"""Manual/hand-labeled data — deliberately its own sqlite file (.media/manual.db),
independent of media.db, because it is the ground truth for future fine-tuning
(YOLO / face-recognition) and must never be touched by bulk ML re-indexing.

Every table here identifies a file by its content checksum (media.db's files.checksum),
never by media.db's files.id. That id is an arbitrary AUTOINCREMENT value scoped to
whatever media.db happens to exist right now — it's reassigned on every rescan order
change and has no meaning at all if media.db is ever rebuilt from scratch. Checksum is
the one thing that's actually stable: the same photo bytes always hash the same way,
so a tag/face/set-membership recorded against a checksum stays correctly attached to
that photo forever, independent of anything that ever happens to media.db."""
import os
import json
import re
import shutil
import sqlite3
import threading
import time
from collections import Counter

from media_manager.database import ThreadLocalDB
from media_manager.migrations import MIGRATIONS

# Auto-generated identity names. 'Unnamed N' is what every new placeholder gets
# (generate_placeholder_identity_name); 'Unknown N' is the legacy scheme that older
# rows may still carry. Both are recognised; only 'Unnamed N' is ever minted.
PLACEHOLDER_NAME_RE = re.compile(r'^(?:Unnamed|Unknown) (\d+)$')


def is_placeholder_identity_name(name):
    """True for an auto-generated placeholder name ('Unnamed N' or legacy 'Unknown N')."""
    return bool(PLACEHOLDER_NAME_RE.match(name or ''))


def _bbox_iou(a, b):
    """Intersection-over-union of two [x1,y1,x2,y2] boxes. Used to recognise that a
    freshly re-detected face is the SAME face as one already stored (the InsightFace
    detector is deterministic, so re-running it on an unchanged image reproduces each
    box almost exactly) — so re-detection re-attaches to the existing row instead of
    cloning it."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


# IoU at/above which two boxes on the same photo+frame are treated as the same face.
# A deterministic detector reproduces a box at ~1.0; two different people's faces
# essentially never overlap this much, so this is safe against false merges.
FACE_SAME_BOX_IOU = 0.7

# Cosine similarity above which a newly detected face is auto-assigned to a known
# identity without asking — deliberately stricter than the 0.45 "suggest a match and
# let a human confirm" threshold used elsewhere, since auto-assignment has no human
# in the loop to catch a wrong guess.
AUTO_MATCH_THRESHOLD = 0.6


def trust_matching_enabled():
    """Trust-aware auto-matching (see ManualDB.get_trusted_face_matrix). MEDIA_FACE_TRUST_MATCHING=0
    is the escape hatch back to "every named face is a reference"."""
    return os.environ.get('MEDIA_FACE_TRUST_MATCHING', '1').strip().lower() not in ('0', 'false', 'no', 'off')


AI_CATEGORY_NAME = 'ai'


def include_ai_enabled():
    """Photos in the `ai` category are normally kept out of face matching (their faces are
    never a reference an auto-match scores against) and out of set suggestions.
    MEDIA_INCLUDE_AI=1 puts them back in everywhere (read once per process, like the other
    MEDIA_* switches; the per-request `include_ai` param on the set-search endpoints
    overrides it for that call)."""
    return os.environ.get('MEDIA_INCLUDE_AI', '0').strip().lower() in ('1', 'true', 'yes', 'on')


# SQL fragment: a faces row whose photo is in the `ai` category (case-insensitive).
_NOT_AI_FACE_SQL = (" AND checksum NOT IN (SELECT fc.checksum FROM file_categories fc "
                    "JOIN categories c ON c.id = fc.category_id WHERE LOWER(c.name) = 'ai')")


def run_migrations(db_path, apply=False):
    """Checks/applies every pending schema migration in media_manager/migrations/
    against a raw manual.db connection — never through ManualDB, whose
    _create_tables() fail-loud-guards against any pending migration (a ManualDB
    can't be constructed until migrations are applied). Backs `media migrate`
    (media.py), not run automatically at app startup.

    Tracked in the `migration_state` table (one row per migration id), so this
    is safe to run repeatedly — a migration already recorded there is skipped
    without even calling its describe_pending/apply. A migration whose
    describe_pending() says there's nothing to do (a fresh install, or a
    manual.db already in the target shape from before this migration existed)
    is recorded as applied immediately, with no write beyond that bookkeeping
    row, so it's not re-checked on every future startup either.

    apply=False (default): reports what's pending, writes nothing else.
    apply=True: backs up db_path once, before the first pending migration
    (shutil.copyfile with a timestamp suffix, same pattern as
    migrate_file_identity.py) — not once per migration, since one backup
    covers the whole run. Each migration then runs inside its own transaction
    — SQLite's DDL is fully transactional, so a failure rolls back that one
    migration cleanly (leaving its target tables completely untouched) and
    this stops immediately without attempting any later migrations.

    Returns a list of report strings, one per migration that was pending (or
    a single "nothing pending" message if none were). Raises on failure
    (never swallows an exception) — the caller (media.py's `migrate` command)
    is expected to let it propagate."""
    if not os.path.isfile(db_path):
        return [f"{db_path} does not exist yet — nothing to migrate."]

    conn = sqlite3.connect(db_path, isolation_level=None)  # explicit BEGIN/COMMIT below, not pysqlite's implicit one
    reports = []
    backup_path = None
    try:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS migration_state (
                key TEXT PRIMARY KEY,
                done_at INTEGER NOT NULL
            )
        ''')
        for migration in MIGRATIONS:
            already_applied = conn.execute(
                'SELECT 1 FROM migration_state WHERE key = ?', (migration.ID,)
            ).fetchone() is not None
            if already_applied:
                continue

            pending_desc = migration.describe_pending(conn)
            if pending_desc is None:
                conn.execute(
                    'INSERT OR IGNORE INTO migration_state (key, done_at) VALUES (?, ?)',
                    (migration.ID, int(time.time()))
                )
                continue

            reports.append(f'{migration.ID}: {pending_desc}')
            if not apply:
                continue

            if backup_path is None:
                backup_path = f'{db_path}.bak-{time.strftime("%Y%m%d%H%M%S")}'
                shutil.copyfile(db_path, backup_path)

            try:
                conn.execute('BEGIN IMMEDIATE')
                result = migration.apply(conn)
                conn.execute(
                    'INSERT OR IGNORE INTO migration_state (key, done_at) VALUES (?, ?)',
                    (migration.ID, int(time.time()))
                )
                conn.execute('COMMIT')
                reports[-1] = f'{migration.ID}: {result}. Backup: {backup_path}'
            except Exception as exc:  # hook-allow: broad — rollback then re-raise
                conn.execute('ROLLBACK')
                raise RuntimeError(
                    f"Migration '{migration.ID}' failed and was rolled back — manual.db "
                    f"is unchanged (a backup was also taken at {backup_path} before "
                    f"starting, just in case): {exc}"
                ) from exc

        if not reports:
            return ['Nothing pending — manual.db is already up to date.']
        if not apply:
            reports.append('Re-run with --apply to perform these migration(s).')
        return reports
    finally:
        conn.close()


class ManualDB(ThreadLocalDB):
    def __init__(self, db_path):
        super().__init__(db_path)
        self._create_tables()
        # Cache invalidation for the face-embedding matrices below. Every method
        # that inserts/updates/deletes a row in `faces` bumps self._face_ver; each
        # cached matrix accessor stores the version it was built at and rebuilds
        # only when that stored version != self._face_ver. Coarse over-invalidation
        # (bumping on a write that couldn't actually change the matrix, e.g. a
        # favorite bump) is deliberately fine — a stale-cache MISS is not. Shared
        # single-process cache (uvicorn --workers 1); the lock guards concurrent
        # rebuilds across request threads (ThreadLocalDB gives each thread its own
        # connection, but these Python-side attributes are shared on the instance).
        self._face_ver = 0
        self._matrix_lock = threading.Lock()
        self._named_matrix_cache = None   # (version, (identities, matrix))
        self._all_faces_matrix_cache = None  # (version, (face_ids, checksums, identities, matrix))
        self._trusted_matrix_cache = None  # (version, (identities, matrix, weights))

    def _create_tables(self):
        cur = self.conn.cursor()

        # Fail loudly if this is an old file_id-keyed manual.db, rather than letting
        # 'CREATE TABLE IF NOT EXISTS' silently no-op and crash confusingly on the
        # first query that references the (missing) checksum column.
        existing_tag_cols = {row[1] for row in cur.execute('PRAGMA table_info(tags)')}
        if 'file_id' in existing_tag_cols and 'checksum' not in existing_tag_cols:
            raise RuntimeError(
                "This manual.db is still on the old file_id-keyed schema (file_id "
                "referenced media.db's arbitrary, rebuild-unstable row id). There is "
                "no automatic migration for this — file_id alone can't be reliably "
                "mapped to a checksum after the fact. If you still have the old "
                "media.db this manual.db was created against, a one-off script could "
                "resolve file_id -> checksum from it before rebuilding either db. "
                "Otherwise, this manual.db needs to be recreated from scratch."
            )
        # Fail loudly if any registered migration (media_manager/migrations/) is
        # still pending, rather than letting 'CREATE TABLE IF NOT EXISTS' silently
        # no-op against an old shape and crash confusingly on the first query that
        # expects the new one. Unlike the additive migrations elsewhere in this
        # method (simple ADD COLUMN + backfill, safe to run silently), a pending
        # migration here is a genuine data-rewriting change — deliberately NOT run
        # automatically. See `media migrate --apply`.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS migration_state (
                key TEXT PRIMARY KEY,
                done_at INTEGER NOT NULL
            )
        ''')
        pending_ids = []
        for migration in MIGRATIONS:
            applied = cur.execute('SELECT 1 FROM migration_state WHERE key = ?', (migration.ID,)).fetchone()
            if applied:
                continue
            if migration.describe_pending(cur) is not None:
                pending_ids.append(migration.ID)
        if pending_ids:
            raise RuntimeError(
                "manual.db has pending schema migration(s): " + ', '.join(pending_ids) + ". Run:\n"
                "    media migrate --dry-run   # see what would change, writes nothing\n"
                "    media migrate --apply     # backs up manual.db, then migrates\n"
                "first. Nothing has been written by this run."
            )

        cur.execute('''
            CREATE TABLE IF NOT EXISTS tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL UNIQUE,
                created_at INTEGER NOT NULL
            )
        ''')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_tags (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                checksum TEXT NOT NULL,
                tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
                polarity TEXT NOT NULL DEFAULT 'positive',
                x1 REAL, y1 REAL, x2 REAL, y2 REAL,
                image_width INTEGER, image_height INTEGER,
                frame_index INTEGER,
                favorite INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL
            )
        ''')
        # Read-only convenience view exposing every file_tags column plus the joined
        # tag label (mirrors sets_with_studio) — every read site that used to select
        # straight from the old flat `tags` table and read row['label'] directly can
        # just select FROM this instead of rewriting its own join.
        cur.execute('''
            CREATE VIEW IF NOT EXISTS file_tags_with_label AS
            SELECT ft.*, t.label AS label
            FROM file_tags ft
            JOIN tags t ON t.id = ft.tag_id
        ''')

        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_favorites (
                checksum TEXT PRIMARY KEY,
                created_at INTEGER NOT NULL,
                count INTEGER NOT NULL DEFAULT 1
            )
        ''')
        # Favorites are a counter now, not a toggle. A row's presence still means
        # "favorited" (count > 0) so all the existing presence-based queries stay
        # correct; the count column just records how many times it was bumped.
        existing_fav_cols = {row[1] for row in cur.execute('PRAGMA table_info(file_favorites)')}
        if 'count' not in existing_fav_cols:
            cur.execute('ALTER TABLE file_favorites ADD COLUMN count INTEGER NOT NULL DEFAULT 1')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_titles (
                checksum TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
        ''')
        # Trash: a soft-delete holding area (checksum-keyed like everything here). Placing
        # a file here marks it for eventual removal WITHOUT deleting any bytes or labels —
        # it stays fully reversible (restore_from_trash). Actual on-disk deletion is a
        # separate, deliberate step that is intentionally NOT implemented yet. `reason`
        # records why ('duplicate','low_quality','damaged','manual', ...), `kept_checksum`
        # records the survivor it was merged into (provenance), and `note` holds free-form
        # context (e.g. the original path/folder) so nothing is lost when it's cleared.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS trash (
                checksum TEXT PRIMARY KEY,
                reason TEXT,
                kept_checksum TEXT,
                source_file_id INTEGER,
                note TEXT,
                created_at INTEGER NOT NULL
            )
        ''')
        # Path-level trash for exact duplicates: an on-disk copy whose bytes the library
        # already tracks at another path (`kept_path`). The checksum-keyed `trash` above
        # can't hold these — trashing the shared checksum would trash the kept original
        # too. Filled by the web's "Track this folder" instead of duplicates.txt; nothing
        # is deleted. Restoring one tracks it as a second location of the same content.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS trashed_paths (
                path TEXT PRIMARY KEY,
                checksum TEXT NOT NULL,
                kept_path TEXT,
                reason TEXT,
                created_at INTEGER NOT NULL
            )
        ''')
        # Exact duplicates (same bytes at several paths) a human decided to keep in full
        # on /duplicates — hidden there until the content shows up at more paths.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS exact_dup_kept (
                checksum TEXT PRIMARY KEY,
                path_count INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            )
        ''')
        # generated_artifacts: images/videos this app produced FROM a set (collages,
        # slideshows, and later AI-generated media). Kept out of the `files` library
        # (their `path` is under generated/, which scans skip) and recorded here so
        # they can be listed/browsed and, crucially, labelled by `origin`:
        #   'composite' = real photos stitched (NOT AI)   'ai' = model-synthesized.
        # `kind` = collage|slideshow|... ; `params` = JSON (model, seed, prompt, ...)
        # for reproducibility. `path` is relative to data_root.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS generated_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                set_id INTEGER,
                kind TEXT NOT NULL,
                origin TEXT NOT NULL,
                path TEXT NOT NULL,
                media_type TEXT,
                model TEXT,
                params TEXT,
                created_at INTEGER NOT NULL
            )
        ''')
        # not_a_duplicate: pairs of checksums the user confirmed are NOT duplicates (e.g.
        # a burst that merely looks alike). Canonical order (checksum_a < checksum_b) so a
        # pair is stored once; the near-dup grouper skips these so they never resurface.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS not_a_duplicate (
                checksum_a TEXT NOT NULL,
                checksum_b TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (checksum_a, checksum_b)
            )
        ''')
        # Manually-captured video frames: each still (child_checksum, a hidden file in
        # media.db) links back to the source video (parent_checksum) + the timestamp it
        # was grabbed at. Lets the video's page list its saved frames and a captured
        # still link back to its video. Checksum-keyed like everything else here.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS frame_captures (
                child_checksum TEXT PRIMARY KEY,
                parent_checksum TEXT NOT NULL,
                time_ms INTEGER NOT NULL,
                created_at INTEGER NOT NULL
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_frame_captures_parent ON frame_captures (parent_checksum)')
        # Marks a video whose frames have already been face-scanned by the bulk
        # "Scan video frames for faces" job, so a re-run skips it (the scan is expensive).
        # Additive/idempotent — keyed by the video's content checksum like everything here.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS video_frame_scans (
                checksum TEXT PRIMARY KEY,
                scanned_at INTEGER NOT NULL
            )
        ''')
        # Experimental age/gender estimation (MiVOLO, run in an isolated venv — see
        # age_estimator.py) — deliberately its own table, not touching files/faces at
        # all, so the whole feature can be dropped with a single DROP TABLE if it
        # doesn't work out. checksum+face_ref are logical references (the same
        # "auto:<id>"/"manual:<id>" strings used everywhere else for faces), not a
        # SQL foreign key, since a face's real row lives in one of two different
        # tables depending on whether it's auto-detected or manually confirmed.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS face_age_estimates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                checksum TEXT NOT NULL,
                face_ref TEXT NOT NULL,
                age REAL,
                gender TEXT,
                model TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                UNIQUE(face_ref, model)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_age_estimates_checksum ON face_age_estimates (checksum)')
        # NSFW score per photo (nsfw_detector.py): one row per checksum. `detections` keeps the
        # RAW NudeNet output as JSON so the 0..1 `score` can be recomputed (rescore_nsfw) after
        # re-tuning the label weights, without re-scanning the library. `reviewed_ok` = a human
        # looked at it and cleared it (hidden from the review queue, score untouched).
        cur.execute('''
            CREATE TABLE IF NOT EXISTS nsfw_scores (
                checksum TEXT PRIMARY KEY,
                score REAL NOT NULL,
                detections TEXT NOT NULL,
                model TEXT NOT NULL,
                reviewed_ok INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_nsfw_scores_score ON nsfw_scores (score)')
        # A studio is one-per-set (not multi-valued like tags/categories), so this is
        # a plain id'd lookup table (same shape as `categories`) referenced by a
        # single FK column on `sets` — no join table needed.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS studios (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                created_at INTEGER NOT NULL
            )
        ''')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS sets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                studio TEXT,
                created_at INTEGER NOT NULL,
                favorite INTEGER NOT NULL DEFAULT 0,
                UNIQUE(name, studio)
            )
        ''')
        existing_set_cols = {row[1] for row in cur.execute('PRAGMA table_info(sets)')}
        if 'favorite' not in existing_set_cols:
            cur.execute('ALTER TABLE sets ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0')
        # studio used to be a free-text column directly on sets (no id — the
        # UNIQUE(name, studio) above was already dead weight even then, since
        # SQLite treats every NULL studio as distinct for UNIQUE purposes, see
        # find_sets_by_name's docstring), so renaming a studio meant a blind
        # UPDATE ... WHERE studio = ? string rewrite across every set instead of
        # renaming one row. Migrated once into the real `studios` table above,
        # dedup'd by exact name, via a plain ALTER TABLE ADD COLUMN + backfill
        # rather than the file_sets-style rename+recreate+copy+drop: sets.id is
        # referenced by file_sets/file_set_exclusions/identity_set_assignments/
        # set_aliases, so rebuilding this table would mean carefully preserving
        # every existing id and the sqlite_sequence counter — real risk for no
        # benefit when only a column (not the primary key) is changing.
        #
        # The old `studio` column itself is deliberately NOT dropped afterward
        # (app code never reads/writes it again once studio_id exists — see
        # sets_with_studio below) — SQLite's ALTER TABLE DROP COLUMN refuses to
        # drop a column that's part of a table-level constraint, and it's still
        # named in UNIQUE(name, studio) above; dropping that constraint needs
        # the same disruptive full rebuild this approach exists to avoid, so
        # the column is left behind as harmless dead weight instead.
        if 'studio' in existing_set_cols and 'studio_id' not in existing_set_cols:
            cur.execute('ALTER TABLE sets ADD COLUMN studio_id INTEGER REFERENCES studios(id)')
            cur.execute('''
                INSERT OR IGNORE INTO studios (name, created_at)
                SELECT DISTINCT studio, ? FROM sets WHERE studio IS NOT NULL AND studio != ''
            ''', (int(time.time()),))
            cur.execute('''
                UPDATE sets SET studio_id = (SELECT id FROM studios WHERE studios.name = sets.studio)
                WHERE sets.studio IS NOT NULL AND sets.studio != ''
            ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_sets_studio_id ON sets (studio_id)')
        # Read-only convenience view exposing every current `sets` column (the old
        # `studio` text column deliberately excluded, per above — replaced by the
        # freshly joined name under the same key) plus the joined studio *name*
        # (mirrors database.py's files_with_path view over files+file_paths) —
        # every read site that used to do `SELECT * FROM sets`/`s.*` and read
        # row['studio'] directly can just select FROM this instead of rewriting
        # its own join. Writes still go through the real `sets`/`studios` tables
        # — views aren't written to.
        cur.execute('''
            CREATE VIEW IF NOT EXISTS sets_with_studio AS
            SELECT s.id, s.name, s.created_at, s.favorite, s.studio_id, st.name AS studio
            FROM sets s
            LEFT JOIN studios st ON st.id = s.studio_id
        ''')

        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_sets (
                checksum TEXT NOT NULL,
                set_id INTEGER NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (checksum, set_id)
            )
        ''')
        # file_sets used to have a bare UNIQUE on checksum, limiting a file to one set.
        # SQLite can't ALTER a table's primary key in place, so rebuild it if it's still
        # in that old single-set-per-file shape (detected by the composite PK being
        # absent — a freshly created table above already has it).
        file_sets_pk_cols = {row[1] for row in cur.execute('PRAGMA table_info(file_sets)') if row[5] > 0}
        if file_sets_pk_cols != {'checksum', 'set_id'}:
            cur.execute('ALTER TABLE file_sets RENAME TO file_sets_old')
            cur.execute('''
                CREATE TABLE file_sets (
                    checksum TEXT NOT NULL,
                    set_id INTEGER NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
                    created_at INTEGER NOT NULL,
                    PRIMARY KEY (checksum, set_id)
                )
            ''')
            cur.execute('''
                INSERT INTO file_sets (checksum, set_id, created_at)
                SELECT checksum, set_id, created_at FROM file_sets_old
            ''')
            cur.execute('DROP TABLE file_sets_old')
        # checksum (leftmost of the PK above) is already indexed via the PK itself,
        # but set_id alone is not — every "which files are in set X" lookup
        # (get_files_by_set, used once per set on /sets, /studios, and the
        # set-similarity ranking helpers) filters by set_id alone and was doing a
        # full table scan without this.
        cur.execute('CREATE INDEX IF NOT EXISTS idx_file_sets_set_id ON file_sets (set_id)')
        # Manual per-set ordering: a nullable rank so a user can arrange a set's
        # files in an arbitrary order on the web set page. NULL means "never
        # manually positioned" and sorts last, falling back to created_at (see
        # get_files_by_set's manual_order path). A plain ADD COLUMN is safe here
        # (unlike the PK rebuild above) since only a column, not the key, changes.
        file_sets_cols = {row[1] for row in cur.execute('PRAGMA table_info(file_sets)')}
        if 'position' not in file_sets_cols:
            cur.execute('ALTER TABLE file_sets ADD COLUMN position INTEGER')
        # A human-confirmed "this file does NOT belong in this set" — the
        # negative counterpart to file_sets, same (checksum, set_id) shape,
        # scoped per-set (unlike faces' single global `rejected` flag, since
        # a file can genuinely belong to one set while being a confirmed
        # non-match for another). Kept as real ground truth like everything
        # else in this file, not just a session-scoped UI convenience — see
        # this module's docstring on why manual decisions are never thrown
        # away here, even ones that only exist to say "not this".
        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_set_exclusions (
                checksum TEXT NOT NULL,
                set_id INTEGER NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (checksum, set_id)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_file_set_exclusions_set_id ON file_set_exclusions (set_id)')
        # A human-confirmed "this person appears somewhere in this photo,"
        # independent of any specific detected face — no bbox, no embedding.
        # Exists for photos where face detection missed the person entirely
        # (turned away, obscured, out of frame at detection time, etc.) but a
        # human still recognizes them; the regular per-face path
        # (add_manual_face/promote_auto_face, which always carries a real
        # ArcFace embedding) stays how every other identity confirmation is
        # recorded, so this table is never mistaken for training data about
        # what a face looks like — it only ever answers "who's in this photo."
        cur.execute('''
            CREATE TABLE IF NOT EXISTS identity_photo_assignments (
                checksum TEXT NOT NULL,
                identity TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (checksum, identity)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_identity_photo_assignments_identity ON identity_photo_assignments (identity)')
        # A human-confirmed "this person appears in this set" — a single link, not
        # one row per member photo. Deliberately dynamic: which photos that implies
        # is resolved at read time from the set's current membership (see
        # get_sets_linked_to_identity's callers), so adding a photo to a linked set
        # later makes it "theirs" automatically, with no re-confirmation and no
        # extra row written.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS identity_set_assignments (
                set_id INTEGER NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
                identity TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (set_id, identity)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_identity_set_assignments_identity ON identity_set_assignments (identity)')
        # "This person does NOT belong on this set's roster" — same reasoning as
        # file_set_exclusions above, just for a person instead of a photo. Needed
        # because a person can end up on a set's "People present" list without
        # ever being explicitly linked (identity_set_assignments): a detected
        # face, or a whole-photo assignment, on one of the set's own photos is
        # enough (see get_people_present_in_set/get_all_people_for_sets). Without
        # this table there'd be no way to remove such a person from the set's
        # people list — unlink_identity_from_set only has a row to delete for the
        # explicit-link source, so removal has to also suppress the other two.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS identity_set_exclusions (
                set_id INTEGER NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
                identity TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (set_id, identity)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_identity_set_exclusions_identity ON identity_set_exclusions (identity)')
        # Alternate names for a set ("bts22" for "Behind The Scenes 2022") — same
        # shape/reasoning as identity_aliases below: a lookup convenience only,
        # never written onto the set's own name/studio columns, resolved back to
        # the owning set_id at search time (see resolve_set_alias). PK on alias
        # alone keeps an alias unambiguous across every set, same as identities.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS set_aliases (
                set_id INTEGER NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
                alias TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (alias)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_set_aliases_set_id ON set_aliases (set_id)')
        # Alternate names for an identity ("girlfriend" / "babe" both meaning the
        # same person) — purely a lookup convenience layered on top of the single
        # canonical `identity` string every faces/assignment row actually stores;
        # an alias is never written onto a face/assignment row itself, only
        # resolved back to its canonical identity at lookup time (see
        # resolve_identity_name), so renaming the canonical identity doesn't
        # require touching every alias row's meaning, just its `identity` column.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS identity_aliases (
                identity TEXT NOT NULL,
                alias TEXT NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (alias)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_identity_aliases_identity ON identity_aliases (identity)')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                temperature REAL NOT NULL DEFAULT 0.75,
                created_at INTEGER NOT NULL
            )
        ''')
        # Categories are multi-valued: a file can carry any number of manual
        # category assignments (one row per (checksum, category_id) pair), plus
        # per-category rejections — "confirmed NOT in category X" — recorded the
        # same way file_set_exclusions already records "confirmed not in set X"
        # (see exclude_file_from_set's docstring for the same reasoning: this is
        # the category-suggestion swipe stream's reject action, permanent ground
        # truth, not a session-only convenience).
        #
        # file_category_overrides used to be the single table here: checksum as a
        # bare PRIMARY KEY (one category per file), with a category_id IS NULL row
        # meaning "human explicitly said no category" (a global flag, since only
        # one category could ever apply anyway). That shape can't hold more than
        # one real category per file, so it's split into the two tables below and
        # migrated once if the old table is still present — the old global
        # "no category" rows have no clean per-category equivalent to migrate
        # into and are simply dropped (a rare edge case; the file just starts
        # fresh with no manual categories and no exclusions instead).
        old_overrides_exists = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='file_category_overrides'"
        ).fetchone() is not None
        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_categories (
                checksum TEXT NOT NULL,
                category_id INTEGER NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (checksum, category_id)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_file_categories_category ON file_categories (category_id)')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_category_exclusions (
                checksum TEXT NOT NULL,
                category_id INTEGER NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (checksum, category_id)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_file_category_exclusions_category ON file_category_exclusions (category_id)')

        # Locations — a named place (optional physical coordinates) assignable to
        # a photo, a set, and a studio (a studio may have many). Multi-valued, same
        # shape as categories: the entity lives in `locations`, with a link table
        # per target keyed the way manual.db keys each of those (checksum for files,
        # the entity id for sets/studios). EXIF-derived per-photo coordinates live
        # separately in media.db (files.gps_lat/gps_lon) — these are the user's
        # curated named places.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS locations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                gps_lat REAL,
                gps_lon REAL,
                created_at INTEGER NOT NULL
            )
        ''')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_locations (
                checksum TEXT NOT NULL,
                location_id INTEGER NOT NULL REFERENCES locations(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (checksum, location_id)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_file_locations_location ON file_locations (location_id)')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS set_locations (
                set_id INTEGER NOT NULL REFERENCES sets(id) ON DELETE CASCADE,
                location_id INTEGER NOT NULL REFERENCES locations(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (set_id, location_id)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_set_locations_location ON set_locations (location_id)')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS studio_locations (
                studio_id INTEGER NOT NULL REFERENCES studios(id) ON DELETE CASCADE,
                location_id INTEGER NOT NULL REFERENCES locations(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (studio_id, location_id)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_studio_locations_location ON studio_locations (location_id)')
        # A human-confirmed "this photo was NOT taken at this place" — the negative
        # counterpart to file_locations, exactly the shape/reasoning of
        # file_set_exclusions (see its comment above): the location page's
        # suggestion swipe stack needs somewhere permanent to record a reject, or
        # the same photo is re-ranked and re-offered on every refill. Scoped
        # per-location because a photo genuinely belonging to one place says
        # nothing about another.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_location_exclusions (
                checksum TEXT NOT NULL,
                location_id INTEGER NOT NULL REFERENCES locations(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (checksum, location_id)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_file_location_exclusions_location ON file_location_exclusions (location_id)')
        # Marked objects — the human ground truth for object-exemplar location
        # search. Each location has named bounding boxes drawn on its photos
        # (e.g. "brown couch", "folding fan", "tiles"). positive rows = objects
        # to search for (the marked exemplars the search UI offers as selectable
        # objects); negative rows = location-specific "looks similar but not this"
        # regions recorded from rejected search results. Box coords are in the
        # photo's ORIGINAL pixels (x1,y1,x2,y2 with image_width/image_height so a
        # resized render can rescale). checksum-keyed ground truth, same as the
        # location link tables above.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS location_objects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                checksum TEXT NOT NULL,
                x1 REAL, y1 REAL, x2 REAL, y2 REAL,
                image_width INTEGER, image_height INTEGER,
                polarity TEXT NOT NULL DEFAULT 'positive',
                created_at INTEGER NOT NULL
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_location_objects_loc ON location_objects(location_id)')
        # A studio assigned directly to an individual file (photo/video), multi-valued,
        # exactly like file_locations/file_categories — studios used to be a set-only
        # attribute (sets.studio_id); this lets an item carry a studio of its own.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS file_studios (
                checksum TEXT NOT NULL,
                studio_id INTEGER NOT NULL REFERENCES studios(id) ON DELETE CASCADE,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (checksum, studio_id)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_file_studios_studio ON file_studios (studio_id)')
        if old_overrides_exists:
            cur.execute('''
                INSERT OR IGNORE INTO file_categories (checksum, category_id, created_at)
                SELECT checksum, category_id, created_at FROM file_category_overrides
                WHERE category_id IS NOT NULL
            ''')
            cur.execute('DROP TABLE file_category_overrides')

        cur.execute('''
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                checksum TEXT NOT NULL,
                identity TEXT,
                x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                embedding BLOB NOT NULL,
                bbox_source TEXT NOT NULL,
                source_face_id INTEGER,
                image_width INTEGER,
                image_height INTEGER,
                rejected INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                frame_index INTEGER,
                favorite INTEGER NOT NULL DEFAULT 0,
                reviewed_ok INTEGER NOT NULL DEFAULT 0
            )
        ''')
        existing_face_cols2 = {row[1] for row in cur.execute('PRAGMA table_info(faces)')}
        if 'frame_index' not in existing_face_cols2:
            cur.execute('ALTER TABLE faces ADD COLUMN frame_index INTEGER')
        if 'favorite' not in existing_face_cols2:
            cur.execute('ALTER TABLE faces ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0')
        # "A human verified this face is this person": set by the person cleanup's
        # swipe "keep". Also set by an older, since-removed review queue, so rows
        # carrying it are protected from any automatic removal.
        if 'reviewed_ok' not in existing_face_cols2:
            cur.execute('ALTER TABLE faces ADD COLUMN reviewed_ok INTEGER NOT NULL DEFAULT 0')
        # Quarter-turns (0..3, clockwise) to apply to this face's crop when rendering
        # it — set when a user manually rotates a sideways/upside-down face while
        # naming it; the stored embedding is re-computed at the same orientation so
        # display and matching agree.
        if 'rotation' not in existing_face_cols2:
            cur.execute('ALTER TABLE faces ADD COLUMN rotation INTEGER NOT NULL DEFAULT 0')
        # When the user picked this face as its person's profile picture (📌 on
        # /person/{name}); the newest non-rejected one per identity wins over the
        # automatic "first/newest face" choice everywhere a person's crop is shown.
        # Lives on the face row so renames and merges carry it along.
        if 'profile_at' not in existing_face_cols2:
            cur.execute('ALTER TABLE faces ADD COLUMN profile_at INTEGER')
        # How this face's person-assignment came to be: 'auto' (the auto-matcher promoted
        # it, no human involved), 'human' (someone named/confirmed/assigned it), NULL
        # (written before this column existed: unknown). The person cleanup only ever
        # touches 'auto' rows (and NULL ones when the user opts in) -- see
        # person_cleanup.eligibility.
        if 'origin' not in existing_face_cols2:
            cur.execute('ALTER TABLE faces ADD COLUMN origin TEXT')
        # Trust tier of a named face (3 manual/anchor, 2 swipe-approved, 1 auto, 0 unknown;
        # see person_cleanup.face_trust). Additive; filled once by _migrate_face_trust.
        if 'trust' not in existing_face_cols2:
            cur.execute('ALTER TABLE faces ADD COLUMN trust INTEGER NOT NULL DEFAULT 0')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_file_tags_checksum ON file_tags (checksum)')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_file_tags_tag_id ON file_tags (tag_id)')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_manual_faces_checksum ON faces (checksum)')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_manual_faces_identity ON faces (identity)')
        cur.execute(
            'CREATE UNIQUE INDEX IF NOT EXISTS idx_manual_faces_source '
            'ON faces (source_face_id) WHERE source_face_id IS NOT NULL'
        )
        # Body identities — the ground-truth mirror of `faces`, for "who" a body
        # crop is (clothing/pose/build via a body embedding, not a face). Kept here in manual.db
        # keyed by checksum (not in media.db's derived, rebuildable body_embeddings)
        # for the same reason faces.identity lives here: a label a human made must
        # survive a media.db rescan. `source_body_id` points back at the media.db
        # body_embeddings row the label was made from (when it came from the swipe
        # stream or "Label person"), so the suggestion stream can exclude bodies
        # already decided for a person. A `rejected=1` row is a kept hard-negative
        # ("this body is NOT <identity>") so the stream never re-offers it.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS body_identities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                checksum TEXT NOT NULL,
                identity TEXT,
                x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                embedding BLOB NOT NULL,
                model TEXT NOT NULL,
                source_body_id INTEGER,
                image_width INTEGER,
                image_height INTEGER,
                rejected INTEGER NOT NULL DEFAULT 0,
                created_at INTEGER NOT NULL,
                frame_index INTEGER,
                source TEXT NOT NULL DEFAULT 'manual'
            )
        ''')
        # `source` tells a human label ('manual') from one inferred by geometry
        # ('face-link': the body box that contained a named face). Auto links are
        # overridable — a manual label or a body-swipe reject on the same body wins —
        # so a wrong containment guess is never permanent. ALTER for pre-existing DBs.
        _bi_cols = {row[1] for row in cur.execute('PRAGMA table_info(body_identities)')}
        if 'source' not in _bi_cols:
            cur.execute("ALTER TABLE body_identities ADD COLUMN source TEXT NOT NULL DEFAULT 'manual'")
        cur.execute('CREATE INDEX IF NOT EXISTS idx_body_identities_checksum ON body_identities (checksum)')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_body_identities_identity ON body_identities (identity)')
        cur.execute(
            'CREATE UNIQUE INDEX IF NOT EXISTS idx_body_identities_source '
            'ON body_identities (source_body_id) WHERE source_body_id IS NOT NULL'
        )
        # Per-identity face negatives: "this auto-detected face is NOT <identity>".
        # Distinct from reject_auto_face (a GLOBAL 'not a face / not anyone' that pulls
        # the face out of the unknown pool): a negative keeps the face available to be
        # matched to the RIGHT person, it just bars this one identity. Keyed by
        # source_face_id (the media.db auto face id) because that survives the face
        # being returned to the unknown pool. Written by the /person cleanup (new anchor-based one).
        cur.execute('''
            CREATE TABLE IF NOT EXISTS face_identity_negatives (
                source_face_id INTEGER NOT NULL,
                identity       TEXT NOT NULL,
                created_at     INTEGER NOT NULL,
                UNIQUE(source_face_id, identity)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_face_neg_identity ON face_identity_negatives (identity)')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_face_neg_source ON face_identity_negatives (source_face_id)')
        # Person cleanup (anchor-based): the anchors the user picked per person, and an
        # audit/undo log of every removal / sticky keep. A batch row is one user action
        # (kind 'bulk' = "Remove N far faces", 'swipe_remove' / 'swipe_keep' = one card);
        # an item row keeps the face's full pre-change row (JSON) so undo can put it back
        # exactly. Additive only; nothing else reads these tables.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS person_cleanup_anchors (
                identity   TEXT NOT NULL,
                face_id    INTEGER NOT NULL,
                created_at INTEGER NOT NULL,
                PRIMARY KEY (identity, face_id)
            )
        ''')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS person_cleanup_batches (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                identity   TEXT NOT NULL,
                kind       TEXT NOT NULL,
                params     TEXT,
                created_at INTEGER NOT NULL,
                undone_at  INTEGER
            )
        ''')
        cur.execute('''
            CREATE TABLE IF NOT EXISTS person_cleanup_items (
                batch_id        INTEGER NOT NULL,
                face_id         INTEGER NOT NULL,
                source_face_id  INTEGER,
                added_negative  INTEGER NOT NULL DEFAULT 0,
                prev_row        TEXT NOT NULL,
                PRIMARY KEY (batch_id, face_id)
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_pc_batches_identity ON person_cleanup_batches (identity)')
        # An anchor row now means "the user PICKED this face as an anchor": picking promotes
        # it to trust 3, and the tier/origin it had before is kept here so un-picking can
        # put it back. (Rows from before the trust tiers have prev_trust NULL; the
        # migration below promotes them.)
        anchor_cols = {row[1] for row in cur.execute('PRAGMA table_info(person_cleanup_anchors)')}
        for col, ddl in (('prev_trust', 'INTEGER'), ('prev_origin', 'TEXT')):
            if col not in anchor_cols:
                cur.execute(f'ALTER TABLE person_cleanup_anchors ADD COLUMN {col} {ddl}')
        # Face group review (/find_all_faces): auto-face ids of groups the user dismissed
        # as "not one person". Keyed by the media.db face id (same durable-enough key as
        # face_identity_negatives.source_face_id). A recomputed group whose members are
        # mostly in here stays hidden. Additive (CREATE IF NOT EXISTS), so no migration.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS face_group_rejections (
                source_face_id INTEGER PRIMARY KEY,
                batch_id       TEXT NOT NULL,
                created_at     INTEGER NOT NULL
            )
        ''')
        cur.execute('''CREATE TABLE IF NOT EXISTS schema_flags (
                          name TEXT PRIMARY KEY, applied_at INTEGER NOT NULL)''')
        # Persistent positive/negative text prompts attached to a tag/category/set,
        # steering that entity's swipe-suggestion Rocchio centroid (see web.py's
        # _prompt_embeddings) the same way a confirmed/rejected PHOTO already does
        # -- but anchored on a SigLIP 2 text embedding instead, so a brand-new
        # entity with zero examples yet can still rank sensibly from the first
        # swipe. entity_key is the tag's label, or str(category_id)/str(set_id) --
        # a plain string so one table covers every kind without separate FKs.
        cur.execute('''
            CREATE TABLE IF NOT EXISTS entity_prompts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                entity_key TEXT NOT NULL,
                prompt TEXT NOT NULL,
                polarity TEXT NOT NULL DEFAULT 'positive',
                created_at INTEGER NOT NULL
            )
        ''')
        cur.execute('CREATE INDEX IF NOT EXISTS idx_entity_prompts_kind_key '
                    'ON entity_prompts (kind, entity_key)')
        self._migrate_face_trust(cur)
        self.conn.commit()

    # ---- Entity steering prompts (tags/categories/sets -> Rocchio centroid) ---

    def list_entity_prompts(self, kind, entity_key):
        """[{'id','prompt','polarity','created_at'}, ...] for one (kind, entity_key),
        oldest first. kind: 'tag' | 'category' | 'set' | 'location' | 'studio'."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT id, prompt, polarity, created_at FROM entity_prompts
            WHERE kind = ? AND entity_key = ? ORDER BY created_at, id
        ''', (kind, str(entity_key)))
        return [{'id': r[0], 'prompt': r[1], 'polarity': r[2], 'created_at': r[3]}
                for r in cur.fetchall()]

    def add_entity_prompt(self, kind, entity_key, prompt, polarity='positive'):
        if polarity not in ('positive', 'negative'):
            raise ValueError(f"polarity must be 'positive' or 'negative', got {polarity!r}")
        cur = self.conn.cursor()
        cur.execute('''
            INSERT INTO entity_prompts (kind, entity_key, prompt, polarity, created_at)
            VALUES (?, ?, ?, ?, ?)
        ''', (kind, str(entity_key), prompt.strip(), polarity, int(time.time())))
        self.conn.commit()
        return cur.lastrowid

    def update_entity_prompt(self, prompt_id, prompt, polarity=None):
        """Edit a stored prompt's text (and optionally polarity). False if no such id."""
        if polarity is not None and polarity not in ('positive', 'negative'):
            raise ValueError(f"polarity must be 'positive' or 'negative', got {polarity!r}")
        cur = self.conn.cursor()
        if polarity is None:
            cur.execute('UPDATE entity_prompts SET prompt = ? WHERE id = ?', (prompt.strip(), prompt_id))
        else:
            cur.execute('UPDATE entity_prompts SET prompt = ?, polarity = ? WHERE id = ?',
                        (prompt.strip(), polarity, prompt_id))
        self.conn.commit()
        return cur.rowcount > 0

    def remove_entity_prompt(self, prompt_id):
        cur = self.conn.cursor()
        cur.execute('DELETE FROM entity_prompts WHERE id = ?', (prompt_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def move_entity_prompts(self, kind, old_key, new_key, cur=None):
        """Re-key every steering prompt of (kind, old_key) onto (kind, new_key). Used when
        an entity is renamed (tag: keyed by label) or merged into another (set/studio:
        keyed by id). A prompt whose exact (text, polarity) already sits on new_key is
        dropped rather than duplicated, so the destination keeps its own copy. Returns
        the number of rows moved. Pass cur= to run inside the caller's transaction (then
        nothing is committed here)."""
        old_key, new_key = str(old_key), str(new_key)
        if old_key == new_key:
            return 0  # guard: the dedupe below would otherwise match every row
        own = cur is None
        if own:
            cur = self.conn.cursor()
        cur.execute('''
            DELETE FROM entity_prompts
            WHERE kind = ? AND entity_key = ? AND EXISTS (
                SELECT 1 FROM entity_prompts d
                WHERE d.kind = entity_prompts.kind AND d.entity_key = ?
                  AND d.prompt = entity_prompts.prompt AND d.polarity = entity_prompts.polarity)
        ''', (kind, old_key, new_key))
        cur.execute('UPDATE entity_prompts SET entity_key = ? WHERE kind = ? AND entity_key = ?',
                    (new_key, kind, old_key))
        moved = cur.rowcount
        if own:
            self.conn.commit()
        return moved

    def delete_entity_prompts(self, kind, key, cur=None):
        """Delete every steering prompt of (kind, key) -- called when that entity is
        deleted so no prompt is left orphaned. Returns the number of rows deleted.
        cur= runs it inside the caller's transaction (no commit here)."""
        own = cur is None
        if own:
            cur = self.conn.cursor()
        cur.execute('DELETE FROM entity_prompts WHERE kind = ? AND entity_key = ?', (kind, str(key)))
        deleted = cur.rowcount
        if own:
            self.conn.commit()
        return deleted

    def add_face_group_rejection(self, source_face_ids, batch_id):
        """Remember a dismissed face group: its auto-face ids stay 'rejected as a unit'."""
        now = int(time.time())
        cur = self.conn.cursor()
        cur.executemany('INSERT OR REPLACE INTO face_group_rejections '
                        '(source_face_id, batch_id, created_at) VALUES (?, ?, ?)',
                        [(int(i), str(batch_id), now) for i in source_face_ids])
        self.conn.commit()

    def get_face_group_rejected_ids(self):
        """Set of auto-face ids belonging to any dismissed group."""
        cur = self.conn.cursor()
        cur.execute('SELECT source_face_id FROM face_group_rejections')
        return {r[0] for r in cur.fetchall()}

    def clear_face_group_rejections(self):
        cur = self.conn.cursor()
        cur.execute('DELETE FROM face_group_rejections')
        self.conn.commit()
        return cur.rowcount

    def _migrate_face_trust(self, cur):
        """One-time, additive backfill of faces.origin/trust for rows that predate the
        trust tiers (flag 'faces_trust_v1' makes it run once; it also only touches named
        rows still at trust 0, so rows that already carry a trust are never rewritten).
        Mirrors person_cleanup.derive_trust:
          favorite / profile picture / hand-drawn box ........ trust 3, origin 'human'
          reviewed_ok ........................................ trust 2, origin 'human'
          origin 'human' (nothing else) ...................... trust 3
          origin 'auto' or never recorded (NULL) ............. trust 1, origin 'auto'
        Earlier hand picks in person_cleanup_anchors are promoted to 3 (remembering what
        they were). Unnamed rows are left alone."""
        if cur.execute("SELECT 1 FROM schema_flags WHERE name = 'faces_trust_v1'").fetchone():
            return
        cur.execute("""
            UPDATE faces SET
              trust = CASE
                WHEN favorite > 0 OR profile_at IS NOT NULL OR bbox_source != 'auto' THEN 3
                WHEN reviewed_ok THEN 2
                WHEN origin = 'human' THEN 3
                ELSE 1 END,
              origin = CASE
                WHEN favorite > 0 OR profile_at IS NOT NULL OR bbox_source != 'auto' OR reviewed_ok THEN 'human'
                WHEN origin IS NULL THEN 'auto'
                ELSE origin END
            WHERE trust = 0 AND identity IS NOT NULL""")
        cur.execute("""
            UPDATE person_cleanup_anchors SET
              prev_trust = (SELECT CASE WHEN f.reviewed_ok THEN 2 ELSE 1 END FROM faces f WHERE f.id = face_id),
              prev_origin = (SELECT f.origin FROM faces f WHERE f.id = face_id)
            WHERE prev_trust IS NULL AND face_id IN (SELECT id FROM faces WHERE trust < 3)""")
        cur.execute("""
            UPDATE faces SET trust = 3, origin = 'human'
            WHERE trust < 3 AND identity IS NOT NULL
              AND id IN (SELECT face_id FROM person_cleanup_anchors)""")
        cur.execute("INSERT INTO schema_flags (name, applied_at) VALUES ('faces_trust_v1', ?)",
                    (int(time.time()),))

    # ------------------------------------------------------------------
    # Tags
    # ------------------------------------------------------------------

    def _find_or_create_tag(self, label):
        """Exact-match find-or-create for a tag definition row by label (mirrors
        _find_or_create_studio) — the write paths below always resolve/create a tag
        this way rather than storing the label text directly on the instance row."""
        cur = self.conn.cursor()
        row = cur.execute('SELECT id FROM tags WHERE label = ?', (label,)).fetchone()
        if row is not None:
            return row[0]
        cur.execute('INSERT INTO tags (label, created_at) VALUES (?, ?)', (label, int(time.time())))
        return cur.lastrowid

    def add_tag(self, checksum, label, polarity='positive', frame_index=None):
        """Whole-image tag (no bbox). polarity='negative' records a human correction —
        e.g. YOLO detected "car" but there is no car — so it can be excluded from search
        and used to suppress that false-positive detection chip in the UI. frame_index
        set means this tag applies to that one frame of an animated file, not the file
        as a whole."""
        tag_id = self._find_or_create_tag(label.strip())
        cur = self.conn.cursor()
        cur.execute(
            'INSERT INTO file_tags (checksum, tag_id, polarity, x1,y1,x2,y2, image_width,image_height, created_at, frame_index) '
            'VALUES (?,?,?,NULL,NULL,NULL,NULL,NULL,NULL,?,?)',
            (checksum, tag_id, polarity, int(time.time()), frame_index)
        )
        self.conn.commit()
        return cur.lastrowid

    def add_spatial_tag(self, checksum, label, x1, y1, x2, y2, image_width, image_height, frame_index=None, polarity='positive'):
        """A tag scoped to a region — a YOLO-style (image, bbox, label) training
        example. frame_index set means this region is on that specific frame of an
        animated file. polarity='negative' marks this specific region as a
        confirmed NON-example — e.g. a dog, boxed and labeled "monstera plant"
        with polarity='negative', a hard negative for the embedding tag classifier
        (see embedding_tag_classifier.py) — distinct from a whole-image negative
        (add_tag's polarity='negative'), which says "this photo has no X"
        rather than "this specific region here is definitely not X"."""
        tag_id = self._find_or_create_tag(label.strip())
        cur = self.conn.cursor()
        cur.execute(
            'INSERT INTO file_tags (checksum, tag_id, polarity, x1,y1,x2,y2, image_width,image_height, created_at, frame_index) '
            'VALUES (?,?,?,?,?,?,?,?,?,?,?)',
            (checksum, tag_id, polarity, x1, y1, x2, y2, image_width, image_height, int(time.time()), frame_index)
        )
        self.conn.commit()
        return cur.lastrowid

    def remove_tag(self, tag_id):
        """Deletes one tag *instance* row by its own id (the id param here is a
        file_tags.id, i.e. one photo's tag, not the shared tags.id definition)."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM file_tags WHERE id = ?', (tag_id,))
        self.conn.commit()

    def remove_tag_by_label(self, checksum, label, polarity, spatial=False):
        """Delete a single whole-file tag row by (checksum, label, polarity) rather
        than by numeric id — lets a caller (the tag-suggestion swipe stream's undo)
        reverse its own add_tag call without having to thread the row id it never
        asked for back through a fetch response. A label with no matching tag
        definition at all has nothing to delete — no-op, not a create.

        spatial=True instead removes this (checksum, label, polarity)'s REGION rows
        (x1 IS NOT NULL) — the undo for a swipe confirm/reject that stored a box. The
        swipe never learns the new row id (it doesn't read the POST response), and a
        just-decided photo has at most the one region row this undoes."""
        cur = self.conn.cursor()
        row = cur.execute('SELECT id FROM tags WHERE label = ?', (label,)).fetchone()
        if row is None:
            return
        box_clause = 'x1 IS NOT NULL' if spatial else 'x1 IS NULL'
        # Never frame-scoped rows: those belong to one video frame, not the
        # file, and no by-label caller (swipe undo, grid bulk-remove) means
        # them — every feed that shows a by-label chip excludes frame rows.
        cur.execute(
            f'DELETE FROM file_tags WHERE checksum = ? AND tag_id = ? AND polarity = ? '
            f'AND {box_clause} AND frame_index IS NULL',
            (checksum, row[0], polarity)
        )
        self.conn.commit()

    def update_tag_label(self, tag_id, new_label):
        """Fix a typo on THIS ONE photo's tag instance (tag_id here is a file_tags.id) —
        deliberately a per-instance move, not a global rename: resolves/creates the tag
        definition for new_label and repoints just this one instance row to it, so
        every other photo still carrying the old label is unaffected. See
        rename_tag_label for the "rename everywhere" equivalent."""
        new_tag_id = self._find_or_create_tag(new_label.strip())
        cur = self.conn.cursor()
        cur.execute('UPDATE file_tags SET tag_id = ? WHERE id = ?', (new_tag_id, tag_id))
        self.conn.commit()

    def bump_tag_favorite(self, tag_id, delta):
        """Increment/decrement a tag instance's favorite count (floored at 0);
        returns the new count. tag_id is file_tags.id."""
        cur = self.conn.cursor()
        cur.execute('UPDATE file_tags SET favorite = max(0, favorite + ?) WHERE id = ?', (delta, tag_id))
        self.conn.commit()
        row = cur.execute('SELECT favorite FROM file_tags WHERE id = ?', (tag_id,)).fetchone()
        return row[0] if row else 0

    def rename_tag_label(self, old_label, new_label):
        """Renames a label everywhere it's used. If new_label already belongs to a
        *different* tag, this is a real merge — every instance row pointing at the old
        tag is repointed to the existing one and the now-empty old tag row is deleted
        (tags.label is UNIQUE, so two rows can never share a label); otherwise it's a
        plain single-row rename. Mirrors rename_studio exactly."""
        new_label = new_label.strip()
        cur = self.conn.cursor()
        old_row = cur.execute('SELECT id FROM tags WHERE label = ?', (old_label,)).fetchone()
        if old_row is None:
            return
        old_id = old_row[0]
        existing = cur.execute('SELECT id FROM tags WHERE label = ? AND id != ?', (new_label, old_id)).fetchone()
        if existing is not None:
            cur.execute('UPDATE file_tags SET tag_id = ? WHERE tag_id = ?', (existing[0], old_id))
            cur.execute('DELETE FROM tags WHERE id = ?', (old_id,))
        else:
            cur.execute('UPDATE tags SET label = ? WHERE id = ?', (new_label, old_id))
        # Steering prompts are keyed by label: follow the tag to its new label (dupes kept on the target).
        self.move_entity_prompts('tag', old_label, new_label, cur=cur)
        self.conn.commit()

    def delete_tag_label(self, label):
        """Removes the tag everywhere — every instance row cascades away via
        file_tags.tag_id's ON DELETE CASCADE once the definition row is deleted."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM tags WHERE label = ?', (label,))
        self.delete_entity_prompts('tag', label, cur=cur)
        self.conn.commit()

    def get_tags(self, checksum):
        """Return full tag rows (id, label, polarity, x1..y2, image_width, image_height) for a file."""
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM file_tags_with_label WHERE checksum = ? ORDER BY id', (checksum,))
        return cur.fetchall()

    def get_whole_image_tag_labels(self, checksum):
        """Positive whole-file (non-spatial, non-frame-scoped) tag labels — feeds
        card/nav display, never includes negative tags since those are corrections,
        not "this file has X". Frame-scoped tags don't show up in this default list."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT label FROM file_tags_with_label WHERE checksum = ? AND x1 IS NULL AND frame_index IS NULL "
            "AND polarity = 'positive' ORDER BY label",
            (checksum,)
        )
        return [row[0] for row in cur.fetchall()]

    def get_negated_labels(self, checksum):
        """Labels a human has explicitly rejected for this file — used to suppress a
        matching auto-detected class from showing up as a "Detected objects" chip."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT DISTINCT label FROM file_tags_with_label WHERE checksum = ? AND polarity = 'negative'",
            (checksum,)
        )
        return {row[0] for row in cur.fetchall()}

    def get_files_by_tag(self, label, limit=100):
        """Positive matches only — a negative tag is a rejection, it must never match search.
        Tag membership here = a positive whole-image OR region row (any frame); this is the
        canonical 'files that have tag T' definition, shared with list_all_tags (counts).
        list_tags_for_checksums (card chips) is a display subset that omits frame-scoped.
        Returns checksums; resolve to current file_id/path via Database.get_files_by_checksums."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT DISTINCT checksum FROM file_tags_with_label WHERE label = ? AND polarity = 'positive' ORDER BY checksum LIMIT ?",
            (label, limit)
        )
        return [row[0] for row in cur.fetchall()]

    def get_decided_checksums_for_tag(self, label):
        """Checksums with ANY tag row for this label — positive (already tagged) or
        negative (explicitly rejected) — must never be re-suggested for this label."""
        cur = self.conn.cursor()
        cur.execute('SELECT DISTINCT checksum FROM file_tags_with_label WHERE label = ?', (label,))
        return {row[0] for row in cur.fetchall()}

    def get_whole_image_tag_polarities(self, label):
        """{checksum: polarity} for every whole-image (x1 IS NULL AND frame_index
        IS NULL) row of this label — the embedding tag-classifier's training source:
        'positive' rows are this tag's confirmed examples, 'negative' rows are
        confirmed non-examples (a human explicitly rejected a detection), giving
        the classifier real negatives to learn from rather than just guessing
        from unlabeled photos."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT checksum, polarity FROM file_tags_with_label "
            "WHERE label = ? AND x1 IS NULL AND frame_index IS NULL",
            (label,)
        )
        return {row[0]: row[1] for row in cur.fetchall()}

    def get_spatial_tags_for_label(self, label):
        """[(checksum, x1, y1, x2, y2, image_width, image_height), ...] for this
        label's positive-polarity bbox rows (see add_spatial_tag) — the YOLO
        tag-classifier's training source, already in the same (image, box, label)
        shape a YOLO dataset needs. YOLO has no explicit "negative box" concept
        (an unboxed region in a training image is already an implicit negative),
        so negative-polarity regions are deliberately excluded here — see
        get_all_spatial_tags_for_label for the embedding classifier's version, which
        needs both polarities as explicit hard-negative crops."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT checksum, x1, y1, x2, y2, image_width, image_height FROM file_tags_with_label "
            "WHERE label = ? AND x1 IS NOT NULL AND polarity = 'positive'",
            (label,)
        )
        return cur.fetchall()

    def get_all_spatial_tags_for_label(self, label):
        """[(checksum, x1, y1, x2, y2, image_width, image_height, polarity), ...]
        for this label's bbox rows of EITHER polarity — the embedding tag
        classifier's region-level training source (see
        embedding_tag_classifier.py): a positive region crop is "this specific area
        is X", a negative region crop is a hard negative — e.g. a dog boxed
        and labeled "monstera plant" with polarity='negative' — a much more
        precise training signal than a whole-image polarity when the same
        photo has both the target and a look-alike in it."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT checksum, x1, y1, x2, y2, image_width, image_height, polarity FROM file_tags_with_label "
            "WHERE label = ? AND x1 IS NOT NULL",
            (label,)
        )
        return cur.fetchall()

    def list_all_tags(self):
        """[(label, file_count), ...] for positive tags, ordered by count desc. Counts
        DISTINCT files, not tag rows, so the nav count equals what get_files_by_tag
        returns for that label (a photo with three 'cat' region boxes counts once, not
        three times). Tag membership = a positive whole-image OR region row, any frame —
        the ONE definition shared with get_files_by_tag (search); cards
        (list_tags_for_checksums) show a display subset that omits frame-scoped rows.
        Keep these three in sync."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT label, COUNT(DISTINCT checksum) as cnt FROM file_tags_with_label "
            "WHERE polarity = 'positive' GROUP BY label ORDER BY cnt DESC"
        )
        return cur.fetchall()

    def list_tags_for_checksums(self, checksums):
        """Batched positive tag lookup for cards: {checksum: [label, ...]}, deduped by
        label. Includes REGION (bbox) tags, not just whole-image ones — a hand-drawn
        region is the strongest 'this photo contains X' signal, so a region-only-tagged
        photo must still show the chip (this matches get_files_by_tag/list_all_tags,
        which never filtered on x1; the old `x1 IS NULL` here made cards silently
        disagree with search + counts). Frame-scoped tags stay excluded — they belong to
        one video frame, not the whole file. Chunked for unbounded caller lists."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f"SELECT DISTINCT checksum, label FROM file_tags_with_label "
                f"WHERE frame_index IS NULL AND polarity = 'positive' "
                f'AND checksum IN ({placeholders}) ORDER BY label',
                tuple(chunk)
            )
            for checksum, label in cur.fetchall():
                result.setdefault(checksum, []).append(label)
        return result

    def get_all_positive_labels(self):
        """Distinct positive tag labels (whole-image + spatial) — expands the YOLO-World
        vocabulary with every object a human has confirmed, so it starts looking for
        things it wasn't originally told about."""
        cur = self.conn.cursor()
        cur.execute("SELECT DISTINCT label FROM file_tags_with_label WHERE polarity = 'positive' ORDER BY label")
        return [row[0] for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # File favorites
    # ------------------------------------------------------------------

    def bump_file_favorite(self, checksum, delta):
        """Increment/decrement a photo's favorite count by `delta`, floored at 0.
        Presence in file_favorites still means favorited (count > 0): a decrement
        that reaches 0 deletes the row so every presence-based query stays correct.
        Returns the new count."""
        cur = self.conn.cursor()
        if delta > 0:
            cur.execute(
                'INSERT INTO file_favorites (checksum, count, created_at) VALUES (?, ?, ?) '
                'ON CONFLICT(checksum) DO UPDATE SET count = count + excluded.count',
                (checksum, delta, int(time.time()))
            )
        elif delta < 0:
            cur.execute('UPDATE file_favorites SET count = count + ? WHERE checksum = ?', (delta, checksum))
            cur.execute('DELETE FROM file_favorites WHERE checksum = ? AND count <= 0', (checksum,))
        self.conn.commit()
        return self.get_file_favorite_count(checksum)

    def add_frame_capture(self, child_checksum, parent_checksum, time_ms):
        """Record that `child_checksum` (a captured still) came from `parent_checksum`
        (a video) at `time_ms`. Idempotent — recapturing the identical frame reuses
        the row (same child checksum)."""
        cur = self.conn.cursor()
        cur.execute(
            'INSERT INTO frame_captures (child_checksum, parent_checksum, time_ms, created_at) '
            'VALUES (?, ?, ?, ?) ON CONFLICT(child_checksum) DO UPDATE SET '
            'parent_checksum=excluded.parent_checksum, time_ms=excluded.time_ms',
            (child_checksum, parent_checksum, int(time_ms), int(time.time()))
        )
        self.conn.commit()

    def get_frame_captures_for(self, parent_checksum):
        """[{child_checksum, time_ms}] captured from this video, ordered by time."""
        cur = self.conn.cursor()
        cur.execute('SELECT child_checksum, time_ms FROM frame_captures WHERE parent_checksum = ? ORDER BY time_ms',
                    (parent_checksum,))
        return [{'child_checksum': r[0], 'time_ms': r[1]} for r in cur.fetchall()]

    def mark_video_frame_scanned(self, checksum):
        """Record that this video's frames were face-scanned (bulk video-face job), so a
        re-run skips it. Idempotent — re-marking just refreshes scanned_at."""
        cur = self.conn.cursor()
        cur.execute('INSERT OR REPLACE INTO video_frame_scans (checksum, scanned_at) VALUES (?, ?)',
                    (checksum, int(time.time())))
        self.conn.commit()

    def get_frame_scanned_video_checksums(self):
        """Set of video checksums already face-scanned — the skip list for the bulk job."""
        cur = self.conn.cursor()
        cur.execute('SELECT checksum FROM video_frame_scans')
        return {row[0] for row in cur.fetchall()}

    def get_capture_counts_by_parent(self):
        """{parent_checksum: number_of_captured_stills} across the whole library — one
        query so the bulk 'Capture frames' job can skip videos that already have enough."""
        cur = self.conn.cursor()
        cur.execute('SELECT parent_checksum, COUNT(*) FROM frame_captures GROUP BY parent_checksum')
        return {row[0]: row[1] for row in cur.fetchall()}

    def get_all_frame_capture_parents(self):
        """{child_still_checksum: parent_video_checksum} for the whole library — lets the
        near-dup grouper tell a captured video still (and its source) from a real photo."""
        cur = self.conn.cursor()
        cur.execute('SELECT child_checksum, parent_checksum FROM frame_captures')
        return {row[0]: row[1] for row in cur.fetchall()}

    def get_parent_capture(self, child_checksum):
        """{parent_checksum, time_ms} for a captured still, or None if not a capture."""
        cur = self.conn.cursor()
        cur.execute('SELECT parent_checksum, time_ms FROM frame_captures WHERE child_checksum = ?', (child_checksum,))
        row = cur.fetchone()
        return {'parent_checksum': row[0], 'time_ms': row[1]} if row else None

    def get_file_favorite_count(self, checksum):
        cur = self.conn.cursor()
        cur.execute('SELECT count FROM file_favorites WHERE checksum = ?', (checksum,))
        row = cur.fetchone()
        return row[0] if row else 0

    def get_favorite_counts(self, checksums):
        """Batched: {checksum: count} for the favorited subset of `checksums`
        (count > 0). Mirrors get_favorite_checksums; absent checksums are 0."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'SELECT checksum, count FROM file_favorites WHERE checksum IN ({placeholders})',
                tuple(chunk)
            )
            for row in cur.fetchall():
                result[row[0]] = row[1]
        return result

    def get_favorite_checksums(self, checksums):
        """Batched lookup: subset of `checksums` that are favorited. Chunked (see
        _chunked) since callers can hand this an unbounded, library-wide list."""
        if not checksums:
            return set()
        cur = self.conn.cursor()
        result = set()
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'SELECT checksum FROM file_favorites WHERE checksum IN ({placeholders})',
                tuple(chunk)
            )
            result.update(row[0] for row in cur.fetchall())
        return result

    def is_file_favorite(self, checksum):
        cur = self.conn.cursor()
        cur.execute('SELECT 1 FROM file_favorites WHERE checksum = ?', (checksum,))
        return cur.fetchone() is not None

    # --- generated artifacts (set → new image/video, kept out of the library) --------
    def add_generated_artifact(self, kind, origin, path, set_id=None,
                               media_type=None, model=None, params=None):
        """Record an artifact this app produced from a set. `path` is relative to
        data_root (under generated/). `origin` is 'composite' (real photos) or 'ai'
        (model-synthesized). `params` may be a dict (JSON-encoded here) for repro.
        Returns the new row id."""
        if origin not in ('composite', 'ai'):
            raise ValueError(f"origin must be 'composite' or 'ai', got {origin!r}")
        if isinstance(params, (dict, list)):
            params = json.dumps(params)
        cur = self.conn.cursor()
        cur.execute(
            '''INSERT INTO generated_artifacts
                   (set_id, kind, origin, path, media_type, model, params, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
            (set_id, kind, origin, path, media_type, model, params, int(time.time()))
        )
        self.conn.commit()
        return cur.lastrowid

    def list_generated_artifacts(self, set_id=None, limit=200):
        """Newest-first list of generated artifacts, optionally scoped to one set."""
        cur = self.conn.cursor()
        if set_id is None:
            cur.execute('SELECT * FROM generated_artifacts ORDER BY created_at DESC, id DESC '
                        'LIMIT ?', (limit,))
        else:
            cur.execute('SELECT * FROM generated_artifacts WHERE set_id = ? '
                        'ORDER BY created_at DESC, id DESC LIMIT ?', (set_id, limit))
        return [dict(r) for r in cur.fetchall()]

    def get_generated_artifact(self, artifact_id):
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM generated_artifacts WHERE id = ?', (artifact_id,))
        row = cur.fetchone()
        return dict(row) if row else None

    def delete_generated_artifact_by_path(self, path):
        """Drop the provenance row for a generated file (keyed by rel path)."""
        self.conn.execute('DELETE FROM generated_artifacts WHERE path = ?', (path,))
        self.conn.commit()

    def remove_all_for_checksum(self, checksum):
        """HARD-remove every manual.db row referencing this content — paired with
        Database.delete_file_completely for AI-item deletion (the one place the app
        truly deletes; real photos always use the reversible trash instead)."""
        cur = self.conn.cursor()
        cur.execute('BEGIN')
        try:
            for table in ('file_tags', 'file_favorites', 'file_titles', 'trash',
                          'video_frame_scans', 'face_age_estimates', 'nsfw_scores', 'file_sets',
                          'file_set_exclusions', 'identity_photo_assignments',
                          'file_categories', 'file_category_exclusions', 'file_locations',
                          'file_location_exclusions', 'file_studios', 'location_objects', 'faces'):
                cur.execute(f'DELETE FROM {table} WHERE checksum = ?', (checksum,))
            cur.execute('DELETE FROM frame_captures WHERE child_checksum = ? OR parent_checksum = ?',
                        (checksum, checksum))
            cur.execute('DELETE FROM not_a_duplicate WHERE checksum_a = ? OR checksum_b = ?',
                        (checksum, checksum))
            cur.execute('COMMIT')
        except Exception:  # hook-allow: broad — rollback then re-raise
            cur.execute('ROLLBACK')
            raise

    # --- trash (soft-delete holding area; no bytes/labels are removed here) -----------
    def add_to_trash(self, checksum, reason=None, kept_checksum=None,
                     source_file_id=None, note=None):
        """Place a file's content in the trash (reversible). Idempotent: re-trashing
        updates the reason/provenance. Removes nothing on disk and touches no labels —
        that stays intact so a restore is lossless and eventual deletion can migrate
        labels first."""
        cur = self.conn.cursor()
        cur.execute(
            '''INSERT INTO trash (checksum, reason, kept_checksum, source_file_id, note, created_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(checksum) DO UPDATE SET
                   reason = excluded.reason,
                   kept_checksum = excluded.kept_checksum,
                   source_file_id = excluded.source_file_id,
                   note = excluded.note''',
            (checksum, reason, kept_checksum, source_file_id, note, int(time.time()))
        )
        self.conn.commit()

    def add_trashed_paths(self, rows, reason='duplicate'):
        """Put on-disk duplicate copies in the path-level trash. `rows` are
        (path, existing_path, checksum); re-adding a path refreshes its kept_path and
        checksum but keeps its original created_at. Returns how many were new."""
        cur = self.conn.cursor()
        before = cur.execute('SELECT COUNT(*) FROM trashed_paths').fetchone()[0]
        now = int(time.time())
        cur.executemany(
            'INSERT INTO trashed_paths (path, checksum, kept_path, reason, created_at) '
            'VALUES (?, ?, ?, ?, ?) ON CONFLICT(path) DO UPDATE SET '
            'checksum = excluded.checksum, kept_path = excluded.kept_path, reason = excluded.reason',
            [(path, checksum, kept, reason, now) for path, kept, checksum in rows])
        self.conn.commit()
        return cur.execute('SELECT COUNT(*) FROM trashed_paths').fetchone()[0] - before

    def list_trashed_paths(self, limit=500, offset=0):
        """Path-level trash rows (dicts), newest first, for the /trash page."""
        cur = self.conn.cursor()
        cur.execute('SELECT path, checksum, kept_path, reason, created_at FROM trashed_paths '
                    'ORDER BY created_at DESC, path LIMIT ? OFFSET ?', (limit, offset))
        return [dict(zip(('path', 'checksum', 'kept_path', 'reason', 'created_at'), r))
                for r in cur.fetchall()]

    def count_trashed_paths(self):
        return self.conn.execute('SELECT COUNT(*) FROM trashed_paths').fetchone()[0]

    def get_trashed_path(self, path):
        row = self.conn.execute('SELECT path, checksum, kept_path, reason, created_at '
                                'FROM trashed_paths WHERE path = ?', (path,)).fetchone()
        return dict(zip(('path', 'checksum', 'kept_path', 'reason', 'created_at'), row)) if row else None

    def get_trashed_paths_under(self, rel_folder=''):
        """set() of trashed paths anywhere under folder `rel_folder` ('' = all)."""
        cur = self.conn.cursor()
        if rel_folder:
            escaped = ''.join('[' + c + ']' if c in '*?[' else c for c in rel_folder)
            cur.execute('SELECT path FROM trashed_paths WHERE path GLOB ?', (escaped + '/*',))
        else:
            cur.execute('SELECT path FROM trashed_paths')
        return {r[0] for r in cur.fetchall()}

    def remove_trashed_paths(self, paths):
        """Drop paths from the path-level trash. Returns how many were there."""
        cur = self.conn.cursor()
        removed = 0
        for path in paths:
            removed += cur.execute('DELETE FROM trashed_paths WHERE path = ?', (path,)).rowcount
        self.conn.commit()
        return removed

    def mark_exact_dup_kept(self, checksum, path_count):
        """A human kept every copy of this exact duplicate (/duplicates "Keep all").
        Hidden until more than `path_count` copies are tracked."""
        self.conn.execute('INSERT INTO exact_dup_kept (checksum, path_count, created_at) VALUES (?, ?, ?) '
                          'ON CONFLICT(checksum) DO UPDATE SET path_count = excluded.path_count',
                          (checksum, path_count, int(time.time())))
        self.conn.commit()

    def get_exact_dup_kept(self):
        """{checksum: path_count} for every exact duplicate kept in full."""
        return dict(self.conn.execute('SELECT checksum, path_count FROM exact_dup_kept').fetchall())

    def restore_from_trash(self, checksum):
        """Take a file back out of the trash. Returns True if it was trashed."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM trash WHERE checksum = ?', (checksum,))
        self.conn.commit()
        return cur.rowcount > 0

    def is_trashed(self, checksum):
        cur = self.conn.cursor()
        cur.execute('SELECT 1 FROM trash WHERE checksum = ?', (checksum,))
        return cur.fetchone() is not None

    def get_trashed_checksums(self, checksums=None):
        """Trashed checksums as a set(). With `checksums`, the trashed subset of that
        list (chunked, for excluding trash from a page of results); without, the whole
        trash set (for a library-wide filter)."""
        cur = self.conn.cursor()
        if checksums is None:
            cur.execute('SELECT checksum FROM trash')
            return {row[0] for row in cur.fetchall()}
        result = set()
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(f'SELECT checksum FROM trash WHERE checksum IN ({placeholders})', tuple(chunk))
            result.update(row[0] for row in cur.fetchall())
        return result

    def count_trash(self):
        cur = self.conn.cursor()
        cur.execute('SELECT COUNT(*) FROM trash')
        row = cur.fetchone()
        return row[0] if row else 0

    def list_trash(self, limit=200, offset=0):
        """Trash rows, newest first — backs the /trash review page."""
        cur = self.conn.cursor()
        cur.execute(
            '''SELECT checksum, reason, kept_checksum, source_file_id, note, created_at
               FROM trash ORDER BY created_at DESC LIMIT ? OFFSET ?''',
            (limit, offset)
        )
        return cur.fetchall()

    def merge_labels(self, keeper_checksum, loser_checksum, same_image=True):
        """UNION every user label from `loser_checksum` onto `keeper_checksum`, preserving
        max information (see the near-dup merge). Additive: never deletes a keeper label.
        One transaction, one commit; rolls back and re-raises on any error (no silent
        partial merge). Returns a summary dict of what was absorbed (for the trash note).

        same_image=True  (lower-quality copy / damaged twin — identical pixels): also
        migrates the PIXEL-TIED labels (spatial tags, faces + their age estimates,
        video frame-captures), which only make sense when the bboxes still line up.
        same_image=False (burst / screenshot — different pixels): skips those.

        Auto data (media.db tags/detections/category matches) is intentionally NOT
        migrated. Does NOT trash the loser — the caller does that after this returns."""
        now = int(time.time())
        cur = self.conn.cursor()
        summary = {}
        try:
            # Title — keeper wins; only take the loser's if the keeper has none.
            ktitle = cur.execute('SELECT title FROM file_titles WHERE checksum=?', (keeper_checksum,)).fetchone()
            ltitle = cur.execute('SELECT title FROM file_titles WHERE checksum=?', (loser_checksum,)).fetchone()
            if ltitle and not ktitle:
                cur.execute('INSERT OR REPLACE INTO file_titles (checksum, title, created_at) VALUES (?, ?, ?)',
                            (keeper_checksum, ltitle[0], now))
                summary['title'] = 'taken'

            # Favorites — keep the higher counter. MAX (not SUM) so a replayed merge (a
            # retried partial resolve, or a double-submit) can't keep inflating the count;
            # the loser's own row is left intact so a restore stays lossless.
            lfav = cur.execute('SELECT count FROM file_favorites WHERE checksum=?', (loser_checksum,)).fetchone()
            if lfav and lfav[0]:
                cur.execute(
                    '''INSERT INTO file_favorites (checksum, created_at, count) VALUES (?, ?, ?)
                       ON CONFLICT(checksum) DO UPDATE SET count = MAX(count, excluded.count)''',
                    (keeper_checksum, now, lfav[0]))
                summary['fav'] = lfav[0]

            # Tags — copy loser rows with no matching keeper signature (NULL-safe via IS).
            # Spatial (bbox) tags are pixel-tied → same-image only.
            spatial_filter = '' if same_image else ' AND l.x1 IS NULL'
            cur.execute(
                f'''INSERT INTO file_tags
                        (checksum, tag_id, polarity, x1, y1, x2, y2, image_width, image_height,
                         frame_index, favorite, created_at)
                    SELECT ?, l.tag_id, l.polarity, l.x1, l.y1, l.x2, l.y2, l.image_width,
                           l.image_height, l.frame_index, l.favorite, ?
                    FROM file_tags l
                    WHERE l.checksum = ?{spatial_filter}
                      AND NOT EXISTS (
                          SELECT 1 FROM file_tags k WHERE k.checksum = ?
                            AND k.tag_id = l.tag_id AND k.polarity = l.polarity
                            AND k.frame_index IS l.frame_index
                            AND k.x1 IS l.x1 AND k.y1 IS l.y1 AND k.x2 IS l.x2 AND k.y2 IS l.y2)''',
                (keeper_checksum, now, loser_checksum, keeper_checksum))
            summary['tags_added'] = cur.rowcount

            # Sets — add memberships (dedup on PK), clear any keeper exclusion for a set it
            # now belongs to, then carry loser exclusions for sets the keeper isn't in.
            cur.execute('''INSERT OR IGNORE INTO file_sets (checksum, set_id, created_at)
                           SELECT ?, set_id, ? FROM file_sets WHERE checksum = ?''',
                        (keeper_checksum, now, loser_checksum))
            summary['sets_added'] = cur.rowcount
            cur.execute('''DELETE FROM file_set_exclusions WHERE checksum = ?
                           AND set_id IN (SELECT set_id FROM file_sets WHERE checksum = ?)''',
                        (keeper_checksum, keeper_checksum))
            cur.execute('''INSERT OR IGNORE INTO file_set_exclusions (checksum, set_id, created_at)
                           SELECT ?, set_id, ? FROM file_set_exclusions WHERE checksum = ?
                           AND set_id NOT IN (SELECT set_id FROM file_sets WHERE checksum = ?)''',
                        (keeper_checksum, now, loser_checksum, keeper_checksum))

            # Categories — same shape as sets.
            cur.execute('''INSERT OR IGNORE INTO file_categories (checksum, category_id, created_at)
                           SELECT ?, category_id, ? FROM file_categories WHERE checksum = ?''',
                        (keeper_checksum, now, loser_checksum))
            summary['cats_added'] = cur.rowcount
            cur.execute('''DELETE FROM file_category_exclusions WHERE checksum = ?
                           AND category_id IN (SELECT category_id FROM file_categories WHERE checksum = ?)''',
                        (keeper_checksum, keeper_checksum))
            cur.execute('''INSERT OR IGNORE INTO file_category_exclusions (checksum, category_id, created_at)
                           SELECT ?, category_id, ? FROM file_category_exclusions WHERE checksum = ?
                           AND category_id NOT IN (SELECT category_id FROM file_categories WHERE checksum = ?)''',
                        (keeper_checksum, now, loser_checksum, keeper_checksum))

            # Locations + whole-photo identity assignments — semantic, safe for both modes.
            cur.execute('''INSERT OR IGNORE INTO file_locations (checksum, location_id, created_at)
                           SELECT ?, location_id, ? FROM file_locations WHERE checksum = ?''',
                        (keeper_checksum, now, loser_checksum))
            cur.execute('''INSERT OR IGNORE INTO identity_photo_assignments (checksum, identity, created_at)
                           SELECT ?, identity, ? FROM identity_photo_assignments WHERE checksum = ?''',
                        (keeper_checksum, now, loser_checksum))

            if same_image:
                # Pixel-tied: re-key faces (+ their age estimates) and video frame-captures
                # to the keeper. UPDATE OR IGNORE so the source_face_id partial-unique index
                # can't abort the merge (a colliding row is simply left behind).
                cur.execute('UPDATE OR IGNORE faces SET checksum = ? WHERE checksum = ?',
                            (keeper_checksum, loser_checksum))
                summary['faces_moved'] = cur.rowcount
                cur.execute('UPDATE face_age_estimates SET checksum = ? WHERE checksum = ?',
                            (keeper_checksum, loser_checksum))
                cur.execute('UPDATE frame_captures SET parent_checksum = ? WHERE parent_checksum = ?',
                            (keeper_checksum, loser_checksum))

            self.conn.commit()
            return summary
        except Exception:  # hook-allow: broad — rollback then re-raise
            self.conn.rollback()
            raise

    # --- not-a-duplicate memory (near-dup review) -------------------------------------
    @staticmethod
    def _dup_pair(a, b):
        return (a, b) if a <= b else (b, a)

    def add_not_duplicate(self, checksum_a, checksum_b):
        """Record that two files are NOT duplicates so the grouper never pairs them again."""
        a, b = self._dup_pair(checksum_a, checksum_b)
        cur = self.conn.cursor()
        cur.execute('INSERT OR IGNORE INTO not_a_duplicate (checksum_a, checksum_b, created_at) VALUES (?, ?, ?)',
                    (a, b, int(time.time())))
        self.conn.commit()

    def add_not_duplicate_group(self, checksums):
        """Mark every pair within a group as not-a-duplicate (e.g. a whole burst)."""
        cur = self.conn.cursor()
        now = int(time.time())
        cs = list(checksums)
        rows = []
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                a, b = self._dup_pair(cs[i], cs[j])
                rows.append((a, b, now))
        cur.executemany('INSERT OR IGNORE INTO not_a_duplicate (checksum_a, checksum_b, created_at) VALUES (?, ?, ?)', rows)
        self.conn.commit()

    def get_not_duplicate_pairs(self):
        """All dismissed pairs as a set of frozenset({a, b}) — the near-dup compute skips
        any czkawka group whose every pair is dismissed, so they never resurface."""
        cur = self.conn.cursor()
        cur.execute('SELECT checksum_a, checksum_b FROM not_a_duplicate')
        return {frozenset((a, b)) for a, b in cur.fetchall()}

    def get_random_favorite_checksums(self, limit=6):
        """Random sample of favorited whole-photo checksums, bounded by `limit`
        regardless of how many photos are favorited — homepage Favorites teaser."""
        cur = self.conn.cursor()
        cur.execute('SELECT checksum FROM file_favorites ORDER BY RANDOM() LIMIT ?', (limit,))
        return [row[0] for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # File titles
    # ------------------------------------------------------------------

    def set_file_title(self, checksum, title):
        """A human-given title for a photo, independent of its filename. An empty/
        blank title clears it back to "no title" rather than storing an empty row."""
        cur = self.conn.cursor()
        title = title.strip() if title else ''
        if title:
            cur.execute('''
                INSERT INTO file_titles (checksum, title, created_at) VALUES (?, ?, ?)
                ON CONFLICT(checksum) DO UPDATE SET title=excluded.title
            ''', (checksum, title, int(time.time())))
        else:
            cur.execute('DELETE FROM file_titles WHERE checksum = ?', (checksum,))
        self.conn.commit()

    def get_file_title(self, checksum):
        cur = self.conn.cursor()
        cur.execute('SELECT title FROM file_titles WHERE checksum = ?', (checksum,))
        row = cur.fetchone()
        return row[0] if row is not None else None

    def get_titles_for_checksums(self, checksums):
        """Batched lookup: {checksum: title} for whichever of `checksums` have one —
        avoids N+1 queries on list pages (mirrors list_tags_for_checksums). Chunked
        (see _chunked) since callers can hand this an unbounded, library-wide list."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'SELECT checksum, title FROM file_titles WHERE checksum IN ({placeholders})',
                tuple(chunk)
            )
            result.update(cur.fetchall())
        return result

    # ------------------------------------------------------------------
    # NSFW scores (see nsfw_detector.py)

    def save_nsfw_scan(self, checksum, detections, model):
        """Store raw detections + their 0..1 score for a photo. A rescan replaces the row but
        keeps an existing reviewed_ok clearance."""
        import json
        from . import nsfw_detector
        score = nsfw_detector.score_detections(detections)
        cur = self.conn.cursor()
        cur.execute('''
            INSERT INTO nsfw_scores (checksum, score, detections, model, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(checksum) DO UPDATE SET score = excluded.score,
                detections = excluded.detections, model = excluded.model,
                created_at = excluded.created_at
        ''', (checksum, score, json.dumps(detections), model, int(time.time())))
        self.conn.commit()
        return score

    def rescore_nsfw(self):
        """Recompute every stored score from its raw detections (after editing the label
        weights). Returns the number of rows updated."""
        import json
        from . import nsfw_detector
        cur = self.conn.cursor()
        cur.execute('SELECT checksum, detections FROM nsfw_scores')
        rows = [(nsfw_detector.score_detections(json.loads(d)), c) for c, d in cur.fetchall()]
        cur.executemany('UPDATE nsfw_scores SET score = ? WHERE checksum = ?', rows)
        self.conn.commit()
        return len(rows)

    def get_nsfw_scores(self, checksums=None):
        """{checksum: score}. With `checksums`, only those (chunked); without, every scanned photo."""
        cur = self.conn.cursor()
        if checksums is None:
            cur.execute('SELECT checksum, score FROM nsfw_scores')
            return {r[0]: r[1] for r in cur.fetchall()}
        out, cs = {}, list(checksums)
        for i in range(0, len(cs), 500):
            chunk = cs[i:i + 500]
            cur.execute(f"SELECT checksum, score FROM nsfw_scores WHERE checksum IN ({','.join('?' * len(chunk))})", chunk)
            out.update({r[0]: r[1] for r in cur.fetchall()})
        return out

    def get_nsfw_scanned_checksums(self):
        cur = self.conn.cursor()
        cur.execute('SELECT checksum FROM nsfw_scores')
        return {r[0] for r in cur.fetchall()}

    def get_nsfw_flagged(self, min_score=0.5, max_score=1.0, include_reviewed=False, limit=None):
        """[(checksum, score, detections_json, reviewed_ok)] with min_score <= score <= max_score,
        highest score first — the review queue."""
        cur = self.conn.cursor()
        sql = 'SELECT checksum, score, detections, reviewed_ok FROM nsfw_scores WHERE score >= ? AND score <= ?'
        if not include_reviewed:
            sql += ' AND reviewed_ok = 0'
        sql += ' ORDER BY score DESC'
        params = [min_score, max_score]
        if limit:
            sql += ' LIMIT ?'
            params.append(limit)
        cur.execute(sql, params)
        return cur.fetchall()

    def set_nsfw_reviewed(self, checksum, ok=True):
        cur = self.conn.cursor()
        cur.execute('UPDATE nsfw_scores SET reviewed_ok = ? WHERE checksum = ?', (1 if ok else 0, checksum))
        self.conn.commit()
        return cur.rowcount > 0

    # Age/gender estimates (experimental — see age_estimator.py)
    # ------------------------------------------------------------------

    def save_age_estimates(self, checksum, results, model):
        """Upsert each {'face_ref', 'age', 'gender'} result — re-running the estimate
        on the same face updates its row in place rather than piling up duplicates.

        A face the user has manually aged/gendered (a model='manual' row, written by
        set_manual_age_gender) is SKIPPED: manual values take precedence over the ML
        estimator everywhere, so an estimate re-run must never clobber them."""
        cur = self.conn.cursor()
        now = int(time.time())
        refs = [r['face_ref'] for r in results]
        manual_refs = set()
        if refs:
            ph = ','.join('?' * len(refs))
            manual_refs = {row[0] for row in cur.execute(
                f"SELECT face_ref FROM face_age_estimates WHERE model = 'manual' AND face_ref IN ({ph})",
                refs).fetchall()}
        for r in results:
            if r['face_ref'] in manual_refs:
                continue  # manual override wins — don't overwrite with an ML guess
            cur.execute('''
                INSERT INTO face_age_estimates (checksum, face_ref, age, gender, model, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(face_ref, model) DO UPDATE SET age=excluded.age, gender=excluded.gender,
                    checksum=excluded.checksum, created_at=excluded.created_at
            ''', (checksum, r['face_ref'], r.get('age'), r.get('gender'), model, now))
        self.conn.commit()

    def set_manual_age_gender(self, checksum, face_ref, age, gender):
        """Store a MANUAL age/gender for one face (face_ref = 'manual:{id}' / 'auto:{id}').

        Manual values must win over the ML estimator everywhere. Several readers just
        take the newest row, or AVG across every row for a face — so rather than teach
        all ten of them to prefer manual, we keep exactly ONE row per face: delete
        whatever estimate(s) exist for this ref, then insert the manual row
        (model='manual'). save_age_estimates() also skips manual refs, so a later ML
        re-run can't overwrite it. Passing age=None with no gender clears the override
        (the face reverts to having no estimate until it's re-estimated)."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM face_age_estimates WHERE face_ref = ?', (face_ref,))
        if age is not None or gender:
            cur.execute('''
                INSERT INTO face_age_estimates (checksum, face_ref, age, gender, model, created_at)
                VALUES (?, ?, ?, ?, 'manual', ?)
            ''', (checksum, face_ref, age, gender or None, int(time.time())))
        self.conn.commit()

    def get_age_estimates_for_checksum(self, checksum):
        cur = self.conn.cursor()
        cur.execute(
            'SELECT face_ref, age, gender, model FROM face_age_estimates WHERE checksum = ?',
            (checksum,)
        )
        return cur.fetchall()

    def get_checksums_with_age_estimate(self):
        """Every checksum that already has at least one age estimate, as a set() — lets
        the bulk 'estimate ages' job skip photos it has already processed."""
        cur = self.conn.cursor()
        cur.execute('SELECT DISTINCT checksum FROM face_age_estimates')
        return {row[0] for row in cur.fetchall()}

    def get_age_estimate_for_face_ref(self, face_ref):
        """Single-face lookup — unlike get_age_estimates_for_checksum (every face on
        one photo), this is for callers that already know exactly which face they
        want (e.g. a set's "people present" representative face)."""
        cur = self.conn.cursor()
        cur.execute(
            'SELECT age, gender FROM face_age_estimates WHERE face_ref = ? ORDER BY created_at DESC LIMIT 1',
            (face_ref,)
        )
        return cur.fetchone()

    def get_ages_for_face_refs(self, face_refs):
        """Batched {face_ref: {'age': float, 'gender': str}} for a specific set of
        face refs — each ref's own most-recently-run estimate (mirrors
        get_age_estimate_for_face_ref's single-ref shape, batched). Unlike
        get_ages_for_identities_by_checksum (one value per (checksum, identity),
        averaged across however many of that identity's faces are on that photo),
        this resolves each INDIVIDUAL face instance's own age independently — needed
        when the same identity has more than one face on one photo (e.g. a
        before/after collage) and each occurrence must keep its own real estimate
        rather than being blended with the other's."""
        if not face_refs:
            return {}
        result = {}
        cur = self.conn.cursor()
        for chunk in self._chunked(list(face_refs)):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(f'''
                SELECT face_ref, age, gender FROM face_age_estimates
                WHERE face_ref IN ({placeholders})
                ORDER BY created_at DESC
            ''', tuple(chunk))
            for face_ref, age, gender in cur.fetchall():
                if face_ref not in result:
                    result[face_ref] = {'age': age, 'gender': gender}
        return result

    def get_ages_for_identities(self, identities):
        """Best-effort {identity: {'age': float, 'gender': str}} for every identity in
        `identities` that has an age/gender estimate on at least one of their faces
        (see face_age_estimates) — most identities won't, since estimating is a
        manual per-photo action, not automatic; callers should treat a missing key
        as "no estimate yet". An identity with estimates from more than one face
        uses the single most recently created one (mirrors
        get_age_estimate_for_face_ref's single-face resolution, just resolved
        across all of an identity's faces instead of one caller-chosen face)."""
        if not identities:
            return {}
        placeholders = ','.join('?' for _ in identities)
        cur = self.conn.cursor()
        cur.execute(f'''
            SELECT f.identity, fae.age, fae.gender
            FROM faces f
            JOIN face_age_estimates fae ON fae.face_ref = 'manual:' || f.id
            WHERE f.identity IN ({placeholders}) AND f.rejected = 0 AND fae.age IS NOT NULL
            ORDER BY fae.created_at DESC
        ''', tuple(identities))
        result = {}
        for identity, age, gender in cur.fetchall():
            if identity not in result:
                result[identity] = {'age': age, 'gender': gender}
        return result

    def get_average_ages_for_identities_in_sets(self, set_ids):
        """{(set_id, identity): {'age': float, 'gender': str}} averaged across only
        each set's own member photos (file_sets), not the identity's whole
        library — this is what a set's own roster (set_meta_line) should show,
        since "18" from some unrelated photo of the same person is meaningless
        context for this set. Gender is the most common non-null value across
        those faces (age estimates can drift photo to photo, but gender
        shouldn't); ties keep whichever SQLite happens to return first. Unlike
        get_ages_for_identities, this deliberately does NOT fall back to a
        global estimate when an identity has none within a given set — a
        missing key means "no estimate for this person within this set yet",
        not "no estimate anywhere". Batched across every set_id in one query
        (mirrors _attach_set_people's existing batching over multiple sets).

        Gender's "most common value" is resolved in Python from one flat
        query, not a correlated subquery re-scanning faces/face_age_estimates
        once per (set, identity) row — that pattern is O(rows × faces-per-set)
        and got slow as either grew; this is a single O(rows) pass."""
        if not set_ids:
            return {}
        placeholders = ','.join('?' for _ in set_ids)
        cur = self.conn.cursor()
        cur.execute(f'''
            SELECT fs.set_id, f.identity, fae.age, fae.gender
            FROM faces f
            JOIN face_age_estimates fae ON fae.face_ref = 'manual:' || f.id
            JOIN file_sets fs ON fs.checksum = f.checksum
            WHERE fs.set_id IN ({placeholders}) AND f.identity IS NOT NULL
                  AND f.rejected = 0 AND fae.age IS NOT NULL
        ''', tuple(set_ids))
        ages = {}      # (set_id, identity) -> [age, ...]
        genders = {}   # (set_id, identity) -> Counter(gender -> count)
        for set_id, identity, age, gender in cur.fetchall():
            key = (set_id, identity)
            ages.setdefault(key, []).append(age)
            if gender is not None:
                genders.setdefault(key, Counter())[gender] += 1
        return {
            key: {
                'age': sum(age_list) / len(age_list),
                'gender': genders[key].most_common(1)[0][0] if key in genders else None,
            }
            for key, age_list in ages.items()
        }

    def get_ages_for_identities_by_checksum(self, checksums):
        """{checksum: {identity: {'age': float, 'gender': str}}} — this specific
        photo's own estimate for each identity recognized in it, averaged across
        only that identity's face(s) on that one checksum (usually just one, but
        a person occasionally appears twice in a group photo). This is the
        per-photo counterpart to get_average_ages_for_identities_in_set: a photo
        card's "who's in this photo" chip should show what get_age_estimates_for_checksum
        would show if you clicked into that exact photo, not some other estimate
        of the same person from a different photo. Chunked (see _chunked) since
        callers can hand this an unbounded, library-wide list."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(f'''
                SELECT f.checksum, f.identity, AVG(fae.age),
                       (SELECT gender FROM face_age_estimates fae2
                        JOIN faces f2 ON fae2.face_ref = 'manual:' || f2.id
                        WHERE f2.checksum = f.checksum AND f2.identity = f.identity
                              AND fae2.gender IS NOT NULL
                        GROUP BY fae2.gender ORDER BY COUNT(*) DESC LIMIT 1)
                FROM faces f
                JOIN face_age_estimates fae ON fae.face_ref = 'manual:' || f.id
                WHERE f.checksum IN ({placeholders}) AND f.identity IS NOT NULL
                      AND f.rejected = 0 AND fae.age IS NOT NULL
                GROUP BY f.checksum, f.identity
            ''', tuple(chunk))
            for checksum, identity, age, gender in cur.fetchall():
                result.setdefault(checksum, {})[identity] = {'age': age, 'gender': gender}
        return result

    def get_estimated_checksums(self, checksums):
        """Batched lookup: subset of `checksums` that already have at least one
        face_age_estimates row (regardless of whether age/gender actually resolved —
        a face_ref with a row here has already been run through the model). Mirrors
        get_favorite_checksums's exact shape. Lets "estimate all" on a person page
        skip photos already done on a previous run instead of redoing them —
        deliberately not get_average_ages_for_checksums, which filters out NULL ages
        and would wrongly re-queue a photo whose face(s) failed to yield an age.
        Chunked (see _chunked) since callers can hand this an unbounded, library-wide
        list."""
        if not checksums:
            return set()
        cur = self.conn.cursor()
        result = set()
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'SELECT DISTINCT checksum FROM face_age_estimates WHERE checksum IN ({placeholders})',
                tuple(chunk)
            )
            result.update(row[0] for row in cur.fetchall())
        return result

    def get_average_ages_for_checksums(self, checksums):
        """Batched lookup: {checksum: average age} across every face with an estimate
        on that photo — feeds "sort by age" on gallery-style views. A photo with no
        estimate at all is simply absent from the result (not 0). Chunked (see
        _chunked) since callers can hand this an unbounded, library-wide list —
        this is exactly the gallery's `sort=age` path, which enriches the whole
        library before slicing to a page."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'''SELECT checksum, AVG(age) FROM face_age_estimates
                    WHERE checksum IN ({placeholders}) AND age IS NOT NULL
                    GROUP BY checksum''',
                tuple(chunk)
            )
            result.update(cur.fetchall())
        return result

    # ------------------------------------------------------------------
    # Sets
    # ------------------------------------------------------------------

    def _find_or_create_studio(self, name):
        """Exact-match find-or-create for a studio row by name. Deliberately not
        case-insensitive — the "did you mean the existing studio 'Acme'?" prompt
        for a near-miss spelling lives entirely in find_studio_variant, called by
        web.py *before* create_set/rename_set ever get a confirmed name; this just
        resolves or creates whatever exact string it's given."""
        cur = self.conn.cursor()
        row = cur.execute('SELECT id FROM studios WHERE name = ?', (name,)).fetchone()
        if row is not None:
            return row[0]
        cur.execute('INSERT INTO studios (name, created_at) VALUES (?, ?)', (name, int(time.time())))
        return cur.lastrowid

    def create_set(self, name, studio=None):
        """Idempotent: returns the existing set's id if (name, studio) already
        exists. Checks via find_set first rather than relying on `sets`'
        UNIQUE(name, studio) + INSERT OR IGNORE — SQLite treats every NULL
        studio as distinct for UNIQUE purposes, so that combination silently
        inserted a fresh duplicate row every time for the common
        studio-less case instead of ever actually being ignored."""
        name = name.strip()
        studio = studio.strip() if studio else None
        existing = self.find_set(name, studio)
        if existing is not None:
            return existing['id']
        studio_id = self._find_or_create_studio(studio) if studio else None
        cur = self.conn.cursor()
        cur.execute(
            'INSERT INTO sets (name, studio_id, created_at) VALUES (?, ?, ?)',
            (name, studio_id, int(time.time()))
        )
        self.conn.commit()
        return cur.lastrowid

    def find_set(self, name, studio=None):
        cur = self.conn.cursor()
        cur.execute(
            'SELECT * FROM sets_with_studio WHERE name = ? AND studio IS ?',
            (name, studio)
        )
        return cur.fetchone()

    def get_set(self, set_id):
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM sets_with_studio WHERE id = ?', (set_id,))
        return cur.fetchone()

    def list_sets(self, favorite_only=False, studio=None):
        cur = self.conn.cursor()
        clauses = []
        params = []
        if favorite_only:
            clauses.append('s.favorite > 0')
        if studio is not None:
            clauses.append('s.studio = ?')
            params.append(studio)
        where = ('WHERE ' + ' AND '.join(clauses)) if clauses else ''
        cur.execute(f'''
            SELECT s.id, s.name, s.studio, s.created_at, s.favorite, COUNT(fs.checksum) as image_count
            FROM sets_with_studio s
            LEFT JOIN file_sets fs ON fs.set_id = s.id
            {where}
            GROUP BY s.id
            ORDER BY s.name
        ''', tuple(params))
        return cur.fetchall()

    def count_sets(self):
        """Cheap set count, avoiding list_sets()'s LEFT JOIN/image_count aggregation
        — used by the homepage stats section, which runs on every page load."""
        cur = self.conn.cursor()
        cur.execute('SELECT COUNT(*) FROM sets')
        return cur.fetchone()[0]

    def list_studios(self):
        """Every studio with at least one set, with set count and total image count
        — feeds the Studios wall page. Real join against the studios table now,
        not a GROUP BY over a free-text sets.studio column."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT st.id as id, st.name as studio, COUNT(DISTINCT s.id) as set_count, COUNT(fs.checksum) as image_count
            FROM studios st
            JOIN sets s ON s.studio_id = st.id
            LEFT JOIN file_sets fs ON fs.set_id = s.id
            GROUP BY st.id
            ORDER BY st.name
        ''')
        return cur.fetchall()

    def rename_studio(self, old_name, new_name):
        """Renames a studio everywhere it's used. If new_name already belongs to a
        *different* studio, this is a real merge — every set pointing at the old
        studio is repointed to the existing one and the now-empty old studio row
        is deleted (studios.name is UNIQUE, so two rows can never share a name);
        otherwise it's a plain single-row rename."""
        new_name = new_name.strip()
        cur = self.conn.cursor()
        old_row = cur.execute('SELECT id FROM studios WHERE name = ?', (old_name,)).fetchone()
        if old_row is None:
            return
        old_id = old_row[0]
        existing = cur.execute('SELECT id FROM studios WHERE name = ? AND id != ?', (new_name, old_id)).fetchone()
        if existing is not None:
            cur.execute('UPDATE sets SET studio_id = ? WHERE studio_id = ?', (existing[0], old_id))
            self.move_entity_prompts('studio', old_id, existing[0], cur=cur)
            cur.execute('DELETE FROM studios WHERE id = ?', (old_id,))
        else:
            cur.execute('UPDATE studios SET name = ? WHERE id = ?', (new_name, old_id))
        self.conn.commit()

    def rename_set(self, set_id, name, studio=None):
        studio = studio.strip() if studio else None
        studio_id = self._find_or_create_studio(studio) if studio else None
        cur = self.conn.cursor()
        cur.execute(
            'UPDATE sets SET name = ?, studio_id = ? WHERE id = ?',
            (name.strip(), studio_id, set_id)
        )
        self.conn.commit()

    def find_sets_by_name(self, name, exclude_id=None):
        """Case-insensitive name match, ignoring studio — the `sets` table's own
        UNIQUE(name, studio) constraint doesn't actually stop duplicates in
        practice (SQLite treats every NULL studio as distinct for UNIQUE
        purposes, and studio is NULL on most sets), so this is what backs the
        rename-time "a set with this name already exists, merge them?" prompt."""
        import re
        import unicodedata

        def norm(v):
            # NFKC folds non-breaking spaces / compatibility forms; collapse
            # whitespace runs so "Foo  Bar" and "Foo Bar" count as the same name.
            return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', v or '')).strip().casefold()

        target = norm(name)
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM sets_with_studio')
        return [r for r in cur.fetchall()
                if r['id'] != exclude_id and norm(r['name']) == target]

    def find_studio_variant(self, studio, exclude_set_id=None):
        """If a studio already exists elsewhere under a different exact
        spelling (case-insensitive match, different exact string — e.g. typed
        "acme" when sets already use "Acme"), return its existing spelling +
        how many sets/images use it — backs a prompt offering to reuse the
        existing spelling instead of fragmenting the same studio across two
        differently-cased studios rows."""
        if not studio:
            return None
        cur = self.conn.cursor()
        query = '''
            SELECT st.name as studio, COUNT(DISTINCT s.id) as set_count, COUNT(fs.checksum) as image_count
            FROM studios st
            JOIN sets s ON s.studio_id = st.id
            LEFT JOIN file_sets fs ON fs.set_id = s.id
            WHERE LOWER(st.name) = LOWER(?) AND st.name != ?
        '''
        params = [studio, studio]
        if exclude_set_id is not None:
            query += ' AND s.id != ?'
            params.append(exclude_set_id)
        query += ' GROUP BY st.id'
        cur.execute(query, params)
        return cur.fetchone()

    def find_identity_variant(self, name):
        """If a different person is already known under this name's exact
        case-insensitive spelling but a different exact string (e.g. renaming
        onto "joe" when "Joe" already exists), return that identity + its
        face count. A rename onto an *exact*-spelling match already merges
        automatically (identity is just a shared string key with no separate
        id — every face row simply now reads the same string) — this only
        catches the case-differs case, which wouldn't share that string and
        so wouldn't otherwise merge, backing a warn-before-rename prompt."""
        if not name:
            return None
        cur = self.conn.cursor()
        cur.execute('''
            SELECT identity, COUNT(*) as cnt FROM faces
            WHERE identity IS NOT NULL AND rejected = 0 AND LOWER(identity) = LOWER(?) AND identity != ?
            GROUP BY identity
        ''', (name, name))
        return cur.fetchone()

    def count_identity(self, name):
        """Return the number of non-rejected faces tagged with this exact
        identity name. Used by the rename endpoint to detect exact-match
        collisions (renaming "Alice" onto "Bob" when "Bob" already exists)."""
        if not name:
            return 0
        cur = self.conn.cursor()
        cur.execute(
            'SELECT COUNT(*) FROM faces WHERE identity = ? AND rejected = 0',
            (name,)
        )
        row = cur.fetchone()
        return row[0] if row else 0

    def merge_sets(self, source_id, dest_id):
        """Folds source_id into dest_id: every member photo, exclusion, and
        linked identity moves over (skipped, not errored, wherever dest_id
        already has that same row — see the UPDATE OR IGNORE calls below),
        dest_id's favorite flag is OR'd with source's, then source_id itself
        is deleted. Deleting it cascades away whatever file_sets/
        file_set_exclusions/identity_set_assignments rows still point at it —
        exactly the ones skipped above because dest_id already had that same
        (checksum/identity) pairing, so it's correct for them to just vanish
        rather than raise a duplicate-key error. Returns dest_id."""
        cur = self.conn.cursor()
        cur.execute('UPDATE OR IGNORE file_sets SET set_id = ? WHERE set_id = ?', (dest_id, source_id))
        cur.execute('UPDATE OR IGNORE file_set_exclusions SET set_id = ? WHERE set_id = ?', (dest_id, source_id))
        cur.execute('UPDATE OR IGNORE identity_set_assignments SET set_id = ? WHERE set_id = ?', (dest_id, source_id))
        cur.execute('UPDATE OR IGNORE set_aliases SET set_id = ? WHERE set_id = ?', (dest_id, source_id))
        source = self.get_set(source_id)
        if source is not None and source['favorite']:
            # Favorites are counters now — sum the merged set's count into dest.
            cur.execute('UPDATE sets SET favorite = favorite + ? WHERE id = ?', (source['favorite'], dest_id))
        self.move_entity_prompts('set', source_id, dest_id, cur=cur)
        cur.execute('DELETE FROM sets WHERE id = ?', (source_id,))
        self.conn.commit()
        return dest_id

    def delete_set(self, set_id):
        """Deletes the set entity only — member files are untouched, `file_sets` rows
        for it are removed automatically via ON DELETE CASCADE."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM sets WHERE id = ?', (set_id,))
        self.delete_entity_prompts('set', set_id, cur=cur)
        self.conn.commit()

    def bump_set_favorite(self, set_id, delta):
        """Increment/decrement a set's favorite count (floored at 0); returns
        the new count."""
        cur = self.conn.cursor()
        cur.execute('UPDATE sets SET favorite = max(0, favorite + ?) WHERE id = ?', (delta, set_id))
        self.conn.commit()
        row = cur.execute('SELECT favorite FROM sets WHERE id = ?', (set_id,)).fetchone()
        return row[0] if row else 0

    def add_set_alias(self, set_id, alias):
        """Record `alias` as an alternate name for this set — same shape/
        reasoning as add_identity_alias: unique across every set (PRIMARY KEY
        on alias alone), silently repointed to this set_id if re-added
        elsewhere (INSERT OR REPLACE)."""
        alias = alias.strip()
        if not alias:
            return
        cur = self.conn.cursor()
        cur.execute(
            'INSERT OR REPLACE INTO set_aliases (set_id, alias, created_at) VALUES (?, ?, ?)',
            (set_id, alias, int(time.time()))
        )
        self.conn.commit()

    def remove_set_alias(self, alias):
        cur = self.conn.cursor()
        cur.execute('DELETE FROM set_aliases WHERE alias = ?', (alias,))
        self.conn.commit()

    def get_aliases_for_set(self, set_id):
        cur = self.conn.cursor()
        cur.execute('SELECT alias FROM set_aliases WHERE set_id = ? ORDER BY alias', (set_id,))
        return [row[0] for row in cur.fetchall()]

    def get_aliases_for_sets(self, set_ids):
        """{set_id: [alias, ...]} for every set_id in set_ids, one query total —
        same batching reasoning as _attach_set_people's get_identities_for_sets,
        for /api/sets attaching aliases to every set at once."""
        if not set_ids:
            return {}
        cur = self.conn.cursor()
        placeholders = ','.join('?' for _ in set_ids)
        cur.execute(f'SELECT set_id, alias FROM set_aliases WHERE set_id IN ({placeholders}) ORDER BY alias', tuple(set_ids))
        result = {}
        for set_id, alias in cur.fetchall():
            result.setdefault(set_id, []).append(alias)
        return result

    def find_set_id_by_alias(self, alias):
        """Resolves an alias to its owning set_id, or None if unknown — the
        set-alias counterpart to resolve_identity_name."""
        cur = self.conn.cursor()
        cur.execute('SELECT set_id FROM set_aliases WHERE alias = ?', (alias,))
        row = cur.fetchone()
        return row[0] if row else None

    def assign_file_to_set(self, checksum, set_id):
        """A file can belong to any number of sets — this adds a membership, it never
        replaces one."""
        cur = self.conn.cursor()
        cur.execute('''
            INSERT OR IGNORE INTO file_sets (checksum, set_id, created_at) VALUES (?, ?, ?)
        ''', (checksum, set_id, int(time.time())))
        # A file can't be both a confirmed member and a confirmed exclusion for
        # the same set — a later confirm (e.g. from the photo page) always wins.
        cur.execute('DELETE FROM file_set_exclusions WHERE checksum = ? AND set_id = ?', (checksum, set_id))
        self.conn.commit()

    def remove_file_from_set(self, checksum, set_id):
        cur = self.conn.cursor()
        cur.execute('DELETE FROM file_sets WHERE checksum = ? AND set_id = ?', (checksum, set_id))
        self.conn.commit()

    def exclude_file_from_set(self, checksum, set_id):
        """Record a human's 'not this set' decision for this file — the
        suggestion stream's reject action. Permanent ground truth, not a
        session-only UI convenience: a file excluded here is never offered
        as a suggestion for this same set again (see get_excluded_checksums_
        for_set), and this is exactly the kind of manual-vs-ML-derived
        negative example this database exists to preserve for future
        training."""
        cur = self.conn.cursor()
        cur.execute('''
            INSERT OR IGNORE INTO file_set_exclusions (checksum, set_id, created_at) VALUES (?, ?, ?)
        ''', (checksum, set_id, int(time.time())))
        self.conn.commit()

    def remove_set_exclusion(self, checksum, set_id):
        """Undo a prior exclude_file_from_set call (the reject-swipe's Ctrl+Z)."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM file_set_exclusions WHERE checksum = ? AND set_id = ?', (checksum, set_id))
        self.conn.commit()

    def get_excluded_checksums_for_set(self, set_id):
        """Every checksum a human has confirmed does NOT belong in this set —
        used to permanently filter these out of future suggestion candidates
        for this set, the same way file_sets' own members are filtered out."""
        cur = self.conn.cursor()
        cur.execute('SELECT checksum FROM file_set_exclusions WHERE set_id = ?', (set_id,))
        return {row[0] for row in cur.fetchall()}

    def get_files_by_set(self, set_id, limit=200, manual_order=False):
        """Returns checksums; resolve to current file_id/path via Database.get_files_by_checksums.

        With manual_order=True, orders by the user-assigned `position` (see
        set_file_positions), placing never-positioned members (NULL) last, tie-broken
        by created_at then checksum for a stable order. Without it, order is left to
        SQLite (rowid/insertion order) as before."""
        cur = self.conn.cursor()
        if manual_order:
            cur.execute('''
                SELECT checksum FROM file_sets WHERE set_id = ?
                ORDER BY (position IS NULL), position, created_at, checksum
                LIMIT ?
            ''', (set_id, limit))
        else:
            cur.execute('SELECT checksum FROM file_sets WHERE set_id = ? LIMIT ?', (set_id, limit))
        return [row[0] for row in cur.fetchall()]

    def set_file_positions(self, set_id, ordered_checksums):
        """Persist a full manual ordering for a set: writes position = index for each
        checksum in the given order. Writing the entire order (rather than swapping
        two rows) keeps positions dense and lets the up/down and number-input UI
        actions share one code path. Checksums not in this set are simply no-ops."""
        cur = self.conn.cursor()
        for idx, checksum in enumerate(ordered_checksums):
            cur.execute('UPDATE file_sets SET position = ? WHERE set_id = ? AND checksum = ?',
                        (idx, set_id, checksum))
        self.conn.commit()

    def get_sets_for_file(self, checksum):
        """Every set this file belongs to (a file can be in more than one)."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT s.* FROM sets_with_studio s JOIN file_sets fs ON fs.set_id = s.id
            WHERE fs.checksum = ? ORDER BY s.name
        ''', (checksum,))
        return cur.fetchall()

    def get_top_favorite_checksums(self, limit=60):
        """Favorited checksums, most-favorited first — (checksum, count) rows.
        file_favorites only holds favorited rows so this stays small/cheap."""
        cur = self.conn.cursor()
        cur.execute('SELECT checksum, count FROM file_favorites WHERE count > 0 '
                    'ORDER BY count DESC, checksum LIMIT ?', (limit,))
        return cur.fetchall()

    def get_all_favorite_checksums(self):
        """set() of every favorited checksum (count > 0) — one cheap query, for
        excluding favorites from the 'unloved' feed."""
        cur = self.conn.cursor()
        cur.execute('SELECT checksum FROM file_favorites WHERE count > 0')
        return {row[0] for row in cur.fetchall()}

    def get_checksums_with_manual_tags(self):
        """Whole-library set() of checksums carrying at least one positive manual tag —
        one indexed DISTINCT scan (idx_file_tags_checksum). For the home 'needs
        attention' exclusion."""
        cur = self.conn.cursor()
        cur.execute("SELECT DISTINCT checksum FROM file_tags WHERE polarity = 'positive'")
        return {row[0] for row in cur.fetchall()}

    def count_set_member_checksums(self):
        """Cheap count of distinct set-member checksums (no set() materialization)."""
        cur = self.conn.cursor()
        cur.execute('SELECT COUNT(DISTINCT checksum) FROM file_sets')
        row = cur.fetchone()
        return row[0] if row else 0

    def count_identities(self):
        """Cheap count of distinct confirmed identities (mirrors get_identity_summary's
        filter) without the per-identity GROUP BY + thumbnail resolution."""
        cur = self.conn.cursor()
        cur.execute('SELECT COUNT(DISTINCT identity) FROM faces WHERE identity IS NOT NULL AND rejected = 0')
        row = cur.fetchone()
        return row[0] if row else 0

    def count_named_faces(self):
        """Count of named face INSTANCES (not distinct people) — every confirmed
        identity-bearing face row (promoted from a detection or hand-drawn). The
        counterpart to media.db's count_unidentified_faces: naming lives here, not on
        media.db's faces.identity (which stays NULL), so this is the real 'identified
        faces' number for /stats."""
        cur = self.conn.cursor()
        cur.execute('SELECT COUNT(*) FROM faces WHERE identity IS NOT NULL AND rejected = 0')
        row = cur.fetchone()
        return row[0] if row else 0

    def storage_stats(self):
        """Entity counts + on-disk size for the /stats page — the user-labeled side of
        the library (manual.db)."""
        cur = self.conn.cursor()

        def count(sql):
            return cur.execute(sql).fetchone()[0]

        return {
            'tags': len(self.list_all_tags()),
            'categories': count('SELECT COUNT(*) FROM categories'),
            'sets': self.count_sets(),
            'studios': count('SELECT COUNT(*) FROM studios'),
            'identities': self.count_identities(),
            'locations': count('SELECT COUNT(*) FROM locations'),
            'favorites': count('SELECT COUNT(*) FROM file_favorites'),
            'db_bytes': os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0,
        }

    def get_all_set_member_checksums(self):
        """Every checksum that belongs to at least one set, as a plain set() —
        one cheap query independent of any candidate list size, unlike
        get_sets_for_checksums (which needs one bound SQL parameter per
        checksum and has to be chunked for a large *caller-supplied* list).
        Used by the set-suggestion stream's avoid_existing check, which
        otherwise needs this same yes/no answer for every file in the whole
        library that clears the similarity threshold — recomputing that via
        chunked IN(...) lookups on every single background buffer refill was
        the actual slow part once a library got large, not just the SQLite
        bound-parameter crash it was originally chunked to avoid."""
        cur = self.conn.cursor()
        cur.execute('SELECT DISTINCT checksum FROM file_sets')
        return {row[0] for row in cur.fetchall()}

    def get_all_photo_identity_checksums(self):
        """Every checksum with at least one whole-photo name assignment
        (identity_photo_assignments), as a plain set() — one cheap query, mirrors
        get_all_set_member_checksums. Complements get_all_checksums_with_named_face
        so the home 'Needs attention' filter can exclude photos named either via a
        detected face or via a faceless whole-photo assignment."""
        cur = self.conn.cursor()
        cur.execute('SELECT DISTINCT checksum FROM identity_photo_assignments')
        return {row[0] for row in cur.fetchall()}

    def get_sets_for_checksums(self, checksums):
        """Batched lookup: {checksum: [{'id', 'name', 'studio'}, ...]} — avoids N+1
        queries on list pages (mirrors list_tags_for_checksums). Chunked (see
        _chunked) since callers can hand this an unbounded, library-wide list."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'''SELECT fs.checksum, s.id, s.name, s.studio
                    FROM file_sets fs JOIN sets_with_studio s ON s.id = fs.set_id
                    WHERE fs.checksum IN ({placeholders}) ORDER BY s.name''',
                tuple(chunk)
            )
            for checksum, set_id, name, studio in cur.fetchall():
                result.setdefault(checksum, []).append({'id': set_id, 'name': name, 'studio': studio})
        return result

    # ------------------------------------------------------------------
    # Bulk decisions for a whole-set swipe card (see web.py group_sets).
    # Each is ONE transaction and returns the checksums it actually changed, so
    # the undo can reverse exactly those and nothing a user had set before.
    # ------------------------------------------------------------------

    def bulk_add_whole_tag(self, checksums, label, polarity='positive'):
        """Whole-image tag `label` on every checksum that has NO whole-image,
        non-frame row for this label yet (either polarity: an earlier human decision
        is never overwritten). One commit. Returns the checksums written."""
        checksums = list(dict.fromkeys(checksums))
        if not checksums:
            return []
        tag_id = self._find_or_create_tag(label.strip())
        cur = self.conn.cursor()
        have = set()
        for chunk in self._chunked(checksums):
            ph = ','.join('?' for _ in chunk)
            cur.execute(f'SELECT DISTINCT checksum FROM file_tags WHERE tag_id = ? AND x1 IS NULL '
                        f'AND frame_index IS NULL AND checksum IN ({ph})', (tag_id, *chunk))
            have.update(r[0] for r in cur.fetchall())
        todo = [c for c in checksums if c not in have]
        now = int(time.time())
        cur.executemany(
            'INSERT INTO file_tags (checksum, tag_id, polarity, x1,y1,x2,y2, image_width,image_height, created_at, frame_index) '
            'VALUES (?,?,?,NULL,NULL,NULL,NULL,NULL,NULL,?,NULL)',
            [(c, tag_id, polarity, now) for c in todo])
        self.conn.commit()
        return todo

    def bulk_remove_whole_tag(self, checksums, label, polarity):
        """Undo of bulk_add_whole_tag: deletes the whole-image, non-frame rows of
        (label, polarity) on exactly these checksums, one commit."""
        checksums = list(checksums)
        cur = self.conn.cursor()
        row = cur.execute('SELECT id FROM tags WHERE label = ?', (label,)).fetchone()
        if row is None or not checksums:
            return
        for chunk in self._chunked(checksums):
            ph = ','.join('?' for _ in chunk)
            cur.execute(f'DELETE FROM file_tags WHERE tag_id = ? AND polarity = ? AND x1 IS NULL '
                        f'AND frame_index IS NULL AND checksum IN ({ph})', (row[0], polarity, *chunk))
        self.conn.commit()

    def bulk_set_category(self, checksums, category_id, exclude=False):
        """Add `category_id` to (or, exclude=True, record a 'not this category' for)
        every checksum that has neither already; one commit. Returns the checksums
        written."""
        checksums = list(dict.fromkeys(checksums))
        if not checksums:
            return []
        cur = self.conn.cursor()
        skip = set()
        for table in ('file_categories', 'file_category_exclusions'):
            for chunk in self._chunked(checksums):
                ph = ','.join('?' for _ in chunk)
                cur.execute(f'SELECT checksum FROM {table} WHERE category_id = ? AND checksum IN ({ph})',
                            (category_id, *chunk))
                skip.update(r[0] for r in cur.fetchall())
        todo = [c for c in checksums if c not in skip]
        table = 'file_category_exclusions' if exclude else 'file_categories'
        now = int(time.time())
        cur.executemany(f'INSERT OR IGNORE INTO {table} (checksum, category_id, created_at) VALUES (?, ?, ?)',
                        [(c, category_id, now) for c in todo])
        self.conn.commit()
        if todo and not exclude:
            self._bump_if_ai_category(category_id)
        return todo

    def bulk_unset_category(self, checksums, category_id, exclude=False):
        """Undo of bulk_set_category on exactly these checksums."""
        checksums = list(checksums)
        if not checksums:
            return
        cur = self.conn.cursor()
        table = 'file_category_exclusions' if exclude else 'file_categories'
        for chunk in self._chunked(checksums):
            ph = ','.join('?' for _ in chunk)
            cur.execute(f'DELETE FROM {table} WHERE category_id = ? AND checksum IN ({ph})', (category_id, *chunk))
        self.conn.commit()
        if not exclude:
            self._bump_if_ai_category(category_id)

    def _bulk_insert_new(self, table, col, key, checksums):
        """INSERT the (checksum, key) pairs not already in `table` (one commit) and
        return the checksums actually written, so an undo can reverse exactly those."""
        checksums = list(dict.fromkeys(checksums))
        if not checksums:
            return []
        cur = self.conn.cursor()
        have = set()
        for chunk in self._chunked(checksums):
            ph = ','.join('?' for _ in chunk)
            cur.execute(f'SELECT checksum FROM {table} WHERE {col} = ? AND checksum IN ({ph})', (key, *chunk))
            have.update(r[0] for r in cur.fetchall())
        todo = [c for c in checksums if c not in have]
        now = int(time.time())
        cur.executemany(f'INSERT OR IGNORE INTO {table} (checksum, {col}, created_at) VALUES (?, ?, ?)',
                        [(c, key, now) for c in todo])
        self.conn.commit()
        return todo

    def _bulk_delete(self, table, col, key, checksums):
        checksums = list(checksums)
        if not checksums:
            return
        cur = self.conn.cursor()
        for chunk in self._chunked(checksums):
            ph = ','.join('?' for _ in chunk)
            cur.execute(f'DELETE FROM {table} WHERE {col} = ? AND checksum IN ({ph})', (key, *chunk))
        self.conn.commit()

    def bulk_add_file_studio(self, checksums, studio_id):
        """file_studios row (what the studio page's per-photo approve writes) for every
        checksum lacking it; returns the checksums written."""
        return self._bulk_insert_new('file_studios', 'studio_id', studio_id, checksums)

    def bulk_remove_file_studio(self, checksums, studio_id):
        self._bulk_delete('file_studios', 'studio_id', studio_id, checksums)

    def bulk_add_file_location(self, checksums, location_id):
        """file_locations row for every checksum lacking it; returns those written."""
        return self._bulk_insert_new('file_locations', 'location_id', location_id, checksums)

    def bulk_remove_file_location(self, checksums, location_id):
        self._bulk_delete('file_locations', 'location_id', location_id, checksums)

    def bulk_exclude_from_location(self, checksums, location_id):
        """'Not this place' (the location page's reject) for every checksum lacking one;
        returns those written."""
        return self._bulk_insert_new('file_location_exclusions', 'location_id', location_id, checksums)

    def bulk_remove_location_exclusion(self, checksums, location_id):
        self._bulk_delete('file_location_exclusions', 'location_id', location_id, checksums)

    # ------------------------------------------------------------------
    # Categories
    # ------------------------------------------------------------------

    def _clamp_temperature(self, temperature):
        return max(0.0, min(1.0, temperature))

    def create_category(self, name, temperature=0.75):
        """Find-or-create (mirrors create_set): if the category already exists,
        its stored temperature is NOT updated — call set_category_temperature
        for that."""
        cur = self.conn.cursor()
        cur.execute(
            'INSERT OR IGNORE INTO categories (name, temperature, created_at) VALUES (?, ?, ?)',
            (name.strip(), self._clamp_temperature(temperature), int(time.time()))
        )
        self.conn.commit()
        cur.execute('SELECT id FROM categories WHERE name = ?', (name.strip(),))
        return cur.fetchone()[0]

    def find_category(self, name):
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM categories WHERE name = ?', (name,))
        return cur.fetchone()

    def get_category(self, category_id):
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM categories WHERE id = ?', (category_id,))
        return cur.fetchone()

    def list_categories(self):
        """Return category rows with id, name, temperature, created_at, image_count —
        image_count here is manual-assignment-only (file_categories rows), mirroring
        list_sets's image_count."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT c.id, c.name, c.temperature, c.created_at,
                   COUNT(fc.checksum) as image_count
            FROM categories c
            LEFT JOIN file_categories fc
                ON fc.category_id = c.id
            GROUP BY c.id
            ORDER BY c.name
        ''')
        return cur.fetchall()

    def rename_category(self, category_id, name):
        self._bump_if_ai_category(category_id)   # renaming AWAY from "ai"
        cur = self.conn.cursor()
        cur.execute('UPDATE categories SET name = ? WHERE id = ?', (name.strip(), category_id))
        self.conn.commit()
        self._bump_if_ai_category(category_id)   # renaming TO "ai"

    def set_category_temperature(self, category_id, temperature):
        cur = self.conn.cursor()
        cur.execute(
            'UPDATE categories SET temperature = ? WHERE id = ?',
            (self._clamp_temperature(temperature), category_id)
        )
        self.conn.commit()

    def delete_category(self, category_id):
        """Deletes the category entity only. Any file_categories row that pointed
        at it is removed automatically via ON DELETE CASCADE — those files simply
        lose this one category (they may still have others) rather than being
        pushed into "explicitly no categories" (file_category_excluded is a
        separate, unrelated decision — see its own docstring)."""
        self._bump_if_ai_category(category_id)
        cur = self.conn.cursor()
        cur.execute('DELETE FROM categories WHERE id = ?', (category_id,))
        self.delete_entity_prompts('category', category_id, cur=cur)
        self.conn.commit()

    def add_file_category(self, checksum, category_id):
        """Add category_id to this file's manual categories — additive, never
        replaces any category the file already has (mirrors assign_file_to_set)."""
        cur = self.conn.cursor()
        cur.execute('''
            INSERT OR IGNORE INTO file_categories (checksum, category_id, created_at)
            VALUES (?, ?, ?)
        ''', (checksum, category_id, int(time.time())))
        self.conn.commit()
        self._bump_if_ai_category(category_id)

    def _bump_if_ai_category(self, category_id):
        """The `ai` category's membership feeds the face-match reference matrices, so a
        change to it must invalidate their caches (other categories don't)."""
        row = self.get_category(category_id)
        if row is not None and (row['name'] or '').strip().lower() == AI_CATEGORY_NAME:
            self._face_ver += 1

    def get_ai_checksums(self):
        """Checksums of every photo in the `ai` category, as a set()."""
        cur = self.conn.cursor()
        cur.execute('SELECT fc.checksum FROM file_categories fc JOIN categories c '
                    'ON c.id = fc.category_id WHERE LOWER(c.name) = ?', (AI_CATEGORY_NAME,))
        return {r[0] for r in cur.fetchall()}

    def remove_file_category(self, checksum, category_id):
        """Remove just this one category from the file — any other categories it
        has are untouched (mirrors remove_file_from_set)."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM file_categories WHERE checksum = ? AND category_id = ?', (checksum, category_id))
        self.conn.commit()
        self._bump_if_ai_category(category_id)

    def get_categories_for_checksum(self, checksum):
        """Every category manually assigned to this file — {'id', 'name'} per row."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT c.id, c.name FROM file_categories fc JOIN categories c ON c.id = fc.category_id
            WHERE fc.checksum = ? ORDER BY c.name
        ''', (checksum,))
        return [{'id': row[0], 'name': row[1]} for row in cur.fetchall()]

    def get_categories_for_checksums(self, checksums):
        """Batched lookup: {checksum: [{'id','name'}, ...]} — avoids N+1 queries on
        list pages (mirrors get_sets_for_checksums). Chunked (see _chunked) since
        callers can hand this an unbounded, library-wide list."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(f'''
                SELECT fc.checksum, c.id, c.name
                FROM file_categories fc JOIN categories c ON c.id = fc.category_id
                WHERE fc.checksum IN ({placeholders}) ORDER BY c.name
            ''', tuple(chunk))
            for checksum, cat_id, name in cur.fetchall():
                result.setdefault(checksum, []).append({'id': cat_id, 'name': name})
        return result

    def exclude_file_from_category(self, checksum, category_id):
        """Record a human's 'not this category' decision for this file — the
        category-suggestion stream's reject action. Permanent ground truth, same
        shape/reasoning as exclude_file_from_set: a file rejected for category X
        is never offered as a suggestion for X again, but remains fully eligible
        for every other category."""
        cur = self.conn.cursor()
        cur.execute('''
            INSERT OR IGNORE INTO file_category_exclusions (checksum, category_id, created_at) VALUES (?, ?, ?)
        ''', (checksum, category_id, int(time.time())))
        self.conn.commit()

    def remove_category_exclusion(self, checksum, category_id):
        """Undo a prior exclude_file_from_category call (the reject-swipe's Ctrl+Z)."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM file_category_exclusions WHERE checksum = ? AND category_id = ?', (checksum, category_id))
        self.conn.commit()

    def get_excluded_checksums_for_category(self, category_id):
        """Every checksum a human has confirmed does NOT belong in this category —
        used to permanently filter these out of future suggestion candidates for
        this category (mirrors get_excluded_checksums_for_set)."""
        cur = self.conn.cursor()
        cur.execute('SELECT checksum FROM file_category_exclusions WHERE category_id = ?', (category_id,))
        return {row[0] for row in cur.fetchall()}

    def get_category_exclusions_for_checksums(self, checksums):
        """Batched lookup: {checksum: {category_id, ...}} — which categories each
        of `checksums` has been rejected for, used by the resolver to suppress
        just those specific auto-matches (mirrors get_categories_for_checksums'
        batching shape). Chunked (see _chunked) since callers can hand this an
        unbounded, library-wide list."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'SELECT checksum, category_id FROM file_category_exclusions WHERE checksum IN ({placeholders})',
                tuple(chunk)
            )
            for checksum, category_id in cur.fetchall():
                result.setdefault(checksum, set()).add(category_id)
        return result

    def get_example_checksums_for_category(self, category_id, limit=1000):
        """Files manually assigned to this category — the ML training examples
        used to build a similarity centroid (mirrors get_files_by_set)."""
        cur = self.conn.cursor()
        cur.execute(
            'SELECT checksum FROM file_categories WHERE category_id = ? LIMIT ?',
            (category_id, limit)
        )
        return [row[0] for row in cur.fetchall()]

    # ---- Locations (named places; mirror the category accessors) --------------

    def create_location(self, name, gps_lat=None, gps_lon=None):
        """Find-or-create by name (mirrors create_category). If it already exists,
        its stored coordinates are NOT overwritten — call set_location_coords."""
        cur = self.conn.cursor()
        cur.execute(
            'INSERT OR IGNORE INTO locations (name, gps_lat, gps_lon, created_at) VALUES (?, ?, ?, ?)',
            (name.strip(), gps_lat, gps_lon, int(time.time()))
        )
        self.conn.commit()
        cur.execute('SELECT id FROM locations WHERE name = ?', (name.strip(),))
        return cur.fetchone()[0]

    def get_location(self, location_id):
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM locations WHERE id = ?', (location_id,))
        return cur.fetchone()

    def list_locations(self):
        """Location rows + a file_count (manual file assignments only), mirroring
        list_categories' image_count."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT l.id, l.name, l.gps_lat, l.gps_lon, l.created_at,
                   COUNT(fl.checksum) as file_count
            FROM locations l
            LEFT JOIN file_locations fl ON fl.location_id = l.id
            GROUP BY l.id
            ORDER BY l.name
        ''')
        return cur.fetchall()

    def rename_location(self, location_id, name):
        cur = self.conn.cursor()
        cur.execute('UPDATE locations SET name = ? WHERE id = ?', (name.strip(), location_id))
        self.conn.commit()

    def set_location_coords(self, location_id, gps_lat, gps_lon):
        cur = self.conn.cursor()
        cur.execute('UPDATE locations SET gps_lat = ?, gps_lon = ? WHERE id = ?',
                    (gps_lat, gps_lon, location_id))
        self.conn.commit()

    def delete_location(self, location_id):
        """Delete the location entity; ON DELETE CASCADE removes every
        file/set/studio link to it (mirrors delete_category). location_objects
        has no FK (it's content ground truth, not a link), so clear it here."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM location_objects WHERE location_id = ?', (location_id,))
        cur.execute('DELETE FROM locations WHERE id = ?', (location_id,))
        self.delete_entity_prompts('location', location_id, cur=cur)
        self.conn.commit()

    def add_file_location(self, checksum, location_id):
        cur = self.conn.cursor()
        cur.execute('INSERT OR IGNORE INTO file_locations (checksum, location_id, created_at) VALUES (?, ?, ?)',
                    (checksum, location_id, int(time.time())))
        self.conn.commit()

    def remove_file_location(self, checksum, location_id):
        cur = self.conn.cursor()
        cur.execute('DELETE FROM file_locations WHERE checksum = ? AND location_id = ?', (checksum, location_id))
        self.conn.commit()

    def get_locations_for_checksum(self, checksum):
        """Every location assigned to this file — [{'id','name','gps_lat','gps_lon'}]."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT l.id, l.name, l.gps_lat, l.gps_lon
            FROM file_locations fl JOIN locations l ON l.id = fl.location_id
            WHERE fl.checksum = ? ORDER BY l.name
        ''', (checksum,))
        return [{'id': r[0], 'name': r[1], 'gps_lat': r[2], 'gps_lon': r[3]} for r in cur.fetchall()]

    def get_locations_for_checksums(self, checksums):
        """Batched: {checksum: [{'id','name','gps_lat','gps_lon'}, ...]} (mirrors
        get_categories_for_checksums; chunked for library-wide lists)."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(f'''
                SELECT fl.checksum, l.id, l.name, l.gps_lat, l.gps_lon
                FROM file_locations fl JOIN locations l ON l.id = fl.location_id
                WHERE fl.checksum IN ({placeholders}) ORDER BY l.name
            ''', tuple(chunk))
            for checksum, lid, name, lat, lon in cur.fetchall():
                result.setdefault(checksum, []).append(
                    {'id': lid, 'name': name, 'gps_lat': lat, 'gps_lon': lon})
        return result

    def get_checksums_for_location(self, location_id):
        cur = self.conn.cursor()
        cur.execute('SELECT checksum FROM file_locations WHERE location_id = ?', (location_id,))
        return {row[0] for row in cur.fetchall()}

    def get_checksums_with_any_location(self):
        """Every checksum that has at least one assigned location (for the
        'has location metadata' search filter, unioned with EXIF-geotagged files)."""
        cur = self.conn.cursor()
        cur.execute('SELECT DISTINCT checksum FROM file_locations')
        return {row[0] for row in cur.fetchall()}

    def exclude_file_from_location(self, checksum, location_id):
        """Record a human's 'not this place' decision for this file — the
        location suggestion stack's reject action. Permanent ground truth for
        the same reason exclude_file_from_set is: without it a rejected photo
        keeps clearing the similarity threshold and gets re-offered on every
        buffer refill, forever."""
        cur = self.conn.cursor()
        cur.execute('''
            INSERT OR IGNORE INTO file_location_exclusions (checksum, location_id, created_at) VALUES (?, ?, ?)
        ''', (checksum, location_id, int(time.time())))
        self.conn.commit()

    def remove_location_exclusion(self, checksum, location_id):
        """Undo a prior exclude_file_from_location call (the reject-swipe's Ctrl+Z)."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM file_location_exclusions WHERE checksum = ? AND location_id = ?',
                    (checksum, location_id))
        self.conn.commit()

    def get_excluded_checksums_for_location(self, location_id):
        """Every checksum a human has confirmed does NOT belong at this location —
        filtered out of future suggestion candidates the same way the location's
        own file_locations members are."""
        cur = self.conn.cursor()
        cur.execute('SELECT checksum FROM file_location_exclusions WHERE location_id = ?', (location_id,))
        return {row[0] for row in cur.fetchall()}

    def add_set_location(self, set_id, location_id):
        cur = self.conn.cursor()
        cur.execute('INSERT OR IGNORE INTO set_locations (set_id, location_id, created_at) VALUES (?, ?, ?)',
                    (set_id, location_id, int(time.time())))
        self.conn.commit()

    def remove_set_location(self, set_id, location_id):
        cur = self.conn.cursor()
        cur.execute('DELETE FROM set_locations WHERE set_id = ? AND location_id = ?', (set_id, location_id))
        self.conn.commit()

    def get_locations_for_set(self, set_id):
        cur = self.conn.cursor()
        cur.execute('''
            SELECT l.id, l.name, l.gps_lat, l.gps_lon
            FROM set_locations sl JOIN locations l ON l.id = sl.location_id
            WHERE sl.set_id = ? ORDER BY l.name
        ''', (set_id,))
        return [{'id': r[0], 'name': r[1], 'gps_lat': r[2], 'gps_lon': r[3]} for r in cur.fetchall()]

    def get_checksums_for_sets_at_location(self, location_id):
        """Every checksum belonging to a SET that is linked to this location.
        A set_locations link is the "this whole shoot happened here" statement,
        so its members are already answered for even though no file_locations
        row exists for them — the location suggestion stack subtracts these from
        its candidate pool, which is what lets one keystroke settle an entire
        set instead of writing a per-photo row. Read-only; resolved at query
        time so adding a photo to a linked set later is covered automatically."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT fs.checksum
            FROM set_locations sl JOIN file_sets fs ON fs.set_id = sl.set_id
            WHERE sl.location_id = ?
        ''', (location_id,))
        return {row[0] for row in cur.fetchall()}

    def add_studio_location(self, studio_id, location_id):
        cur = self.conn.cursor()
        cur.execute('INSERT OR IGNORE INTO studio_locations (studio_id, location_id, created_at) VALUES (?, ?, ?)',
                    (studio_id, location_id, int(time.time())))
        self.conn.commit()

    def remove_studio_location(self, studio_id, location_id):
        cur = self.conn.cursor()
        cur.execute('DELETE FROM studio_locations WHERE studio_id = ? AND location_id = ?', (studio_id, location_id))
        self.conn.commit()

    def get_locations_for_studio(self, studio_id):
        cur = self.conn.cursor()
        cur.execute('''
            SELECT l.id, l.name, l.gps_lat, l.gps_lon
            FROM studio_locations sl JOIN locations l ON l.id = sl.location_id
            WHERE sl.studio_id = ? ORDER BY l.name
        ''', (studio_id,))
        return [{'id': r[0], 'name': r[1], 'gps_lat': r[2], 'gps_lon': r[3]} for r in cur.fetchall()]

    # --- Studios assigned directly to individual files (mirrors file_locations) ---
    def create_studio(self, name):
        """Find-or-create a studio by exact name, returning its id (public, commits;
        wraps _find_or_create_studio which the set path uses mid-transaction)."""
        studio_id = self._find_or_create_studio(name.strip())
        self.conn.commit()
        return studio_id

    def get_studio(self, studio_id):
        cur = self.conn.cursor()
        cur.execute('SELECT id, name FROM studios WHERE id = ?', (studio_id,))
        row = cur.fetchone()
        return {'id': row[0], 'name': row[1]} if row else None

    def list_all_studios(self):
        """Every studio (unlike list_studios, which is scoped to studios that have at
        least one SET for the sets-oriented wall), with its set count and per-file
        assignment count — feeds the item studio picker so any existing studio,
        including one only ever assigned to individual items, can be reused."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT st.id AS id, st.name AS name,
                   (SELECT COUNT(*) FROM sets s WHERE s.studio_id = st.id) AS set_count,
                   (SELECT COUNT(*) FROM file_studios f WHERE f.studio_id = st.id) AS file_count
            FROM studios st
            ORDER BY st.name
        ''')
        return cur.fetchall()

    def add_file_studio(self, checksum, studio_id):
        cur = self.conn.cursor()
        cur.execute('INSERT OR IGNORE INTO file_studios (checksum, studio_id, created_at) VALUES (?, ?, ?)',
                    (checksum, studio_id, int(time.time())))
        self.conn.commit()

    def remove_file_studio(self, checksum, studio_id):
        cur = self.conn.cursor()
        cur.execute('DELETE FROM file_studios WHERE checksum = ? AND studio_id = ?', (checksum, studio_id))
        self.conn.commit()

    def get_studios_for_checksum(self, checksum):
        """Every studio assigned to this file — [{'id','name'}]."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT st.id, st.name FROM file_studios fs JOIN studios st ON st.id = fs.studio_id
            WHERE fs.checksum = ? ORDER BY st.name
        ''', (checksum,))
        return [{'id': r[0], 'name': r[1]} for r in cur.fetchall()]

    def get_studios_for_checksums(self, checksums):
        """Batched: {checksum: [{'id','name'}, ...]} (mirrors get_locations_for_checksums)."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(f'''
                SELECT fs.checksum, st.id, st.name
                FROM file_studios fs JOIN studios st ON st.id = fs.studio_id
                WHERE fs.checksum IN ({placeholders}) ORDER BY st.name
            ''', tuple(chunk))
            for checksum, sid, name in cur.fetchall():
                result.setdefault(checksum, []).append({'id': sid, 'name': name})
        return result

    def get_checksums_for_studio(self, studio_id):
        cur = self.conn.cursor()
        cur.execute('SELECT checksum FROM file_studios WHERE studio_id = ?', (studio_id,))
        return {row[0] for row in cur.fetchall()}

    def get_all_category_checksums(self):
        """{category_id: set(checksum), ...} for every manual category assignment,
        one query total — avoids the one-query-per-category loop get_category_counts
        and the search palette's _category_checksums_by_name used to do (mirrors
        _set_checksums_by_id/_tag_checksums_by_label's batching idiom in web.py)."""
        cur = self.conn.cursor()
        cur.execute('SELECT category_id, checksum FROM file_categories')
        result = {}
        for category_id, checksum in cur.fetchall():
            result.setdefault(category_id, set()).add(checksum)
        return result

    def get_all_category_exclusions(self):
        """{category_id: set(checksum), ...} for every category exclusion, one
        query total — same batching reasoning as get_all_category_checksums."""
        cur = self.conn.cursor()
        cur.execute('SELECT category_id, checksum FROM file_category_exclusions')
        result = {}
        for category_id, checksum in cur.fetchall():
            result.setdefault(category_id, set()).add(checksum)
        return result

    # ------------------------------------------------------------------
    # Faces
    # ------------------------------------------------------------------

    def add_manual_face(self, checksum, bbox, embedding_bytes, image_width, image_height, frame_index=None):
        """A hand-drawn face box — entirely a human annotation. frame_index set means
        this box was drawn on that specific frame of an animated file."""
        x1, y1, x2, y2 = bbox
        cur = self.conn.cursor()
        cur.execute('''
            INSERT INTO faces (checksum, identity, x1,y1,x2,y2, embedding, bbox_source, source_face_id,
                                image_width, image_height, created_at, frame_index)
            VALUES (?, NULL, ?,?,?,?, ?, 'manual', NULL, ?, ?, ?, ?)
        ''', (checksum, x1, y1, x2, y2, embedding_bytes, image_width, image_height, int(time.time()), frame_index))
        self.conn.commit()
        self._face_ver += 1
        return cur.lastrowid

    def promote_auto_face(self, source_face_id, checksum, bbox, embedding_bytes, identity,
                           image_width, image_height, frame_index=None, rotation=0,
                           auto_matched=False, trust=None):
        """Naming an auto-detected face copies it into manual.db (upsert, keyed on source_face_id
        so renaming the same auto-detected face twice doesn't create a duplicate row). Clears
        any prior rejection — naming a face after all is a stronger, more recent signal.

        source_face_id is intentionally NOT the durable identity here (checksum is) — it's
        only a same-session dedup key scoped to the current media.db's faces table, which
        gets fully regenerated by `media faces`. If media.db is ever rebuilt, a re-promotion
        of "the same" face just becomes a fresh row instead of updating in place; harmless,
        just means occasionally re-confirming a name after a full rebuild.

        Promoting changes this face's ref from "auto:<source_face_id>" to
        "manual:<new_id>" — anything keyed to the old ref (namely a saved age/gender
        estimate, see face_age_estimates) would otherwise silently stop showing up
        the moment someone names the face, so carry it forward here rather than
        leaving it orphaned under a ref nothing displays anymore.

        `rotation` (quarter-turns clockwise) is recorded at insert time because a
        confirm that carries a rotation also carries the embedding computed at that
        orientation — writing the two together keeps a row from ever existing with a
        rotated vector and an unrotated rotation, which is what a follow-up
        set_face_rotation UPDATE would briefly allow. The upsert branch overwrites it
        too: re-confirming the same face at a new angle is the newer decision.

        `auto_matched=True` is passed ONLY by the auto-matching pipeline (a face the
        machine assigned via find_matching_identity); it records origin='auto'. Every
        other caller is a human decision and records origin='human'. A machine
        re-promotion never downgrades a row a human already confirmed.

        `trust` (see person_cleanup.face_trust): auto_matched -> 1; otherwise the caller
        says 3 (named by hand, the default) or 2 (approved through a swipe / bulk
        confirm). On re-promotion the stored trust only ever goes up (MAX)."""
        if trust is None:
            trust = 1 if auto_matched else 3
        trust = 1 if auto_matched else int(trust)
        origin = 'auto' if trust < 2 else 'human'
        x1, y1, x2, y2 = bbox
        cur = self.conn.cursor()
        cur.execute('''
            INSERT INTO faces (checksum, identity, x1,y1,x2,y2, embedding, bbox_source, source_face_id,
                                image_width, image_height, rejected, created_at, frame_index, rotation,
                                origin, trust)
            VALUES (?, ?, ?,?,?,?, ?, 'auto', ?, ?, ?, 0, ?, ?, ?, ?, ?)
            ON CONFLICT(source_face_id) WHERE source_face_id IS NOT NULL
                DO UPDATE SET identity=excluded.identity, rejected=0,
                              embedding=excluded.embedding, rotation=excluded.rotation,
                              origin=CASE WHEN faces.origin = 'human' AND excluded.origin = 'auto'
                                          THEN 'human' ELSE excluded.origin END,
                              trust=MAX(faces.trust, excluded.trust)
        ''', (checksum, identity, x1, y1, x2, y2, embedding_bytes, source_face_id,
              image_width, image_height, int(time.time()), frame_index, int(rotation) % 4,
              origin, trust))
        cur.execute('SELECT id FROM faces WHERE source_face_id = ?', (source_face_id,))
        new_id = cur.fetchone()[0]

        old_ref, new_ref = f'auto:{source_face_id}', f'manual:{new_id}'
        cur.execute('SELECT 1 FROM face_age_estimates WHERE face_ref = ?', (new_ref,))
        if cur.fetchone() is None:
            # Only migrate if the new ref doesn't already have its own estimate —
            # e.g. re-estimated after an earlier promotion — which should win over
            # whatever was saved before this promotion.
            cur.execute(
                'UPDATE face_age_estimates SET face_ref = ? WHERE face_ref = ?',
                (new_ref, old_ref)
            )
        self.conn.commit()
        self._face_ver += 1
        return new_id

    def reject_auto_face(self, source_face_id, checksum, bbox, embedding_bytes, image_width, image_height, frame_index=None):
        """A human said 'this is not a face' (or 'wrong person, remove it') for an
        auto-detected box. Kept as a row (rejected=1, identity=NULL) instead of deleted —
        a confirmed hard-negative is still useful signal for training a better detector,
        and the source_face_id upsert keeps it from ever reappearing as 'unidentified'."""
        x1, y1, x2, y2 = bbox
        cur = self.conn.cursor()
        cur.execute('''
            INSERT INTO faces (checksum, identity, x1,y1,x2,y2, embedding, bbox_source, source_face_id,
                                image_width, image_height, rejected, created_at, frame_index)
            VALUES (?, NULL, ?,?,?,?, ?, 'auto', ?, ?, ?, 1, ?, ?)
            ON CONFLICT(source_face_id) WHERE source_face_id IS NOT NULL
                DO UPDATE SET rejected=1, identity=NULL
        ''', (checksum, x1, y1, x2, y2, embedding_bytes, source_face_id,
              image_width, image_height, int(time.time()), frame_index))
        self.conn.commit()
        self._face_ver += 1

    def delete_face_decision_by_source(self, source_face_id):
        """Hard-delete the manual.db row (if any) created by promote_auto_face or
        reject_auto_face for this auto-detected face — restoring it to fully
        unhandled, unlike reject_auto_face's kept-as-hard-negative row. Used to
        undo a face swipe decision (confirm or reject) back to the pre-decision
        state; safe because the face-suggestion stream only ever offers faces
        with no existing manual.db row for this source_face_id (see
        _unpromoted_auto_faces)."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM faces WHERE source_face_id = ?', (source_face_id,))
        self.conn.commit()
        self._face_ver += 1

    def reject_face(self, manual_face_id):
        """Reject an existing manual.db row (manually-added or already-promoted) — kept,
        not deleted, for the same reason as reject_auto_face."""
        cur = self.conn.cursor()
        cur.execute('UPDATE faces SET rejected = 1, identity = NULL WHERE id = ?', (manual_face_id,))
        self.conn.commit()
        self._face_ver += 1

    # ---- Per-identity face negatives (written by the person cleanup): bar one identity from a
    # ---- face without removing it from the unknown pool (see the table comment).

    def add_face_identity_negative(self, source_face_id, identity):
        """Record 'auto face `source_face_id` is NOT `identity`'. Idempotent."""
        cur = self.conn.cursor()
        cur.execute('INSERT OR IGNORE INTO face_identity_negatives (source_face_id, identity, created_at) '
                    'VALUES (?,?,?)', (int(source_face_id), identity, int(time.time())))
        self.conn.commit()

    def remove_face_identity_negative(self, source_face_id, identity):
        """Undo a face negative (the cleanup's undo)."""
        cur = self.conn.cursor()
        cur.execute('DELETE FROM face_identity_negatives WHERE source_face_id = ? AND identity = ?',
                    (int(source_face_id), identity))
        self.conn.commit()

    def get_negated_face_ids_for_identity(self, identity):
        """set() of source_face_ids barred from `identity` — excluded from that person's
        face-suggestion stream and auto-match promotion so a cleaned face never returns."""
        cur = self.conn.cursor()
        cur.execute('SELECT source_face_id FROM face_identity_negatives WHERE identity = ?', (identity,))
        return {int(r[0]) for r in cur.fetchall()}

    def is_face_negated(self, source_face_id, identity):
        """True if this auto face was marked 'not <identity>'."""
        cur = self.conn.cursor()
        cur.execute('SELECT 1 FROM face_identity_negatives WHERE source_face_id = ? AND identity = ? LIMIT 1',
                    (int(source_face_id), identity))
        return cur.fetchone() is not None

    # ---- Person cleanup (anchor-based; see person_cleanup.py). Every write below is ONE
    # ---- transaction, and every removal/keep re-checks eligibility on the stored row
    # ---- (the caller's candidate list is never trusted).

    def get_identity_face_rows(self, identity):
        """Every non-rejected face row (all columns) currently assigned to `identity`."""
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM faces WHERE identity = ? AND rejected = 0 ORDER BY id', (identity,))
        return cur.fetchall()

    def get_cleanup_anchor_ids(self, identity):
        """Faces the user PICKED as anchors on the cleanup page (and thereby promoted to
        trust 3). The effective anchor set is every trust-3 face; see get_anchor_rows."""
        cur = self.conn.cursor()
        cur.execute('SELECT face_id FROM person_cleanup_anchors WHERE identity = ? AND prev_trust IS NOT NULL '
                    'ORDER BY created_at, face_id', (identity,))
        return [int(r[0]) for r in cur.fetchall()]

    def set_cleanup_anchors(self, identity, face_ids):
        """Set the faces the user PICKS as anchors. Picking = confirming by hand, so a
        picked face below trust 3 is promoted to 3 (its previous tier/origin are stored so
        un-picking restores them). A previously picked face missing from `face_ids` is
        demoted back, unless it has since been favorited / made the profile picture.
        Hand-set trust-3 faces are anchors regardless and are never changed here.
        Only faces currently assigned to `identity` are accepted; returns
        {'picked': ids now picked, 'demoted': ids put back}."""
        from media_manager import person_cleanup as pc
        rows = {int(r['id']): r for r in self.get_identity_face_rows(identity)}
        wanted = []
        for fid in face_ids:
            fid = int(fid)
            if fid in rows and fid not in wanted:
                wanted.append(fid)
        cur = self.conn.cursor()
        picked, demoted = [], []
        try:
            now = int(time.time())
            cur.execute('SELECT face_id, prev_trust, prev_origin FROM person_cleanup_anchors '
                        'WHERE identity = ? AND prev_trust IS NOT NULL', (identity,))
            existing = {int(r[0]): (r[1], r[2]) for r in cur.fetchall()}
            for fid, (pt, po) in existing.items():
                if fid in wanted:
                    continue
                row = rows.get(fid)
                if row is not None and not (row['favorite'] or row['profile_at']) and pc.face_trust(row) == 3:
                    cur.execute('UPDATE faces SET trust = ?, origin = ? WHERE id = ?', (pt, po, fid))
                    demoted.append(fid)
                cur.execute('DELETE FROM person_cleanup_anchors WHERE identity = ? AND face_id = ?',
                            (identity, fid))
            for fid in wanted:
                if fid in existing:
                    picked.append(fid)
                    continue
                row = rows[fid]
                t = pc.face_trust(row)
                if t >= 3:
                    continue        # already a hand-set anchor; nothing to record or change
                cur.execute('INSERT OR REPLACE INTO person_cleanup_anchors '
                            '(identity, face_id, created_at, prev_trust, prev_origin) VALUES (?,?,?,?,?)',
                            (identity, fid, now, t, row['origin']))
                cur.execute("UPDATE faces SET trust = 3, origin = 'human' WHERE id = ?", (fid,))
                picked.append(fid)
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        if picked or demoted:
            self._face_ver += 1
        return {'picked': picked, 'demoted': demoted}

    def set_face_anchor(self, manual_face_id, anchor):
        """Toggle exactly ONE face's anchor status, without touching its identity or any
        other face of the same person — the padlock on /photo. Same bookkeeping as
        set_cleanup_anchors (picking promotes to trust 3 and remembers the prior tier in
        person_cleanup_anchors so un-picking restores it exactly), just scoped to a single
        face instead of replacing a person's whole picked set.

        Raises ValueError if the face doesn't exist or has no identity (nothing to anchor).
        Returns {'trust': new/unchanged trust, 'locked': bool, 'changed': bool}:
          locked=True means this face is a hand-set anchor that was never "picked" via the
          cleanup page (e.g. named directly, or favorited/a profile picture) — same as
          cleanup_person.html's own locked faces, it can be set anchor but not un-set here."""
        from media_manager import person_cleanup as pc
        cur = self.conn.cursor()
        fid = int(manual_face_id)
        cur.execute('SELECT * FROM faces WHERE id = ?', (fid,))
        row = cur.fetchone()
        if row is None:
            raise ValueError('face not found')
        identity = row['identity']
        if identity is None:
            raise ValueError('face has no identity')
        t = pc.face_trust(row)
        try:
            if anchor:
                if t >= pc.TRUST_MANUAL:
                    return {'trust': t, 'locked': False, 'changed': False}
                now = int(time.time())
                cur.execute('INSERT OR REPLACE INTO person_cleanup_anchors '
                            '(identity, face_id, created_at, prev_trust, prev_origin) VALUES (?,?,?,?,?)',
                            (identity, fid, now, t, row['origin']))
                cur.execute("UPDATE faces SET trust = 3, origin = 'human' WHERE id = ?", (fid,))
                self.conn.commit()
                self._face_ver += 1
                return {'trust': 3, 'locked': False, 'changed': True}
            if t < pc.TRUST_MANUAL:
                return {'trust': t, 'locked': False, 'changed': False}
            cur.execute('SELECT prev_trust, prev_origin FROM person_cleanup_anchors '
                        'WHERE identity = ? AND face_id = ? AND prev_trust IS NOT NULL', (identity, fid))
            rec = cur.fetchone()
            if rec is None or row['favorite'] or row['profile_at']:
                return {'trust': t, 'locked': True, 'changed': False}
            pt, po = rec[0], rec[1]
            cur.execute('UPDATE faces SET trust = ?, origin = ? WHERE id = ?', (pt, po, fid))
            cur.execute('DELETE FROM person_cleanup_anchors WHERE identity = ? AND face_id = ?', (identity, fid))
            self.conn.commit()
            self._face_ver += 1
            return {'trust': pt, 'locked': False, 'changed': True}
        except Exception:
            self.conn.rollback()
            raise

    @staticmethod
    def _row_to_json(row):
        import base64
        out = {}
        for k in row.keys():
            v = row[k]
            out[k] = {'b64': base64.b64encode(v).decode('ascii')} if isinstance(v, (bytes, bytearray)) else v
        return json.dumps(out)

    @staticmethod
    def _row_from_json(text):
        import base64
        d = json.loads(text)
        return {k: (base64.b64decode(v['b64']) if isinstance(v, dict) and 'b64' in v else v)
                for k, v in d.items()}

    def _cleanup_batch(self, cur, identity, kind, params):
        cur.execute('INSERT INTO person_cleanup_batches (identity, kind, params, created_at) VALUES (?,?,?,?)',
                    (identity, kind, json.dumps(params or {}), int(time.time())))
        return cur.lastrowid

    def cleanup_remove_faces(self, identity, face_ids, include_approved=False, kind='bulk', params=None,
                             protect_ids=()):
        """Un-assign `face_ids` from `identity` exactly like the old broom did: the manual
        row is deleted (the media.db face falls back into the unknown pool) and a
        per-identity negative is written so it is never re-matched to this person. The
        pre-change row is logged for undo. SKIPPED, never removed: faces that are not
        currently this person's, anything set by hand (trust 3, person_cleanup.eligibility
        'protected'), `protect_ids`, and swipe-approved faces (trust 2) unless this is a
        one-by-one swipe_remove with include_approved (a bulk removal NEVER takes them).
        Returns {batch_id, removed: [{face_id, source_face_id}], skipped: [{face_id,
        reason}]}; batch_id is None if nothing was removed. Caller must then call
        media.db mark_faces_handled(source ids, 0)."""
        from media_manager import person_cleanup as pc
        protect = {int(i) for i in protect_ids}
        cur = self.conn.cursor()
        removed, skipped = [], []
        batch_id = None
        try:
            for fid in dict.fromkeys(int(f) for f in face_ids):
                cur.execute('SELECT * FROM faces WHERE id = ?', (fid,))
                row = cur.fetchone()
                if row is None or row['identity'] != identity or row['rejected']:
                    skipped.append({'face_id': fid, 'reason': 'not_assigned'})
                    continue
                if fid in protect:
                    skipped.append({'face_id': fid, 'reason': 'anchor'})
                    continue
                elig = pc.eligibility(row)
                if elig == 'protected':
                    skipped.append({'face_id': fid, 'reason': 'protected'})
                    continue
                if elig == 'approved' and not (include_approved and kind == 'swipe_remove'):
                    skipped.append({'face_id': fid, 'reason': 'approved'})
                    continue
                if batch_id is None:
                    batch_id = self._cleanup_batch(cur, identity, kind, params)
                src = int(row['source_face_id'])
                cur.execute('INSERT OR IGNORE INTO face_identity_negatives (source_face_id, identity, created_at) '
                            'VALUES (?,?,?)', (src, identity, int(time.time())))
                added = cur.rowcount
                cur.execute('INSERT INTO person_cleanup_items (batch_id, face_id, source_face_id, added_negative, prev_row) '
                            'VALUES (?,?,?,?,?)', (batch_id, fid, src, added, self._row_to_json(row)))
                cur.execute('DELETE FROM faces WHERE id = ?', (fid,))
                removed.append({'face_id': fid, 'source_face_id': src})
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        if removed:
            self._face_ver += 1
        return {'batch_id': batch_id, 'removed': removed, 'skipped': skipped}

    def cleanup_keep_faces(self, identity, face_ids, include_approved=False):
        """Sticky keep for swipe-right: an automatic face the user vouched for becomes
        APPROVED (trust 2, origin='human', reviewed_ok=1) so it is never a bulk-removal
        candidate again. Hand-set faces (trust 3) are NOT rewritten; an already approved
        face is left as is (it is only offered with include_approved). Returns
        {batch_id, kept, skipped}."""
        from media_manager import person_cleanup as pc
        cur = self.conn.cursor()
        kept, skipped = [], []
        batch_id = None
        try:
            for fid in dict.fromkeys(int(f) for f in face_ids):
                cur.execute('SELECT * FROM faces WHERE id = ?', (fid,))
                row = cur.fetchone()
                if row is None or row['identity'] != identity or row['rejected']:
                    skipped.append({'face_id': fid, 'reason': 'not_assigned'})
                    continue
                elig = pc.eligibility(row)
                if elig == 'protected' or (elig == 'approved' and not include_approved):
                    skipped.append({'face_id': fid, 'reason': 'protected' if elig == 'protected' else 'approved'})
                    continue
                if batch_id is None:
                    batch_id = self._cleanup_batch(cur, identity, 'swipe_keep', None)
                cur.execute('INSERT INTO person_cleanup_items (batch_id, face_id, source_face_id, added_negative, prev_row) '
                            'VALUES (?,?,?,0,?)', (batch_id, fid, row['source_face_id'], self._row_to_json(row)))
                cur.execute("UPDATE faces SET origin = 'human', reviewed_ok = 1, trust = MAX(trust, 2) WHERE id = ?",
                            (fid,))
                kept.append(fid)
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        if kept:
            self._face_ver += 1
        return {'batch_id': batch_id, 'kept': kept, 'skipped': skipped}

    def get_last_cleanup_batch(self, identity, kinds=('bulk',)):
        cur = self.conn.cursor()
        q = ','.join('?' * len(kinds))
        cur.execute(f'SELECT * FROM person_cleanup_batches WHERE identity = ? AND undone_at IS NULL '
                    f'AND kind IN ({q}) ORDER BY id DESC LIMIT 1', (identity, *kinds))
        return cur.fetchone()

    def get_last_swipe_batch_for_face(self, identity, face_id):
        cur = self.conn.cursor()
        cur.execute('SELECT b.* FROM person_cleanup_batches b JOIN person_cleanup_items i ON i.batch_id = b.id '
                    "WHERE b.identity = ? AND b.undone_at IS NULL AND b.kind IN ('swipe_keep','swipe_remove') "
                    'AND i.face_id = ? ORDER BY b.id DESC LIMIT 1', (identity, int(face_id)))
        return cur.fetchone()

    def undo_cleanup_batch(self, batch_id):
        """Undo one logged batch: removed faces get their row back (same id, same
        identity/embedding/flags) and the negative this batch added is dropped; kept
        faces get their old origin/reviewed_ok/trust back. A removed face whose source was
        meanwhile assigned elsewhere is not resurrected (reported in `skipped`).
        Returns {restored: [{face_id, source_face_id}], skipped: [...]} or None if the
        batch is unknown / already undone."""
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM person_cleanup_batches WHERE id = ? AND undone_at IS NULL', (int(batch_id),))
        batch = cur.fetchone()
        if batch is None:
            return None
        identity = batch['identity']
        restored, skipped = [], []
        try:
            cur.execute('SELECT * FROM person_cleanup_items WHERE batch_id = ?', (batch['id'],))
            for item in cur.fetchall():
                prev = self._row_from_json(item['prev_row'])
                fid = int(item['face_id'])
                if batch['kind'] == 'swipe_keep':
                    cur.execute('UPDATE faces SET origin = ?, reviewed_ok = ?, trust = ? WHERE id = ? AND identity = ?',
                                (prev.get('origin'), prev.get('reviewed_ok') or 0, prev.get('trust') or 0,
                                 fid, identity))
                    restored.append({'face_id': fid, 'source_face_id': item['source_face_id']})
                    continue
                src = item['source_face_id']
                cur.execute('SELECT 1 FROM faces WHERE id = ? OR source_face_id = ?', (fid, src))
                if cur.fetchone() is not None:
                    skipped.append({'face_id': fid, 'reason': 'source_reassigned'})
                    continue
                cols = list(prev.keys())
                cur.execute(f'INSERT INTO faces ({",".join(cols)}) VALUES ({",".join("?" * len(cols))})',
                            [prev[c] for c in cols])
                if item['added_negative']:
                    cur.execute('DELETE FROM face_identity_negatives WHERE source_face_id = ? AND identity = ?',
                                (src, identity))
                restored.append({'face_id': fid, 'source_face_id': src})
            cur.execute('UPDATE person_cleanup_batches SET undone_at = ? WHERE id = ?', (int(time.time()), batch['id']))
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        self._face_ver += 1
        return {'restored': restored, 'skipped': skipped, 'kind': batch['kind'], 'identity': identity}


    def set_face_rotation(self, manual_face_id, rotation, embedding_bytes=None):
        """Persist a manual 90° rotation (0..3 quarter-turns, clockwise) on a face so
        its crop renders upright everywhere. When `embedding_bytes` is given, replace
        the stored embedding with the one computed at this orientation so matching
        agrees with what's displayed."""
        cur = self.conn.cursor()
        if embedding_bytes is not None:
            cur.execute('UPDATE faces SET rotation = ?, embedding = ? WHERE id = ?',
                        (int(rotation) % 4, embedding_bytes, manual_face_id))
        else:
            cur.execute('UPDATE faces SET rotation = ? WHERE id = ?',
                        (int(rotation) % 4, manual_face_id))
        self.conn.commit()
        self._face_ver += 1

    def assign_identity(self, manual_face_id, name, trust=3):
        """Name a manual.db face. Default trust 3 (a hand-set face, always an anchor);
        pass 2 for a swipe approval. Trust only goes up here (MAX)."""
        trust = max(2, int(trust))
        cur = self.conn.cursor()
        cur.execute("UPDATE faces SET identity = ?, rejected = 0, origin = 'human', "
                    "trust = MAX(trust, ?) WHERE id = ?",
                    (name.strip(), trust, manual_face_id))
        self.conn.commit()
        self._face_ver += 1

    def unassign_identity_for_checksum(self, checksum, name):
        """Clear the identity (back to unidentified, not rejected) for every
        manual.db face row on this one photo currently named `name` — used by
        the person-search page's bulk "make unknown again" action, for when
        the auto-categorizer's confidence threshold wrongly merged someone
        into this identity, or a misclick joined the wrong two people.
        Returns the number of rows updated."""
        cur = self.conn.cursor()
        cur.execute(
            'UPDATE faces SET identity = NULL WHERE checksum = ? AND identity = ?',
            (checksum, name)
        )
        self.conn.commit()
        self._face_ver += 1
        return cur.rowcount

    def rename_identity(self, old_name, new_name):
        """Renames a person everywhere they appear — every manual.db face row with
        this identity, every whole-photo assignment (identity_photo_assignments),
        and every set link (identity_set_assignments) — not just a single face,
        fixing a typo/renaming once instead of hunting down each place this string
        was written."""
        new_name = new_name.strip()
        cur = self.conn.cursor()
        cur.execute('UPDATE faces SET identity = ? WHERE identity = ?', (new_name, old_name))
        cur.execute('UPDATE body_identities SET identity = ? WHERE identity = ?', (new_name, old_name))
        cur.execute('UPDATE face_identity_negatives SET identity = ? WHERE identity = ?', (new_name, old_name))
        cur.execute('UPDATE person_cleanup_anchors SET identity = ? WHERE identity = ?', (new_name, old_name))
        cur.execute('UPDATE person_cleanup_batches SET identity = ? WHERE identity = ?', (new_name, old_name))
        cur.execute('UPDATE OR IGNORE identity_photo_assignments SET identity = ? WHERE identity = ?', (new_name, old_name))
        cur.execute('UPDATE OR IGNORE identity_set_assignments SET identity = ? WHERE identity = ?', (new_name, old_name))
        cur.execute('UPDATE OR IGNORE identity_set_exclusions SET identity = ? WHERE identity = ?', (new_name, old_name))
        cur.execute('UPDATE identity_aliases SET identity = ? WHERE identity = ?', (new_name, old_name))
        self.conn.commit()
        self._face_ver += 1

    def add_identity_alias(self, identity, alias):
        """Record `alias` as an alternate name for `identity` ("babe" for
        "girlfriend"). An alias is unique across the whole table (PRIMARY KEY on
        alias alone) — it can't simultaneously mean two different people, and it
        silently overwrites its own previous canonical identity if re-added
        pointing elsewhere (INSERT OR REPLACE), matching "aliases are just a
        lookup shortcut" rather than a decision worth erroring over."""
        alias = alias.strip()
        identity = identity.strip()
        if not alias or alias == identity:
            return
        cur = self.conn.cursor()
        cur.execute(
            'INSERT OR REPLACE INTO identity_aliases (identity, alias, created_at) VALUES (?, ?, ?)',
            (identity, alias, int(time.time()))
        )
        self.conn.commit()

    def remove_identity_alias(self, alias):
        cur = self.conn.cursor()
        cur.execute('DELETE FROM identity_aliases WHERE alias = ?', (alias,))
        self.conn.commit()

    def get_aliases_for_identity(self, identity):
        cur = self.conn.cursor()
        cur.execute('SELECT alias FROM identity_aliases WHERE identity = ? ORDER BY alias', (identity,))
        return [row[0] for row in cur.fetchall()]

    def resolve_identity_name(self, name):
        """If `name` is a known alias, return its canonical identity; otherwise
        return `name` unchanged (it's either already canonical, or genuinely
        unknown — callers that need to distinguish 'unknown' already check that
        separately, e.g. via _identity_checksums coming back empty)."""
        cur = self.conn.cursor()
        cur.execute('SELECT identity FROM identity_aliases WHERE alias = ?', (name,))
        row = cur.fetchone()
        return row[0] if row else name

    def bump_face_favorite(self, manual_face_id, delta):
        """Increment/decrement a manual face's favorite count (floored at 0);
        returns the new count."""
        cur = self.conn.cursor()
        cur.execute('UPDATE faces SET favorite = max(0, favorite + ?) WHERE id = ?', (delta, manual_face_id))
        if delta > 0:  # favoriting is a hand mark: the face is an anchor (never lowered again here)
            cur.execute("UPDATE faces SET trust = 3, origin = 'human' WHERE id = ? AND identity IS NOT NULL "
                        "AND trust < 3", (manual_face_id,))
        self.conn.commit()
        self._face_ver += 1
        row = cur.execute('SELECT favorite FROM faces WHERE id = ?', (manual_face_id,)).fetchone()
        return row[0] if row else 0

    def get_faces_for_file(self, checksum):
        """Non-rejected face rows for a file — feeds the photo-page face chips.
        Includes frame-specific rows alongside whole-file ones; frame_index in the
        result lets the UI badge frame-specific detections. Includes trust/origin/
        reviewed_ok/profile_at so the caller can read each face's anchor tier via
        person_cleanup.face_trust (the padlock on /photo)."""
        cur = self.conn.cursor()
        cur.execute(
            'SELECT id, x1,y1,x2,y2, identity, bbox_source, source_face_id, frame_index, favorite, rotation, '
            'trust, origin, reviewed_ok, profile_at FROM faces '
            'WHERE checksum = ? AND rejected = 0 ORDER BY id',
            (checksum,)
        )
        return cur.fetchall()

    def get_all_faces_for_checksum(self, checksum):
        """Every face row for a photo INCLUDING rejected ones, with coordinates +
        source metadata — the reconciliation input for a re-detect (see
        relink_or_none / web.api_detect_faces). Unlike get_faces_for_file this does
        not drop rejected rows: a re-detect must recognise a box the human already
        rejected and NOT re-promote it."""
        cur = self.conn.cursor()
        cur.execute(
            'SELECT id, x1,y1,x2,y2, identity, bbox_source, source_face_id, rejected, frame_index '
            'FROM faces WHERE checksum = ? ORDER BY id',
            (checksum,)
        )
        return cur.fetchall()

    def set_face_source_id(self, manual_face_id, source_face_id):
        """Repoint a manual.db face row at a (new) media.db face id. Clears the id from
        any other row first so the partial-unique index on source_face_id can't be
        violated. Used by a re-detect to re-attach an existing decision to the freshly
        regenerated media.db face rather than creating a duplicate."""
        cur = self.conn.cursor()
        cur.execute('UPDATE faces SET source_face_id = NULL WHERE source_face_id = ?', (source_face_id,))
        cur.execute('UPDATE faces SET source_face_id = ? WHERE id = ?', (source_face_id, manual_face_id))
        self.conn.commit()
        self._face_ver += 1

    def dedupe_auto_faces_for_checksum(self, checksum, min_iou=FACE_SAME_BOX_IOU):
        """Collapse duplicate auto-promoted face rows a pre-fix re-detect left behind.

        Earlier, each re-run of face detection promoted a fresh manual.db row under a
        new source_face_id (media.db regenerates its face ids), so the same face piled
        up as N identical named rows and showed N times on the photo. Two rows are
        duplicates when they share frame_index and their boxes overlap >= min_iou; the
        keeper is the one WITH an identity, then the newest. Only bbox_source='auto',
        non-rejected rows are considered — hand-drawn boxes and rejected hard-negatives
        are never touched. Returns the number of rows deleted."""
        cur = self.conn.cursor()
        cur.execute(
            'SELECT id, x1,y1,x2,y2, identity, created_at, frame_index FROM faces '
            "WHERE checksum = ? AND rejected = 0 AND bbox_source = 'auto' ORDER BY id",
            (checksum,)
        )
        rows = [dict(r) for r in cur.fetchall()]
        used = [False] * len(rows)
        drop = []
        for i in range(len(rows)):
            if used[i]:
                continue
            used[i] = True
            cluster = [rows[i]]
            bi = (rows[i]['x1'], rows[i]['y1'], rows[i]['x2'], rows[i]['y2'])
            for j in range(i + 1, len(rows)):
                if used[j] or rows[j]['frame_index'] != rows[i]['frame_index']:
                    continue
                bj = (rows[j]['x1'], rows[j]['y1'], rows[j]['x2'], rows[j]['y2'])
                if _bbox_iou(bi, bj) >= min_iou:
                    used[j] = True
                    cluster.append(rows[j])
            if len(cluster) > 1:
                cluster.sort(key=lambda r: (1 if r['identity'] else 0, r['created_at'], r['id']))
                drop.extend(r['id'] for r in cluster[:-1])   # keep the last (best) one
        if drop:
            cur.executemany('DELETE FROM faces WHERE id = ?', [(d,) for d in drop])
            self.conn.commit()
            self._face_ver += 1
        return len(drop)

    def get_identities_for_checksums(self, checksums):
        """Batched lookup: {checksum: [name, ...]} of *named* faces only (unknown/
        unidentified faces are deliberately excluded) — feeds card-level "who's in
        this photo" chips without an N+1 query per file. Chunked (see _chunked)
        since callers can hand this an unbounded, library-wide list."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'''SELECT DISTINCT checksum, identity FROM faces
                    WHERE checksum IN ({placeholders}) AND identity IS NOT NULL AND rejected = 0
                    ORDER BY identity''',
                tuple(chunk)
            )
            for checksum, identity in cur.fetchall():
                result.setdefault(checksum, []).append(identity)
        return result

    def get_photo_assignments_for_checksums(self, checksums):
        """Batched form of get_identities_assigned_to_photo: {checksum: [name, ...]} of
        whole-photo (faceless) identity assignments. Chunked like
        get_identities_for_checksums. A recognized person on a photo can come from
        EITHER a named face or one of these assignments, so callers that reason about
        'who is in this photo' (e.g. the set 'exclude non-matching faces' filter) must
        union both sources — a face lookup alone silently misses faceless assignments."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'''SELECT DISTINCT checksum, identity FROM identity_photo_assignments
                    WHERE checksum IN ({placeholders})''',
                tuple(chunk)
            )
            for checksum, identity in cur.fetchall():
                result.setdefault(checksum, []).append(identity)
        return result

    def get_named_faces_with_bbox_for_checksums(self, checksums):
        """Batched lookup: {checksum: [{identity, x1, y1, x2, y2, frame_index}, ...]}
        of *named* (identified, non-rejected) faces with their bounding boxes — feeds
        the interactive /random feed's tappable transparent face squares. Bboxes are
        in ORIGINAL image pixels (same coordinate system as the photo page); the client
        normalizes against img.naturalWidth/naturalHeight. Chunked like
        get_identities_for_checksums since the caller list can be library-wide."""
        if not checksums:
            return {}
        cur = self.conn.cursor()
        result = {}
        for chunk in self._chunked(checksums):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(
                f'''SELECT checksum, identity, x1, y1, x2, y2, frame_index FROM faces
                    WHERE checksum IN ({placeholders}) AND identity IS NOT NULL AND rejected = 0
                    ORDER BY id''',
                tuple(chunk)
            )
            for checksum, identity, x1, y1, x2, y2, frame_index in cur.fetchall():
                if None in (x1, y1, x2, y2):
                    continue
                result.setdefault(checksum, []).append({
                    'identity': identity, 'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'frame_index': frame_index,
                })
        return result

    def get_all_checksums_with_named_face(self):
        """Every checksum with at least one identified (named, non-rejected)
        face, as a plain set() — same one-cheap-query-instead-of-chunked-
        per-candidate-lookups shape as get_all_set_member_checksums, for the
        face-suggestion stream's avoid_existing check."""
        cur = self.conn.cursor()
        cur.execute("SELECT DISTINCT checksum FROM faces WHERE identity IS NOT NULL AND rejected = 0")
        return {row[0] for row in cur.fetchall()}

    def get_all_checksums_with_manual_face_decision(self):
        """Every checksum with at least one manual.db faces row at all —
        confirmed, rejected, or otherwise manually touched. Broader than
        get_all_checksums_with_named_face (which excludes rejected rows): a
        rejected-but-undecided face still represents real human work that a
        `--reindex` rescan must not silently discard by regenerating the
        underlying auto-detected face rows out from under it (see
        database.py's clear_primary_ml_data `skip_faces` param)."""
        cur = self.conn.cursor()
        cur.execute('SELECT DISTINCT checksum FROM faces')
        return {row[0] for row in cur.fetchall()}

    def get_favorite_faces(self):
        """Non-rejected, favorited manual.db face rows (always named or hand-drawn,
        since only manual rows can be favorited)."""
        cur = self.conn.cursor()
        cur.execute(
            'SELECT id, checksum, identity FROM faces WHERE favorite > 0 AND rejected = 0 ORDER BY identity, id'
        )
        return cur.fetchall()

    def get_promoted_source_ids(self):
        """Every media.db faces.id that already has a manual.db row — named, still-unnamed-
        but-manually-touched, or rejected. Used to compute 'auto faces not yet handled' via
        a Python-side set difference (no cross-db JOIN). Deliberately includes rejected rows
        too, so a rejected auto-detection never resurfaces as 'unidentified'."""
        cur = self.conn.cursor()
        cur.execute('SELECT source_face_id FROM faces WHERE source_face_id IS NOT NULL')
        return {row[0] for row in cur.fetchall()}

    def get_face(self, face_id):
        cur = self.conn.cursor()
        cur.execute('SELECT * FROM faces WHERE id = ?', (face_id,))
        return cur.fetchone()

    def get_all_faces_with_embedding(self):
        """Return [(id, checksum, identity, embedding_bytes), ...] for every non-rejected
        manual.db face."""
        cur = self.conn.cursor()
        cur.execute('SELECT id, checksum, identity, embedding FROM faces WHERE rejected = 0')
        return cur.fetchall()

    @staticmethod
    def _usable_embedding_rows(rows, label):
        """Drop face rows whose embedding blob can't take part in a float32 matrix —
        empty, not a whole number of float32s, or a different width than the rows
        before it — printing each rejection. Rows are (identity, embedding) and come
        back unchanged minus the rejects, paired with the dimension they all share
        (None if nothing survived).

        A single bad row is enough to blow up the reshape for the ENTIRE named set,
        which takes face matching down library-wide; dropping it loudly keeps every
        other reference face usable. Shared rather than duplicated so the plain list
        accessors and the cached matrix can never disagree about which reference faces
        exist — a mismatch there means scores computed against a set the caller thinks
        it enumerated."""
        kept = []
        dim = None
        for row in rows:
            identity, blob = row[0], row[1]
            if not blob:
                print(f"WARNING: {label} dropping face for identity {identity!r} — "
                      f"empty embedding blob")
                continue
            if len(blob) % 4 != 0:
                print(f"WARNING: {label} dropping face for identity {identity!r} — "
                      f"embedding blob length {len(blob)} not a multiple of 4 (not float32)")
                continue
            row_dim = len(blob) // 4
            if dim is None:
                dim = row_dim
            elif row_dim != dim:
                print(f"WARNING: {label} dropping face for identity {identity!r} — "
                      f"embedding dim {row_dim} != expected {dim}")
                continue
            kept.append(row)
        return kept, dim

    def get_named_face_embeddings(self):
        """Return [(identity, embedding_bytes), ...] for faces a human has named,
        filtered to blobs that can actually be stacked (see _usable_embedding_rows)."""
        cur = self.conn.cursor()
        cur.execute("SELECT identity, embedding FROM faces WHERE identity IS NOT NULL AND rejected = 0")
        kept, _dim = self._usable_embedding_rows(cur.fetchall(), 'get_named_face_embeddings')
        return kept

    def update_face_embedding(self, manual_face_id, embedding_bytes, rotation=None):
        """Replace a manual row's stored vector (and optionally its rotation) — the
        renormalization backfill refreshing a promoted face. rotation=None leaves the
        existing value alone, since a backfill that only re-derives the embedding must
        not silently undo a human's manual quarter-turn. Invalidates the cached named
        matrix like every other embedding write: a stale cache here means matching
        against vectors that no longer exist on disk."""
        cur = self.conn.cursor()
        if rotation is None:
            cur.execute('UPDATE faces SET embedding = ? WHERE id = ?',
                        (embedding_bytes, manual_face_id))
        else:
            cur.execute('UPDATE faces SET embedding = ?, rotation = ? WHERE id = ?',
                        (embedding_bytes, int(rotation) % 4, manual_face_id))
        self.conn.commit()
        self._face_ver += 1

    def get_manual_ids_by_source(self, source_ids):
        """{source_face_id: manual_faces.id} for the given media.db face ids that have
        a manual row. Lets a caller holding auto: refs reach the manual rows in one
        batched lookup instead of a query per face (the renormalization backfill needs
        exactly this to push corrected vectors through to promoted faces)."""
        result = {}
        ids = [int(i) for i in source_ids]
        if not ids:
            return result
        cur = self.conn.cursor()
        for chunk in self._chunked(ids):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(f'SELECT source_face_id, id FROM faces '
                        f'WHERE source_face_id IN ({placeholders})', tuple(chunk))
            for source_face_id, manual_id in cur.fetchall():
                result[source_face_id] = manual_id
        return result

    def get_trusted_source_ids(self, source_ids, min_trust=3):
        """The subset of media.db face ids (as source_face_id) whose manual.db row is
        hand-set (trust >= `min_trust`, default 3 = human-confirmed). Background jobs
        that would rewrite a face's vector use this to leave those alone."""
        ids = [int(i) for i in source_ids]
        found = set()
        if not ids:
            return found
        cur = self.conn.cursor()
        for chunk in self._chunked(ids):
            placeholders = ','.join('?' for _ in chunk)
            cur.execute(f'SELECT source_face_id FROM faces WHERE trust >= ? '
                        f'AND source_face_id IN ({placeholders})', (int(min_trust), *chunk))
            found.update(int(r[0]) for r in cur.fetchall())
        return found

    def set_profile_face(self, identity, face_id):
        """Make manual face `face_id` the profile picture of `identity`. False if
        the face doesn't exist, is rejected, or belongs to someone else."""
        cur = self.conn.cursor()
        row = cur.execute('SELECT identity, rejected FROM faces WHERE id = ?', (face_id,)).fetchone()
        if row is None or row[0] != identity or row[1]:
            return False
        cur.execute('UPDATE faces SET profile_at = NULL WHERE identity = ? AND profile_at IS NOT NULL', (identity,))
        cur.execute('UPDATE faces SET profile_at = ? WHERE id = ?', (int(time.time()), face_id))
        cur.execute("UPDATE faces SET trust = 3, origin = 'human' WHERE id = ? AND trust < 3", (face_id,))
        self.conn.commit()
        self._face_ver += 1
        return True

    def clear_profile_face(self, identity):
        """Back to the automatic choice for `identity`'s profile picture."""
        self.conn.execute('UPDATE faces SET profile_at = NULL WHERE identity = ?', (identity,))
        self.conn.commit()

    def get_profile_face_ids(self):
        """{identity: manual face id} for every person with a user-picked profile
        picture (the most recently picked non-rejected one)."""
        cur = self.conn.cursor()
        cur.execute('SELECT identity, id FROM faces '
                    'WHERE identity IS NOT NULL AND rejected = 0 AND profile_at IS NOT NULL '
                    'ORDER BY profile_at, id')
        return {identity: face_id for identity, face_id in cur.fetchall()}

    def get_profile_face_id(self, identity):
        """The user-picked profile face id for one identity, or None."""
        row = self.conn.execute('SELECT id FROM faces WHERE identity = ? AND rejected = 0 '
                                'AND profile_at IS NOT NULL ORDER BY profile_at DESC, id DESC LIMIT 1',
                                (identity,)).fetchone()
        return row[0] if row else None

    def get_identity_reference_faces(self):
        """{identity: representative manual face id} — one crop per person to show
        beside their name in the review UI's candidate list. A favorited face wins
        (that is what favoriting a face is FOR), otherwise the oldest one, so the
        representative is stable across sessions instead of drifting as faces are
        added."""
        cur = self.conn.cursor()
        cur.execute("SELECT identity, id FROM faces "
                    "WHERE identity IS NOT NULL AND rejected = 0 AND embedding != x'' "
                    "ORDER BY identity, favorite DESC, id")
        result = {}
        for identity, face_id in cur.fetchall():
            if identity not in result:
                result[identity] = face_id
        for identity, face_id in self.get_profile_face_ids().items():
            if identity in result:
                result[identity] = face_id
        return result

    def get_named_face_embeddings_with_ids(self):
        """Like get_named_face_embeddings but includes each face's id, so a caller can
        show the closest matching person's actual crop (via /face-crop/manual:<id>) next
        to the name — used by the face-naming 'closest matches' suggestions."""
        cur = self.conn.cursor()
        cur.execute("SELECT id, identity, embedding FROM faces WHERE identity IS NOT NULL AND rejected = 0")
        return cur.fetchall()

    def get_named_face_matrix(self):
        """Cached, write-invalidated counterpart to get_named_face_embeddings for the
        hot auto-match path (find_matching_identity): returns
        (identities: list[str], matrix: np.ndarray[K, D] float32) where row i of
        matrix is the embedding of face identities[i]. The K×D matrix is built once
        and reused across requests, rebuilt only when the faces table changes (see
        self._face_ver) — instead of re-SELECTing every named embedding blob and
        re-stacking it on EVERY newly detected face, which is a web-server OOM cause.

        Empty result → ([], np.empty((0, 0), np.float32)). Rows with an empty or
        wrong-length embedding blob are skipped (with a printed warning) so one bad
        row can't crash the rebuild. Returns the SAME cached objects on a cache hit
        — callers must treat the matrix as read-only (don't mutate in place)."""
        import numpy as np  # hook-allow: lazy — heavy
        with self._matrix_lock:
            cached = self._named_matrix_cache
            if cached is not None and cached[0] == self._face_ver:
                return cached[1]

            cur = self.conn.cursor()
            cur.execute(
                "SELECT identity, embedding FROM faces "
                "WHERE identity IS NOT NULL AND rejected = 0 AND embedding != x''"
                + ('' if include_ai_enabled() else _NOT_AI_FACE_SQL)
            )
            rows, dim = self._usable_embedding_rows(cur.fetchall(), 'get_named_face_matrix')

            if not rows:
                result = ([], np.empty((0, 0), dtype=np.float32))
            else:
                identities = [r[0] for r in rows]
                matrix = np.frombuffer(b''.join(r[1] for r in rows),
                                       dtype=np.float32).reshape(len(rows), dim)
                result = (identities, matrix)

            self._named_matrix_cache = (self._face_ver, result)
            return result

    def score_named_faces(self, query):
        """Cosine-score the cached K×D named-reference matrix against `query`,
        returning a float32 [K] scores array aligned row-for-row with
        get_named_face_matrix()'s `identities` list. GPU fast-path: keep the
        matrix resident in VRAM (keyed by 'named_faces' + self._face_ver — the
        SAME counter get_named_face_matrix invalidates its numpy cache on, so
        residency is never stale) and upload just the query. On CPU / no GPU,
        gpu_search.matvec returns None and we fall back to the identical numpy
        dot, so auto-matching stays byte-identical off-GPU. Empty (nobody named
        yet) → empty array. `query` may be any array-like of the embedding dim."""
        import numpy as np  # hook-allow: lazy — heavy
        from media_manager import gpu_search  # hook-allow: lazy — numpy/torch GPU path
        _identities, matrix = self.get_named_face_matrix()
        q = np.asarray(query, dtype=np.float32)
        if matrix.shape[0] == 0:
            return np.empty(0, dtype=np.float32)
        scores = gpu_search.matvec('named_faces', self._face_ver, matrix, q)
        if scores is None:
            scores = matrix.dot(q)  # numpy fallback (CPU / no-GPU) — unchanged path
        return scores

    def get_all_faces_matrix(self):
        """Cached, write-invalidated counterpart to get_all_faces_with_embedding:
        returns (face_ids: np.ndarray[int64], checksums: list[str],
        identities: list, matrix: np.ndarray[K, D] float32), where row i of matrix is
        the embedding of the face face_ids[i] / checksums[i] / identities[i] (identity
        may be None for an unnamed face). Built once and reused across requests,
        rebuilt only when the faces table changes (see self._face_ver) — instead of
        dumping every non-rejected embedding blob per request (a web-server OOM cause).

        Empty result → (np.empty(0, np.int64), [], [], np.empty((0, 0), np.float32)).
        Rows with an empty or wrong-length embedding blob are skipped (with a printed
        warning). Returns the SAME cached objects on a cache hit — callers must treat
        the returned arrays/lists as read-only (don't mutate in place)."""
        import numpy as np  # hook-allow: lazy — heavy
        with self._matrix_lock:
            cached = self._all_faces_matrix_cache
            if cached is not None and cached[0] == self._face_ver:
                return cached[1]

            cur = self.conn.cursor()
            cur.execute(
                "SELECT id, checksum, identity, embedding FROM faces "
                "WHERE rejected = 0 AND embedding != x''"
            )
            rows = cur.fetchall()

            face_ids = []
            checksums = []
            identities = []
            blobs = []
            dim = None
            for face_id, checksum, identity, blob in rows:
                if not blob:
                    print(f"WARNING: get_all_faces_matrix dropping face id {face_id} "
                          f"(checksum {checksum}) — empty embedding blob")
                    continue
                if len(blob) % 4 != 0:
                    print(f"WARNING: get_all_faces_matrix dropping face id {face_id} "
                          f"(checksum {checksum}) — embedding blob length {len(blob)} "
                          f"not a multiple of 4 (not float32)")
                    continue
                row_dim = len(blob) // 4
                if dim is None:
                    dim = row_dim
                elif row_dim != dim:
                    print(f"WARNING: get_all_faces_matrix dropping face id {face_id} "
                          f"(checksum {checksum}) — embedding dim {row_dim} != "
                          f"expected {dim}")
                    continue
                face_ids.append(face_id)
                checksums.append(checksum)
                identities.append(identity)
                blobs.append(blob)

            if not blobs:
                result = (np.empty(0, dtype=np.int64), [], [], np.empty((0, 0), dtype=np.float32))
            else:
                matrix = np.frombuffer(b''.join(blobs), dtype=np.float32).reshape(len(blobs), dim)
                result = (np.asarray(face_ids, dtype=np.int64), checksums, identities, matrix)

            self._all_faces_matrix_cache = (self._face_ver, result)
            return result

    def get_trusted_face_matrix(self):
        """(identities, matrix, weights) of the faces auto-matching may score against.

        Rule (MEDIA_FACE_TRUST_MATCHING=0 disables it: all named faces, weight 1):
          * an identity with ANY face of trust >= 2 is represented ONLY by its trust >= 2
            faces, weighted 1.0 (trust 3, hand-set) / 0.7 (trust 2, swipe-approved);
          * an identity with no such face (brand new, or only auto-matched faces) falls
            back to all its faces (trust 1 / legacy), weight 1.0.
        So an auto-matched face can never become the reference that attracts the next
        auto match (the cascade that filled people with look-alikes). Cached per
        self._face_ver like get_named_face_matrix (rebuilt on any faces write); when
        nothing is excluded the matrix IS the named-face matrix object (no copy)."""
        import numpy as np  # hook-allow: lazy — heavy
        from media_manager import person_cleanup as pc
        enabled = trust_matching_enabled()
        ver = self._face_ver   # stamp the cache with the version it was READ at
        with self._matrix_lock:
            cached = self._trusted_matrix_cache
            if cached is not None and cached[0] == (ver, enabled):
                return cached[1]
        if not enabled:
            names, matrix = self.get_named_face_matrix()
            result = (names, matrix, np.ones(len(names), dtype=np.float32))
        else:
            cur = self.conn.cursor()
            cur.execute("SELECT identity, embedding, trust FROM faces "
                        "WHERE identity IS NOT NULL AND rejected = 0 AND embedding != x''"
                        + ('' if include_ai_enabled() else _NOT_AI_FACE_SQL))
            rows, dim = self._usable_embedding_rows(cur.fetchall(), 'get_trusted_face_matrix')
            if not rows:
                result = ([], np.empty((0, 0), dtype=np.float32), np.empty(0, dtype=np.float32))
            else:
                has_trusted = {r[0] for r in rows if (r[2] or 0) >= pc.TRUST_APPROVED}
                keep = [r for r in rows if r[0] not in has_trusted or (r[2] or 0) >= pc.TRUST_APPROVED]
                weights = np.asarray([pc.TRUST_MATCH_WEIGHTS.get(int(r[2] or 0), 1.0) for r in keep],
                                     dtype=np.float32)
                if len(keep) == len(rows):
                    matrix = self.get_named_face_matrix()[1]
                else:
                    matrix = np.frombuffer(b''.join(r[1] for r in keep),
                                           dtype=np.float32).reshape(len(keep), dim)
                result = ([r[0] for r in keep], matrix, weights)
        with self._matrix_lock:
            self._trusted_matrix_cache = ((ver, enabled), result)
        return result

    def find_matching_identity(self, embedding_bytes, threshold=None):
        """Return (identity, score) for the closest known person if similarity clears
        `threshold` (defaults to AUTO_MATCH_THRESHOLD), else (None, None). Powers
        auto-matching a newly detected face to an existing identity without asking.

        References follow get_trusted_face_matrix (hand-set / approved faces only once an
        identity has any). The threshold applies to the raw cosine; the trust weight
        (1.0 hand-set, 0.7 approved) only ranks candidates that already clear it."""
        if threshold is None:
            threshold = AUTO_MATCH_THRESHOLD
        import numpy as np  # hook-allow: lazy — heavy
        names, matrix, weights = self.get_trusted_face_matrix()
        if matrix.shape[0] == 0:
            return None, None
        query = np.frombuffer(embedding_bytes, dtype=np.float32)
        from media_manager import gpu_search  # hook-allow: lazy — numpy/torch GPU path
        nc = self._named_matrix_cache
        key = 'named_faces' if nc is not None and nc[1][1] is matrix else 'trusted_faces'
        scores = gpu_search.matvec(key, self._face_ver, matrix, query)
        if scores is None:
            scores = matrix.dot(query)  # numpy fallback (CPU / no-GPU)
        ok = scores >= threshold
        if not ok.any():
            return None, None
        best_idx = int(np.where(ok, scores * weights, -np.inf).argmax())
        return names[best_idx], float(scores[best_idx])

    def get_embeddings_for_identity(self, name):
        """Return [embedding_bytes, ...] for every face already confirmed as this person
        (a person can have more than one confirmed face)."""
        cur = self.conn.cursor()
        cur.execute("SELECT embedding FROM faces WHERE identity = ? AND rejected = 0", (name,))
        return [row[0] for row in cur.fetchall()]

    def get_faces_for_identity(self, name):
        """[(face_id, checksum, embedding_bytes), ...] for every real face row
        currently assigned to this identity — the candidate pool for the
        "Split" review (see get_embeddings_for_identity, same WHERE clause,
        plus id/checksum since split needs to reassign each specific face, not
        just compare embeddings)."""
        cur = self.conn.cursor()
        cur.execute("SELECT id, checksum, embedding FROM faces WHERE identity = ? AND rejected = 0", (name,))
        return cur.fetchall()

    # ---- Body identities (ground-truth "who is this body", mirrors the faces
    # ---- methods above but for body crops (DINOv2/SigLIP, see body_index.model_tag); see the body_identities table).

    def add_body_label(self, checksum, identity, bbox, embedding_bytes, model,
                       image_width=None, image_height=None, source_body_id=None,
                       frame_index=None, rejected=0, source='manual'):
        """Record one ground-truth body label: this crop on `checksum` is (or,
        with rejected=1, is NOT) `identity`. Mirrors add_manual_face. Upserts on
        source_body_id so re-deciding the same media.db body replaces the prior
        decision rather than piling up rows (the unique partial index enforces it).
        `identity` may be None only for an anonymous saved crop (name not given).
        `source` is 'manual' for a human label or 'face-link' for one inferred from
        a named face's body box (see get_body_label_by_source for the override rule)."""
        x1, y1, x2, y2 = [float(v) for v in bbox]
        cur = self.conn.cursor()
        if source_body_id is not None:
            self._delete_body_rows_by_source(cur, source_body_id)
        cur.execute(
            '''INSERT INTO body_identities
               (checksum, identity, x1, y1, x2, y2, embedding, model, source_body_id,
                image_width, image_height, rejected, created_at, source)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (checksum, identity, x1, y1, x2, y2, embedding_bytes, model,
             (int(source_body_id) if source_body_id is not None else None),
             image_width, image_height, int(rejected), int(time.time()), source)
        )
        self.conn.commit()
        return cur.lastrowid

    def get_body_label_by_source(self, source_body_id):
        """The existing decision for a media.db body, or None. Lets the face->body
        auto-linker skip a body a human already decided (manual label or reject) and
        never clobber it — auto links only fill genuinely undecided bodies."""
        cur = self.conn.cursor()
        cur.execute(
            'SELECT id, identity, rejected, source FROM body_identities WHERE source_body_id = ?',
            (int(source_body_id),))
        row = cur.fetchone()
        if row is None:
            return None
        return {'id': row[0], 'identity': row[1], 'rejected': row[2], 'source': row[3]}

    def get_named_face_boxes(self):
        """[(checksum, identity, [x1,y1,x2,y2]), ...] for every confirmed, non-rejected
        named face — the input to the face->body backfill. Real faces only (a crop
        with a box); whole-photo identity assignments have no box to match a body to."""
        cur = self.conn.cursor()
        cur.execute('''SELECT checksum, identity, x1, y1, x2, y2 FROM faces
                       WHERE identity IS NOT NULL AND rejected = 0''')
        return [(r[0], r[1], [r[2], r[3], r[4], r[5]]) for r in cur.fetchall()]

    def get_named_faces_for_checksum(self, checksum):
        """[(identity, [x1,y1,x2,y2]), ...] for the named faces ON one photo — the
        first (GPU-free, near-certain) signal when suggesting who a drawn body is."""
        cur = self.conn.cursor()
        cur.execute('''SELECT identity, x1, y1, x2, y2 FROM faces
                       WHERE checksum = ? AND identity IS NOT NULL AND rejected = 0''', (checksum,))
        return [(r[0], [r[1], r[2], r[3], r[4]]) for r in cur.fetchall()]

    def get_all_body_label_embeddings(self, model=None):
        """[(identity, embedding_bytes), ...] over every confirmed body label — the
        anchor pool for suggesting an identity from a drawn body crop (body match).
        With `model` only labels embedded in that space (stale ones are skipped)."""
        cur = self.conn.cursor()
        cur.execute('''SELECT identity, embedding FROM body_identities
                       WHERE identity IS NOT NULL AND rejected = 0
                         AND (? IS NULL OR model = ?)''', (model, model))
        return cur.fetchall()

    def get_stale_body_labels(self, model, identity=None):
        """[(id, checksum, [x1,y1,x2,y2]), ...] confirmed labels whose vector is NOT in
        space `model` (e.g. anchors from a retired model) -- to be re-cropped and re-embedded."""
        cur = self.conn.cursor()
        sql = '''SELECT id, checksum, x1, y1, x2, y2 FROM body_identities
                  WHERE identity IS NOT NULL AND rejected = 0 AND model != ?'''
        args = [model]
        if identity is not None:
            sql += ' AND identity = ?'
            args.append(identity)
        cur.execute(sql, args)
        return [(r[0], r[1], [r[2], r[3], r[4], r[5]]) for r in cur.fetchall()]

    def update_body_label_embedding(self, label_id, embedding_bytes, model):
        """Replace a label's vector + space tag in place (stale-anchor refresh)."""
        cur = self.conn.cursor()
        cur.execute('UPDATE body_identities SET embedding = ?, model = ? WHERE id = ?',
                    (embedding_bytes, model, int(label_id)))
        self.conn.commit()

    def reject_body_candidate(self, source_body_id, checksum, identity, bbox,
                              embedding_bytes, model):
        """'This body is NOT <identity>' from the body-search swipe — kept as a
        rejected=1 row so the stream never re-offers it (mirrors reject_auto_face)."""
        return self.add_body_label(checksum, identity, bbox, embedding_bytes, model,
                                   source_body_id=source_body_id, rejected=1)

    def delete_body_decision_by_source(self, source_body_id):
        """Undo a body confirm/reject made from a media.db body row (Ctrl+Z) — hard
        delete so the body returns to the unlabeled pool (mirrors
        delete_face_decision_by_source)."""
        cur = self.conn.cursor()
        deleted = self._delete_body_rows_by_source(cur, source_body_id)
        self.conn.commit()
        return deleted

    @staticmethod
    def _delete_body_rows_by_source(cur, source_body_id):
        """Delete the body_identities row(s) for a media.db body AND their body-only
        age estimates (face_ref 'body:{id}', see get_bodies_for_age) — the new row a
        re-decision inserts gets a fresh id, so the old estimate would otherwise be
        orphaned. Does not commit; returns how many body rows went."""
        ids = [r[0] for r in cur.execute(
            'SELECT id FROM body_identities WHERE source_body_id = ?', (int(source_body_id),)).fetchall()]
        if ids:
            cur.executemany('DELETE FROM face_age_estimates WHERE face_ref = ?',
                            [(f'body:{i}',) for i in ids])
        cur.execute('DELETE FROM body_identities WHERE source_body_id = ?', (int(source_body_id),))
        return cur.rowcount

    def get_bodies_for_age(self, checksum):
        """[{'id', 'identity', 'bbox'}, ...] for the bodies on one photo that can be
        age/gender-estimated from the body crop alone: confirmed (not rejected) and
        human-drawn/labelled — a 'face-link' body was inferred FROM a named face, so
        that face's own estimate already covers it. Their estimates live in
        face_age_estimates under face_ref 'body:{id}'. The caller still drops any
        body that contains a face (see web.py _bodies_for_age)."""
        cur = self.conn.cursor()
        cur.execute('''SELECT id, identity, x1, y1, x2, y2 FROM body_identities
                       WHERE checksum = ? AND rejected = 0 AND source != 'face-link'
                       ORDER BY id''', (checksum,))
        return [{'id': r[0], 'identity': r[1], 'bbox': [r[2], r[3], r[4], r[5]]}
                for r in cur.fetchall()]

    def get_body_embeddings_for_identity(self, name, model=None):
        """[embedding_bytes, ...] for every body crop confirmed as this person —
        the anchors the body-suggestion stream ranks the unlabeled pool against.
        With `model`, only anchors in that embedding space."""
        cur = self.conn.cursor()
        cur.execute("SELECT embedding FROM body_identities WHERE identity = ? AND rejected = 0 "
                    "AND (? IS NULL OR model = ?)", (name, model, model))
        return [row[0] for row in cur.fetchall()]

    def get_decided_body_source_ids(self, name):
        """set() of media.db body_embeddings ids already confirmed OR rejected for
        `name` — excluded from that person's suggestion stream so a decided body is
        never offered again."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT source_body_id FROM body_identities WHERE identity = ? AND source_body_id IS NOT NULL",
            (name,))
        return {int(r[0]) for r in cur.fetchall()}

    def get_photos_with_body_identity(self, name, limit=1000):
        """Checksums with at least one body confirmed as `name` (rejected=0) — the
        body half of a person's unified presence (see _identity_instances)."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT DISTINCT checksum FROM body_identities WHERE identity = ? AND rejected = 0 LIMIT ?",
            (name, limit))
        return [r[0] for r in cur.fetchall()]

    def get_body_label_counts(self):
        """{identity: count} of confirmed body labels — lets a page show whether a
        person has any body anchors to search by at all."""
        cur = self.conn.cursor()
        cur.execute('''SELECT identity, COUNT(*) FROM body_identities
                       WHERE identity IS NOT NULL AND rejected = 0 GROUP BY identity''')
        return {r[0]: r[1] for r in cur.fetchall()}

    def get_all_identities(self):
        """Return [(identity, count), ...] ordered by count descending."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT identity, COUNT(*) as cnt FROM faces
            WHERE identity IS NOT NULL AND rejected = 0
            GROUP BY identity
            ORDER BY cnt DESC
        ''')
        return cur.fetchall()

    def get_cooccurring_identities(self, name, limit=12):
        """Other people who appear in the SAME photos/videos as `name`, ranked by how
        many they share — the "friends" of a person. Co-presence counts both a named
        face on a checksum AND a whole-photo identity assignment (so a video, whose
        people are credited whole-photo rather than as face crops, still counts), and
        each shared checksum is counted once. Returns [(identity, shared_count), ...]
        most-shared first."""
        cur = self.conn.cursor()
        cur.execute('''
            WITH presence AS (
                SELECT DISTINCT checksum, identity FROM faces
                WHERE identity IS NOT NULL AND rejected = 0
                UNION
                SELECT checksum, identity FROM identity_photo_assignments
            ),
            mine AS (SELECT checksum FROM presence WHERE identity = ?)
            SELECT p.identity, COUNT(DISTINCT p.checksum) AS shared
            FROM presence p JOIN mine m ON m.checksum = p.checksum
            WHERE p.identity != ?
            GROUP BY p.identity
            ORDER BY shared DESC, p.identity
            LIMIT ?
        ''', (name, name, limit))
        return [(r[0], r[1]) for r in cur.fetchall()]

    def get_shared_checksums(self, name_a, name_b):
        """Checksums where BOTH `name_a` and `name_b` are present — the photos/videos
        the two people share, backing the "N together" browse-queue link on /person.
        Presence mirrors get_cooccurring_identities: a named face on a checksum OR a
        whole-photo identity assignment (so a video, credited whole-photo rather than
        as face crops, still counts). Each shared checksum is returned once. Returns
        checksums; resolve to current file_id/path via Database.get_files_by_checksums."""
        cur = self.conn.cursor()
        cur.execute('''
            WITH presence AS (
                SELECT DISTINCT checksum, identity FROM faces
                WHERE identity IS NOT NULL AND rejected = 0
                UNION
                SELECT checksum, identity FROM identity_photo_assignments
            )
            SELECT DISTINCT a.checksum
            FROM presence a JOIN presence b ON a.checksum = b.checksum
            WHERE a.identity = ? AND b.identity = ?
        ''', (name_a, name_b))
        return [r[0] for r in cur.fetchall()]

    def get_identity_summary(self):
        """One row per unique identity — (identity, count, last_modified, ref,
        checksum) — for the single unique-faces grid on /faces. count and
        last_modified (a unix timestamp) are computed over every non-rejected
        confirmed face for that identity; last_modified is the created_at of
        the most recently confirmed one, used as a "last modified" proxy since
        faces has no updated_at column. The representative thumbnail is that
        same most-recent row (MAX(id)), so the grid shows the newest-confirmed
        face rather than an arbitrary one."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT identity, COUNT(*) as cnt, MAX(created_at) as last_modified, MAX(id) as rep_id
            FROM faces
            WHERE identity IS NOT NULL AND rejected = 0
            GROUP BY identity
        ''')
        rows = cur.fetchall()
        if not rows:
            return []
        profile_ids = self.get_profile_face_ids()
        rep_by_identity = {row['identity']: profile_ids.get(row['identity'], row['rep_id']) for row in rows}
        rep_ids = list(rep_by_identity.values())
        placeholders = ','.join('?' for _ in rep_ids)
        cur.execute(f'SELECT id, checksum FROM faces WHERE id IN ({placeholders})', rep_ids)
        checksum_by_id = {r['id']: r['checksum'] for r in cur.fetchall()}
        return [
            {
                'identity': row['identity'],
                'count': row['cnt'],
                'last_modified': row['last_modified'],
                'ref': f"manual:{rep_by_identity[row['identity']]}",
                'checksum': checksum_by_id.get(rep_by_identity[row['identity']]),
            }
            for row in rows
        ]

    def get_representative_face_ids(self):
        """{identity: earliest non-rejected manual.db face id} for every named
        identity — feeds a thumbnail (a representative face crop) per person in
        the identity picker, same "first face for this name" query
        get_people_present_in_set uses for its own fallback lookup."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT identity, MIN(id) FROM faces
            WHERE identity IS NOT NULL AND rejected = 0
            GROUP BY identity
        ''')
        result = {identity: face_id for identity, face_id in cur.fetchall()}
        result.update(self.get_profile_face_ids())
        return result

    def get_files_by_face_identity(self, name, limit=100):
        """Returns checksums; resolve to current file_id/path via Database.get_files_by_checksums."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT DISTINCT checksum FROM faces WHERE LOWER(identity) LIKE LOWER(?) AND rejected = 0 LIMIT ?",
            (f'%{name}%', limit)
        )
        return [row[0] for row in cur.fetchall()]

    def get_files_by_face_identity_exact(self, name, limit=1000):
        """Exact-match sibling of get_files_by_face_identity — identity names on
        faces are always assigned verbatim (never free-typed), so callers that
        already have a canonical name in hand (e.g. /person/{name}) don't need
        substring matching, and exact match lets this use idx_manual_faces_identity
        instead of forcing a full table scan the way LOWER(identity) LIKE '%...%'
        does (see _identity_checksums_by_name in web.py for prior art on this)."""
        cur = self.conn.cursor()
        cur.execute(
            "SELECT DISTINCT checksum FROM faces WHERE identity = ? AND rejected = 0 LIMIT ?",
            (name, limit)
        )
        return [row[0] for row in cur.fetchall()]

    def assign_identity_to_photo(self, checksum, identity):
        """See identity_photo_assignments' schema comment: a whole-photo, no-bbox
        identity confirmation, for photos where no individual face crop exists
        to attach the identity to. Assigning to a whole set is a separate,
        single-row mechanism — see link_identity_to_set — not a loop over this."""
        cur = self.conn.cursor()
        cur.execute('''
            INSERT OR IGNORE INTO identity_photo_assignments (checksum, identity, created_at)
            VALUES (?, ?, ?)
        ''', (checksum, identity, int(time.time())))
        self.conn.commit()

    def remove_identity_photo_assignment(self, checksum, identity):
        cur = self.conn.cursor()
        cur.execute(
            'DELETE FROM identity_photo_assignments WHERE checksum = ? AND identity = ?',
            (checksum, identity)
        )
        self.conn.commit()

    def get_identities_assigned_to_photo(self, checksum):
        """Reverse of get_photos_assigned_to_identity: every name manually,
        faceless-ly assigned to this one photo — what photo.html's "Assigned
        without a face" list renders. Ordered by assignment time so the most
        recently confirmed name shows last, matching face-chip ordering
        elsewhere."""
        cur = self.conn.cursor()
        cur.execute(
            'SELECT identity FROM identity_photo_assignments WHERE checksum = ? ORDER BY created_at',
            (checksum,)
        )
        return [row[0] for row in cur.fetchall()]

    def get_photos_assigned_to_identity(self, identity, limit=1000):
        """Checksums manually whole-photo-assigned to this identity (exact match,
        unlike get_files_by_face_identity's substring search — these are written
        with one exact name, not searched by a user-typed query) — a second,
        independent source of "files for this person" that callers building
        that combined list need to union in alongside get_files_by_face_identity."""
        cur = self.conn.cursor()
        cur.execute(
            'SELECT checksum FROM identity_photo_assignments WHERE identity = ? LIMIT ?',
            (identity, limit)
        )
        return [row[0] for row in cur.fetchall()]

    def link_identity_to_set(self, set_id, identity):
        """'This person appears in this set' — one row, not one per member photo.
        Which photos that implies is resolved dynamically by callers (join against
        the set's current membership at read time), so a photo added to this set
        later is automatically "theirs" too, with nothing further to write here.
        Also clears any prior exclusion for this (set, identity) pair — explicitly
        re-adding someone should undo a previous removal, not silently no-op
        against it (see exclude_identity_from_set)."""
        cur = self.conn.cursor()
        cur.execute('''
            INSERT OR IGNORE INTO identity_set_assignments (set_id, identity, created_at)
            VALUES (?, ?, ?)
        ''', (set_id, identity, int(time.time())))
        cur.execute(
            'DELETE FROM identity_set_exclusions WHERE set_id = ? AND identity = ?',
            (set_id, identity)
        )
        self.conn.commit()

    def unlink_identity_from_set(self, set_id, identity):
        cur = self.conn.cursor()
        cur.execute(
            'DELETE FROM identity_set_assignments WHERE set_id = ? AND identity = ?',
            (set_id, identity)
        )
        self.conn.commit()

    def exclude_identity_from_set(self, set_id, identity):
        """'This person does NOT belong on this set's roster' — see
        identity_set_exclusions' schema comment. Also removes any explicit link
        row, so this is the one call the "×" on a set's People-present entry
        needs regardless of which of the three sources (link, whole-photo
        assignment, or detected face) put that person there."""
        cur = self.conn.cursor()
        cur.execute(
            'DELETE FROM identity_set_assignments WHERE set_id = ? AND identity = ?',
            (set_id, identity)
        )
        cur.execute('''
            INSERT OR IGNORE INTO identity_set_exclusions (set_id, identity, created_at)
            VALUES (?, ?, ?)
        ''', (set_id, identity, int(time.time())))
        self.conn.commit()

    def get_sets_linked_to_identity(self, identity):
        """Every set this identity has been linked to (see link_identity_to_set),
        as full set rows — callers resolve "files for this person" by expanding
        each one's current membership, and mark these as already-linked in the
        set picker UI."""
        cur = self.conn.cursor()
        cur.execute('''
            SELECT s.* FROM sets_with_studio s
            JOIN identity_set_assignments isa ON isa.set_id = s.id
            WHERE isa.identity = ?
            ORDER BY s.name
        ''', (identity,))
        return cur.fetchall()

    def get_identities_for_sets(self, set_ids):
        """Batched reverse of get_sets_linked_to_identity: {set_id: [identity, ...]}
        (sorted, case-insensitively) for every set id given — avoids N+1 queries
        when a page renders many sets at once (mirrors get_sets_for_checksums)."""
        if not set_ids:
            return {}
        placeholders = ','.join('?' for _ in set_ids)
        cur = self.conn.cursor()
        cur.execute(
            f'''SELECT set_id, identity FROM identity_set_assignments
                WHERE set_id IN ({placeholders})''',
            tuple(set_ids)
        )
        result = {}
        for set_id, identity in cur.fetchall():
            result.setdefault(set_id, []).append(identity)
        for identities in result.values():
            identities.sort(key=str.lower)
        return result

    def get_all_people_for_sets(self, set_ids):
        """Batched {set_id: [identity, ...]} (sorted, case-insensitively) for a
        set's FULL roster — every identity linked via identity_set_assignments,
        PLUS anyone with a real named face or a whole-photo assignment on one of
        that set's own member photos (file_sets), minus anything excluded via
        identity_set_exclusions. This is the "sets always have @ with all the
        names, even when not manually set" list: set_meta_line/chip-set should
        show everyone actually present in the set, not just the subset someone
        happened to explicitly link. Mirrors get_people_present_in_set's three
        sources, batched across many sets at once instead of one set + its
        already-resolved member checksums (avoids the N+1 of calling that per
        set on pages rendering many sets, e.g. /sets or a card grid)."""
        if not set_ids:
            return {}
        placeholders = ','.join('?' for _ in set_ids)
        cur = self.conn.cursor()
        cur.execute(f'''
            SELECT fs.set_id, f.identity FROM faces f
            JOIN file_sets fs ON fs.checksum = f.checksum
            WHERE fs.set_id IN ({placeholders}) AND f.identity IS NOT NULL AND f.rejected = 0
            UNION
            SELECT fs.set_id, ipa.identity FROM identity_photo_assignments ipa
            JOIN file_sets fs ON fs.checksum = ipa.checksum
            WHERE fs.set_id IN ({placeholders})
            UNION
            SELECT isa.set_id, isa.identity FROM identity_set_assignments isa
            WHERE isa.set_id IN ({placeholders})
        ''', tuple(set_ids) * 3)
        result = {}
        for set_id, identity in cur.fetchall():
            result.setdefault(set_id, []).append(identity)

        cur.execute(f'''
            SELECT set_id, identity FROM identity_set_exclusions WHERE set_id IN ({placeholders})
        ''', tuple(set_ids))
        excluded = {}
        for set_id, identity in cur.fetchall():
            excluded.setdefault(set_id, set()).add(identity)

        for set_id, identities in result.items():
            names = [name for name in identities if name not in excluded.get(set_id, ())]
            result[set_id] = sorted(set(names), key=str.lower)
        return result

    def generate_placeholder_identity_name(self):
        """The next 'Unnamed N' not currently in use — the ONE generator for every
        auto-named identity (blank-name confirms, face-group prefill and approve).
        Renaming later just goes through the normal rename_identity path; this only
        ever picks the starting string. Legacy 'Unknown N' rows are never renamed or
        reused as a new name; they are only recognised (is_placeholder_identity_name)."""
        existing = {name for name, _count in self.get_all_identities()}
        n = 1
        while f'Unnamed {n}' in existing:
            n += 1
        return f'Unnamed {n}'

    def get_people_present_in_set(self, set_id, member_checksums):
        """Everyone confirmed to appear in this set, from all three sources a
        confirmation can come from: a whole-photo assignment
        (identity_photo_assignments) on one of the set's photos, a whole-set link
        (identity_set_assignments) to this set itself, or a real named face on
        one of the set's own photos. Returns an ordered {identity: representative
        manual.db face id, or None if no crop-able face exists anywhere} dict —
        manually *assigned* people (the first two sources) come first, then
        everyone who's only there via a detected face, each name appearing
        exactly once even if they came from more than one source (e.g. someone
        both manually linked to this set AND separately detected in one of its
        photos surfaces once, in the assigned group). A face id found directly
        in this set is always preferred for the thumbnail; names that only came
        from the manual sources fall back to any named face for them elsewhere
        in the library, and get None only if no such face exists at all.

        Each value is actually a (face_id, set_linked) pair — set_linked is True
        only for the identity_set_assignments source (an explicit "person X is in
        this set" link made via link_identity_to_set/the assign-set endpoint).
        Callers offering a single "remove" action for any entry regardless of
        source should call exclude_identity_from_set, not unlink_identity_from_set
        directly — the latter only has a row to delete for the linked source, so
        an excluded identity (identity_set_exclusions) is always filtered out
        below regardless of which of the three sources would otherwise surface
        it, and stays excluded until explicitly re-added via link_identity_to_set
        (which clears the exclusion)."""
        cur = self.conn.cursor()
        cur.execute('SELECT identity FROM identity_set_exclusions WHERE set_id = ?', (set_id,))
        excluded_names = {row[0] for row in cur.fetchall()}
        face_people = {}
        if member_checksums:
            placeholders = ','.join('?' for _ in member_checksums)
            cur.execute(f'''
                SELECT identity, MIN(id) FROM faces
                WHERE checksum IN ({placeholders}) AND identity IS NOT NULL AND rejected = 0
                GROUP BY identity
            ''', tuple(member_checksums))
            for identity, face_id in cur.fetchall():
                if identity not in excluded_names:
                    face_people[identity] = face_id

        photo_assigned_names = set()
        if member_checksums:
            placeholders = ','.join('?' for _ in member_checksums)
            cur.execute(f'''
                SELECT DISTINCT identity FROM identity_photo_assignments
                WHERE checksum IN ({placeholders})
            ''', tuple(member_checksums))
            photo_assigned_names.update(row[0] for row in cur.fetchall() if row[0] not in excluded_names)

        cur.execute('SELECT identity FROM identity_set_assignments WHERE set_id = ?', (set_id,))
        set_linked_names = {row[0] for row in cur.fetchall() if row[0] not in excluded_names}

        assigned_names = photo_assigned_names | set_linked_names

        people = {}
        for identity in sorted(assigned_names, key=str.lower):
            people[identity] = face_people.get(identity)
        for identity in sorted(face_people.keys(), key=str.lower):
            people.setdefault(identity, face_people[identity])

        missing = [name for name, face_id in people.items() if face_id is None]
        if missing:
            placeholders = ','.join('?' for _ in missing)
            cur.execute(f'''
                SELECT identity, MIN(id) FROM faces
                WHERE identity IN ({placeholders}) AND rejected = 0
                GROUP BY identity
            ''', tuple(missing))
            for identity, face_id in cur.fetchall():
                people[identity] = face_id

        return {identity: (face_id, identity in set_linked_names) for identity, face_id in people.items()}

    # ------------------------------------------------------------------
    # Migration bookkeeping (kept for future one-off migrations; nothing uses this today)
    # ------------------------------------------------------------------

    def is_migrated(self, key):
        cur = self.conn.cursor()
        cur.execute('SELECT 1 FROM migration_state WHERE key = ?', (key,))
        return cur.fetchone() is not None

    def mark_migrated(self, key):
        cur = self.conn.cursor()
        cur.execute(
            'INSERT OR IGNORE INTO migration_state (key, done_at) VALUES (?, ?)',
            (key, int(time.time()))
        )
        self.conn.commit()
