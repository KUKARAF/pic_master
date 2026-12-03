#!/usr/bin/env python3
"""List entity_prompts rows whose entity no longer exists in manual.db.

Read-only: the database is opened with mode=ro and nothing is deleted. Review the
output, then remove rows by hand if you agree they are stale.

Usage: python scripts/find_orphan_prompts.py <manual.db path>

Key formats (see media_manager/manual_db.py):
  tag                 -> entity_key is the tag label (tags.label)
  category/set/location/studio -> entity_key is str(integer id) (categories.id, ...)
"""
import pathlib
import sqlite3
import sys

# kind -> (table, column, id_keyed)
ENTITY_TABLES = {
    'tag': ('tags', 'label', False),
    'category': ('categories', 'id', True),
    'set': ('sets', 'id', True),
    'location': ('locations', 'id', True),
    'studio': ('studios', 'id', True),
}


def find_orphans(conn):
    """Return [(id, kind, entity_key, polarity, prompt, created_at), ...] for prompts
    whose entity is missing. Unknown kinds count as orphans too."""
    existing_ids = {}
    for kind, (table, col, _id_keyed) in ENTITY_TABLES.items():
        existing_ids[kind] = {r[0] for r in conn.execute(f'SELECT {col} FROM {table}')}

    orphans = []
    rows = conn.execute(
        'SELECT id, kind, entity_key, polarity, prompt, created_at FROM entity_prompts ORDER BY kind, entity_key, id')
    for pid, kind, key, polarity, prompt, created_at in rows:
        if kind not in ENTITY_TABLES:
            orphans.append((pid, kind, key, polarity, prompt, created_at))
            continue
        _table, _col, id_keyed = ENTITY_TABLES[kind]
        if id_keyed:
            try:
                ref = int(key)
            except (TypeError, ValueError):
                orphans.append((pid, kind, key, polarity, prompt, created_at))
                continue
        else:
            ref = key
        if ref not in existing_ids[kind]:
            orphans.append((pid, kind, key, polarity, prompt, created_at))
    return orphans


def main(argv):
    if len(argv) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    path = pathlib.Path(argv[1]).expanduser().resolve()
    if not path.is_file():
        print(f'No such file: {path}', file=sys.stderr)
        return 2
    conn = sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)
    try:
        has_prompts = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'entity_prompts'").fetchone()
        if not has_prompts:
            print(f'{path}: no entity_prompts table (nothing to check)')
            return 0
        orphans = find_orphans(conn)
    finally:
        conn.close()

    print(f'{path}: {len(orphans)} orphan prompt row(s)')
    for pid, kind, key, polarity, prompt, created_at in orphans:
        print(f'  id={pid}\tkind={kind}\tentity_key={key!r}\tpolarity={polarity}\t'
              f'created_at={created_at}\tprompt={prompt!r}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
