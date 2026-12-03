"""cover_photo.pick_cover: the DINOv2 most-central-member thumbnail picker that
replaces the old arbitrary member_ids[0] / next(iter(...)) cover choice for
sets, categories, and folders.

All fakes: hand-built low-dimensional unit vectors written straight into the
dino embeddings table (no model, no GPU) -- same style as test_set_suggest_models.py.
"""
import os

import numpy as np

from media_manager import cover_photo
from media_manager.web import create_app

DIM = 4


def _vec(**c):
    v = np.zeros(DIM, np.float32)
    for k, x in c.items():
        v[int(k[1:])] = x
    return (v / np.linalg.norm(v)).astype(np.float32)


def _make_app(tmp_path):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    db, _errors, manual = app.state.dbs
    return app, db, manual


def _add(db, name, vec=None):
    cs = (name * 12)[:40].ljust(40, 'x')
    fid = db.upsert_file_path(name + '.jpg', cs, size=10)
    if vec is not None:
        db.insert_dino_embedding(fid, np.asarray(vec, np.float32).tobytes(), 'dino-test')
    return fid, cs


def test_picks_central_member_over_outlier(tmp_path):
    app, db, _manual = _make_app(tmp_path)
    outlier = _add(db, 'outlier', _vec(e0=1))[0]
    a = _add(db, 'a', _vec(e1=1))[0]
    # 'b' points almost the same direction as 'a' (slightly toward e2) -- a and b
    # form a tight cluster, 'outlier' is orthogonal to both.
    b = _add(db, 'b', _vec(e1=0.99, e2=0.1411))[0]
    db.conn.commit()

    result = cover_photo.pick_cover(db, [outlier, a, b])
    assert result in (a, b), result
    assert result != outlier


def test_fallback_when_fewer_than_two_have_embeddings(tmp_path):
    app, db, _manual = _make_app(tmp_path)
    only = _add(db, 'only', _vec(e0=1))[0]
    none1 = _add(db, 'none1')[0]
    db.conn.commit()

    # 0 embedded members in the given list -> fallback_id, not a crash.
    assert cover_photo.pick_cover(db, [none1], fallback_id=none1) == none1
    # Exactly 1 embedded member among the candidates -> still falls back
    # (centrality needs >= 2 points), default fallback is the smallest id.
    result = cover_photo.pick_cover(db, [only, none1], fallback_id=only)
    assert result == only


def test_empty_input_returns_fallback(tmp_path):
    app, db, _manual = _make_app(tmp_path)
    assert cover_photo.pick_cover(db, [], fallback_id=42) == 42
    assert cover_photo.pick_cover(db, []) is None


def test_default_fallback_is_smallest_id_when_none_given(tmp_path):
    app, db, _manual = _make_app(tmp_path)
    a = _add(db, 'a')[0]
    b = _add(db, 'b')[0]
    db.conn.commit()
    assert cover_photo.pick_cover(db, [b, a]) == min(a, b)


def test_collage_category_member_overrides_dino_pick(tmp_path):
    """A member categorized 'Collage' always wins as cover, even when the
    DINOv2-central pick would have chosen someone else."""
    app, db, manual = _make_app(tmp_path)
    a = _add(db, 'a', _vec(e1=1))[0]
    b = _add(db, 'b', _vec(e1=0.99, e2=0.1411))[0]
    collage_id, collage_cs = _add(db, 'collage', _vec(e3=1))  # DINO-outlier, but categorized
    db.conn.commit()

    cat_id = manual.create_category('Collage')
    manual.add_file_category(collage_cs, cat_id)

    rows = db.get_files_by_ids([a, b, collage_id])
    override = cover_photo.cover_override_checksums(manual)
    assert override == {collage_cs}

    result = cover_photo.pick_cover(
        db, [a, b, collage_id],
        member_checksums=[r['checksum'] for r in rows],
        override_checksums=override)
    assert result == collage_id


def test_no_collage_category_falls_back_to_dino_pick(tmp_path):
    app, db, manual = _make_app(tmp_path)
    a = _add(db, 'a', _vec(e1=1))[0]
    b = _add(db, 'b', _vec(e1=0.99, e2=0.1411))[0]
    db.conn.commit()
    # No 'Collage' category exists at all -- cover_override_checksums must not
    # blow up, just return empty, and pick_cover falls through to DINOv2.
    override = cover_photo.cover_override_checksums(manual)
    assert override == set()
    result = cover_photo.pick_cover(db, [a, b], override_checksums=override)
    assert result in (a, b)


def test_sets_api_serves_central_thumbnail(tmp_path):
    """End-to-end: /api/sets' thumb_id for a 3-member set is the DINOv2-central
    member, not simply the first one added to the set."""
    from fastapi.testclient import TestClient

    app, db, manual = _make_app(tmp_path)
    outlier_id, outlier_cs = _add(db, 'outlier', _vec(e0=1))
    a_id, a_cs = _add(db, 'a', _vec(e1=1))
    b_id, b_cs = _add(db, 'b', _vec(e1=0.99, e2=0.1411))
    db.conn.commit()

    sid = manual.create_set('CoverTest', 'studio')
    # Add the outlier FIRST, so the old member_ids[0]/next(iter(...)) behavior
    # would have thumbnailed it -- the new behavior must not.
    manual.assign_file_to_set(outlier_cs, sid)
    manual.assign_file_to_set(a_cs, sid)
    manual.assign_file_to_set(b_cs, sid)
    db.conn.commit()

    client = TestClient(app)
    r = client.get('/api/sets')
    assert r.status_code == 200, r.text
    s = next(s for s in r.json() if s['id'] == sid)
    assert s['thumb_id'] in (a_id, b_id), s
    assert s['thumb_id'] != outlier_id, s


if __name__ == '__main__':
    import pytest
    raise SystemExit(pytest.main([__file__, '-q']))
