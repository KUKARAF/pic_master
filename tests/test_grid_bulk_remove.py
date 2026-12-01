"""Space photo-grid bulk-remove: the meta feed + endpoints behind the 🗑 bar.

The grid picks photos with Shift+Arrows and offers one trash button per entity
(tag label / set) shared by ALL picked photos. That needs:
  * POST /api/files/meta to report each file's positive tag labels (whole-image
    AND region rows — the same card-chip definition), alongside name + sets;
  * DELETE /api/files/{id}/tags-by-label/all to clear both shapes of a label
    in one call (a region-tagged photo must not silently keep the tag);
  * the existing DELETE /api/files/{id}/sets/{set_id} for set membership.
"""
import os

import pytest
from fastapi.testclient import TestClient

from media_manager.web import create_app


@pytest.fixture
def env(tmp_path):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    db, _errors, manual = app.state.dbs
    ids = {}

    def add(name):
        cs = (name * 12)[:40].ljust(40, 'x')
        ids[name] = (db.upsert_file_path(name + '.jpg', cs, size=10), cs)
        return ids[name]

    add('p1')
    add('p2')
    add('p3')
    db.conn.commit()   # upsert_file_path doesn't commit; the app must see the rows
    # p1: whole-image monstera; p2: REGION monstera — one chip either way.
    manual.add_tag(ids['p1'][1], 'monstera', 'positive')
    manual.add_spatial_tag(ids['p2'][1], 'monstera', 1, 2, 30, 40, 100, 200)
    # basil only on p1 — never shared by a p1+p2 selection.
    manual.add_tag(ids['p1'][1], 'basil', 'positive')
    # A negative row must never surface as a removable "has tag" chip.
    manual.add_tag(ids['p2'][1], 'car', 'negative')
    set_id = manual.create_set('Garden')
    manual.assign_file_to_set(ids['p1'][1], set_id)
    manual.assign_file_to_set(ids['p2'][1], set_id)
    return app, db, manual, ids, set_id, TestClient(app)


def _meta(client, ids, names):
    r = client.post('/api/files/meta', json={'ids': [ids[n][0] for n in names]})
    assert r.status_code == 200, r.text
    return {row['id']: row for row in r.json()}


def test_meta_reports_tags_whole_and_region(env):
    _app, _db, _m, ids, _sid, client = env
    rows = _meta(client, ids, ['p1', 'p2', 'p3'])
    assert rows[ids['p1'][0]]['tags'] == ['basil', 'monstera']
    assert rows[ids['p2'][0]]['tags'] == ['monstera']   # region row counts
    assert rows[ids['p3'][0]]['tags'] == []
    assert 'car' not in rows[ids['p2'][0]]['tags']       # negatives excluded


def test_meta_sets_shape_unchanged(env):
    _app, _db, _m, ids, sid, client = env
    rows = _meta(client, ids, ['p1', 'p3'])
    assert rows[ids['p1'][0]]['sets'] == [{'id': sid, 'name': 'Garden'}]
    assert rows[ids['p3'][0]]['sets'] == []
    assert rows[ids['p1'][0]]['name'] == 'p1.jpg'


def test_meta_frame_scoped_tags_excluded(env):
    _app, _db, manual, ids, _sid, client = env
    manual.add_tag(ids['p3'][1], 'gecko', 'positive', frame_index=2)
    rows = _meta(client, ids, ['p3'])
    assert rows[ids['p3'][0]]['tags'] == []


def test_remove_all_clears_whole_image_row(env):
    _app, _db, _m, ids, _sid, client = env
    fid = ids['p1'][0]
    r = client.delete(f'/api/files/{fid}/tags-by-label/all', params={'label': 'monstera'})
    assert r.status_code == 200, r.text
    assert [t['label'] for t in r.json()['tags']] == ['basil']


def test_remove_all_clears_region_row(env):
    _app, _db, _m, ids, _sid, client = env
    fid = ids['p2'][0]
    r = client.delete(f'/api/files/{fid}/tags-by-label/all', params={'label': 'monstera'})
    assert r.status_code == 200, r.text
    assert all(t['label'] != 'monstera' for t in r.json()['tags'])
    # And the meta feed agrees the chip is gone.
    assert _meta(client, ids, ['p2'])[fid]['tags'] == []


def test_remove_all_clears_both_shapes_and_spares_others(env):
    _app, _db, manual, ids, _sid, client = env
    fid, cs = ids['p1']
    manual.add_spatial_tag(cs, 'monstera', 5, 5, 50, 50, 100, 200)
    manual.add_tag(cs, 'monstera', 'negative')  # rejection is a different polarity
    r = client.delete(f'/api/files/{fid}/tags-by-label/all', params={'label': 'monstera'})
    assert r.status_code == 200, r.text
    tags = r.json()['tags']
    assert [t['label'] for t in tags if t['polarity'] == 'positive'] == ['basil']
    assert any(t['label'] == 'monstera' and t['polarity'] == 'negative' for t in tags)


def test_remove_all_frame_scoped_untouched(env):
    _app, _db, manual, ids, _sid, client = env
    fid, cs = ids['p3']
    manual.add_tag(cs, 'gecko', 'positive', frame_index=1)
    r = client.delete(f'/api/files/{fid}/tags-by-label/all', params={'label': 'gecko'})
    assert r.status_code == 200, r.text
    rows = manual.get_tags(cs)
    assert len(rows) == 1 and rows[0]['frame_index'] == 1


def test_remove_all_unknown_label_is_noop(env):
    _app, _db, _m, ids, _sid, client = env
    fid = ids['p1'][0]
    r = client.delete(f'/api/files/{fid}/tags-by-label/all', params={'label': 'nope'})
    assert r.status_code == 200, r.text
    assert {t['label'] for t in r.json()['tags']} == {'basil', 'monstera'}


def test_bulk_flow_shared_tag_and_set(env):
    """End-to-end of what the 🗑 bar does for a p1+p2 selection: the shared
    entities are monstera + Garden (basil is p1-only), and removing each hits
    every selected file."""
    _app, _db, _m, ids, sid, client = env
    picked = [ids['p1'][0], ids['p2'][0]]
    rows = _meta(client, ids, ['p1', 'p2'])
    shared_tags = set(rows[picked[0]]['tags']) & set(rows[picked[1]]['tags'])
    shared_sets = ({s['id'] for s in rows[picked[0]]['sets']}
                   & {s['id'] for s in rows[picked[1]]['sets']})
    assert shared_tags == {'monstera'}
    assert shared_sets == {sid}
    for fid in picked:
        assert client.delete(f'/api/files/{fid}/tags-by-label/all',
                             params={'label': 'monstera'}).status_code == 200
        assert client.delete(f'/api/files/{fid}/sets/{sid}').status_code == 200
    rows = _meta(client, ids, ['p1', 'p2'])
    for fid in picked:
        assert 'monstera' not in rows[fid]['tags']
        assert rows[fid]['sets'] == []
    # p1 keeps its unshared tag.
    assert rows[picked[0]]['tags'] == ['basil']
