"""Tag-suggestion swipe stream: negative feedback (Rocchio) + stored-bbox cards.

All fakes: hand-built low-dimensional vectors written straight into the embedding
tables (no model, no GPU). Covers the 'basil marked not-monstera keeps suggesting
basil' bug (whole-image negatives must steer the centroid) and the missing-box
issue (embedding-ranked cards should carry the stored YOLO-World detection box,
so a swipe confirm/reject persists a real spatial tag).
"""
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from media_manager import embedding_tag_classifier as ct
from media_manager.web import create_app

DIMS = {'siglip': 8, 'dino': 6}


def _vec(dim, **c):
    v = np.zeros(dim, np.float32)
    for k, x in c.items():
        v[int(k[1:])] = x
    return (v / np.linalg.norm(v)).astype(np.float32)


@pytest.fixture
def env(tmp_path):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    db, _errors, manual = app.state.dbs
    ids = {}

    def add(name, **c):
        cs = (name * 12)[:40].ljust(40, 'x')
        fid = db.upsert_file_path(name + '.jpg', cs, size=10)
        for space, dim in DIMS.items():
            getattr(db, f'insert_{space}_embedding')(fid, _vec(dim, **c).tobytes(), f'{space}-test')
        ids[name] = (fid, cs)
        return fid

    add('m1', e0=1)                       # confirmed monstera
    add('m2', e0=1, e1=0.01)              # confirmed monstera
    add('basil_rej', e1=1)                # basil photo, rejected as 'not monstera'
    add('basil1', e0=1, e1=0.4)           # undecided basil look-alike
    add('mon1', e0=1, e2=0.6)             # undecided monstera look-alike
    add('regionneg', e1=1)                # only a REGION negative (see test below)
    db.set_file_dimensions_batch([(100, 200, ids[n][0]) for n in ids])
    db.conn.commit()

    for n in ('m1', 'm2'):
        manual.add_tag(ids[n][1], 'monstera', 'positive')
    return app, db, manual, ids, TestClient(app)


def _next(client, model=None, label='monstera'):
    url = f'/api/tags/{label}/suggestions/next?count=10'
    if model:
        url += f'&model={model}'
    r = client.post(url, json={'exclude': []})
    assert r.status_code == 200, r.text
    return r.json()['cards']


def _names(cards, ids):
    rev = {v[0]: k for k, v in ids.items()}
    return [rev[c['file_id']] for c in cards]


def test_plain_centroid_prefers_basil_lookalike(env):
    """Baseline (the old behavior): with no negatives, the basil look-alike
    out-cosines the monstera look-alike against the plain positive centroid."""
    _app, _db, _m, ids, client = env
    names = _names(_next(client), ids)
    assert names[:2] == ['basil1', 'mon1']
    assert set(names[2:]) == {'regionneg', 'basil_rej'}  # both undecided, near-zero cos


def test_whole_image_negative_steers_centroid(env):
    """Marking the basil photo 'not monstera' (whole-image negative) must pull the
    centroid away from the basil direction: the monstera look-alike now ranks first,
    and the rejected photo itself is never re-suggested."""
    _app, _db, manual, ids, client = env
    manual.add_tag(ids['basil_rej'][1], 'monstera', 'negative')
    names = _names(_next(client), ids)
    assert 'basil_rej' not in names
    assert names.index('mon1') < names.index('basil1')
    # both embedding spaces get the same relevance feedback
    names_dino = _names(_next(client, model='dino'), ids)
    assert names_dino.index('mon1') < names_dino.index('basil1')


def test_region_negative_does_not_steer_whole_image_centroid(env):
    """A region hard-negative says 'not monstera in THIS box' — the photo may still
    contain one elsewhere, so it must not act as a whole-image non-example."""
    _app, _db, manual, ids, client = env
    manual.add_spatial_tag(ids['regionneg'][1], 'monstera', 0, 0, 10, 10, 100, 200, polarity='negative')
    names = _names(_next(client), ids)
    assert 'regionneg' not in names          # decided -> excluded from the pool
    assert names[:2] == ['basil1', 'mon1']   # ...but the centroid is unchanged


def test_cards_carry_stored_detection_bbox(env):
    """An embedding-ranked card gets the stored YOLO-World box for the tag's class,
    normalized 0..1; files without a detection for the class get no bbox."""
    _app, db, _m, ids, client = env
    db.insert_detections(ids['mon1'][0], [('monstera', 0.9, 10.0, 20.0, 50.0, 60.0)], 'yolo-test')
    cards = {c['file_id']: c for c in _next(client)}
    assert cards[ids['mon1'][0]]['bbox'] == [0.1, 0.1, 0.5, 0.3]
    assert 'bbox' not in cards[ids['basil1'][0]]


def test_detection_class_match_is_case_insensitive(env):
    _app, db, _m, ids, client = env
    db.insert_detections(ids['mon1'][0], [('Monstera', 0.9, 10.0, 20.0, 50.0, 60.0)], 'yolo-test')
    cards = {c['file_id']: c for c in _next(client)}
    assert cards[ids['mon1'][0]]['bbox'] == [0.1, 0.1, 0.5, 0.3]


def test_no_dims_no_bbox(env):
    """Without stored image dims a pixel box can't be normalized — fall back to a
    whole-image card rather than emit a wrong box."""
    _app, db, _m, ids, client = env
    db.insert_detections(ids['mon1'][0], [('monstera', 0.9, 10.0, 20.0, 50.0, 60.0)], 'yolo-test')
    db.set_file_dimensions_batch([(None, None, ids['mon1'][0])])
    db.conn.commit()
    cards = {c['file_id']: c for c in _next(client)}
    assert 'bbox' not in cards[ids['mon1'][0]]


def _write_classifier(root, dim):
    """A fake trained SigLIP probe pointing at +e0, stamped for the current model."""
    out = ct.classifier_dir(str(root), 'monstera', 'siglip_model')
    os.makedirs(out, exist_ok=True)
    w = np.zeros(dim, np.float32)
    w[0] = 5.0
    np.savez(os.path.join(out, 'weights.npz'), w=w, b=np.float32(0.0),
             space='siglip', embedding_model=ct.current_embedding_model('siglip'))


def test_classifier_cards_carry_bbox_and_confirm_persists_region(env, tmp_path):
    """The SigLIP-classifier stream gets the same stored box, and the swipe
    confirm's /tags/region POST (normalized=true, as search.html sends it) stores
    a real pixel-space spatial tag — the training data the YOLO/embedding
    classifiers learn from."""
    _app, db, manual, ids, client = env
    _write_classifier(tmp_path, DIMS['siglip'])
    db.insert_detections(ids['mon1'][0], [('monstera', 0.9, 10.0, 20.0, 50.0, 60.0)], 'yolo-test')
    r = client.post('/api/tags/monstera/suggestions/next-by-model?model=siglip&count=10',
                    json={'exclude': []})
    assert r.status_code == 200, r.text
    card = next(c for c in r.json()['cards'] if c['file_id'] == ids['mon1'][0])
    assert card['bbox'] == [0.1, 0.1, 0.5, 0.3]

    r = client.post(f"/api/files/{ids['mon1'][0]}/tags/region", json={
        'label': 'monstera', 'bbox': card['bbox'], 'normalized': True, 'polarity': 'positive',
        'image_width': card['image_width'], 'image_height': card['image_height']})
    assert r.status_code == 200, r.text
    rows = manual.get_spatial_tags_for_label('monstera')
    assert len(rows) == 1
    cs, x1, y1, x2, y2, w, h = rows[0]
    assert cs == ids['mon1'][1]
    assert (x1, y1, x2, y2, w, h) == (10.0, 20.0, 50.0, 60.0, 100, 200)
