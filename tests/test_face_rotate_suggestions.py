"""Manual face rotation must keep returning identity suggestions.

Pressing "rotate face" re-embeds the face at the new orientation. A face turned to
an in-between orientation embeds badly, so its honest scores fall below the usual
CANDIDATE_FLOOR — which used to empty the list after one or two presses. Also a
detector/worker failure during the re-embed must not blank it.
"""
import os
import tempfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from media_manager import web
from media_manager.web import create_app

D = 512


def _unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


class FakeDetector:
    """embed_bbox returns a vector only weakly similar to Ann (cos ~0.1), like a
    sideways face; or raises when `boom`."""
    def __init__(self, vec, boom=False):
        self.vec, self.boom, self.calls = vec, boom, []

    def embed_bbox(self, img, bbox, pad_ratio=0.3, auto_orient=True):
        self.calls.append(auto_orient)
        if self.boom:
            raise RuntimeError('worker down')
        return {'bbox': None, 'embedding': self.vec, 'det_score': 0.0, 'angle': 0.0}


@pytest.fixture
def world(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, '.media'))
        img = np.full((200, 200, 3), 128, np.uint8)
        cv2.imwrite(os.path.join(tmp, 'p.jpg'), img)
        cv2.imwrite(os.path.join(tmp, 'q.jpg'), img)
        app = create_app(tmp)
        db, _e, manual = app.state.dbs
        rng = np.random.default_rng(1)
        ann = _unit(rng.standard_normal(D))
        other = rng.standard_normal(D)
        weak = _unit(0.1 * ann + _unit(other - other.dot(ann) * ann))   # cos(ann) ~ 0.1 < floor
        cs, cs2 = 'c' * 40, 'd' * 40
        db.upsert_file_path('p.jpg', cs, size=100)
        db.upsert_file_path('q.jpg', cs2, size=100)
        db.conn.commit()
        named = manual.add_manual_face(cs, (50, 50, 150, 150), ann.tobytes(), 200, 200)
        manual.assign_identity(named, 'Ann')
        unk = manual.add_manual_face(cs2, (50, 50, 150, 150), ann.tobytes(), 200, 200)
        det = FakeDetector(weak)
        monkeypatch.setattr(web, '_get_face_detector', lambda: det)
        yield TestClient(app), 'manual:%d' % unk, det


@pytest.mark.parametrize('rotate', [0, 1, 2, 3, 4, 5, -1])
def test_rotate_returns_suggestions(world, rotate):
    client, ref, det = world
    r = client.get('/api/faces/%s/suggestions' % ref, params={'rotate': rotate})
    assert r.status_code == 200, r.text
    names = [s['name'] for s in r.json()['suggestions']]
    assert 'Ann' in names, (rotate, r.json())
    r = client.get('/api/faces/%s/candidates' % ref, params={'rotate': rotate})
    assert r.json()['candidates'], rotate
    if rotate % 4:
        assert det.calls and not any(det.calls)   # re-embedded literally, no auto-orient


def test_detector_failure_falls_back_to_stored(world):
    client, ref, det = world
    det.boom = True
    r = client.get('/api/faces/%s/suggestions' % ref, params={'rotate': 1})
    assert r.status_code == 200
    assert [s['name'] for s in r.json()['suggestions']] == ['Ann']
