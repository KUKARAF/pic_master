"""Automatic face rotation must not mint 'hub' faces that match everyone.

Covers the orientation gate (weak non-face crops keep their embedding) and the
bulk match job's try_rotations (best rotation not first, threshold margin,
det_score 0 never promoted).
"""
import os
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from media_manager import web
from media_manager.face_detector import FaceDetector
from media_manager.web import ROTATION_MATCH_MARGIN, create_app

D = 512
UPRIGHT_KPS = np.array([[30, 40], [70, 40], [50, 60], [35, 80], [65, 80]], np.float32)


def _face(score, kps=UPRIGHT_KPS):
    return SimpleNamespace(det_score=score, kps=kps, normed_embedding=np.ones(4, np.float32))


def test_weak_rotated_read_with_no_upright_read_is_rejected():
    reads = [(1, _face(0.5))]
    assert FaceDetector._choose_orientation(None, reads, 0.4) is None
    assert FaceDetector._choose_orientation(None, reads, 0.0) is None


def test_rotated_read_must_beat_incumbent_by_margin():
    assert FaceDetector._choose_orientation(None, [(1, _face(0.62))], 0.60) is None
    assert FaceDetector._choose_orientation(None, [(1, _face(0.9))], 0.60) is not None


def _bare_detector():
    det = FaceDetector.__new__(FaceDetector)
    det.det_thresh = 0.5
    det._pcn_failed = True
    return det


def test_backstop_keeps_embedding_of_weak_non_face_crop():
    det = _bare_detector()
    emb = np.arange(4, dtype=np.float32)
    faces = [{'bbox': [10, 10, 90, 90], 'det_score': 0.4, 'embedding': emb.copy(), 'angle': 0.0}]
    det._app_get = lambda crop: []   # upright read finds nothing
    det._quarter_turn_reads = lambda crop, upright: [(1, _face(0.5))]
    det._quarter_turn_backstop(np.zeros((100, 100, 3), np.uint8), faces, set())
    assert np.array_equal(faces[0]['embedding'], emb) and faces[0]['angle'] == 0.0


def test_backstop_skips_tiny_faces():
    det = _bare_detector()
    called = []
    det._app_get = lambda crop: called.append(1) or []
    faces = [{'bbox': [10, 10, 20, 20], 'det_score': 0.6,
              'embedding': np.zeros(4, np.float32), 'angle': 0.0}]
    det._quarter_turn_backstop(np.zeros((100, 100, 3), np.uint8), faces, set())
    assert not called


def _unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def _with_cos(ann, c, rng):
    o = rng.standard_normal(D)
    o = _unit(o - o.dot(ann) * ann)
    return _unit(c * ann + np.sqrt(1 - c * c) * o)


class SeqDetector:
    """embed_bbox returns queued (vector, det_score) per call."""
    def __init__(self):
        self.queue = []

    def embed_bbox(self, img, bbox, pad_ratio=0.3, auto_orient=True):
        v, s = self.queue.pop(0)
        return {'bbox': None, 'embedding': v, 'det_score': s, 'angle': 0.0}


@pytest.fixture
def bulk(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, '.media'))
        for n in ('p.jpg', 'q.jpg'):
            cv2.imwrite(os.path.join(tmp, n), np.full((200, 200, 3), 128, np.uint8))
        app = create_app(tmp)
        db, _e, manual = app.state.dbs
        rng = np.random.default_rng(3)
        ann = _unit(rng.standard_normal(D))
        cs, cs2 = 'c' * 40, 'd' * 40
        db.upsert_file_path('p.jpg', cs, size=100)
        qid = db.upsert_file_path('q.jpg', cs2, size=100)
        db.conn.commit()
        manual.assign_identity(
            manual.add_manual_face(cs, (50, 50, 150, 150), ann.tobytes(), 200, 200), 'Ann')
        db.insert_faces(qid, [{'bbox': [50, 50, 150, 150], 'embedding': _with_cos(ann, 0.0, rng),
                               'det_score': 0.9}], 'test')
        db.conn.commit()
        det = SeqDetector()
        monkeypatch.setattr(web, '_get_face_detector', lambda: det)
        client = TestClient(app)

        def run():
            assert client.post('/api/match-faces/start?threshold=0.6&try_rotations=1').json()['started']
            for _ in range(200):
                s = client.get('/api/match-faces/status').json()
                if not s['running']:
                    return s
                time.sleep(0.05)
            raise AssertionError('job did not finish')

        def ann_faces():
            return {c: i for i, c, _e in manual.get_faces_for_identity('Ann')}

        yield SimpleNamespace(run=run, det=det, ann=ann, rng=rng, ann_faces=ann_faces,
                              manual=manual, cs2=cs2)


def test_try_rotations_picks_best_not_first(bulk):
    b = bulk
    thr = 0.6 + ROTATION_MATCH_MARGIN
    b.det.queue = [(_with_cos(b.ann, thr + 0.02, b.rng), 0.9),   # first to clear
                   (_with_cos(b.ann, thr + 0.2, b.rng), 0.9),    # best
                   (_with_cos(b.ann, thr + 0.05, b.rng), 0.9)]
    s = b.run()
    assert s['error'] is None and s['matched'] == 1 and s['rotated'] == 1
    faces = b.ann_faces()
    assert b.cs2 in faces
    assert b.manual.get_face(faces[b.cs2])['rotation'] == 2


def test_try_rotations_requires_margin_over_threshold(bulk):
    b = bulk
    b.det.queue = [(_with_cos(b.ann, 0.6 + ROTATION_MATCH_MARGIN - 0.02, b.rng), 0.9)] * 3
    s = b.run()
    assert s['matched'] == 0 and b.cs2 not in b.ann_faces()


def test_det_score_zero_never_promoted_or_rotated(bulk):
    b = bulk
    b.det.queue = [(b.ann.copy(), 0.0)] * 3   # perfect vector, but unaligned fallback
    s = b.run()
    assert s['matched'] == 0 and s['rotated'] == 0 and b.cs2 not in b.ann_faces()
