"""NSFW scoring: pure score function, DB storage/rescore, scan job (fake detector), review API,
worker handler wire shape. No nudenet needed (the detector is faked)."""
import io
import os
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from media_manager import nsfw_detector, web, worker_protocol, worker_server
from media_manager.database import Database
from media_manager.media_manager import scan_folder
from media_manager.web import create_app


def test_score_detections():
    assert nsfw_detector.score_detections([]) == 0.0
    assert nsfw_detector.score_detections([['FACE_FEMALE', 0.99, 0, 0, 1, 1]]) == 0.0
    assert nsfw_detector.score_detections([['FEMALE_BREAST_EXPOSED', 0.8, 0, 0, 1, 1]]) == 0.8
    # covered (swimwear) is far below exposed, and the max wins
    covered = nsfw_detector.score_detections([['FEMALE_BREAST_COVERED', 0.9, 0, 0, 1, 1]])
    assert 0.25 < covered < 0.4
    both = [['FEMALE_BREAST_COVERED', 0.9, 0, 0, 1, 1], ['BUTTOCKS_EXPOSED', 0.5, 0, 0, 1, 1]]
    assert nsfw_detector.score_detections(both) == 0.45
    assert nsfw_detector.top_label(both) == 'BUTTOCKS_EXPOSED'
    # dict form (NudeNet's native output)
    assert nsfw_detector.score_detections([{'class': 'ANUS_EXPOSED', 'score': 0.5}]) == 0.5


@pytest.fixture
def client(tmp_path, monkeypatch):
    os.makedirs(tmp_path / '.media')
    db = Database(str(tmp_path / '.media' / 'media.db'))
    for name, color in (('a.jpg', 'red'), ('b.jpg', 'blue'), ('c.jpg', 'green')):
        Image.new('RGB', (64, 48), color).save(tmp_path / name)
    app = create_app(str(tmp_path))
    c = TestClient(app)
    c.app_state = app
    return c, tmp_path


def _fake_detector(monkeypatch, by_color):
    class Fake:
        model_id = 'fake'

        def detect(self, data):
            px = Image.open(io.BytesIO(data)).getpixel((0, 0))
            return by_color[max(range(3), key=lambda i: px[i])]
    monkeypatch.setattr(nsfw_detector, 'get_detector', lambda: Fake())


def test_scan_job_then_review_api(client, monkeypatch):
    c, root = client
    db, _errs, manual = c.app_state.state.dbs
    scan_folder(db, manual, str(root), '.')
    _fake_detector(monkeypatch, {
        0: [['FEMALE_BREAST_EXPOSED', 0.9, 0, 0, 5, 5]],   # red   -> 0.9
        1: [['BUTTOCKS_COVERED', 0.8, 0, 0, 5, 5]],         # blue  -> 0.24
        2: [],                                              # green -> 0
    })
    r = c.post('/api/nsfw-scan/start').json()
    assert r['started'] and r['total'] == 3
    for _ in range(100):
        st = c.get('/api/nsfw-scan/status').json()
        if not st['running']:
            break
        time.sleep(0.1)
    assert st['error'] is None and st['done'] == 3 and st['flagged'] == 1 and st['pending'] == 0

    items = c.get('/api/nsfw/flagged?min_score=0&max_score=1').json()
    assert items['total'] == 3
    assert [round(i['score'], 2) for i in items['items']] == [0.9, 0.24, 0.0]
    assert items['items'][0]['label'] == 'FEMALE_BREAST_EXPOSED'
    asc = c.get('/api/nsfw/flagged?min_score=0&order=asc').json()['items']
    assert asc[0]['score'] == 0.0
    # default threshold only returns the flagged one
    assert c.get('/api/nsfw/flagged').json()['total'] == 1

    top = items['items'][0]
    assert c.post(f"/api/nsfw/{top['checksum']}/ok").json()['reviewed_ok'] is True
    assert c.get('/api/nsfw/flagged').json()['total'] == 0
    assert c.get('/api/nsfw/flagged?include_reviewed=true').json()['total'] == 1
    assert c.post('/api/nsfw/nope/ok').status_code == 404
    assert c.get('/nsfw').status_code == 200

    # rescore from stored raw detections after a weight change
    monkeypatch.setitem(nsfw_detector.LABEL_WEIGHTS, 'BUTTOCKS_COVERED', 1.0)
    assert c.post('/api/nsfw-scan/rescore').json()['rescored'] == 3
    scores = sorted(i['score'] for i in c.get('/api/nsfw/flagged?min_score=0&include_reviewed=true').json()['items'])
    assert scores == [0.0, 0.8, 0.9]


def test_worker_handler_wire_shape(monkeypatch):
    class Fake:
        model_id = 'fake'

        def detect(self, data):
            if data == b'bad':
                raise ValueError('boom')
            return [['ANUS_EXPOSED', 0.5, 1, 2, 3, 4]]
    monkeypatch.setattr(nsfw_detector, 'get_detector', lambda: Fake())
    req = worker_protocol.pack({'items': [{'name': 'x.jpg', 'image': b'ok'}, {'name': 'y.jpg', 'image': b'bad'}]})
    resp = worker_protocol.unpack(worker_server.HANDLERS[worker_protocol.PATH_NSFW_SCAN](
        worker_protocol.PATH_NSFW_SCAN, req, None, None, None, None))
    assert resp['error'] is None and resp['proto'] == worker_protocol.NSFW_PROTOCOL_VERSION
    assert resp['results'][0]['detections'] == [['ANUS_EXPOSED', 0.5, 1, 2, 3, 4]]
    assert 'boom' in resp['results'][1]['error']
    assert worker_protocol.PATH_NSFW_SCAN in worker_protocol.ALL_PATHS


def test_model_selection_and_download_guard(tmp_path, monkeypatch):
    monkeypatch.delenv(nsfw_detector.MODEL_ENV, raising=False)
    assert nsfw_detector.model_choice() == '640m' and nsfw_detector.model_id() == 'nudenet-3.4-640m'
    monkeypatch.setenv(nsfw_detector.MODEL_ENV, '320n')
    assert nsfw_detector.ensure_model_file() is None          # bundled nano model
    assert nsfw_detector.model_id() == 'nudenet-3.4-320n'
    with pytest.raises(FileNotFoundError):
        nsfw_detector.ensure_model_file('/nope/x.onnx')
    custom = tmp_path / 'x.onnx'
    custom.write_bytes(b'x')
    assert nsfw_detector.ensure_model_file(str(custom)) == str(custom)
    # a cached 640m of the wrong size is NOT trusted (would re-download)
    monkeypatch.setattr(nsfw_detector, 'WEIGHTS_DIR', str(tmp_path))
    (tmp_path / '640m.onnx').write_bytes(b'short')
    monkeypatch.setattr('urllib.request.urlopen', lambda *a, **k: (_ for _ in ()).throw(OSError('no net')))
    with pytest.raises(OSError):
        nsfw_detector.ensure_model_file('640m', log=lambda *_: None)
