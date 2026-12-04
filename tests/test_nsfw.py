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

        def load(self):
            return self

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

        def load(self):
            return self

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
    with pytest.raises(RuntimeError, match='download failed'):
        nsfw_detector.ensure_model_file('640m', log=lambda *_: None)

    # a login/HTML page instead of the model is rejected (and leaves no .part behind)
    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr('urllib.request.urlopen', lambda *a, **k: Resp(b'<html>login</html>'))
    with pytest.raises(RuntimeError, match='HTML error/login'):
        nsfw_detector.ensure_model_file('640m', log=lambda *_: None)
    assert not (tmp_path / '640m.onnx.part').exists()


def _fake_ort(monkeypatch, available, active):
    import sys
    import types

    class Sess:
        def __init__(self, path, providers=None):
            self.providers = providers

        def get_providers(self):
            return active

    ort = types.SimpleNamespace(get_available_providers=lambda: available, InferenceSession=Sess)
    monkeypatch.setitem(sys.modules, 'onnxruntime', ort)

    class FakeNude:
        def __init__(self, model_path=None):
            self.onnx_session = types.SimpleNamespace(get_inputs=lambda: [types.SimpleNamespace(shape=[1, 3, 640, 640])])

    monkeypatch.setitem(sys.modules, 'nudenet', types.SimpleNamespace(NudeDetector=FakeNude, __file__='/x/nudenet/__init__.py'))
    monkeypatch.setattr(nsfw_detector, 'ensure_model_file', lambda *a, **k: '/x/640m.onnx')


def test_no_silent_cpu_fallback(monkeypatch):
    from media_manager import compute
    monkeypatch.delenv('MEDIA_DEVICE', raising=False)
    monkeypatch.setattr(compute, 'torch_device', lambda: 'xpu')

    # 1) wanted Intel GPU but the build has no OpenVINO EP -> loud, actionable error
    _fake_ort(monkeypatch, ['CPUExecutionProvider'], ['CPUExecutionProvider'])
    with pytest.raises(nsfw_detector.NsfwAcceleratorError, match='onnxruntime-openvino'):
        nsfw_detector.NsfwDetector().load()

    # 2) EP present but ORT silently dropped to CPU at init -> loud
    _fake_ort(monkeypatch, ['OpenVINOExecutionProvider', 'CPUExecutionProvider'], ['CPUExecutionProvider'])
    with pytest.raises(nsfw_detector.NsfwAcceleratorError, match='refusing to scan on CPU'):
        nsfw_detector.NsfwDetector().load()

    # 3) accelerator genuinely active -> loads
    _fake_ort(monkeypatch, ['OpenVINOExecutionProvider', 'CPUExecutionProvider'],
              ['OpenVINOExecutionProvider', 'CPUExecutionProvider'])
    assert nsfw_detector.NsfwDetector().load().model_id == 'nudenet-3.4-640m'

    # 4) torch finding no GPU is NOT permission to use the CPU...
    monkeypatch.setattr(compute, 'torch_device', lambda: 'cpu')
    _fake_ort(monkeypatch, ['CPUExecutionProvider'], ['CPUExecutionProvider'])
    with pytest.raises(nsfw_detector.NsfwAcceleratorError, match='MEDIA_DEVICE=cpu'):
        nsfw_detector.NsfwDetector().load()
    # ...only an explicit MEDIA_DEVICE=cpu is
    monkeypatch.setenv('MEDIA_DEVICE', 'cpu')
    assert nsfw_detector.NsfwDetector().load()


def test_worker_fails_whole_request_when_gpu_broken(monkeypatch):
    class Broken:
        model_id = 'x'

        def load(self):
            raise nsfw_detector.NsfwAcceleratorError('OpenVINOExecutionProvider session failed')
    monkeypatch.setattr(nsfw_detector, 'get_detector', lambda: Broken())
    req = worker_protocol.pack({'items': [{'name': 'x.jpg', 'image': b'ok'}]})
    resp = worker_protocol.unpack(worker_server.HANDLERS[worker_protocol.PATH_NSFW_SCAN](
        worker_protocol.PATH_NSFW_SCAN, req, None, None, None, None))
    assert resp['results'] == [] and 'OpenVINO' in resp['error']


def test_cancel_and_status_and_search_chip(client, monkeypatch):
    import threading
    c, root = client
    db, _errs, manual = c.app_state.state.dbs
    scan_folder(db, manual, str(root), '.')
    gate = threading.Event()

    class Slow:
        model_id = 'fake'

        def load(self):
            gate.wait(5)          # job sits here, "running", until the test releases it
            return self

        def detect(self, data):
            return [['FEMALE_BREAST_EXPOSED', 0.9, 0, 0, 5, 5]]
    monkeypatch.setattr(nsfw_detector, 'get_detector', lambda: Slow())

    assert c.post('/api/nsfw-scan/start').json()['total'] == 3
    st = c.get('/api/nsfw-scan/status').json()
    assert st['running'] and st['total'] == 3 and st['pending'] == 3 and st['cancelled'] is False

    assert c.post('/api/bulk-cancel?start=/api/nsfw-scan/start').json() == {'cancelled': True}
    gate.set()
    for _ in range(100):
        st = c.get('/api/nsfw-scan/status').json()
        if not st['running']:
            break
        time.sleep(0.05)
    assert st['cancelled'] is True and st['done'] == 0 and st['error'] is None
    assert st['pending'] == 3                      # nothing was scanned; a re-run picks it all up
    # unknown / non-cancellable job paths are refused, idle job is a no-op
    assert c.post('/api/bulk-cancel?start=/api/fetch-cities/start').status_code == 409
    assert c.post('/api/bulk-cancel?start=/api/nsfw-scan/start').json() == {'cancelled': False}

    # the queue panel path also lists it as cancellable while running
    from media_manager import job_queue
    assert '/api/nsfw-scan/start' in job_queue.JOB_WEIGHTS

    # search chip: f=nsfw:<min score> ANDs with other filters; sort=nsfw is accepted
    cs = [r['checksum'] for r in db.conn.execute('SELECT checksum FROM files_with_path').fetchall()]
    manual.save_nsfw_scan(cs[0], [['FEMALE_BREAST_EXPOSED', 0.9, 0, 0, 1, 1]], 'm')
    manual.save_nsfw_scan(cs[1], [['BUTTOCKS_COVERED', 0.8, 0, 0, 1, 1]], 'm')
    import re

    def shown(url):
        return set(re.findall(r'/thumb/(\d+)', c.get(url).text))
    assert len(shown('/search?f=nsfw:0.5')) == 1      # only the 0.9 photo
    assert len(shown('/search?f=nsfw:0.2')) == 2      # 0.9 and the 0.24 swimwear one
    assert not shown('/search?f=nsfw:0.99')
    assert c.get('/search?f=nsfw:0.2&sort=nsfw&order=desc').status_code == 200


def test_sort_by_nsfw_in_ui_pages(client):
    import re
    c, root = client
    db, _errs, manual = c.app_state.state.dbs
    scan_folder(db, manual, str(root), '.')
    rows = db.conn.execute('SELECT id, checksum FROM files_with_path ORDER BY id').fetchall()
    ids = [r['id'] for r in rows]
    # scores: file0 = 0.2, file1 = 0.9, file2 = unscanned
    manual.save_nsfw_scan(rows[0]['checksum'], [['BUTTOCKS_COVERED', 0.7, 0, 0, 1, 1]], 'm')   # 0.21
    manual.save_nsfw_scan(rows[1]['checksum'], [['ANUS_EXPOSED', 0.9, 0, 0, 1, 1]], 'm')       # 0.9
    sid = manual.create_set('S', None)
    for r in rows:
        manual.assign_file_to_set(r['checksum'], sid)

    def order(url):
        seen = []
        for m in re.findall(r'/thumb/(\d+)', c.get(url).text):
            if int(m) not in seen:
                seen.append(int(m))
        return seen

    assert order(f'/sets/{sid}?sort=nsfw&order=desc') == [ids[1], ids[0], ids[2]]   # unscanned always last
    assert order(f'/sets/{sid}?sort=nsfw&order=asc') == [ids[0], ids[1], ids[2]]
    html = c.get(f'/sets/{sid}?sort=nsfw').text
    assert '<option value="nsfw" selected>NSFW score</option>' in html and 'Highest first' in html
    assert 'value="nsfw"' in c.get('/search?f=nsfw:0.1&sort=nsfw').text   # search results offer it too
    assert 'value="nsfw"' not in c.get('/videos').text             # videos aren't scanned
    # changing the sort keeps the active filters (hidden inputs), incl. repeated f= values
    html = c.get('/search?f=nsfw:0.1&f=set:%d&sort=nsfw' % sid).text
    assert 'name="f" value="nsfw:0.1"' in html and 'name="f" value="set:%d"' % sid in html
