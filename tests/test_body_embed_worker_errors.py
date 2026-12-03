"""POST /api/files/{id}/bodies and /body-search: a worker failure while embedding the
crop (HTTP 500 from embed_both_batch, unreachable worker, wrong-model vectors, a crop
the worker could not embed) must surface as a clean 502/503 JSON error, not a bare 500;
a degenerate / non-finite bbox is a 4xx. Also: the worker's dispatch turns a handler that
escapes its own catch into a packed 200 error body instead of an HTTP 500."""
import os
import sys
import tempfile
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

sys.modules.setdefault('cv2', MagicMock())

from media_manager import web, worker_client, worker_protocol, worker_server  # hook-allow: staged
from media_manager.web import create_app  # hook-allow: staged
from PIL import Image


class _Boom:
    def __init__(self, exc):
        self.exc = exc

    def embed_pil_images(self, images):
        raise self.exc


def _setup(tmp):
    os.makedirs(os.path.join(tmp, '.media'), exist_ok=True)
    Image.new('RGB', (200, 300), (10, 20, 30)).save(os.path.join(tmp, 'a.jpg'))
    app = create_app(tmp)
    db = app.state.dbs[0]
    fid = db.upsert_file_path('a.jpg', 'a' * 40, size=100)
    db.conn.commit()
    return app, fid


@pytest.mark.parametrize('exc,status', [
    (RuntimeError("worker request 'embed_both_batch' failed: HTTP 500 'Internal Server Error'"), 502),
    (worker_client.WorkerError('boom'), 502),
    (ValueError('embed_pil_images failed for [(0, "x")]'), 502),
    (worker_client.WorkerUnavailable('down'), 503),
])
@pytest.mark.parametrize('route', ['bodies', 'body-search'])
def test_worker_failure_is_clean_http_error(monkeypatch, exc, status, route):
    with tempfile.TemporaryDirectory() as tmp:
        app, fid = _setup(tmp)
        monkeypatch.setattr(web, '_get_body_embedder', lambda: _Boom(exc))
        r = TestClient(app).post(f'/api/files/{fid}/{route}', json={'bbox': [10, 10, 100, 200]})
        assert r.status_code == status, r.text
        assert r.json()['detail']


@pytest.mark.parametrize('raw', [
    '{"bbox": [0, 0, NaN, 100]}', '{"bbox": [0, 0, Infinity, 100]}',
    '{"bbox": [5, 5, 5, 100]}', '{"bbox": [50, 50, 10, 10]}', '{"bbox": [0, 0, 10, 10]}'])
def test_degenerate_bbox_is_4xx_and_never_embeds(monkeypatch, raw):
    with tempfile.TemporaryDirectory() as tmp:
        app, fid = _setup(tmp)
        monkeypatch.setattr(web, '_get_body_embedder', lambda: _Boom(AssertionError('must not embed')))
        r = TestClient(app).post(f'/api/files/{fid}/bodies', content=raw,
                                 headers={'content-type': 'application/json'})
        assert r.status_code in (400, 422), r.text


def test_worker_dispatch_turns_escaped_handler_exception_into_200(monkeypatch):
    def bad(*a):
        raise KeyError('escaped')
    monkeypatch.setitem(worker_server.HANDLERS, worker_protocol.PATH_EMBED_BOTH_BATCH, bad)
    r = TestClient(worker_server.build_app()).post('/' + worker_protocol.PATH_EMBED_BOTH_BATCH, content=b'')
    assert r.status_code == 200
    assert 'KeyError' in worker_protocol.unpack(r.content)['error']
