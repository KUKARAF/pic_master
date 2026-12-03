"""Worker status polling: the uvicorn access-log filter for successful
/api/worker/status lines, and the TTL cache behind WorkerClient.is_available()
(which the endpoint calls on every poll)."""
import logging

from media_manager import web, worker_client


def _access_record(path, status):
    # uvicorn.access args: (client_addr, method, full_path, http_version, status_code)
    return logging.LogRecord(
        'uvicorn.access', logging.INFO, __file__, 1,
        '%s - "%s %s HTTP/%s" %d', ('127.0.0.1:1', 'GET', path, '1.1', status), None)


def test_filter_drops_successful_worker_status_polls():
    f = web.WorkerStatusAccessFilter()
    assert f.filter(_access_record('/api/worker/status', 200)) is False
    assert f.filter(_access_record('/api/worker/status?x=1', 200)) is False


def test_filter_keeps_non_200_worker_status_and_other_paths():
    f = web.WorkerStatusAccessFilter()
    assert f.filter(_access_record('/api/worker/status', 500)) is True
    assert f.filter(_access_record('/api/worker/status', 404)) is True
    assert f.filter(_access_record('/api/photos', 200)) is True
    assert f.filter(_access_record('/api/worker/statusx', 200)) is True


def test_filter_keeps_records_with_unexpected_args_shape():
    f = web.WorkerStatusAccessFilter()
    rec = logging.LogRecord('uvicorn.access', logging.INFO, __file__, 1, 'plain', None, None)
    assert f.filter(rec) is True


def test_install_is_idempotent():
    logger = logging.getLogger('uvicorn.access')
    before = list(logger.filters)
    try:
        for f in list(logger.filters):
            if isinstance(f, web.WorkerStatusAccessFilter):
                logger.removeFilter(f)
        web._install_worker_status_access_filter()
        web._install_worker_status_access_filter()
        installed = [f for f in logger.filters if isinstance(f, web.WorkerStatusAccessFilter)]
        assert len(installed) == 1
    finally:
        for f in list(logger.filters):
            logger.removeFilter(f)
        for f in before:
            logger.addFilter(f)


def test_is_available_is_ttl_cached(monkeypatch):
    c = worker_client.WorkerClient('/nonexistent')
    monkeypatch.setattr(c, '_load_cfg', lambda: {'enabled': True, 'address': 'http://x:1'})
    monkeypatch.setattr(c, '_ensure_session', lambda: None)
    calls = []

    def fake_request(path, payload, **kw):
        calls.append(path)
        return {'ok': True}

    monkeypatch.setattr(c, 'request', fake_request)
    assert c.is_available() is True
    assert c.is_available() is True
    assert len(calls) == 1  # second call served from the TTL cache
