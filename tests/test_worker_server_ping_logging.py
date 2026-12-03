"""Successful ping replies are not logged (the web app pings constantly); every
other op and every failing ping still log."""
import pytest

from media_manager import worker_server, worker_protocol


@pytest.fixture
def fake_models(monkeypatch):
    monkeypatch.setattr(worker_server.models, 'loaded_model_ids',
                        lambda: ['insightface-buffalo_l'])


def test_successful_ping_logs_nothing(fake_models, capsys):
    packed = worker_server.handle_ping('ping', b'', None, None, None, None)
    out = capsys.readouterr().out
    assert out == ''
    resp = worker_protocol.unpack(packed)
    assert resp['ok'] is True
    assert resp['models'] == ['insightface-buffalo_l']


def test_other_op_success_still_logs(capsys):
    worker_server._log_handled_ok('detect_faces', '(f.jpg) -> 2 faces')
    assert 'handled detect_faces (f.jpg) -> 2 faces' in capsys.readouterr().out


def test_failing_ping_still_logs(monkeypatch, capsys):
    def boom():
        raise RuntimeError('models unavailable')
    monkeypatch.setattr(worker_server.models, 'loaded_model_ids', boom)

    packed = worker_server.handle_ping('ping', b'', None, None, None, None)
    captured = capsys.readouterr()
    assert 'ERROR models unavailable' in captured.out
    resp = worker_protocol.unpack(packed)
    assert resp['ok'] is False
    assert 'models unavailable' in resp['error']
