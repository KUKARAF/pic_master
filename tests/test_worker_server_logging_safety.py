"""worker_server._log_handler_error: every request handler is documented
(build_app) to always return HTTP 200 with a packed error body, even on an
internal exception. That invariant used to be silently broken whenever
logging the exception (traceback.print_exc() / print(..., flush=True))
itself raised -- e.g. a closed stdout/stderr pipe (BrokenPipeError) -- since
that second exception happened inside the handler's own `except` suite and so
was never caught by it, escaping all the way out as an unhandled 500 with no
useful detail. _log_handler_error must swallow a logging failure instead of
letting it replace the real error.
"""
import builtins

import pytest

from media_manager import worker_server, worker_protocol


def test_log_handler_error_swallows_a_print_failure(monkeypatch, capsys):
    real_print = builtins.print

    def boom_print(*a, **k):
        raise BrokenPipeError('simulated closed stdout')

    monkeypatch.setattr(builtins, 'print', boom_print)
    # Must not raise, even though every print() call it makes fails.
    worker_server._log_handler_error('some-op (f.jpg)', RuntimeError('original failure'))
    monkeypatch.setattr(builtins, 'print', real_print)


def test_handle_ping_still_returns_200_body_when_logging_is_broken(monkeypatch):
    def boom():
        raise RuntimeError('models unavailable')
    monkeypatch.setattr(worker_server.models, 'loaded_model_ids', boom)

    def boom_print(*a, **k):
        raise BrokenPipeError('simulated closed stdout')
    monkeypatch.setattr(builtins, 'print', boom_print)

    packed = worker_server.handle_ping('ping', b'', None, None, None, None)
    resp = worker_protocol.unpack(packed)
    assert resp['ok'] is False
    assert 'models unavailable' in resp['error']


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
