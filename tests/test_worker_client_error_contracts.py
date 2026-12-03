"""RemoteAgeEstimator / RemoteYOLODetector must uphold the error contract their
docstrings promise (RuntimeError, or a never-raises per-item error) even when
the underlying transport fails outright (WorkerError/WorkerUnavailable from a
non-200 response, timeout, or unreachable worker) -- not just when the worker
replies 200 with a packed {'error': ...}. Before this fix, a transport failure
leaked the raw WorkerError/WorkerUnavailable straight past callers that only
catch RuntimeError (e.g. web.py's api_estimate_age), turning a clean 500 with
a useful detail into an unhandled-exception 500 with none.
"""
import os
import tempfile

import pytest

from media_manager.worker_client import (
    RemoteAgeEstimator, RemoteYOLODetector, WorkerError, WorkerUnavailable,
)


class _BoomClient:
    """Fakes WorkerClient: .record is a no-op, .request always raises."""
    def __init__(self, exc):
        self._exc = exc

    def record(self, *a, **k):
        pass

    def request(self, *a, **k):
        raise self._exc


@pytest.mark.parametrize('exc', [
    WorkerError("worker request 'estimate_age' failed: HTTP 500 'Internal Server Error'"),
    WorkerUnavailable("cannot reach worker"),
])
def test_age_estimator_wraps_transport_errors_as_runtime_error(tmp_path, exc):
    img = tmp_path / 'f.jpg'
    img.write_bytes(b'\xff\xd8\xff\xe0fake')
    est = RemoteAgeEstimator(_BoomClient(exc))
    with pytest.raises(RuntimeError):
        est.estimate(str(img), faces=[{'ref': 'auto:1', 'bbox': [0, 0, 1, 1]}])


@pytest.mark.parametrize('exc', [
    WorkerError("worker request 'detect_objects' failed: HTTP 500 'Internal Server Error'"),
    WorkerUnavailable("cannot reach worker"),
])
def test_yolo_detector_never_raises_folds_transport_error_per_item(tmp_path, exc):
    img = tmp_path / 'f.jpg'
    img.write_bytes(b'\xff\xd8\xff\xe0fake')
    det = RemoteYOLODetector(_BoomClient(exc))
    results = det.detect_images([str(img)])
    assert len(results) == 1
    path, detections, error = results[0]
    assert path == str(img)
    assert detections == []
    assert error is not None and str(exc) in error


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
