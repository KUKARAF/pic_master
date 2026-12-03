"""Job-path decode marking: a per-image decode failure in the three bulk jobs
(detect-faces, phash, pair-embed) must mark the file damaged WITH its reason
persisted to files.broken_reason — and an infra/our-side failure must not.

Why these three: they were the last log-only holes in the "only decoder evidence
marks damaged" doctrine. The /thumb route marks via _mark_decode_failure and
broken_finder marks during its scan, but these job loops swallowed the per-image
error into errors.log + failed++ (detect-faces) / a bare `return False` (phash) /
`pair is None` (the pair-embed writer) and the file was never flagged, so the
next job re-picked it forever (the bug that started this: a truncated GIF that
cv2 and PIL both refused, seen in every scan, never in the Damaged bucket).

Classification here is string-based — face_detector.detect_faces returns
(path, faces, str(exc)) and the embed path's failed=[(path, msg)] carry only the
text of the exception, so web._decode_error_text recognises the decoder's own
signatures ('image file is truncated', 'cannot identify image file', …) while
excluding infra ones (Errno 24 EMFILE, ENOSPC, MemoryError, a vanished file).
Exception-typed sites (phash's _make_thumbnail) are already classified upstream.

Run: python -m pytest tests/test_job_marking.py   (or standalone)
"""
import errno
import os
import tempfile
import time
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from media_manager import web as webmod
from media_manager.web import create_app


def _app(tmp):
    os.makedirs(os.path.join(tmp, '.media'), exist_ok=True)
    app = create_app(tmp)
    db, errors, manual = app.state.dbs
    return app, db, errors, manual, TestClient(app)


def _add_file(tmp, db, name, data=None):
    """A file row whose bytes exist on disk: a real 64x48 JPEG unless `data`."""
    path = os.path.join(tmp, name)
    if data is None:
        Image.new('RGB', (64, 48), (90, 120, 150)).save(path, format='JPEG')
    else:
        with open(path, 'wb') as f:
            f.write(data)
    cs = (name.replace('.', '') * 40)[:40]
    fid = db.upsert_file_path(name, cs, size=os.path.getsize(path))
    db.conn.commit()
    return fid, cs


def _truncated_gif(path, size=(60, 40), cut=40):
    """A single-frame GIF torn in place (last `cut` bytes gone) — the header still
    parses, so the failure is a truncated-stream decode error, the case that
    started this feature. Returns the path."""
    Image.new('RGB', size, (10, 200, 30)).save(path, format='GIF')
    with open(path, 'rb') as f:
        data = f.read()
    with open(path, 'wb') as f:
        f.write(data[:-cut])
    return path


def _add_truncated_gif(tmp, db, name='torn.gif'):
    """A file row for genuinely truncated GIF bytes (the real fixture, unlike
    _add_file which writes a healthy JPEG) — the per-image error the real
    detector returns for these is PIL's truncation text."""
    path = _truncated_gif(os.path.join(tmp, name))
    cs = (name.replace('.', '') * 40)[:40]
    fid = db.upsert_file_path(name, cs, size=os.path.getsize(path))
    db.conn.commit()
    return fid, cs


def _wait(client, url):
    for _ in range(400):
        st = client.get(url).json()
        if not st['running']:
            return st
        time.sleep(0.05)
    raise AssertionError(f'{url} never finished')


def _broken(db, fid):
    row = db.get_file_by_id(fid)
    return row['broken'], row['broken_reason']


def _msgs(errors):
    return [r[1] for r in errors.conn.execute('SELECT path, message FROM errors').fetchall()]


# --- 0. the string classifier itself -----------------------------------------------

def test_decode_error_text_signatures():
    # Decoder verdicts (the text PIL / OpenCV 5 actually emit for bad bytes).
    for txt in ('image file is truncated (43 bytes not processed)',
                "cannot identify image file '<tmp>/bad.jpg'",
                'OSError: image file is truncated',
                'broken data stream when reading image file',
                'Truncated File Read',
                'Premature end of JPEG file',
                "cv2.error: can't read header: Unexpected end of input stream",
                'Decompressed Data Too Large'):
        assert webmod._decode_error_text(txt) == txt, txt
    # Infra (ours): never a verdict on the bytes.
    for txt in ('OSError: [Errno 24] Too many open files',
                'OSError: [Errno 13] Permission denied',
                'cannot read file: No such file or directory',
                'OSError: [Errno 28] No space left on device',
                'OSError: [Errno 5] Input/output error',
                'MemoryError'):
        assert webmod._decode_error_text(txt) is None, txt
    # Infra beats decode: an errno text never marks even if a decoder word appears.
    assert webmod._decode_error_text(
        'OSError: [Errno 24] Too many open files while reading image file is truncated') is None
    # Unknown / our-side text (a bug, a transport message, a model complaint).
    for txt in ('cannot decode', 'cv2.imread returned None', 'no embedding returned',
                'unsupported extension', 'boom: no GPU', 'failed to allocate memory',
                'CUDA error: out of memory'):
        assert webmod._decode_error_text(txt) is None, txt
    assert webmod._decode_error_text(None) is None and webmod._decode_error_text('') is None


# --- 1. detect-faces job ------------------------------------------------------------

class _FakeDetector:
    """The minimal detector surface _process_detect_faces touches: model_id,
    batch_size (getattr default), detect_faces -> [(abs_path, faces, error)].
    Errors are injected per basename, verbatim, as the real one returns str(exc)."""

    _model_name = 'fake'

    def __init__(self, errors, batch_size=8):
        self._errors = dict(errors)     # {basename: error text or None}
        self.batch_size = batch_size
        self.face_timing = None
        self.flight = None

    @staticmethod
    def model_id(_name):
        return 'fake'

    def detect_faces(self, paths):
        out = []
        for p in paths:
            err = self._errors.get(os.path.basename(p))
            out.append((p, [], err) if err else (p, [], None))
        return out


def test_detect_faces_job_marks_truncated_gif():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, errors, _manual, client = _app(tmp)
        fid, _cs = _add_truncated_gif(tmp, db)
        # The per-image error the real detector returns for these bytes: PIL's own
        # truncation text (cv2 gave up first, the PIL fallback gave up second).
        det = _FakeDetector({'torn.gif': 'image file is truncated (43 bytes not processed)'})
        with patch.object(webmod, '_get_face_detector', lambda: det):
            assert client.post('/api/detect-faces/start').json()['started'] is True
            st = _wait(client, '/api/detect-faces/status')
        assert st['error'] is None and st['done'] == 1, st
        broken, reason = _broken(db, fid)
        assert broken is not None, 'truncated GIF never marked by detect-faces'
        assert reason is not None and reason.startswith('detect-faces: '), reason
        assert 'truncated' in reason, reason
        # And the human-visible log line, not just the raw error.
        assert any('detect-faces → marked damaged' in m and 'truncated' in m
                   for m in _msgs(errors)), _msgs(errors)


def test_detect_faces_job_infra_error_stays_log_only():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, errors, _manual, client = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'ok.jpg')
        det = _FakeDetector({'ok.jpg': 'OSError: [Errno 24] Too many open files'})
        with patch.object(webmod, '_get_face_detector', lambda: det):
            assert client.post('/api/detect-faces/start').json()['started'] is True
            st = _wait(client, '/api/detect-faces/status')
        assert st['error'] is None
        broken, reason = _broken(db, fid)
        assert broken is None, 'EMFILE must not mark a healthy file damaged'
        # Logged as the failure it is (retried next run), just never marked.
        assert any('Too many open files' in m for m in _msgs(errors))
        assert not any('marked damaged' in m for m in _msgs(errors))


def test_detect_faces_job_unknown_error_stays_log_only():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, errors, _manual, client = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'ok.jpg')
        # A non-decoder, non-infra per-image error (a bug or a model complaint):
        # doctrine says no verdict on the bytes, so no mark.
        det = _FakeDetector({'ok.jpg': 'cv2.imread returned None'})
        with patch.object(webmod, '_get_face_detector', lambda: det):
            client.post('/api/detect-faces/start')
            st = _wait(client, '/api/detect-faces/status')
        assert st['error'] is None
        assert _broken(db, fid) == (None, None)
        assert not any('marked damaged' in m for m in _msgs(errors))


# --- 2. phash job -------------------------------------------------------------------

def test_phash_job_marks_corrupt_source():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, errors, _manual, client = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'bad.jpg', data=b'junk junk junk')
        assert client.post('/api/phash/start').json()['started'] is True
        st = _wait(client, '/api/phash/status')
        assert st['error'] is None and st['done'] == 1, st
        broken, reason = _broken(db, fid)
        assert broken is not None, 'corrupt source never marked by the phash job'
        assert reason is not None and 'cannot identify image file' in reason, reason
        assert any('phash → marked damaged' in m for m in _msgs(errors))


def test_phash_job_save_failure_does_not_mark():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, errors, _manual, client = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'good.jpg')

        def full_disk(img, dst, quality):
            raise OSError(errno.ENOSPC, 'No space left on device')

        with patch.object(webmod, '_save_jpeg_atomic', full_disk):
            assert client.post('/api/phash/start').json()['started'] is True
            st = _wait(client, '/api/phash/status')
        assert st['error'] is None
        broken, reason = _broken(db, fid)
        assert broken is None, 'ENOSPC while saving a thumbnail must not mark the source'
        assert reason is None
        assert not any('marked damaged' in m for m in _msgs(errors))
        # Nothing was marked, so the file stays a phash candidate for a retry once
        # the disk recovers — /api/phash/status has no 'failed' key (running/done/
        # total/error/pending), the file shows up as still pending, and a second
        # run retries it for real (the retryable-our-side-failure doctrine).
        assert st['pending'] == 1, st
        assert client.post('/api/phash/start').json()['started'] is True
        st2 = _wait(client, '/api/phash/status')
        assert st2['error'] is None, st2
        assert _broken(db, fid) == (None, None), 'retry must still not mark the file'


# --- 3. pair-embed job --------------------------------------------------------------

_DIM = 6


def _fake_embed_env(monkeypatch, errors_for):
    """The pair-embed local path with _local_embed_shared faked to fail
    `errors_for` basenames with `msg` (the embed pipeline's failed=[(path, msg)]),
    everything else embedded successfully. Mirrors test_siglip_dino_web's env."""

    class FakeEmb:
        def __init__(self, which):
            self.which = which
            self.batch_size = 4
            self.workers = 1

        def model_id(self):
            return f'fake-{self.which}/v1'

    def fake_shared(embs, paths, stats=None):
        sig, dino, failed = [], [], []
        for p in paths:
            if os.path.basename(p) in errors_for:
                failed.append((p, errors_for[os.path.basename(p)]))
                continue
            v = np.zeros(_DIM, dtype=np.float32)
            v[hash(os.path.basename(p)) % _DIM] = 1.0
            sig.append(v)
            dino.append(v)
        return [np.array(sig), np.array(dino)], failed

    monkeypatch.setattr(webmod, '_worker_client', None)
    monkeypatch.setattr(webmod, '_get_siglip_embedder', lambda: FakeEmb('siglip'))
    monkeypatch.setattr(webmod, '_get_dino_embedder', lambda: FakeEmb('dino'))
    monkeypatch.setattr(webmod, '_local_embed_shared', fake_shared)
    # /api/siglip-dino/status calls _ml_device_label() -> compute.accelerator_label(),
    # which imports torch — not installed in this environment (a pre-existing gap:
    # tests/test_siglip_dino_web.py fails on it at HEAD too, untouched by our diff).
    # The label is display-only; pin it so polling the job stays about the job.
    monkeypatch.setattr(webmod, '_ml_device_label', lambda: 'cpu')
    # The status endpoint's pending probe lazily imports media_manager.embedders
    # (torch is not installed here): give it a fake module with static model ids.
    import sys
    import types
    fake_mod = types.ModuleType('media_manager.embedders')
    fake_mod.SigLIP2Embedder = type('S', (), {'model_id': staticmethod(lambda: 'fake-siglip/v1')})
    fake_mod.DINOv2Embedder = type('D', (), {'model_id': staticmethod(lambda: 'fake-dino/v1')})
    monkeypatch.setitem(sys.modules, 'media_manager.embedders', fake_mod)


def test_pair_embed_job_marks_decode_failure(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        _fake_embed_env(monkeypatch, {'torn.jpg': 'image file is truncated (5 bytes not processed)'})
        _app_, db, errors, _manual, client = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'torn.jpg')
        assert client.post('/api/siglip-dino/start').json()['started'] is True
        st = _wait(client, '/api/siglip-dino/status')
        assert st['error'] is None and st['failed'] == 1, st
        broken, reason = _broken(db, fid)
        assert broken is not None, 'decode-failed image never marked by the pair-embed job'
        assert reason is not None and reason.startswith('siglip+dino: '), reason
        assert 'truncated' in reason, reason
        assert any('siglip+dino → marked damaged' in m and 'truncated' in m
                   for m in _msgs(errors)), _msgs(errors)


def test_pair_embed_job_infra_error_stays_log_only(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        _fake_embed_env(monkeypatch, {'ok.jpg': 'OSError: [Errno 24] Too many open files'})
        _app_, db, errors, _manual, client = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'ok.jpg')
        assert client.post('/api/siglip-dino/start').json()['started'] is True
        st = _wait(client, '/api/siglip-dino/status')
        assert st['error'] is None and st['failed'] == 1, st
        assert _broken(db, fid) == (None, None), 'EMFILE must not mark the file'
        assert any('Too many open files' in m for m in _msgs(errors))
        assert not any('marked damaged' in m for m in _msgs(errors))


def test_pair_embed_job_unknown_error_stays_log_only(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        # The embed pipeline's own catch-all for a file it couldn't hand to the
        # models: not a decoder verdict, never a mark.
        _fake_embed_env(monkeypatch, {'ok.jpg': 'cannot decode'})
        _app_, db, errors, _manual, client = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'ok.jpg')
        client.post('/api/siglip-dino/start')
        st = _wait(client, '/api/siglip-dino/status')
        assert st['error'] is None and st['failed'] == 1, st
        assert _broken(db, fid) == (None, None)
        assert not any('marked damaged' in m for m in _msgs(errors))


# --- 4. /api/broken shows the job-marked reason --------------------------------------

def test_api_broken_after_job_mark():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, errors, _manual, client = _app(tmp)
        fid, _cs = _add_truncated_gif(tmp, db)
        det = _FakeDetector({'torn.gif': 'image file is truncated (43 bytes not processed)'})
        with patch.object(webmod, '_get_face_detector', lambda: det):
            assert client.post('/api/detect-faces/start').json()['started'] is True
            _wait(client, '/api/detect-faces/status')
        items = client.get('/api/broken').json()['items']
        assert len(items) == 1
        assert items[0]['file_id'] == fid
        # The Damaged card's reason is the decoder's own text, prefixed by the
        # job that produced it.
        assert items[0]['reason'] == db.get_file_by_id(fid)['broken_reason']
        assert items[0]['reason'].startswith('detect-faces: ')
        assert 'truncated' in items[0]['reason']


def run():
    test_decode_error_text_signatures()
    test_detect_faces_job_marks_truncated_gif()
    test_detect_faces_job_infra_error_stays_log_only()
    test_detect_faces_job_unknown_error_stays_log_only()
    test_phash_job_marks_corrupt_source()
    test_phash_job_save_failure_does_not_mark()
    test_pair_embed_job_marks_decode_failure()
    test_pair_embed_job_infra_error_stays_log_only()
    test_pair_embed_job_unknown_error_stays_log_only()
    test_api_broken_after_job_mark()
    print('OK  all three job paths mark decode failures with reasons; infra stays log-only')
    print('ALL ASSERTIONS PASSED')


if __name__ == '__main__':
    run()
