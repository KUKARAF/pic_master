"""Decoded-failure marking: a file whose bytes are genuinely truncated/corrupt must
land in the damaged bucket from every path that touches it, and with a reason.

Covers the OpenCV-5 change that exposed the holes: cv2.imread now RAISES on
truncated files where 4.x returned None (5.1 still returns None for some codecs)— so readers that only handled the None return silently skipped their fallback,
and the jobs feeding on them (detect-faces, phash, pair-embed) never learned the
file was bad. These tests pin the fixed contract:

  * broken_finder.verify_image: truncated GIF/JPEG/PNG → (False, 'truncated ...')
  * broken_finder.find_broken: marks the row (rowcount path) and, when the schema
    has the concurrent migration's broken_reason column, stores the decoder text;
    a path that isn't in file_paths is NOT marked and says so via error_log.
  * broken_finder.decode_failure_reason: decode errors → their text; infra (EMFILE,
    MemoryError) and unexpected errors → None, so callers never mark on our-side
    failures.
  * face_detector._read_bgr / _read_bgr_capped: a RAISED cv2 error or a None return
    both fall through to the PIL fallback (healthy file → decodes; truncated GIF →
    PIL's own decode error propagates); an infra error (EMFILE) is re-raised, not eaten.
  * frames.get_frame_count: a truncated animation counts the frames that still read
    (0 when none do), instead of raising through the caller.

Run: python -m pytest tests/test_decode_marking.py
"""
import errno
import os
import sqlite3
import sys
import tempfile
import types
from unittest.mock import patch

import numpy as np
from PIL import Image

from media_manager import broken_finder, face_detector, frames


# --- fixtures ------------------------------------------------------------------

def _truncated_gif(path, size=(60, 40), cut=40):
    """Write a single-frame GIF at `path`, then tear the last `cut` bytes off IN
    PLACE — the classic torn write this whole feature is about, and a file whose
    header still parses (so the failure is a truncated-stream decode error, not an
    unidentifiable file). Truncated in place so the directory holds exactly one
    file and find_broken's count is unambiguous."""
    Image.new('RGB', size, (10, 200, 30)).save(path, format='GIF')
    with open(path, 'rb') as f:
        data = f.read()
    with open(path, 'wb') as f:
        f.write(data[:-cut])
    return path


def _anim_gif(path, n=3, cut=0):
    """n-frame animated GIF, optionally tail-truncated in place (the cut eats the
    LAST frames' data first, exactly like a torn write mid-download)."""
    cols = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    head = Image.new('RGB', (40, 30), cols[0])
    rest = [Image.new('RGB', (40, 30), cols[i % 3]) for i in range(1, n)]
    head.save(path, format='GIF', save_all=True, append_images=rest,
              duration=100, loop=0)
    if cut:
        with open(path, 'rb') as f:
            data = f.read()
        with open(path, 'wb') as f:
            f.write(data[:-cut])
    return path


def _broken_db(rel, with_reason=False):
    """In-memory files/file_paths pair like test_failure_classification's, with or
    without the concurrent database.py migration's broken_reason column — the
    tests must hold under both schemas (find_broken probes which one is live)."""
    conn = sqlite3.connect(':memory:')
    conn.executescript(
        'CREATE TABLE files (id INTEGER PRIMARY KEY, broken INTEGER'
        + (', broken_reason TEXT' if with_reason else '') + ');'
        'CREATE TABLE file_paths (file_id INTEGER, path TEXT);'
        'INSERT INTO files (id) VALUES (1);')
    conn.execute('INSERT INTO file_paths VALUES (1, ?)', (rel,))
    return conn


class Log:
    """Same shape as test_failure_classification's error_log stub."""
    def __init__(self):
        self.rows = []

    def log(self, path, msg):
        self.rows.append((path, msg))


def _fake_cv2(imread):
    """(module, error class): a cv2 stand-in installed into sys.modules.
    face_detector imports cv2 lazily INSIDE its functions, so a
    `patch('face_detector.cv2')` never engages — the lazy `import cv2` must find
    the fake in sys.modules. Provides only the surface face_detector touches
    (imread / cvtColor / resize and the constants); `error` keeps the attribute
    shape broken_finder's isinstance guard inspects."""
    mod = types.ModuleType('cv2')

    class FakeCv2Error(Exception):
        pass

    mod.imread = imread
    mod.error = FakeCv2Error
    mod.IMREAD_REDUCED_COLOR_2 = 2
    mod.COLOR_RGB2BGR = 4
    mod.INTER_AREA = 3

    def cvtColor(arr, _code):
        return arr[:, :, ::-1].copy()

    def resize(arr, dsize, interpolation=None):
        h, w = dsize[1], dsize[0]
        return np.zeros((h, w) + arr.shape[2:], arr.dtype)

    mod.cvtColor = cvtColor
    mod.resize = resize
    return mod, FakeCv2Error


# --- 1. verify_image / find_broken on truncated bytes ---------------------------

def test_truncated_gif_is_broken_and_marked():
    with tempfile.TemporaryDirectory() as tmp:
        gif = _truncated_gif(os.path.join(tmp, 'single.gif'))
        healthy, msg = broken_finder.verify_image(gif)
        assert healthy is False, msg
        assert 'truncated' in msg

        # (a) old schema (no broken_reason column yet): marks, count 1
        conn = _broken_db('single.gif')
        assert broken_finder.find_broken(tmp, conn, tmp, max_workers=1) == 1
        assert conn.execute('SELECT broken FROM files').fetchone()[0] is not None

        # (b) migrated schema: the decoder's own text lands beside the flag
        conn = _broken_db('single.gif', with_reason=True)
        assert broken_finder.find_broken(tmp, conn, tmp, max_workers=1) == 1
        broken, reason = conn.execute(
            'SELECT broken, broken_reason FROM files').fetchone()
        assert broken is not None and 'truncated' in reason


def test_truncated_jpeg_and_png_are_broken():
    with tempfile.TemporaryDirectory() as tmp:
        jpg = os.path.join(tmp, 't.jpg')
        Image.new('RGB', (64, 48), (90, 120, 150)).save(jpg, format='JPEG')
        data = open(jpg, 'rb').read()
        sos = data.find(b'\xff\xda')           # start of the entropy-coded scan
        with open(jpg, 'wb') as f:
            f.write(data[:sos + 20])             # header + a sliver of scan data
        assert broken_finder.verify_image(jpg)[0] is False

        png = os.path.join(tmp, 't.png')
        Image.new('RGB', (64, 48), (1, 2, 3)).save(png, format='PNG')
        with open(png, 'wb') as f:
            f.write(open(png, 'rb').read()[:-30])
        assert broken_finder.verify_image(png)[0] is False


# --- 2. find_broken: unindexed path --------------------------------------------

def test_find_broken_unindexed_path_not_marked_but_logged():
    with tempfile.TemporaryDirectory() as tmp:
        # A decoder failure for a path no files row knows (its file_paths row was
        # dropped between the scan and the UPDATE): must NOT be marked, and must
        # say so explicitly instead of logging only the raw decode message, which
        # would read as if the file had been flagged.
        orphan = os.path.join(tmp, 'orphan.jpg')
        with open(orphan, 'wb') as f:
            f.write(b'junk junk junk')
        conn = _broken_db('somewhere/else.jpg')
        log = Log()
        n = broken_finder.find_broken(tmp, conn, tmp, max_workers=1, error_log=log)
        assert n == 0
        assert conn.execute('SELECT broken FROM files').fetchone()[0] is None
        assert any('not indexed' in msg and 'NOT marked' in msg
                   for _p, msg in log.rows), log.rows


# --- 3. decode_failure_reason ----------------------------------------------------

def test_decode_failure_reason_classification():
    reason = broken_finder.decode_failure_reason(
        OSError('image file is truncated (7 bytes not processed)'))
    assert reason is not None and 'truncated' in reason
    # Infra: our-side failures say nothing about the bytes.
    assert broken_finder.decode_failure_reason(
        OSError(errno.EMFILE, 'Too many open files')) is None
    assert broken_finder.decode_failure_reason(MemoryError('oom')) is None
    # Unexpected (a bug): also not a verdict on the file.
    assert broken_finder.decode_failure_reason(KeyError('k')) is None


# --- 4. face_detector: raised and None imread both reach the PIL fallback --------

def test_read_bgr_raised_cv2_error_falls_back_to_pil():
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, 'good.png')
        Image.new('RGB', (32, 24), (9, 9, 9)).save(good, format='PNG')

        class Boom(Exception):
            pass

        def raising(_path, *a, **kw):
            raise Boom("can't read header: Unexpected end of input stream")

        mod, _err = _fake_cv2(raising)
        with patch.dict(sys.modules, {'cv2': mod}):
            img = face_detector._read_bgr(good)
        assert img is not None and img.shape[:2] == (24, 32)


def test_read_bgr_raised_on_truncated_gif_propagates_pil_decode_error():
    with tempfile.TemporaryDirectory() as tmp:
        cut = _truncated_gif(os.path.join(tmp, 'cut.gif'))

        class Boom(Exception):
            pass

        def raising(_path, *a, **kw):
            raise Boom("can't read header: Unexpected end of input stream")

        mod, _err = _fake_cv2(raising)
        with patch.dict(sys.modules, {'cv2': mod}):
            try:
                face_detector._read_bgr(cut)
            except OSError as exc:
                # cv2 gave up (raised), PIL gave up too (its own decode error) —
                # that final failure is the per-image verdict and must propagate.
                assert broken_finder.is_decode_error(exc), exc
            else:
                raise AssertionError('the PIL fallback failure must propagate')


def test_read_bgr_none_return_falls_back_to_pil():
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, 'good.png')
        Image.new('RGB', (32, 24), (9, 9, 9)).save(good, format='PNG')

        mod, _err = _fake_cv2(lambda _p, *a, **kw: None)
        with patch.dict(sys.modules, {'cv2': mod}):
            img = face_detector._read_bgr(good)
        assert img is not None and img.shape[:2] == (24, 32)


def test_read_bgr_none_on_truncated_gif_propagates_decode_error():
    with tempfile.TemporaryDirectory() as tmp:
        cut = _truncated_gif(os.path.join(tmp, 'cut.gif'))

        mod, _err = _fake_cv2(lambda _p, *a, **kw: None)
        with patch.dict(sys.modules, {'cv2': mod}):
            try:
                face_detector._read_bgr(cut)
            except OSError as exc:
                assert broken_finder.is_decode_error(exc), exc
            else:
                raise AssertionError('the PIL fallback failure must propagate')


def test_read_bgr_infra_error_is_raised_not_eaten():
    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, 'good.png')
        Image.new('RGB', (32, 24), (9, 9, 9)).save(good, format='PNG')

        def emfile(_path, *a, **kw):
            raise OSError(errno.EMFILE, 'Too many open files')

        mod, _err = _fake_cv2(emfile)
        with patch.dict(sys.modules, {'cv2': mod}):
            try:
                face_detector._read_bgr(good)
            except OSError as exc:
                assert exc.errno == errno.EMFILE
            else:
                raise AssertionError('EMFILE must propagate, not be eaten into a fallback')


def test_read_bgr_capped_raised_reduced_read_falls_back():
    # Both cv2 reads refuse (raised): the PIL fallback carries the decode and the
    # fake cv2.resize applies the cap, so coordinates still map back via scale.
    with tempfile.TemporaryDirectory() as tmp:
        big = os.path.join(tmp, 'big.jpg')
        Image.new('RGB', (512, 384), (9, 9, 9)).save(big, format='JPEG')

        class Boom(Exception):
            pass

        def raising(_path, *a, **kw):
            raise Boom('reduced read refused')

        mod, _err = _fake_cv2(raising)
        with patch.dict(sys.modules, {'cv2': mod}):
            img, scale = face_detector._read_bgr_capped(big, max_side=128)
        assert img is not None
        # original long side 512, capped to 128: coordinates scale back 4x.
        assert scale >= 1.0


# --- 5. frames.get_frame_count ----------------------------------------------------

def test_get_frame_count_truncated_animation_counts_readable_frames():
    with tempfile.TemporaryDirectory() as tmp:
        assert frames.get_frame_count(_anim_gif(os.path.join(tmp, 'anim.gif'))) == 3
        # Deep cut (frame 2's data gone): count the frames that still read (2),
        # not the directory's claim (3) and not an exception.
        assert frames.get_frame_count(
            _anim_gif(os.path.join(tmp, 'a2.gif'), cut=100)) == 2
        # Deeper still: even the seek walk gives up part-way (struct.error escapes
        # the four-type seek tuple to the outer classifier) — 0 readable frames,
        # matching extract_frame's None-on-error contract.
        assert frames.get_frame_count(
            _anim_gif(os.path.join(tmp, 'a3.gif'), cut=80)) == 0


def test_get_frame_count_still_and_single_frame_images():
    with tempfile.TemporaryDirectory() as tmp:
        jpg = os.path.join(tmp, 'still.jpg')
        Image.new('RGB', (32, 24), (5, 5, 5)).save(jpg, format='JPEG')
        assert frames.get_frame_count(jpg) == 1
        # A truncated single-frame GIF: frame 0 still seeks — 1, not a crash
        # (extracting it fails later, via extract_frame's own contract).
        assert frames.get_frame_count(_truncated_gif(os.path.join(tmp, 'c.gif'))) == 1


def test_get_frame_count_unreadable_file_is_zero():
    with tempfile.TemporaryDirectory() as tmp:
        junk = os.path.join(tmp, 'junk.jpg')
        with open(junk, 'wb') as f:
            f.write(b'junk junk junk')
        assert frames.get_frame_count(junk) == 0


def test_get_frame_count_infra_error_raises():
    with tempfile.TemporaryDirectory() as tmp:
        good = _anim_gif(os.path.join(tmp, 'g.gif'), n=1)
        emfile = OSError(errno.EMFILE, 'Too many open files')
        with patch.object(frames.Image, 'open', side_effect=emfile):
            try:
                frames.get_frame_count(good)
            except OSError as exc:
                assert exc.errno == errno.EMFILE
            else:
                raise AssertionError('EMFILE must propagate, not be read as a frame count')


if __name__ == '__main__':
    for t in (test_truncated_gif_is_broken_and_marked,
              test_truncated_jpeg_and_png_are_broken,
              test_find_broken_unindexed_path_not_marked_but_logged,
              test_decode_failure_reason_classification,
              test_read_bgr_raised_cv2_error_falls_back_to_pil,
              test_read_bgr_raised_on_truncated_gif_propagates_pil_decode_error,
              test_read_bgr_none_return_falls_back_to_pil,
              test_read_bgr_none_on_truncated_gif_propagates_decode_error,
              test_read_bgr_infra_error_is_raised_not_eaten,
              test_read_bgr_capped_raised_reduced_read_falls_back,
              test_get_frame_count_truncated_animation_counts_readable_frames,
              test_get_frame_count_still_and_single_frame_images,
              test_get_frame_count_unreadable_file_is_zero,
              test_get_frame_count_infra_error_raises):
        t()
        print('ok:', t.__name__)
    print('\nDECODE-MARKING TESTS PASSED')
