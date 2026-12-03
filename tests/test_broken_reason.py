"""files.broken_reason: the WHY of a damaged flag, persisted next to the flag.

Until now files.broken was a bare unix timestamp; the reason text lived only in
.media/error.db keyed by path, which loses track the moment a path is moved,
renamed or repointed to another copy. This file pins the new contract:

  * mark_broken(reason=...) persists the text; get_broken_files returns it and
    /api/broken exposes it for the trash Damaged cards.
  * COALESCE semantics: re-marking WITHOUT a reason keeps the old one (a bare
    re-mark must not erase the only explanation we have), a mark WITH a reason
    replaces it (the new decode is the freshest evidence).
  * clear_broken un-flags AND clears the reason — leaving the old text behind
    would describe a decode that no longer fails.
  * the /thumb flow on a genuinely corrupt source routes the decoder's own
    message into broken_reason via _mark_decode_failure.

Run: python -m pytest tests/test_broken_reason.py   (or standalone)
"""
import os
import tempfile
import time

from fastapi.testclient import TestClient
from PIL import Image

from media_manager.web import create_app


def _app(tmp):
    os.makedirs(os.path.join(tmp, '.media'), exist_ok=True)
    app = create_app(tmp)
    db, errors, manual = app.state.dbs
    return app, db, manual, TestClient(app)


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


def _wait_recheck(client):
    for _ in range(200):
        s = client.get('/api/broken/recheck/status').json()
        if not s['running']:
            return s
        time.sleep(0.05)
    raise AssertionError('recheck never finished')


# --- 1. mark_broken reason semantics ---------------------------------------------

def test_mark_broken_with_reason_persists():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, _m, _c = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'a.jpg')
        db.mark_broken(fid, reason='cannot identify image file')
        row = db.get_file_by_id(fid)
        assert row['broken'] is not None
        assert row['broken_reason'] == 'cannot identify image file'

        # get_broken_files exposes it (4th column, dict-keyed so callers are safe).
        rows = db.get_broken_files()
        assert len(rows) == 1
        assert rows[0]['broken_reason'] == 'cannot identify image file'


def test_remark_without_reason_keeps_old_reason():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, _m, _c = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'a.jpg')
        db.mark_broken(fid, reason='cannot identify image file')
        # A caller that re-flags without text (broken_finder's reasonless mark,
        # legacy call sites) must not erase the one explanation we have.
        db.mark_broken(fid)
        assert db.get_file_by_id(fid)['broken_reason'] == 'cannot identify image file'

        # ...while a mark WITH a reason replaces it: the new decode is fresher.
        db.mark_broken(fid, reason='OSError: image file is truncated')
        assert db.get_file_by_id(fid)['broken_reason'] == 'OSError: image file is truncated'


def test_set_broken_reason_replaces_without_touching_flag():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, _m, _c = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'a.jpg')
        db.mark_broken(fid, reason='old decoder message')
        when = db.get_file_by_id(fid)['broken']
        # The recheck job's "still broken" path: refresh the text, keep the flag.
        db.set_broken_reason(fid, 'fresh verify message')
        row = db.get_file_by_id(fid)
        assert row['broken_reason'] == 'fresh verify message'
        assert row['broken'] == when


# --- 2. clear_broken ---------------------------------------------------------------

def test_clear_broken_clears_reason():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, _m, _c = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'a.jpg')
        db.mark_broken(fid, reason='cannot identify image file')
        db.clear_broken(['a.jpg'])
        row = db.get_file_by_id(fid)
        assert row['broken'] is None
        # The text describes a decode that no longer fails — it goes with the flag.
        assert row['broken_reason'] is None
        assert db.get_broken_files() == []


# --- 3. /api/broken ----------------------------------------------------------------

def test_api_broken_includes_reason():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, _m, client = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'a.jpg')
        db.mark_broken(fid, reason='cannot identify image file')
        items = client.get('/api/broken').json()['items']
        assert len(items) == 1
        assert items[0]['file_id'] == fid
        assert items[0]['reason'] == 'cannot identify image file'


# --- 4. the /thumb flow on a corrupt source ----------------------------------------

def test_thumb_decode_failure_persists_reason():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, _m, client = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'bad.jpg', data=b'not an image')
        assert client.get('/thumb/%d' % fid).status_code == 200
        row = db.get_file_by_id(fid)
        assert row['broken'] is not None, 'corrupt source was not flagged'
        # The decoder's own message (PIL's, after the cv2 fallback also fails),
        # routed through _mark_decode_failure.
        assert row['broken_reason'] is not None
        assert 'image' in row['broken_reason'].lower(), row['broken_reason']
        # And surfaced the same way to API consumers.
        items = client.get('/api/broken').json()['items']
        assert items[0]['reason'] == row['broken_reason']


# --- 5. recheck: clear goes with the flag -------------------------------------------

def test_recheck_clears_reason_with_flag():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, _m, client = _app(tmp)
        # A healthy JPEG flagged "damaged" before this change: recheck must clear
        # the flag AND the now-stale reason (or a later reasonless mark_broken
        # would resurrect the stale text via COALESCE).
        fid, _cs = _add_file(tmp, db, 'good.jpg')
        db.mark_broken(fid, reason='stale decode message from an older run')
        assert client.post('/api/broken/recheck/start').json()['started'] is True
        s = _wait_recheck(client)
        assert s['error'] is None and s['cleared'] == 1, s
        row = db.get_file_by_id(fid)
        assert row['broken'] is None
        assert row['broken_reason'] is None


def test_remark_after_clear_does_not_resurrect_old_reason():
    with tempfile.TemporaryDirectory() as tmp:
        _app_, db, _m, _c = _app(tmp)
        fid, _cs = _add_file(tmp, db, 'a.jpg')
        db.mark_broken(fid, reason='first failure')
        db.clear_broken(['a.jpg'])
        # Re-flagged later without a reason: NULL from the clear must NOT fall
        # back to the pre-clear text (COALESCE keeps NULL, it doesn't remember).
        db.mark_broken(fid)
        row = db.get_file_by_id(fid)
        assert row['broken'] is not None
        assert row['broken_reason'] is None


def run():
    test_mark_broken_with_reason_persists()
    test_remark_without_reason_keeps_old_reason()
    test_set_broken_reason_replaces_without_touching_flag()
    test_clear_broken_clears_reason()
    test_api_broken_includes_reason()
    test_thumb_decode_failure_persists_reason()
    test_recheck_clears_reason_with_flag()
    test_remark_after_clear_does_not_resurrect_old_reason()
    print('OK  broken_reason persists, COALESCEs, clears with the flag, and surfaces in /api/broken')
    print('ALL ASSERTIONS PASSED')


if __name__ == '__main__':
    run()
