"""Smoke test for the /files path-regex search (?q=) and GET /api/files?q=.

Seeds a temp media repo (no disk files needed — the search branch never
scandirs) with nested paths under a few folders, plus one hidden file, one
file with two tracked paths (a duplicate), and a matching library row for
get_space_embeddings_for_files to notice.

Covers:
  - nested-path regex (r'2023/.*\.jpg$') matches across folders
  - case-insensitivity (JPEG vs jpg)
  - alternation (raw|cr2)
  - no-match -> empty result + empty-state markup
  - invalid regex -> ValueError from the DB method, page renders 200 with the
    error box, API answers 400 with the detail
  - hidden files excluded
  - limit respected (DB method and API limit param)
  - multiple paths per file deduped in page/API results
  - API item shape (id, path, has_embedding, tags)

Run with the venv python, e.g.:
  .venv/bin/python -m pytest tests/test_path_regex_search.py
It also runs standalone as `python tests/test_path_regex_search.py`.
"""
import os
import tempfile
import time

from fastapi.testclient import TestClient

from media_manager.web import create_app


def _seed(app):
    """Seed nested paths + edge cases; returns {path: file_id}."""
    db, _errors, manual = app.state.dbs

    # Distinct fake checksums per logical file (content-addressable identity:
    # upsert_file_path find-or-creates the content row, so the same checksum
    # with a second path makes a duplicate copy, not a new file).
    rows = [
        # (path, checksum)
        ('trips/2023/beach.jpg', 'a' * 8),
        ('trips/2023/sunset.JPG', 'b' * 8),
        ('trips/2024/city.jpg', 'c' * 8),
        ('cameras/x100v/raws/pic1.RAW', 'd' * 8),
        ('cameras/leica/pic2.cr2', 'e' * 8),
        ('notes/readme.txt', 'f' * 8),
        ('trips/2023/dup/beach.jpg', 'a' * 8),   # second path, same checksum
        ('trips/2022/beach.jpg', 'h' * 8),
    ]
    fid = {}
    for path, cs in rows:
        fid[path] = db.upsert_file_path(path, cs, size=100)
    db.conn.commit()

    # Hidden content: excluded from every search branch (files.hidden = 0 in SQL).
    db.set_file_hidden(fid['trips/2024/city.jpg'])

    # One tag on a checksum so the API's tags field is exercised end-to-end.
    manual.add_tag('a' * 8, 'holiday')

    # A primary siglip embedding row for one file so has_embedding is true
    # somewhere — get_space_embeddings_for_files only sees frame_index = 0.
    db._space_insert('siglip', fid['trips/2023/beach.jpg'], b'\x01' * 16,
                     'siglip-test-model', frame_index=0)

    return fid


def _shown_ids(html, fid):
    """file_ids whose card grid markup appears in the rendered page."""
    return {path for path, i in fid.items() if f'data-file-id="{i}"' in html}


def run():
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, '.media'), exist_ok=True)
    app = create_app(tmp)
    fid = _seed(app)
    client = TestClient(app)

    # ---- DB method ---------------------------------------------------------
    db, _errors, _manual = app.state.dbs

    # Nested-path regex: matches across folders, anchored at the end. The
    # IGNORECASE flag means .jpg$ also folds in sunset.JPG — case-insensitivity
    # and the nested match are the same test here, 2022/ and 2024/ both miss.
    rows = db.search_by_path_regex(r'2023/.*\.jpg$')
    assert sorted(p for _, p, _ in rows) == [
        'trips/2023/beach.jpg',
        'trips/2023/dup/beach.jpg',
        'trips/2023/sunset.JPG',
    ], rows

    # Case-insensitive: .JPG matches a \.jpg$ pattern.
    rows = db.search_by_path_regex(r'sunset\.jpg$')
    assert [p for _, p, _ in rows] == ['trips/2023/sunset.JPG'], rows

    # Alternation across extensions and case folds together.
    rows = db.search_by_path_regex(r'\.(raw|cr2)$')
    assert sorted(p for _, p, _ in rows) == [
        'cameras/leica/pic2.cr2', 'cameras/x100v/raws/pic1.RAW'], rows

    # No match -> empty list, no error.
    assert db.search_by_path_regex(r'^nothing/here') == []

    # Invalid regex -> ValueError carrying the engine's message.
    try:
        db.search_by_path_regex('(unbalanced')
        raise AssertionError('expected ValueError')
    except ValueError as exc:
        assert 'unterminated subpattern' in str(exc), exc

    # Hidden files excluded: 2024/city.jpg is hidden, so its checksum never shows.
    rows = db.search_by_path_regex(r'city\.jpg$')
    assert rows == [], rows

    # limit: the cap trims matches (two beach rows exist for 2023).
    assert len(db.search_by_path_regex(r'beach', limit=1)) == 1

    # ---- /files page -------------------------------------------------------
    # Plain search renders the results grid, not the folder browser.
    r = client.get('/files', params={'q': r'2023/.*\.jpg$'})
    assert r.status_code == 200, r.status_code
    assert 'Search: 2023/.*\\.jpg$' in r.text or 'Search: 2023/.*.jpg$' in r.text
    # Both paths of the duplicate match (plus sunset.JPG via IGNORECASE), but
    # the grid shows the duplicate FILE once: the two beach paths share one
    # file_id, so ONE card div is rendered for it. (macros.card also puts
    # data-file-id on its heart button — count the card div, not the string.)
    assert _shown_ids(r.text, fid) == {
        'trips/2023/beach.jpg', 'trips/2023/dup/beach.jpg', 'trips/2023/sunset.JPG'}
    assert r.text.count(f'class="card" data-file-id="{fid["trips/2023/beach.jpg"]}"') == 1

    # Full path text is shown per card (the "where does it live" affordance).
    assert 'trips/2023/beach.jpg' in r.text

    # No match -> empty state, still 200.
    r = client.get('/files', params={'q': 'zzz-no-match'})
    assert r.status_code == 200
    assert 'No paths match' in r.text
    assert _shown_ids(r.text, fid) == set()

    # Invalid regex -> friendly error box, page still 200 (never a 500).
    r = client.get('/files', params={'q': '(unbalanced'})
    assert r.status_code == 200, r.status_code
    assert 'Invalid search pattern' in r.text
    assert 'unterminated subpattern' in r.text
    assert _shown_ids(r.text, fid) == set()

    # Plain browse (no q) still works and doesn't render search markup.
    r = client.get('/files')
    assert r.status_code == 200
    assert 'Search:' not in r.text
    assert 'Invalid search pattern' not in r.text

    # Whitespace-only q is treated as absent.
    r = client.get('/files', params={'q': '   '})
    assert r.status_code == 200
    assert 'Search:' not in r.text

    # Hidden file never appears in page search either.
    r = client.get('/files', params={'q': r'city\.jpg$'})
    assert _shown_ids(r.text, fid) == set()

    # ---- GET /api/files?q= --------------------------------------------------
    # Three path rows matched (beach x2 via the duplicate + sunset), but only
    # two files exist: the two 2023 beach paths share a checksum, so
    # upsert_file_path gave them ONE file row — "multiple paths per file
    # collapse to one item" is exactly what len(items) < row count checks,
    # and the surviving beach item must carry that file's tag + embedding.
    r = client.get('/api/files', params={'q': r'2023/.*\.jpg$', 'limit': 100})
    assert r.status_code == 200, (r.status_code, r.text)
    items = r.json()
    assert all(set(i) == {'id', 'path', 'has_embedding', 'tags'} for i in items), items
    assert len(items) == 2 and len({i['id'] for i in items}) == 2, items
    beach = next((i for i in items if i['id'] == fid['trips/2023/beach.jpg']), None)
    assert beach is not None, items
    assert beach['path'] in ('trips/2023/beach.jpg', 'trips/2023/dup/beach.jpg'), items
    assert beach['tags'] == ['holiday'], items
    assert beach['has_embedding'] is True, items
    assert all(i['tags'] == [] for i in items if i['id'] != fid['trips/2023/beach.jpg']), items

    # Empty result is an empty list, not an error.
    r = client.get('/api/files', params={'q': 'zzz-no-match'})
    assert r.status_code == 200 and r.json() == []

    # Invalid regex -> 400 with the engine's detail, not a 500.
    r = client.get('/api/files', params={'q': '(unbalanced'})
    assert r.status_code == 400, r.status_code
    assert 'unterminated subpattern' in r.json()['detail'], r.text

    # limit param respected (same two beach rows, cap 1).
    r = client.get('/api/files', params={'q': 'beach', 'limit': 1})
    assert r.status_code == 200 and len(r.json()) == 1, r.text

    # Hidden files excluded from the API search too.
    r = client.get('/api/files', params={'q': r'city\.jpg$'})
    assert r.status_code == 200 and r.json() == []

    # Without q the API still browses (same item shape, offset works).
    r = client.get('/api/files', params={'limit': 100})
    assert r.status_code == 200
    browse_paths = {i['path'] for i in r.json()}
    assert 'trips/2024/city.jpg' not in browse_paths, browse_paths  # still hidden

    print('OK  db: nested, case-fold, alternation, empty, invalid, hidden, limit')
    print('OK  page: results, dedup, empty state, error box, browse intact')
    print('OK  api: shape, dedup, tags, has_embedding, 400, limit, hidden')
    print('ALL ASSERTIONS PASSED')


def test_path_regex_search():
    run()


if __name__ == '__main__':
    run()
