"""Display 'Group sets' on the remaining photo grids: the generic /search results (chips,
category, path/object search, near-here), the /files path-search grid, /similar/{id} and
/semantic (per page). Mirrors tests/test_grid_group_sets.py (the tag page)."""
import os
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from media_manager import web
from media_manager.web import create_app

DIM = 8


def _vec(**c):
    v = np.zeros(DIM, np.float32)
    for k, x in c.items():
        v[int(k[1:])] = x
    return (v / np.linalg.norm(v)).astype(np.float32)


class _FakeEmb:
    """Text embedder stand-in: every query maps onto the e0 axis (all fixture photos sit
    there, so ranking is well defined and every photo is returned)."""
    def embed_text(self, q):
        return _vec(e0=1)


@pytest.fixture
def env(tmp_path, monkeypatch):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    db, _errors, manual = app.state.dbs
    ids = {}

    def add(name, **c):
        cs = (name * 12)[:40].ljust(40, 'x')
        fid = db.upsert_file_path(name + '.jpg', cs, size=10)
        db.insert_siglip_embedding(fid, _vec(**c).tobytes(), 'siglip-test')
        ids[name] = (fid, cs)

    add('t1', e0=1)                      # tagged, in set A
    add('t2', e0=1, e1=0.01)             # tagged, in set A
    add('t3', e0=1, e1=0.02)             # tagged, no set
    add('a_other', e0=1, e2=0.1)         # untagged member of set A
    add('u1', e0=1, e3=0.2)              # set B
    add('u2', e0=1, e3=0.25)             # set B
    add('solo', e0=1, e5=0.5)            # no set
    db.conn.commit()
    sa = manual.create_set('Set A', 'Studio A')
    sb = manual.create_set('Set B')
    for n in ('t1', 't2', 'a_other'):
        manual.assign_file_to_set(ids[n][1], sa)
    for n in ('u1', 'u2'):
        manual.assign_file_to_set(ids[n][1], sb)
    for n in ('t1', 't2', 't3'):
        manual.add_tag(ids[n][1], 'monstera', 'positive')
    monkeypatch.setattr(web, '_get_siglip_embedder', lambda: _FakeEmb())
    return app, db, manual, ids, (sa, sb), TestClient(app)


def _split_grouped(html, grouped_id):
    """(plain grid html, grouped grid html) of a page."""
    grouped = html.split(f'id="{grouped_id}"')[1]
    plain = html.split(grouped_id.rsplit('-grouped', 1)[0] + '"')[1].split(f'id="{grouped_id}"')[0]
    return plain, grouped


def test_search_chip_results_grouped_by_default(env):
    _app, _db, _m, ids, (sa, _sb), client = env
    html = client.get('/search?f=tag:monstera').text
    assert 'id="search-grid-group-sets" checked' in html
    plain, grouped = _split_grouped(html, 'results-grid-grouped')
    assert f'data-file-id="{ids["t1"][0]}"' in plain and f'data-file-id="{ids["t2"][0]}"' in plain
    assert f'href="/sets/{sa}"' in grouped and '2 of 3 photo(s)' in grouped
    assert f'data-file-id="{ids["t3"][0]}"' in grouped
    assert f'data-file-id="{ids["t1"][0]}"' not in grouped and f'data-file-id="{ids["t2"][0]}"' not in grouped
    # the plain grid is the hidden one while the box is ticked
    assert re.search(r'id="results-grid"[^>]*\bhidden\b', html)
    # a set card is not selectable
    card = grouped.split('grid-set-card')[1].split('</div>\n</div>')[0]
    assert 'card-select-checkbox' not in card


def test_search_text_results_grouped(env):
    """Free-text (path/object) search: 't' matches t1/t2/t3 by filename."""
    _app, _db, _m, ids, (sa, _sb), client = env
    html = client.get('/search?q=t').text
    assert 'id="results-grid-grouped"' in html
    grouped = html.split('id="results-grid-grouped"')[1]
    assert f'href="/sets/{sa}"' in grouped
    assert f'data-file-id="{ids["t1"][0]}"' not in grouped


def test_search_without_sets_has_no_grouped_grid(env):
    _app, _db, manual, ids, _sets, client = env
    manual.add_tag(ids['solo'][1], 'plain', 'positive')
    manual.add_tag(ids['u1'][1], 'plain', 'positive')   # one photo of set B: below min 2
    html = client.get('/search?f=tag:plain').text
    assert 'id="results-grid-grouped"' not in html
    assert f'data-file-id="{ids["u1"][0]}"' in html


def test_search_selection_only_acts_on_visible_grid(env):
    """The generic search page's bulk actions read only the VISIBLE grid's photo cards, and
    the selection is cleared whenever the two renderings swap."""
    _app, _db, _m, _ids, _sets, client = env
    html = client.get('/search?f=tag:monstera').text
    assert 'window.__resultsVisibleGrid().querySelectorAll(\'.card-select-checkbox:checked\')' in html
    assert 'window.__resultsClearSelection()' in html
    assert 'const gridPrefix = "search";' in html


def test_files_path_search_grouped_by_default(env):
    _app, _db, _m, ids, (sa, _sb), client = env
    html = client.get('/files?q=t').text
    assert 'id="files-search-grid-group-sets" checked' in html
    plain, grouped = _split_grouped(html, 'files-search-grid-grouped')
    assert f'data-file-id="{ids["t1"][0]}"' in plain
    # 't' also matches a_other.jpg ("other"), so set A has all 3 of its photos among the matches
    assert f'href="/sets/{sa}"' in grouped and '3 match(es)' in grouped
    assert f'data-file-id="{ids["t3"][0]}"' in grouped
    assert f'data-file-id="{ids["t1"][0]}"' not in grouped
    assert re.search(r'id="files-search-grid"[^>]*\bhidden\b', html)


def test_similar_page_grouped_by_default(env):
    _app, _db, _m, ids, (sa, sb), client = env
    html = client.get(f'/similar/{ids["solo"][0]}').text
    assert 'id="similar-grid-group-sets" checked' in html
    plain, grouped = _split_grouped(html, 'similar-grid-grouped')
    assert f'data-file-id="{ids["t1"][0]}"' in plain
    assert f'href="/sets/{sa}"' in grouped
    assert f'href="/sets/{sb}"' in grouped
    assert f'data-file-id="{ids["t1"][0]}"' not in grouped
    assert 'card-select-checkbox' not in grouped.split('grid-set-card')[1].split('</div>\n</div>')[0]


def test_semantic_page_grouped_per_page(env):
    _app, _db, _m, ids, (sa, sb), client = env
    html = client.get('/semantic?q=monstera').text
    assert 'id="semantic-grid-group-sets" checked' in html
    plain, grouped = _split_grouped(html, 'semantic-grid-grouped')
    assert f'data-file-id="{ids["t1"][0]}"' in plain
    assert f'href="/sets/{sa}"' in grouped and f'href="/sets/{sb}"' in grouped
    assert f'data-file-id="{ids["t1"][0]}"' not in grouped


def test_semantic_page_without_results_has_no_toggle(env):
    """Past the last page there are no cards, so there is nothing to group or toggle."""
    _app, _db, _m, _ids, _sets, client = env
    html = client.get('/semantic?q=monstera&page=99').text
    assert 'id="semantic-grid-group-sets"' not in html
    assert 'id="semantic-grid-grouped"' not in html
