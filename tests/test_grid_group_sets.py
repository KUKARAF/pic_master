"""Display 'Group sets' on photo grids: shared helper + the tag page (/search?tag=) +
the per-model review endpoint (next-by-model)."""
import os
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from media_manager import embedding_tag_classifier as ct
from media_manager.set_grouping import collapse_photos_by_set
from media_manager.web import create_app

DIM = 8


def S(i, name=None):
    return {'id': i, 'name': name or f'S{i}', 'studio': None}


def _items(n):
    return [{'id': i} for i in range(1, n + 1)]


# ---- pure helper -----------------------------------------------------------

def test_collapse_order_first_member_position_and_min_group():
    items = _items(6)
    sets = {1: [S(10)], 2: [], 3: [S(10)], 4: [S(20)], 5: [], 6: [S(30)]}
    out = collapse_photos_by_set(items, sets)
    shape = [(e['kind'], e.get('set_id', e.get('item', {}).get('id'))) for e in out]
    # set 10 sits where photo 1 was; sets 20/30 have 1 photo (< min 2): stay photos
    assert shape == [('set', 10), ('photo', 2), ('photo', 4), ('photo', 5), ('photo', 6)]
    assert [i['id'] for i in out[0]['items']] == [1, 3]


def test_one_set_per_photo_default_largest_set_wins():
    items = _items(4)
    sets = {1: [S(1), S(2)], 2: [S(1), S(2)], 3: [S(2)], 4: [S(2)]}   # set 2 has all four
    out = collapse_photos_by_set(items, sets)
    assert [(e['kind'], e.get('set_id')) for e in out] == [('set', 2)]
    assert [i['id'] for i in out[0]['items']] == [1, 2, 3, 4]
    # no photo appears twice
    seen = [i['id'] for e in out if e['kind'] == 'set' for i in e['items']]
    assert len(seen) == len(set(seen))


def test_loser_set_left_below_min_dissolves():
    items = _items(3)
    sets = {1: [S(1), S(2)], 2: [S(1), S(2)], 3: [S(2)]}   # set 2 takes all three
    out = collapse_photos_by_set(items, sets)
    assert [e['set_id'] for e in out] == [2]
    # set 1 would be left with 0 -> not shown
    sets = {1: [S(1), S(2)], 2: [S(2)], 3: [S(1)]}        # 1: {1,3}; 2: {1,2}; tie -> earliest first member (both 0), lowest id
    out = collapse_photos_by_set(items, sets)
    kinds = [(e['kind'], e.get('set_id')) for e in out]
    assert kinds == [('set', 1), ('photo', None)]
    assert [i['id'] for i in out[0]['items']] == [1, 3] and out[1]['item']['id'] == 2


def test_multi_set_counts_photo_in_each_set_and_no_minimum():
    items = _items(3)
    sets = {1: [S(1), S(2)], 2: [S(2)], 3: []}
    out = collapse_photos_by_set(items, sets, multi_set=True, min_group=1)
    assert [(e['kind'], e.get('set_id')) for e in out] == [('set', 1), ('set', 2), ('photo', None)]
    assert [i['id'] for i in out[0]['items']] == [1]
    assert [i['id'] for i in out[1]['items']] == [1, 2]


def test_pagination_independent_grouping():
    """Grouping runs over the full ordered list; slicing afterwards puts a set card on the
    page of its first photo no matter how pages are cut, and the union of pages is stable."""
    items = _items(10)
    sets = {i: [S(1)] for i in (2, 9)}
    sets.update({i: [] for i in (1, 3, 4, 5, 6, 7, 8, 10)})
    full = collapse_photos_by_set(items, sets)
    assert full[1]['kind'] == 'set' and [i['id'] for i in full[1]['items']] == [2, 9]
    pages = [full[:3], full[3:6], full[6:]]
    assert [e for p in pages for e in p] == full
    assert sum(1 for e in full if e['kind'] == 'set') == 1 and len(full) == 9


# ---- tag page + by-model endpoint -----------------------------------------

def _vec(**c):
    v = np.zeros(DIM, np.float32)
    for k, x in c.items():
        v[int(k[1:])] = x
    return (v / np.linalg.norm(v)).astype(np.float32)


@pytest.fixture
def env(tmp_path):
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
    add('u1', e0=1, e3=0.2)              # untagged candidates in set B
    add('u2', e0=1, e3=0.25)
    add('solo', e0=1, e5=0.5)
    db.conn.commit()
    sa = manual.create_set('Set A', 'Studio A')
    sb = manual.create_set('Set B')
    for n in ('t1', 't2', 'a_other'):
        manual.assign_file_to_set(ids[n][1], sa)
    for n in ('u1', 'u2'):
        manual.assign_file_to_set(ids[n][1], sb)
    for n in ('t1', 't2', 't3'):
        manual.add_tag(ids[n][1], 'monstera', 'positive')
    return app, db, manual, ids, (sa, sb), TestClient(app)


def _write_classifier(root):
    out = ct.classifier_dir(str(root), 'monstera', 'siglip_model')
    os.makedirs(out, exist_ok=True)
    w = np.zeros(DIM, np.float32)
    w[0] = 5.0
    np.savez(os.path.join(out, 'weights.npz'), w=w, b=np.float32(0.0),
             space='siglip', embedding_model=ct.current_embedding_model('siglip'))


def test_tag_page_checkbox_checked_by_default_and_grouped_grid(env):
    _app, _db, _m, ids, (sa, _sb), client = env
    html = client.get('/search?tag=monstera').text
    assert 'id="tag-grid-group-sets" checked' in html
    grouped = html.split('id="results-grid-grouped"')[1]
    plain = html.split('id="results-grid"')[1].split('id="results-grid-grouped"')[0]
    # plain grid: every tagged photo; grouped grid: set A card, t3 as a photo, no t1/t2 cards
    assert f'data-file-id="{ids["t1"][0]}"' in plain and f'data-file-id="{ids["t2"][0]}"' in plain
    assert f'href="/sets/{sa}"' in grouped and '2 of 3 tagged photo(s)' in grouped
    assert f'data-file-id="{ids["t3"][0]}"' in grouped
    assert f'data-file-id="{ids["t1"][0]}"' not in grouped and f'data-file-id="{ids["t2"][0]}"' not in grouped
    # the plain grid is the hidden one when the box is ticked by default
    assert re.search(r'id="results-grid"[^>]*\bhidden\b', html)
    # a set card is not selectable (no checkbox inside it)
    card = grouped.split('grid-set-card')[1].split('</div>\n</div>')[0]
    assert 'card-select-checkbox' not in card


def test_tag_page_without_sets_has_no_grouped_grid(env):
    _app, _db, manual, ids, _sets, client = env
    manual.add_tag(ids['solo'][1], 'plain', 'positive')
    manual.add_tag(ids['u1'][1], 'plain', 'positive')   # a single photo of set B: below min 2
    html = client.get('/search?tag=plain').text
    assert 'id="results-grid-grouped"' not in html
    assert f'data-file-id="{ids["u1"][0]}"' in html


def test_bulk_selection_stays_on_photo_cards(env):
    """Select-many/bulk add act on .card-select-checkbox of the VISIBLE grid only, and the
    page's script clears the selection when the grids swap."""
    _app, _db, _m, _ids, _sets, client = env
    html = client.get('/search?tag=monstera').text
    assert 'window.__resultsVisibleGrid().querySelectorAll(\'.card-select-checkbox:checked\')' in html
    assert 'window.__resultsClearSelection()' in html


def test_by_model_groups_sets(env, tmp_path):
    _app, _db, _m, ids, (sa, sb), client = env
    _write_classifier(tmp_path)
    r = client.post('/api/tags/monstera/suggestions/next-by-model?model=siglip&count=10',
                    json={'exclude': []})
    assert r.status_code == 200, r.text
    cards = r.json()['cards']
    sets = {c['set_id']: c for c in cards if c.get('kind') == 'set'}
    assert set(sets) == {sb}                      # B: 2 undecided candidates; A has only a_other
    assert sorted(sets[sb]['candidate_file_ids']) == sorted([ids['u1'][0], ids['u2'][0]])
    assert 'bbox' not in sets[sb] and sets[sb]['ref'] == f'set:{sb}'
    assert {c['file_id'] for c in cards if c.get('kind') != 'set'} == {ids['a_other'][0], ids['solo'][0]}

    off = client.post('/api/tags/monstera/suggestions/next-by-model?model=siglip&count=10&group_sets=false',
                      json={'exclude': []}).json()['cards']
    assert all(c.get('kind') != 'set' for c in off)
    assert {c['file_id'] for c in off} == {ids[n][0] for n in ('u1', 'u2', 'a_other', 'solo')}

    # a decided set ref is not re-dealt as individuals
    again = client.post('/api/tags/monstera/suggestions/next-by-model?model=siglip&count=10',
                        json={'exclude': [f'set:{sb}']}).json()['cards']
    assert {c['file_id'] for c in again} == {ids['a_other'][0], ids['solo'][0]}
