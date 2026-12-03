"""'Group sets' on the tag / category swipe suggestion streams.

Fakes only: low-dimensional hand-built embeddings written straight into the tables.
"""
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from media_manager.set_grouping import group_cards_by_set
from media_manager.web import create_app

DIM = 8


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

    def add(name, embed=True, **c):
        cs = (name * 12)[:40].ljust(40, 'x')
        fid = db.upsert_file_path(name + '.jpg', cs, size=10)
        if embed:
            db.insert_siglip_embedding(fid, _vec(**c).tobytes(), 'siglip-test')
        ids[name] = (fid, cs)
        return fid

    add('m1', e0=1)
    add('m2', e0=1, e1=0.01)
    # set A: 3 candidates + one member with no embedding (never a candidate)
    for n, k in (('a1', 0.10), ('a2', 0.12), ('a3', 0.14)):
        add(n, e0=1, e2=k)
    add('a_noemb', embed=False)
    # set B: 2 candidates; b2 is ALSO in set A (A has more candidates -> goes to A)
    add('b1', e0=1, e3=0.2)
    add('b2', e0=1, e3=0.25)
    # set C: only one candidate -> stays an individual card
    add('c1', e0=1, e4=0.3)
    add('c_other', embed=False)
    add('solo', e0=1, e5=0.5)         # in no set
    add('a_trashed', e0=1, e6=0.1)    # set A member, trashed
    db.conn.commit()
    manual.add_to_trash(ids['a_trashed'][1], reason='test')

    sa = manual.create_set('Set A')
    sb = manual.create_set('Set B', 'Studio B')
    sc = manual.create_set('Set C')
    for n in ('a1', 'a2', 'a3', 'a_noemb', 'b2', 'a_trashed'):
        manual.assign_file_to_set(ids[n][1], sa)
    for n in ('b1', 'b2'):
        manual.assign_file_to_set(ids[n][1], sb)
    for n in ('c1', 'c_other'):
        manual.assign_file_to_set(ids[n][1], sc)
    for n in ('m1', 'm2'):
        manual.add_tag(ids[n][1], 'monstera', 'positive')
    return app, db, manual, ids, (sa, sb, sc), TestClient(app)


def _next(client, group=None, label='monstera'):
    url = f'/api/tags/{label}/suggestions/next?count=20'
    if group is not None:
        url += f'&group_sets={"true" if group else "false"}'
    r = client.post(url, json={'exclude': []})
    assert r.status_code == 200, r.text
    return r.json()['cards']


def _sets(cards):
    return {c['set_id']: c for c in cards if c.get('kind') == 'set'}


def test_tag_grouping(env):
    _app, _db, _m, ids, (sa, sb, sc), client = env
    cards = _next(client)
    sets = _sets(cards)
    # B's candidates are b1 + b2; b2 goes to A (4 candidates incl. trashed one beats 2) so B has just b1
    assert set(sets) == {sa}
    a = sets[sa]
    assert a['ref'] == f'set:{sa}' and a['set_name'] == 'Set A'
    cand = set(a['candidate_file_ids'])
    assert cand == {ids[n][0] for n in ('a1', 'a2', 'a3', 'b2', 'a_trashed')}
    assert a['candidate_count'] == 5
    # trashed + embedding-less... members eligible for bulk: a1,a2,a3,a_noemb,b2 (trashed dropped)
    assert a['member_count'] == 5
    assert a['score'] == max(c['score'] for c in _next(client, group=False) if c['file_id'] in cand)
    assert a['file_id'] in cand and len(a['preview_file_ids']) == 4 and not a.get('bbox')
    # b1, c1 (single-candidate sets) and solo are ordinary photo cards; nothing duplicated
    singles = {c['file_id'] for c in cards if c.get('kind') != 'set'}
    assert singles == {ids[n][0] for n in ('b1', 'c1', 'solo')}
    scores = [c['score'] for c in cards]
    assert scores == sorted(scores, reverse=True)


def test_group_sets_false_restores_old_behaviour(env):
    _app, _db, _m, ids, _sets_, client = env
    cards = _next(client, group=False)
    assert all(c.get('kind') != 'set' for c in cards)
    assert {c['file_id'] for c in cards} == {ids[n][0] for n in (
        'a1', 'a2', 'a3', 'b1', 'b2', 'c1', 'solo', 'a_trashed')}


def test_members_with_tag_excluded_from_pool(env):
    _app, _db, manual, ids, (sa, _sb, _sc), client = env
    for n in ('a2', 'a3', 'a_trashed'):
        manual.add_tag(ids[n][1], 'monstera', 'positive')
    cards = _next(client)
    sets = _sets(cards)
    # A now has a1 + b2 as candidates; still a set card of 2, and the tagged ones are gone
    assert set(sets[sa]['candidate_file_ids']) == {ids['a1'][0], ids['b2'][0]}
    flat = {f for c in cards for f in (c.get('candidate_file_ids') or [c['file_id']])}
    assert not flat & {ids[n][0] for n in ('a2', 'a3', 'a_trashed')}


def test_decided_set_ref_not_redealt(env):
    _app, _db, _m, ids, (sa, _sb, _sc), client = env
    r = client.post('/api/tags/monstera/suggestions/next?count=20', json={'exclude': [f'set:{sa}']})
    flat = {f for c in r.json()['cards'] for f in (c.get('candidate_file_ids') or [c['file_id']])}
    assert not flat & {ids[n][0] for n in ('a1', 'a2', 'a3', 'b2')}


def test_pure_grouping_deterministic_two_sets_tie():
    cards = [{'file_id': 1, 'score': 0.5, 'ref': '1'}, {'file_id': 2, 'score': 0.9, 'ref': '2'},
             {'file_id': 3, 'score': 0.4, 'ref': '3'}]
    sets = {1: [{'id': 7, 'name': 'x', 'studio': None}], 2: [{'id': 7, 'name': 'x', 'studio': None},
                                                           {'id': 3, 'name': 'y', 'studio': None}],
            3: [{'id': 3, 'name': 'y', 'studio': None}]}
    out = group_cards_by_set(cards, sets)
    # file 2 is in sets 3 and 7, both with 2 candidates and max score 0.9: lowest set id (3) wins;
    # set 7 is then left with file 1 alone -> an individual card
    assert [(c.get('kind'), c['ref']) for c in out] == [('set', 'set:3'), (None, '1')]
    assert out[0]['candidate_file_ids'] == [2, 3]


def test_tag_confirm_applies_to_all_members_and_undo(env):
    _app, _db, manual, ids, (sa, _sb, _sc), client = env
    body = {'kind': 'tag', 'key': 'monstera', 'action': 'confirm'}
    r = client.post(f'/api/sets/{sa}/bulk-decision', json=body)
    assert r.status_code == 200
    applied = set(r.json()['applied_file_ids'])
    assert applied == {ids[n][0] for n in ('a1', 'a2', 'a3', 'a_noemb', 'b2')}  # trashed skipped
    pos = set(manual.get_files_by_tag('monstera', limit=100))
    assert {ids[n][1] for n in ('a1', 'a2', 'a3', 'a_noemb', 'b2')} <= pos
    assert ids['a_trashed'][1] not in pos and ids['b1'][1] not in pos
    # idempotent: nothing more to apply
    assert client.post(f'/api/sets/{sa}/bulk-decision', json=body).json()['applied_file_ids'] == []
    # undo reverses exactly what was applied
    client.post(f'/api/sets/{sa}/bulk-decision',
                json={'kind': 'tag', 'key': 'monstera', 'action': 'undo-confirm', 'file_ids': sorted(applied)})
    pos = set(manual.get_files_by_tag('monstera', limit=100))
    assert pos == {ids['m1'][1], ids['m2'][1]}


def test_tag_reject_only_candidates(env):
    _app, _db, manual, ids, (sa, _sb, _sc), client = env
    cands = [ids[n][0] for n in ('a1', 'a2', 'a3', 'b2')]
    r = client.post(f'/api/sets/{sa}/bulk-decision',
                    json={'kind': 'tag', 'key': 'monstera', 'action': 'reject', 'file_ids': cands})
    assert set(r.json()['applied_file_ids']) == set(cands)
    pol = manual.get_whole_image_tag_polarities('monstera')
    assert {c for c, p in pol.items() if p == 'negative'} == {ids[n][1] for n in ('a1', 'a2', 'a3', 'b2')}
    assert ids['a_noemb'][1] not in pol
    # rejected ones are never re-suggested individually
    flat = {c['file_id'] for c in _next(client, group=False)}
    assert not flat & set(cands)
    client.post(f'/api/sets/{sa}/bulk-decision',
                json={'kind': 'tag', 'key': 'monstera', 'action': 'undo-reject', 'file_ids': cands})
    assert not [1 for p in manual.get_whole_image_tag_polarities('monstera').values() if p == 'negative']


def test_category_grouping_and_bulk(env):
    _app, _db, manual, ids, (sa, _sb, _sc), client = env
    cid = manual.create_category('beach')
    for n in ('m1', 'm2'):
        manual.add_file_category(ids[n][1], cid)
    r = client.post(f'/api/categories/{cid}/suggestions/next?count=20&group_sets=true', json={'exclude': []})
    cards = r.json()['cards']
    assert sa in _sets(cards)
    assert sa not in _sets(client.post(f'/api/categories/{cid}/suggestions/next?count=20&group_sets=false',
                                       json={'exclude': []}).json()['cards'])
    r = client.post(f'/api/sets/{sa}/bulk-decision', json={'kind': 'category', 'key': str(cid), 'action': 'confirm'})
    applied = r.json()['applied_file_ids']
    assert set(applied) == {ids[n][0] for n in ('a1', 'a2', 'a3', 'a_noemb', 'b2')}
    assert {ids[n][1] for n in ('a1', 'a_noemb')} <= set(manual.get_example_checksums_for_category(cid))
    client.post(f'/api/sets/{sa}/bulk-decision',
                json={'kind': 'category', 'key': str(cid), 'action': 'undo-confirm', 'file_ids': applied})
    assert set(manual.get_example_checksums_for_category(cid)) == {ids['m1'][1], ids['m2'][1]}
    # reject records exclusions for the candidates only
    cands = [ids['a1'][0], ids['a2'][0]]
    client.post(f'/api/sets/{sa}/bulk-decision',
                json={'kind': 'category', 'key': str(cid), 'action': 'reject', 'file_ids': cands})
    assert manual.get_excluded_checksums_for_category(cid) == {ids['a1'][1], ids['a2'][1]}


def test_templates_render_checkbox_checked(env):
    _app, _db, manual, ids, _s, client = env
    cid = manual.create_category('beach')
    manual.add_file_category(ids['m1'][1], cid)
    html = client.get('/search?tag=monstera').text
    assert 'id="tag-group-sets" checked' in html and 'Group sets' in html
    html = client.get(f'/categories/{cid}').text
    assert 'id="category-group-sets" checked' in html
