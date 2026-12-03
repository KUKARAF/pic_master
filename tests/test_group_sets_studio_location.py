"""'Group sets' on the studio / location swipe suggestion streams (+ bulk-decision kinds)."""
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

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
    for n, k in (('a1', 0.10), ('a2', 0.12), ('a3', 0.14)):
        add(n, e0=1, e2=k)
    add('a_noemb', embed=False)
    add('a_trashed', e0=1, e6=0.1)
    add('solo', e0=1, e5=0.5)
    db.conn.commit()
    manual.add_to_trash(ids['a_trashed'][1], reason='test')
    sa = manual.create_set('Set A')
    for n in ('a1', 'a2', 'a3', 'a_noemb', 'a_trashed'):
        manual.assign_file_to_set(ids[n][1], sa)
    studio = manual.create_studio('Acme')
    loc = manual.create_location('Beach')
    for n in ('m1', 'm2'):
        manual.add_file_studio(ids[n][1], studio)
        manual.add_file_location(ids[n][1], loc)
    return app, db, manual, ids, sa, studio, loc, TestClient(app)


def _cards(client, url, group):
    r = client.post(f'{url}?count=20&group_sets={"true" if group else "false"}'
                    + ('&model=siglip' if 'locations' in url else ''), json={'exclude': []})
    assert r.status_code == 200, r.text
    return r.json()['cards']


def _fid(c):
    return c['file_id'] if 'file_id' in c else c['id']


def test_studio_grouping_and_off(env):
    _a, _d, _m, ids, sa, studio, _l, client = env
    url = f'/api/studios/{studio}/suggestions/next'
    cards = _cards(client, url, True)
    sets = {c['set_id']: c for c in cards if c.get('kind') == 'set'}
    assert set(sets) == {sa} and sets[sa]['candidate_count'] == 4  # incl. trashed candidate
    assert sets[sa]['member_count'] == 4  # trashed member not eligible
    assert {c['file_id'] for c in cards if c.get('kind') != 'set'} == {ids['solo'][0]}
    off = _cards(client, url, False)
    assert all(c.get('kind') != 'set' for c in off)
    # default (param absent) groups
    r = client.post(url + '?count=20', json={'exclude': []})
    assert any(c.get('kind') == 'set' for c in r.json()['cards'])


def test_studio_bulk_confirm_undo_reject(env):
    _a, _d, manual, ids, sa, studio, _l, client = env
    body = {'kind': 'studio', 'key': str(studio), 'action': 'confirm'}
    applied = client.post(f'/api/sets/{sa}/bulk-decision', json=body).json()['applied_file_ids']
    want = {ids[n][0] for n in ('a1', 'a2', 'a3', 'a_noemb')}
    assert set(applied) == want
    have = set(manual.get_checksums_for_studio(studio))
    assert {ids[n][1] for n in ('a1', 'a_noemb')} <= have and ids['a_trashed'][1] not in have
    assert manual.get_set(sa)['studio'] is None   # the set's own studio is untouched
    assert client.post(f'/api/sets/{sa}/bulk-decision', json=body).json()['applied_file_ids'] == []
    client.post(f'/api/sets/{sa}/bulk-decision',
                json={'kind': 'studio', 'key': str(studio), 'action': 'undo-confirm', 'file_ids': applied})
    assert set(manual.get_checksums_for_studio(studio)) == {ids['m1'][1], ids['m2'][1]}
    # reject: the studio page records nothing
    r = client.post(f'/api/sets/{sa}/bulk-decision',
                    json={'kind': 'studio', 'key': str(studio), 'action': 'reject', 'file_ids': list(want)})
    assert r.json()['applied_file_ids'] == []
    assert client.post(f'/api/sets/{sa}/bulk-decision',
                       json={'kind': 'studio', 'key': '9999', 'action': 'confirm'}).status_code == 404


def test_location_grouping_and_off(env):
    _a, _d, _m, ids, sa, _s, loc, client = env
    url = f'/api/locations/{loc}/similar-files'
    cards = _cards(client, url, True)
    sets = {c['set_id']: c for c in cards if c.get('kind') == 'set'}
    assert set(sets) == {sa} and sets[sa]['id'] == sets[sa]['file_id']
    assert all(c['ref'].startswith('set:') or c['ref'].isdigit() for c in cards)
    off = _cards(client, url, False)
    assert all(c.get('kind') != 'set' for c in off)
    assert {c['id'] for c in off} >= {ids[n][0] for n in ('a1', 'a2', 'a3')}


def test_location_bulk_confirm_undo_reject(env):
    _a, _d, manual, ids, sa, _s, loc, client = env
    cands = [ids[n][0] for n in ('a1', 'a2', 'a3', 'a_trashed')]
    r = client.post(f'/api/sets/{sa}/bulk-decision',
                    json={'kind': 'location', 'key': str(loc), 'action': 'confirm', 'file_ids': cands})
    applied = r.json()['applied_file_ids']
    assert set(applied) == {ids[n][0] for n in ('a1', 'a2', 'a3')}      # trashed skipped
    assert manual.get_locations_for_set(sa)[0]['id'] == loc               # whole set linked
    assert ids['a_noemb'][1] in manual.get_checksums_for_sets_at_location(loc)
    # the set's photos no longer come back (neither grouped nor individually)
    url = f'/api/locations/{loc}/similar-files'
    for g in (True, False):
        assert not {_fid(c) for c in _cards(client, url, g) if c.get('kind') != 'set'} & set(applied)
    client.post(f'/api/sets/{sa}/bulk-decision',
                json={'kind': 'location', 'key': str(loc), 'action': 'undo-confirm', 'file_ids': applied})
    assert manual.get_locations_for_set(sa) == []
    assert manual.get_checksums_for_location(loc) == {ids['m1'][1], ids['m2'][1]}
    # reject: exclusion only for the candidates passed in
    rej = [ids['a1'][0], ids['a2'][0]]
    r = client.post(f'/api/sets/{sa}/bulk-decision',
                    json={'kind': 'location', 'key': str(loc), 'action': 'reject', 'file_ids': rej})
    assert set(r.json()['applied_file_ids']) == set(rej)
    assert manual.get_excluded_checksums_for_location(loc) == {ids['a1'][1], ids['a2'][1]}
    client.post(f'/api/sets/{sa}/bulk-decision',
                json={'kind': 'location', 'key': str(loc), 'action': 'undo-reject', 'file_ids': rej})
    assert manual.get_excluded_checksums_for_location(loc) == set()


def test_templates_checkbox_checked(env):
    _a, _d, _m, _ids, _sa, studio, loc, client = env
    assert 'id="studio-group-sets" checked' in client.get(f'/studios/{studio}').text
    assert 'id="location-group-sets" checked' in client.get(f'/locations/{loc}').text
