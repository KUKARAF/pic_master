"""POST /api/search/unified: filters (@person #tag category: set:, not/-), semantic ranking,
base_filter and reference_file_id. Fake low-dim siglip vectors + fake embedder (no model)."""
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from media_manager import web
from media_manager.web import create_app


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


CAR = _unit([1, 0, 0, 0])
PARK = _unit([0, 1, 0, 0])
OTHER = _unit([0, 0, 1, 0])


class FakeEmb:
    VOCAB = {'car': CAR, 'park': PARK}

    def embed_text(self, text):
        if text == 'boom':
            raise RuntimeError('worker down')
        return self.VOCAB[text]


@pytest.fixture
def env(tmp_path, monkeypatch):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    db, _errors, manual = app.state.dbs
    ids, cks = {}, {}

    def add(name, vec):
        cs = (name * 12)[:40].ljust(40, 'x')
        fid = db.upsert_file_path(name + '.jpg', cs, size=10)
        db.insert_siglip_embedding(fid, vec.tobytes(), 'siglip-test')
        ids[name], cks[name] = fid, cs

    add('a', _unit([1, 0.1, 0, 0]))      # car-ish
    add('b', _unit([0.8, 0.5, 0, 0]))    # car + park
    add('c', PARK)
    add('d', OTHER)
    db.conn.commit()

    # john in a,b ; jenny in b,c ; tag beach on a,c ; set "Bogota Trip" = b,d
    for name, files in (('John', 'ab'), ('Jenny', 'bc')):
        for f in files:
            manual.assign_identity_to_photo(cks[f], name)
    for f in 'ac':
        manual.add_tag(cks[f], 'beach')
    sid = manual.create_set('Bogota Trip')
    for f in 'bd':
        manual.assign_file_to_set(cks[f], sid)
    monkeypatch.setattr(web, '_get_siglip_embedder', lambda: FakeEmb())
    return TestClient(app), ids


def _search(client, q, **kw):
    r = client.post('/api/search/unified', json={'q': q, **kw})
    assert r.status_code == 200, r.text
    return r.json()


def _names(body, ids):
    inv = {v: k for k, v in ids.items()}
    return [inv[r['file_id']] for r in body['results']]


def test_empty_query_400(env):
    client, _ = env
    assert client.post('/api/search/unified', json={'q': '  '}).status_code == 400


def test_pure_semantic_ranks_all(env):
    client, ids = env
    body = _search(client, 'car')
    assert _names(body, ids)[:2] == ['a', 'b'] and body['mode'] == 'semantic'
    assert body['interpretation']['query']['semantic_positive'] == 'car'
    assert body['total_candidates'] is None and 'cards' in body


def test_person_filter_case_insensitive_with_semantic(env):
    client, ids = env
    body = _search(client, '@john park')
    assert sorted(_names(body, ids)) == ['a', 'b'] and _names(body, ids)[0] == 'b'
    assert body['mode'] == 'hybrid' and body['total_candidates'] == 2
    assert body['interpretation']['resolved']['people'][0]['name'] == 'John'


def test_filter_only_and_and_semantics(env):
    client, ids = env
    body = _search(client, '@jenny #beach')
    assert _names(body, ids) == ['c'] and body['mode'] == 'filter'
    assert body['results'][0]['score'] is None


def test_not_person_and_dash(env):
    client, ids = env
    for q in ('not @john park', '-@john park'):
        body = _search(client, q)
        assert _names(body, ids)[0] == 'c' and 'a' not in _names(body, ids)
        assert 'b' not in _names(body, ids)


def test_exclude_set_with_quotes(env):
    client, ids = env
    body = _search(client, '@jenny not set:"bogota trip"')
    assert _names(body, ids) == ['c']
    body = _search(client, 'set:"bogota trip"')
    assert sorted(_names(body, ids)) == ['b', 'd']


def test_exclude_only_filter(env):
    client, ids = env
    body = _search(client, '-set:"Bogota Trip"')
    assert sorted(_names(body, ids)) == ['a', 'c']


def test_unresolved_include_gives_nothing_exclude_ignored(env):
    client, ids = env
    body = _search(client, '@nobody park')
    assert body['results'] == [] and body['interpretation']['unresolved'] == {'people': ['nobody']}
    body = _search(client, 'not @nobody park')
    assert len(body['results']) == 4 and body['interpretation']['unresolved'] == {'people': ['nobody']}


def test_negative_semantic_demotes(env):
    client, ids = env
    plain = _names(_search(client, 'park'), ids)
    assert plain[0] == 'c'
    body = _search(client, 'park not car')
    names = _names(body, ids)
    assert names[0] == 'c' and names[-1] == 'a'   # car-heavy 'a' is pushed to the bottom


def test_base_filter_and_paging(env):
    client, ids = env
    body = _search(client, 'car', base_filter='@john', limit=1)
    assert len(body['results']) == 1 and body['has_more'] and body['total_candidates'] == 2
    page2 = _search(client, 'car', base_filter='@john', limit=1, offset=1)
    assert not page2['has_more'] and page2['results'][0]['file_id'] != body['results'][0]['file_id']
    assert body['interpretation']['base']['people_include'] == ['john']
    # base_filter free text is ignored
    assert _search(client, '', base_filter='@john park')['mode'] == 'filter'


def test_reference_file(env):
    client, ids = env
    body = _search(client, '', reference_file_id=ids['c'])
    names = _names(body, ids)
    assert 'c' not in names and names[0] == 'b'
    body = _search(client, '', base_filter='@john', reference_file_id=ids['c'])
    assert sorted(_names(body, ids)) == ['a', 'b']
    assert client.post('/api/search/unified', json={'q': 'x', 'reference_file_id': 9999}).status_code == 404


def test_embed_failure_502(env):
    client, _ = env
    assert client.post('/api/search/unified', json={'q': 'boom'}).status_code == 502


def test_age_gender_filters(env):
    client, ids = env
    manual = client.app.state.dbs[2]
    cks = {n: (n * 12)[:40].ljust(40, 'x') for n in ids}
    now = 1
    for n, ref, age, g in (('a', 'auto:1', 30.2, 'male'), ('b', 'auto:2', 22.0, 'female'),
                           ('c', 'auto:3', 41.0, 'female')):
        manual.conn.execute('INSERT OR REPLACE INTO face_age_estimates (checksum, face_ref, age, gender, model, created_at)'
                            ' VALUES (?,?,?,?,?,?)', (cks[n], ref, age, g, 'mivolo', now))
    manual.conn.commit()
    assert _names(_search(client, 'age=30'), ids) == ['a']
    assert sorted(_names(_search(client, 'age<35'), ids)) == ['a', 'b']
    assert sorted(_names(_search(client, 'gender=F'), ids)) == ['b', 'c']
    assert _names(_search(client, 'gender=F age>30'), ids) == ['c']
    assert sorted(_names(_search(client, '@john gender=F'), ids)) == ['b']
    assert sorted(_names(_search(client, 'not gender=F'), ids)) == ['a', 'd']
    # manual estimate overrides the ML one
    manual.conn.execute('INSERT INTO face_age_estimates (checksum, face_ref, age, gender, model, created_at)'
                        ' VALUES (?,?,?,?,?,?)', (cks['a'], 'auto:1', 50.0, 'female', 'manual', 0))
    manual.conn.commit()
    assert _names(_search(client, 'age=50 gender=F'), ids) == ['a']
