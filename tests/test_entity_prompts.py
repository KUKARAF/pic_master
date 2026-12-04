"""Entity steering prompts: persistent positive/negative text anchors on a
tag/category/set, folded into that entity's Rocchio suggestion centroid (see
web.py's _prompt_embeddings) exactly like a confirmed/rejected photo. This is
what lets a brand-new, still-empty tag/category/set rank sensibly from a
saved prompt alone -- the replacement for the removed one-off /tag-stream
page: the same cold-start capability, now a persistent per-entity setting.

All fakes: hand-built low-dimensional vectors written straight into the
siglip embedding table (no model, no GPU), and a fake SigLIP embedder
monkeypatched onto web._get_siglip_embedder for embed_text() -- same pattern
as test_siglip_dino_web.py / test_tag_stream.py (now removed).
"""
import os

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


class FakeEmb:
    """embed_text maps known phrases to fixed vectors; anything else -> zero-ish."""
    VOCAB = {'anchor-positive': _vec(e0=1), 'anchor-negative': _vec(e2=1)}

    def embed_text(self, text):
        return self.VOCAB.get(text, _vec(e7=1))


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
        return fid

    add('near', e0=1)                  # closest to the 'anchor-positive' prompt vector
    add('far', e2=1)                   # closest to the 'anchor-negative' prompt vector
    add('neutral', e5=1)
    db.conn.commit()

    monkeypatch.setattr(web, '_get_siglip_embedder', lambda: FakeEmb())
    return app, db, manual, ids, TestClient(app)


def test_manual_db_crud(tmp_path):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    _db, _errors, manual = app.state.dbs

    assert manual.list_entity_prompts('tag', 'car') == []
    pid = manual.add_entity_prompt('tag', 'car', ' a red car ', 'positive')
    rows = manual.list_entity_prompts('tag', 'car')
    assert len(rows) == 1
    assert rows[0] == {'id': pid, 'prompt': 'a red car', 'polarity': 'positive',
                        'created_at': rows[0]['created_at']}
    assert manual.remove_entity_prompt(pid) is True
    assert manual.list_entity_prompts('tag', 'car') == []
    assert manual.remove_entity_prompt(pid) is False  # already gone


def test_add_entity_prompt_rejects_bad_polarity(tmp_path):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    _db, _errors, manual = app.state.dbs
    with pytest.raises(ValueError):
        manual.add_entity_prompt('tag', 'car', 'x', 'sideways')


def test_api_crud_roundtrip(env):
    app, db, manual, ids, client = env
    r = client.post('/api/prompts/tag/car', json={'prompt': 'a red car', 'polarity': 'positive'})
    assert r.status_code == 200, r.text
    created = r.json()
    assert created['prompt'] == 'a red car' and created['polarity'] == 'positive'

    r = client.get('/api/prompts/tag/car')
    assert r.status_code == 200 and len(r.json()) == 1

    r = client.delete(f'/api/prompts/tag/car/{created["id"]}')
    assert r.status_code == 200
    assert client.get('/api/prompts/tag/car').json() == []

    r = client.delete(f'/api/prompts/tag/car/{created["id"]}')
    assert r.status_code == 404

    r = client.post('/api/prompts/tag/car', json={'prompt': '  ', 'polarity': 'positive'})
    assert r.status_code == 400

    r = client.post('/api/prompts/tag/car', json={'prompt': 'x', 'polarity': 'sideways'})
    assert r.status_code == 400

    r = client.get('/api/prompts/bogus-kind/car')
    assert r.status_code == 400


def test_cold_start_tag_ranks_from_positive_prompt_alone(env):
    """A tag with ZERO tagged examples still ranks sensibly once it has a
    saved positive prompt -- the core cold-start capability /tag-stream used
    to provide ad-hoc, now a persistent per-tag setting instead."""
    app, db, manual, ids, client = env
    r = client.post('/api/prompts/tag/car', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    assert r.status_code == 200, r.text

    r = client.post('/api/tags/car/suggestions/next?count=10', json={'exclude': []})
    assert r.status_code == 200, r.text
    cards = r.json()['cards']
    rev = {v[0]: k for k, v in ids.items()}
    names = [rev[c['file_id']] for c in cards]
    assert names[0] == 'near', names
    assert set(names) == {'near', 'far', 'neutral'}


def test_negative_prompt_steers_tag_ranking_away(env):
    app, db, manual, ids, client = env
    client.post('/api/prompts/tag/car', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    client.post('/api/prompts/tag/car', json={'prompt': 'anchor-negative', 'polarity': 'negative'})

    r = client.post('/api/tags/car/suggestions/next?count=10', json={'exclude': []})
    cards = r.json()['cards']
    rev = {v[0]: k for k, v in ids.items()}
    names = [rev[c['file_id']] for c in cards]
    # 'far' (the negative anchor's own direction) should rank behind 'neutral'
    # once the negative prompt pulls the centroid away from it.
    assert names.index('far') > names.index('neutral'), names


def test_dino_model_ignores_prompts_no_crash(env):
    """Prompts are SigLIP-only (no DINO text encoder) -- model='dino' must not
    error, it just has no stored examples in that space here so returns []."""
    app, db, manual, ids, client = env
    client.post('/api/prompts/tag/car', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    r = client.post('/api/tags/car/suggestions/next?count=10&model=dino', json={'exclude': []})
    assert r.status_code == 200, r.text
    assert r.json()['cards'] == []


def test_category_suggestions_use_stored_prompts(env):
    app, db, manual, ids, client = env
    cat = manual.create_category('Vehicles')
    client.post(f'/api/prompts/category/{cat}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})

    r = client.post(f'/api/categories/{cat}/suggestions/next?count=10', json={'exclude': []})
    assert r.status_code == 200, r.text
    cards = r.json()['cards']
    rev = {v[0]: k for k, v in ids.items()}
    names = [rev[c['file_id']] for c in cards]
    assert names[0] == 'near', names


def test_set_suggestions_use_stored_prompts_even_when_empty(env):
    """A brand-new, totally empty set still ranks sensibly once it has a saved
    positive prompt -- mean_normalized_centroid(member_embeddings) alone would
    be None for an empty set, so this only works because the prompt branch is
    taken even when honor_negatives's own condition (excluded_checksum_set) is
    false."""
    app, db, manual, ids, client = env
    sid = manual.create_set('Empty', 'studio')
    client.post(f'/api/prompts/set/{sid}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})

    r = client.post(f'/api/sets/{sid}/similar-files?limit=500', json={'exclude': []})
    assert r.status_code == 200, r.text
    rev = {v[0]: k for k, v in ids.items()}
    names = [rev[c['id']] for c in r.json()['cards'] if c['id'] in rev]
    assert names and names[0] == 'near', names


def _names(ids, cards, key='file_id'):
    rev = {v[0]: k for k, v in ids.items()}
    return [rev[c[key]] for c in cards if c[key] in rev]


def test_temp_positive_steers_tag_and_is_not_persisted(env):
    app, db, manual, ids, client = env
    r = client.post('/api/tags/car/suggestions/next?count=10&temp_pos=anchor-negative', json={'exclude': []})
    assert r.status_code == 200, r.text
    assert _names(ids, r.json()['cards'])[0] == 'far'
    assert manual.list_entity_prompts('tag', 'car') == []
    # Without the temp param a cold tag has no centroid at all.
    assert client.post('/api/tags/car/suggestions/next?count=10', json={'exclude': []}).json()['cards'] == []


def test_temp_negative_via_prefix_and_param(env):
    app, db, manual, ids, client = env
    client.post('/api/prompts/tag/car', json={'prompt': 'anchor-positive', 'polarity': 'positive'})

    def far_score(qs=''):
        r = client.post(f'/api/tags/car/suggestions/next?count=10{qs}', json={'exclude': []})
        rev = {v[0]: k for k, v in ids.items()}
        return {rev[c['file_id']]: c['score'] for c in r.json()['cards']}['far']
    base = far_score()
    # 'not ' / '-' prefix in temp_pos, or the separate temp_neg, all push 'far' down.
    for qs in ('&temp_pos=not+anchor-negative', '&temp_pos=-anchor-negative', '&temp_neg=anchor-negative'):
        assert far_score(qs) < base, qs
    assert len(manual.list_entity_prompts('tag', 'car')) == 1


def test_temp_prompts_on_category_and_set(env):
    app, db, manual, ids, client = env
    cat = manual.create_category('Vehicles')
    r = client.post(f'/api/categories/{cat}/suggestions/next?count=10&temp_pos=anchor-positive', json={'exclude': []})
    assert _names(ids, r.json()['cards'])[0] == 'near'
    sid = manual.create_set('Empty', 'studio')
    r = client.post(f'/api/sets/{sid}/similar-files?limit=500&temp_pos=anchor-positive', json={'exclude': []})
    assert _names(ids, r.json()['cards'], 'id')[0] == 'near'
    assert manual.list_entity_prompts('category', cat) == [] and manual.list_entity_prompts('set', sid) == []


def test_temp_prompts_ignored_for_dino(env):
    app, db, manual, ids, client = env
    r = client.post('/api/categories/1/suggestions/next?model=dino&temp_pos=x', json={'exclude': []})
    assert r.status_code in (200, 404)


def test_entity_prompts_wired_before_photo_only_early_return():
    """app.js's one big init IIFE has a top-level `if (!fileId) return;` that every
    non-photo page (search/category/set) hits. The steering-prompt init must come
    before it, or its form never gets a submit handler and the browser falls back
    to a plain GET to /search."""
    js = os.path.join(os.path.dirname(web.__file__), 'static', 'app.js')
    src = open(js, encoding='utf-8').read()
    assert src.index("querySelectorAll('.steering-open-btn')") < src.index('const fileId = window.MEDIA_FILE_ID;')


def test_api_update_prompt(env):
    app, db, manual, ids, client = env
    pid = client.post('/api/prompts/set/7', json={'prompt': 'old', 'polarity': 'positive'}).json()['id']
    r = client.put(f'/api/prompts/set/7/{pid}', json={'prompt': '  new text '})
    assert r.status_code == 200, r.text
    rows = client.get('/api/prompts/set/7').json()
    assert rows[0]['prompt'] == 'new text' and rows[0]['polarity'] == 'positive'
    assert client.put(f'/api/prompts/set/7/{pid}', json={'prompt': 'x', 'polarity': 'negative'}).status_code == 200
    assert client.get('/api/prompts/set/7').json()[0]['polarity'] == 'negative'
    assert client.put(f'/api/prompts/set/7/{pid}', json={'prompt': ' '}).status_code == 400
    assert client.put(f'/api/prompts/set/7/{pid}', json={'prompt': 'x', 'polarity': 'up'}).status_code == 400
    assert client.put('/api/prompts/set/7/99999', json={'prompt': 'x'}).status_code == 404
    assert client.put(f'/api/prompts/bogus/7/{pid}', json={'prompt': 'x'}).status_code == 400


def test_steering_button_wired_on_detail_pages():
    t = os.path.join(os.path.dirname(web.__file__), 'templates')

    def read(n):
        return open(os.path.join(t, n), encoding='utf-8').read()
    macros = read('_macros.html')
    assert 'macro steering_button(' in macros and 'macro entity_prompts(' not in macros
    assert "steering_summary('tag'" in read('search.html')
    assert "steering_summary('category'" in read('category_detail.html')
    assert "steering_summary('set'" in read('set_detail.html')
    assert 'macro steering_summary(' in macros and 'macro temp_steering(' in macros
    for n in ('search.html', 'category_detail.html', 'set_detail.html'):
        assert 'temp_steering(' in read(n) and 'tempSteeringQuery' in read(n)
    loc = read('location_detail.html')
    assert "steering_summary('location'" in loc and "temp_steering('location'" in loc and 'tempSteeringQuery' in loc
    js = open(os.path.join(os.path.dirname(web.__file__), 'static', 'app.js'), encoding='utf-8').read()
    assert 'window.openSteeringModal' in js


def test_studio_list_card_links_to_detail_and_detail_links_sets():
    t = os.path.join(os.path.dirname(web.__file__), 'templates')

    def read(n):
        return open(os.path.join(t, n), encoding='utf-8').read()
    lst = read('studios.html')
    # The card image and name go to the studio detail page, not the sets list.
    assert "studio_href = '/studios/' ~ s.id" in lst
    assert 'href="{{ studio_href }}"' in lst
    assert 'card-img-link" href="/sets?studio' not in lst
    assert 'suggest photos' not in lst
    # Set count stays reachable as a secondary link to the sets listing.
    assert '/sets?studio={{ s.name | urlencode }}">{{ s.set_count }} set(s)</a>' in lst
    det = read('studio_detail.html')
    assert 'Sets in this studio' in det
    assert 'href="/sets?studio={{ studio.name | urlencode }}"' in det


def _loc_names(client, loc, ids, model):
    r = client.post(f'/api/locations/{loc}/similar-files?limit=500&model={model}', json={'exclude': []})
    assert r.status_code == 200, r.text
    rev = {v[0]: k for k, v in ids.items()}
    return [rev[c['id']] for c in r.json()['cards'] if c['id'] in rev]


def _loc_env(env):
    app, db, manual, ids, client = env
    # a member lying in a direction unrelated to every anchor, so the prompts decide the order
    cs = 'member'.ljust(40, 'x')
    fid = db.upsert_file_path('member.jpg', cs, size=10)
    db.insert_siglip_embedding(fid, _vec(e6=1).tobytes(), 'siglip-test')
    db.conn.commit()
    loc = manual.create_location('Kitchen')
    manual.add_file_location(cs, loc)
    return db, manual, ids, client, loc


@pytest.mark.parametrize('model', ['siglip', 'combined', 'place'])
def test_location_prompts_steer_ranking(env, model):
    db, manual, ids, client, loc = _loc_env(env)
    assert client.post(f'/api/prompts/location/{loc}',
                       json={'prompt': 'anchor-positive', 'polarity': 'positive'}).status_code == 200
    names = _loc_names(client, loc, ids, model)
    assert names[0] == 'near', names

    client.post(f'/api/prompts/location/{loc}', json={'prompt': 'anchor-negative', 'polarity': 'negative'})
    names = _loc_names(client, loc, ids, model)
    assert names.index('far') > names.index('neutral'), names


def test_location_prompts_do_not_leak_between_locations(env):
    db, manual, ids, client, loc = _loc_env(env)
    other = manual.create_location('Garage')
    manual.add_file_location('member'.ljust(40, 'x'), other)
    client.post(f'/api/prompts/location/{loc}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    assert _loc_names(client, loc, ids, 'siglip')[0] == 'near'
    assert _loc_names(client, other, ids, 'siglip')[0] != 'near'


def test_location_temp_prompts_steer_without_storing(env):
    db, manual, ids, client, loc = _loc_env(env)
    r = client.post(f'/api/locations/{loc}/similar-files?limit=500&model=siglip&temp_pos=anchor-positive',
                    json={'exclude': []})
    rev = {v[0]: k for k, v in ids.items()}
    assert rev[r.json()['cards'][0]['id']] == 'near'
    assert manual.list_entity_prompts('location', str(loc)) == []


def test_location_dino_model_ignores_prompts(env):
    db, manual, ids, client, loc = _loc_env(env)
    client.post(f'/api/prompts/location/{loc}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    r = client.post(f'/api/locations/{loc}/similar-files?limit=500&model=dino', json={'exclude': []})
    assert r.status_code == 200, r.text


def _studio_names(client, sid, ids, qs=''):
    r = client.post(f'/api/studios/{sid}/suggestions/next?count=10{qs}', json={'exclude': []})
    assert r.status_code == 200, r.text
    return _names(ids, r.json()['cards'])


def test_studio_kind_accepted_by_prompt_api(env):
    app, db, manual, ids, client = env
    sid = manual.create_studio('Acme')
    r = client.post(f'/api/prompts/studio/{sid}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    assert r.status_code == 200, r.text
    assert [p['prompt'] for p in client.get(f'/api/prompts/studio/{sid}').json()] == ['anchor-positive']
    assert manual.list_entity_prompts('studio', str(sid))[0]['prompt'] == 'anchor-positive'


def test_studio_cold_start_ranks_from_positive_prompt_alone(env):
    app, db, manual, ids, client = env
    sid = manual.create_studio('Acme')   # no member files at all
    client.post(f'/api/prompts/studio/{sid}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    names = _studio_names(client, sid, ids)
    assert names[0] == 'near', names
    assert set(names) == {'near', 'far', 'neutral'}


def test_studio_without_members_or_prompts_returns_nothing(env):
    app, db, manual, ids, client = env
    sid = manual.create_studio('Acme')
    assert _studio_names(client, sid, ids) == []


def test_studio_negative_prompt_steers_away(env):
    app, db, manual, ids, client = env
    sid = manual.create_studio('Acme')
    client.post(f'/api/prompts/studio/{sid}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    client.post(f'/api/prompts/studio/{sid}', json={'prompt': 'anchor-negative', 'polarity': 'negative'})
    names = _studio_names(client, sid, ids)
    assert names.index('far') > names.index('neutral'), names


def test_studio_members_excluded_and_steer_centroid(env):
    app, db, manual, ids, client = env
    sid = manual.create_studio('Acme')
    manual.add_file_studio(ids['far'][1], sid)           # a member: never suggested back
    names = _studio_names(client, sid, ids)
    assert 'far' not in names and set(names) == {'near', 'neutral'}, names
    # with a positive prompt pointing at 'near', the member 'far' still pulls the centroid
    client.post(f'/api/prompts/studio/{sid}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    assert _studio_names(client, sid, ids)[0] == 'near'


def test_studio_prompts_survive_rename(env):
    app, db, manual, ids, client = env
    sid = manual.create_studio('Acme')
    client.post(f'/api/prompts/studio/{sid}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    r = client.put('/api/studios/Acme', json={'name': 'Acme Films'})
    assert r.status_code == 200, r.text
    assert manual.get_studio(sid)['name'] == 'Acme Films'
    assert len(client.get(f'/api/prompts/studio/{sid}').json()) == 1
    assert _studio_names(client, sid, ids)[0] == 'near'


def test_studio_temp_prompts_steer_without_storing(env):
    app, db, manual, ids, client = env
    sid = manual.create_studio('Acme')
    assert _studio_names(client, sid, ids, '&temp_pos=anchor-positive')[0] == 'near'
    assert _studio_names(client, sid, ids) == []         # session-only: nothing stored, no centroid
    assert manual.list_entity_prompts('studio', str(sid)) == []


def test_studio_dino_model_ignores_prompts(env):
    app, db, manual, ids, client = env
    sid = manual.create_studio('Acme')
    client.post(f'/api/prompts/studio/{sid}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    r = client.post(f'/api/studios/{sid}/suggestions/next?count=10&model=dino', json={'exclude': []})
    assert r.status_code == 200, r.text
    assert r.json()['cards'] == []


def test_studio_detail_page_and_routes(env):
    app, db, manual, ids, client = env
    sid = manual.create_studio('Acme')
    r = client.get(f'/studios/{sid}')
    assert r.status_code == 200, r.text
    assert 'steering-summary' in r.text and 'data-kind="studio"' in r.text
    assert client.get('/studios/99999').status_code == 404
    assert client.post('/api/studios/99999/suggestions/next', json={'exclude': []}).status_code == 404
    assert client.get('/studios').status_code == 200


# ---- Prompts follow entity rename / merge / delete -------------------------

def _make_tag(manual, label):
    """Create a tag definition row and commit it (the API runs on its own DB
    connection, so an uncommitted write here would lock it out)."""
    manual._find_or_create_tag(label)
    manual.conn.commit()


def _raw_keys(manual, kind):
    """Every (entity_key, prompt, polarity) row stored for one kind."""
    cur = manual.conn.cursor()
    cur.execute('SELECT entity_key, prompt, polarity FROM entity_prompts WHERE kind = ? '
                'ORDER BY entity_key, prompt, polarity', (kind,))
    return [tuple(r) for r in cur.fetchall()]


def test_tag_rename_rekeys_prompts(env):
    app, db, manual, ids, client = env
    _make_tag(manual, 'car')
    client.post('/api/prompts/tag/car', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    client.post('/api/prompts/tag/car', json={'prompt': 'anchor-negative', 'polarity': 'negative'})

    r = client.put('/api/tags/car', json={'label': 'automobile'})
    assert r.status_code == 200, r.text
    assert client.get('/api/prompts/tag/car').json() == []
    moved = client.get('/api/prompts/tag/automobile').json()
    assert sorted((p['prompt'], p['polarity']) for p in moved) == [
        ('anchor-negative', 'negative'), ('anchor-positive', 'positive')]


def test_tag_merge_rename_moves_prompts_and_skips_duplicates(env):
    app, db, manual, ids, client = env
    _make_tag(manual, 'car')
    _make_tag(manual, 'automobile')
    # 'car' has a positive+negative prompt; 'automobile' already has the same positive one.
    manual.add_entity_prompt('tag', 'car', 'anchor-positive', 'positive')
    manual.add_entity_prompt('tag', 'car', 'anchor-negative', 'negative')
    manual.add_entity_prompt('tag', 'automobile', 'anchor-positive', 'positive')
    manual.add_entity_prompt('tag', 'automobile', 'a red car', 'positive')

    r = client.put('/api/tags/car', json={'label': 'automobile'})
    assert r.status_code == 200, r.text
    assert _raw_keys(manual, 'tag') == [
        ('automobile', 'a red car', 'positive'),
        ('automobile', 'anchor-negative', 'negative'),
        ('automobile', 'anchor-positive', 'positive'),   # one copy, not two
    ]


def test_tag_delete_removes_prompts(env):
    app, db, manual, ids, client = env
    _make_tag(manual, 'car')
    client.post('/api/prompts/tag/car', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    manual.add_entity_prompt('tag', 'boat', 'a sailboat', 'positive')   # unrelated, must stay

    r = client.delete('/api/tags/car')
    assert r.status_code == 200, r.text
    assert _raw_keys(manual, 'tag') == [('boat', 'a sailboat', 'positive')]


def test_category_delete_removes_prompts_rename_keeps_them(env):
    app, db, manual, ids, client = env
    cid = manual.create_category('Nature')
    client.post(f'/api/prompts/category/{cid}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})

    r = client.put(f'/api/categories/{cid}', json={'name': 'Wildlife'})
    assert r.status_code == 200, r.text
    assert len(client.get(f'/api/prompts/category/{cid}').json()) == 1   # keyed by id: untouched

    r = client.delete(f'/api/categories/{cid}')
    assert r.status_code == 200, r.text
    assert _raw_keys(manual, 'category') == []


def test_studio_merge_rename_moves_prompts_and_skips_duplicates(env):
    app, db, manual, ids, client = env
    old = manual.create_studio('Acme')
    new = manual.create_studio('Acme Films')
    manual.add_entity_prompt('studio', old, 'anchor-positive', 'positive')
    manual.add_entity_prompt('studio', old, 'anchor-negative', 'negative')
    manual.add_entity_prompt('studio', new, 'anchor-positive', 'positive')   # duplicate

    r = client.put('/api/studios/Acme', json={'name': 'Acme Films'})
    assert r.status_code == 200, r.text
    assert manual.get_studio(old) is None   # merged: old id is gone
    assert _raw_keys(manual, 'studio') == [
        (str(new), 'anchor-negative', 'negative'),
        (str(new), 'anchor-positive', 'positive'),
    ]


def test_set_merge_moves_prompts_and_delete_removes_them(env):
    app, db, manual, ids, client = env
    a = manual.create_set('Set A')
    b = manual.create_set('Set B')
    manual.add_entity_prompt('set', a, 'anchor-positive', 'positive')
    manual.add_entity_prompt('set', a, 'anchor-negative', 'negative')
    manual.add_entity_prompt('set', b, 'anchor-positive', 'positive')

    manual.merge_sets(source_id=a, dest_id=b)
    assert _raw_keys(manual, 'set') == [
        (str(b), 'anchor-negative', 'negative'),
        (str(b), 'anchor-positive', 'positive'),
    ]

    r = client.delete(f'/api/sets/{b}')
    assert r.status_code == 200, r.text
    assert _raw_keys(manual, 'set') == []


def test_location_delete_removes_prompts(env):
    app, db, manual, ids, client = env
    lid = manual.create_location('Beach')
    client.post(f'/api/prompts/location/{lid}', json={'prompt': 'anchor-positive', 'polarity': 'positive'})
    r = client.delete(f'/api/locations/{lid}')
    assert r.status_code == 200, r.text
    assert _raw_keys(manual, 'location') == []


def test_move_entity_prompts_same_key_is_noop(tmp_path):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    _db, _errors, manual = app.state.dbs
    manual.add_entity_prompt('tag', 'car', 'a red car', 'positive')
    assert manual.move_entity_prompts('tag', 'car', 'car') == 0
    assert [p['prompt'] for p in manual.list_entity_prompts('tag', 'car')] == ['a red car']


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))


def test_set_rename_collision_ignores_whitespace_and_case(tmp_path):
    from media_manager.database import Database
    os.makedirs(tmp_path / '.media')
    Database(str(tmp_path / '.media' / 'media.db'))
    c = TestClient(create_app(str(tmp_path)))
    c.post('/api/sets', json={'name': 'Foo Bar'})
    b = c.post('/api/sets', json={'name': 'Other'}).json()
    for n in ('foo bar', 'Foo  Bar', 'Foo Bar', ' Foo Bar '):
        r = c.put(f"/api/sets/{b['id']}", json={'name': n})
        assert r.status_code == 409 and r.json()['conflict'] == 'name', n
