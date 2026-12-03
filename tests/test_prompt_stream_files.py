"""Prompt stream: the /files toolbar's free-text swipe explorer (POST
/api/files/prompt-stream/next + GET /files's "🔮 Prompt stream" button).

Pure exploration -- unlike every other swipe stream in this app, swiping here
never writes anything to the database. Confirm/reject only bias the ORDER of
the next batch for this session (a lightweight session-only Rocchio nudge,
see web.py's _next_prompt_stream_cards), never persisted anywhere.

All fakes: hand-built low-dimensional vectors written straight into the siglip
embedding table (no model, no GPU), and a fake SigLIP embedder monkeypatched
onto web._get_siglip_embedder for embed_text() -- same pattern as
test_entity_prompts.py / test_tag_suggestions.py.
"""
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from media_manager import web
from media_manager.web import create_app


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


# 'near' matches the query vector exactly. 'far' sits on an orthogonal axis
# with a small NEGATIVE nudge toward the query axis (so its baseline score is
# slightly below zero, strictly worse than 'neutral'). 'neutral' sits on its
# own orthogonal axis with a small POSITIVE nudge (slightly above zero) --
# this keeps baseline ranking deterministic (no exact-zero ties to break)
# while still being near-orthogonal to the query for 'far'/'neutral' alike.
QUERY_VEC = _unit([1, 0, 0, 0, 0, 0, 0, 0])
NEAR_VEC = _unit([1, 0, 0, 0, 0, 0, 0, 0])
FAR_VEC = _unit([-0.05, 1, 0, 0, 0, 0, 0, 0])
NEUTRAL_VEC = _unit([0.02, 0, 0, 0, 0, 1, 0, 0])


class FakeEmb:
    """embed_text maps the one known phrase to a fixed vector; anything else errors
    (so a typo in a test shows up loudly instead of silently ranking by garbage)."""
    VOCAB = {'red car': QUERY_VEC}

    def embed_text(self, text):
        if text == 'boom':
            raise RuntimeError('worker down')
        if text not in self.VOCAB:
            raise KeyError(f'unexpected test query {text!r}')
        return self.VOCAB[text]


@pytest.fixture
def env(tmp_path, monkeypatch):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    db, _errors, manual = app.state.dbs
    ids = {}

    def add(name, vec):
        cs = (name * 12)[:40].ljust(40, 'x')
        fid = db.upsert_file_path(name + '.jpg', cs, size=10)
        db.insert_siglip_embedding(fid, vec.tobytes(), 'siglip-test')
        ids[name] = (fid, cs)
        return fid

    add('near', NEAR_VEC)
    add('far', FAR_VEC)
    add('neutral', NEUTRAL_VEC)
    db.conn.commit()

    monkeypatch.setattr(web, '_get_siglip_embedder', lambda: FakeEmb())
    return app, db, manual, ids, TestClient(app)


def _next(client, query='red car', count=10, exclude=None, bias_file_id=None, bias=None):
    params = {'query': query, 'count': str(count)}
    if bias_file_id is not None:
        params['bias_file_id'] = str(bias_file_id)
        params['bias'] = bias
    return client.post('/api/files/prompt-stream/next', params=params,
                        json={'exclude': exclude or []})


def _names(cards, ids):
    rev = {v[0]: k for k, v in ids.items()}
    return [rev[c['file_id']] for c in cards]


def test_ranks_by_query_best_match_first(env):
    """'red car' embeds to the query vector -- 'near' (identical vector) must
    come out on top, worse-than-zero 'far' must come out last."""
    _app, _db, _manual, ids, client = env
    r = _next(client)
    assert r.status_code == 200, r.text
    cards = r.json()['cards']
    names = _names(cards, ids)
    assert names == ['near', 'neutral', 'far'], names
    # every card went through _attach_file_meta and carries the swipe contract
    assert all('filename' in c for c in cards)
    assert all('ref' in c and 'file_id' in c and 'score' in c for c in cards)


def test_empty_query_is_400(env):
    _app, _db, _manual, _ids, client = env
    assert _next(client, query='').status_code == 400
    assert _next(client, query='   ').status_code == 400


def test_embed_failure_is_502(env):
    _app, _db, _manual, _ids, client = env
    assert _next(client, query='boom').status_code == 502


def test_exclude_ids_omit_already_seen_cards(env):
    """The swipe exclude mechanism (SwipeExcludeBody.exclude) must drop a card
    already seen this session, the same contract every other swipe refill
    endpoint honors."""
    _app, _db, _manual, ids, client = env
    first = _next(client, count=1).json()['cards']  # just the top match: 'near'
    seen_refs = [c['ref'] for c in first]
    assert seen_refs == [str(ids['near'][0])]

    r = _next(client, exclude=seen_refs)
    assert r.status_code == 200, r.text
    names = _names(r.json()['cards'], ids)
    assert 'near' not in names
    assert set(names) == {'far', 'neutral'}


def test_bias_resort_changes_order(env):
    """Biasing on 'far's own embedding must move it relative to 'neutral':
    'confirm' should pull it ahead of 'neutral' (it baseline-ranks behind);
    'reject' should push it even further behind. The two biased orders must
    differ -- this is the whole point of the re-sort, and it must never
    persist anything (no tag/category/set endpoint exists for this stream)."""
    _app, _db, _manual, ids, client = env
    baseline = _names(_next(client).json()['cards'], ids)
    assert baseline.index('far') > baseline.index('neutral')

    confirmed = _names(
        _next(client, bias_file_id=ids['far'][0], bias='confirm').json()['cards'], ids)
    rejected = _names(
        _next(client, bias_file_id=ids['far'][0], bias='reject').json()['cards'], ids)

    assert confirmed.index('far') < confirmed.index('neutral'), confirmed
    assert rejected.index('far') > rejected.index('neutral'), rejected
    assert confirmed.index('far') < rejected.index('far')


def test_bias_file_with_no_embedding_in_space_is_ignored(env):
    """An unknown/missing bias_file_id must not 500 -- just no bias applied."""
    _app, _db, _manual, _ids, client = env
    r = _next(client, bias_file_id=999999, bias='confirm')
    assert r.status_code == 200, r.text


def test_files_page_renders_and_has_prompt_stream_button(env):
    _app, _db, _manual, _ids, client = env
    r = client.get('/files')
    assert r.status_code == 200, r.text
    assert 'prompt-stream-toggle-btn' in r.text
    assert '🔮 Prompt stream' in r.text


def test_prompt_stream_feed_page_renders_with_phrase(env):
    """Start on /files opens the swipe-up/down feed (same view as /random), carrying
    the phrase in ?q= and paging through the prompt-stream endpoint."""
    _app, _db, _manual, _ids, client = env
    r = client.get('/prompt-stream', params={'q': 'red car'})
    assert r.status_code == 200, r.text
    assert 'id="feed"' in r.text
    assert 'var query = "red car"' in r.text
    assert '/api/files/prompt-stream/next' in r.text


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
