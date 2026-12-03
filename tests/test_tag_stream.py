"""Prompt-anchored tag stream: rank the library against a free-text SigLIP 2
query via POST /api/tag-stream/suggestions/next, with zero prior tagged
examples required (the text embedding is folded into _next_tag_suggestions as
an extra always-present "positive" -- see its `text_vec` param).

All fakes: hand-built low-dimensional vectors written straight into the siglip
embedding table (no model, no GPU), and a fake SigLIP embedder monkeypatched
onto web._get_siglip_embedder so embed_text() is controllable -- same pattern
as test_siglip_dino_web.py's FakeEmb.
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
    def __init__(self, text_vec):
        self._text_vec = text_vec

    def embed_text(self, text):
        return self._text_vec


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

    # Nothing is tagged 'car' yet anywhere -- the cold-start case this
    # feature exists for.
    add('redcar', e0=1)                 # closest to the query vector below
    add('bluecar', e0=1, e1=0.3)         # related, but further from the query
    add('tree', e2=1)                   # unrelated
    db.conn.commit()

    # The query vector points at e0 -- same direction as 'redcar'.
    monkeypatch.setattr(web, '_get_siglip_embedder', lambda: FakeEmb(_vec(e0=1)))
    return app, db, manual, ids, TestClient(app)


def _next(client, label='car', query='a red car', **extra):
    params = {'label': label, 'query': query, 'count': 10, **extra}
    return client.post('/api/tag-stream/suggestions/next', params=params, json={'exclude': []})


def _names(cards, ids):
    rev = {v[0]: k for k, v in ids.items()}
    return [rev[c['file_id']] for c in cards]


def test_cold_start_ranks_by_text_query(env):
    app, db, manual, ids, client = env
    r = _next(client)
    assert r.status_code == 200, r.text
    cards = r.json()['cards']
    names = _names(cards, ids)
    # Every candidate shows up (no prior tag rows to exclude anything), best
    # match to the query vector first.
    assert names[0] == 'redcar', names
    assert set(names) == {'redcar', 'bluecar', 'tree'}


def test_confirm_persists_real_tag_and_removes_from_stream(env):
    app, db, manual, ids, client = env
    fid, _cs = ids['redcar']
    r = client.post(f'/api/files/{fid}/tags', json={'tag': 'car', 'polarity': 'positive'})
    assert r.status_code == 200, r.text

    r = _next(client)
    cards = r.json()['cards']
    names = _names(cards, ids)
    # Decided files (confirmed OR rejected) are never re-suggested for the
    # same label -- manual.get_decided_checksums_for_tag covers both.
    assert 'redcar' not in names, names
    assert set(names) == {'bluecar', 'tree'}


def test_reject_persists_negative_and_also_removed_from_stream(env):
    app, db, manual, ids, client = env
    fid, _cs = ids['bluecar']
    r = client.post(f'/api/files/{fid}/tags', json={'tag': 'car', 'polarity': 'negative'})
    assert r.status_code == 200, r.text

    r = _next(client)
    names = _names(r.json()['cards'], ids)
    assert 'bluecar' not in names, names
    assert set(names) == {'redcar', 'tree'}


def test_empty_label_or_query_is_400(env):
    app, db, manual, ids, client = env
    r = _next(client, label='   ')
    assert r.status_code == 400, r.text
    r = _next(client, query='   ')
    assert r.status_code == 400, r.text


if __name__ == '__main__':
    import pytest as _pytest
    raise SystemExit(_pytest.main([__file__, '-q']))
