"""Hybrid text + image-similarity search: the /photo/{id} page's 🔍 find-split
segment (POST /api/files/{id}/text-similarity-search).

"Ignore photo" checked is pure text search in the SigLIP 2 space, same ranking math
as /api/search/siglip-text. Unchecked (the default), the query vector blends
this photo's own whole-image embedding with the typed text's embedding via the
standard CLIP-style combined-query trick: L2-normalize both, sum, re-normalize.

All fakes: hand-built low-dimensional vectors written straight into the siglip
embedding table (no model, no GPU), and a fake SigLIP embedder monkeypatched
onto web._get_siglip_embedder for embed_text() -- same pattern as
test_prompt_stream_files.py / test_entity_prompts.py.
"""
import os
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

from media_manager import web
from media_manager.web import create_app


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


# Text embeds to the X axis. The SUBJECT photo (the one the 🔍 button lives on)
# sits on the orthogonal Y axis, so blending it in moves the query off the pure
# text direction. 'cand_text' sits exactly on the text axis (best text-only
# match); 'cand_blend' sits exactly on the blended (text+subject) axis -- so
# text-only and blended modes must rank those two in OPPOSITE order. 'cand_far'
# is orthogonal to everything, a stable last place in both modes.
TEXT_VEC = _unit([1, 0, 0, 0])
SUBJECT_VEC = _unit([0, 1, 0, 0])
CAND_TEXT_VEC = _unit([1, 0, 0, 0])
CAND_BLEND_VEC = _unit([1, 1, 0, 0])
CAND_FAR_VEC = _unit([0, 0, 1, 0])


class FakeEmb:
    """embed_text maps the one known phrase to a fixed vector; anything else errors
    (so a typo in a test shows up loudly instead of silently ranking by garbage)."""
    VOCAB = {'black laptop': TEXT_VEC}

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

    def add(name, vec=None):
        cs = (name * 12)[:40].ljust(40, 'x')
        fid = db.upsert_file_path(name + '.jpg', cs, size=10)
        if vec is not None:
            db.insert_siglip_embedding(fid, vec.tobytes(), 'siglip-test')
        ids[name] = (fid, cs)
        return fid

    add('subject', SUBJECT_VEC)
    add('cand_text', CAND_TEXT_VEC)
    add('cand_blend', CAND_BLEND_VEC)
    add('cand_far', CAND_FAR_VEC)
    add('subject_no_emb', None)  # a second "current photo" with no embedding at all
    db.conn.commit()

    monkeypatch.setattr(web, '_get_siglip_embedder', lambda: FakeEmb())
    return app, db, manual, ids, TestClient(app)


def _search(client, file_id, query='black laptop', ignore_photo=False):
    return client.post(f'/api/files/{file_id}/text-similarity-search',
                        json={'query': query, 'ignore_photo': ignore_photo})


def _names(results, ids):
    rev = {v[0]: k for k, v in ids.items()}
    return [rev[r['file_id']] for r in results if r['file_id'] in rev]


def test_text_only_mode_ranks_by_text_alone(env):
    """ignore_photo=True ignores the subject's own embedding --
    'cand_text' (identical to the query vector) must beat 'cand_blend'."""
    _app, _db, _manual, ids, client = env
    r = _search(client, ids['subject'][0], ignore_photo=True)
    assert r.status_code == 200, r.text
    data = r.json()
    names = _names(data['results'], ids)
    assert names.index('cand_text') < names.index('cand_blend') < names.index('cand_far')
    assert len(data['cards']) == len(data['results'])


def test_blended_mode_differs_from_text_only(env):
    """ignore_photo=False blends in the subject's own embedding -- 'cand_blend'
    (which sits exactly on the blended axis) must now beat 'cand_text', the
    opposite order from text-only mode."""
    _app, _db, _manual, ids, client = env
    text_only = _names(_search(client, ids['subject'][0], ignore_photo=True).json()['results'], ids)
    blended_resp = _search(client, ids['subject'][0], ignore_photo=False)
    assert blended_resp.status_code == 200, blended_resp.text
    blended = _names(blended_resp.json()['results'], ids)

    assert text_only.index('cand_text') < text_only.index('cand_blend')
    assert blended.index('cand_blend') < blended.index('cand_text')
    assert blended != text_only
    # 'cand_far' stays last either way -- orthogonal to both axes.
    assert blended[-1] == 'cand_far' == text_only[-1]


def test_current_photo_never_in_its_own_results(env):
    """The subject's own id must never appear among its own results, in either mode."""
    _app, _db, _manual, ids, client = env
    subject_fid = ids['subject'][0]
    for ignore_photo in (True, False):
        r = _search(client, subject_fid, ignore_photo=ignore_photo)
        assert r.status_code == 200, r.text
        result_ids = [res['file_id'] for res in r.json()['results']]
        assert subject_fid not in result_ids


def test_empty_query_is_400(env):
    _app, _db, _manual, ids, client = env
    subject_fid = ids['subject'][0]
    assert _search(client, subject_fid, query='').status_code == 400
    assert _search(client, subject_fid, query='   ').status_code == 400


def test_embed_failure_is_502(env):
    _app, _db, _manual, ids, client = env
    assert _search(client, ids['subject'][0], query='boom').status_code == 502


def test_no_photo_embedding_falls_back_to_text_only_with_message(env):
    """Blended mode requested on a photo with no siglip embedding yet must fall back
    to text-only (not 500), carrying a 'message' explaining the fallback -- the same
    ranking a text-only call would give."""
    _app, _db, _manual, ids, client = env
    no_emb_fid = ids['subject_no_emb'][0]

    r = _search(client, no_emb_fid, ignore_photo=False)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data['message']
    assert data['no_embedding'] is False  # the SPACE has embeddings; only this photo lacks one

    text_only = _search(client, no_emb_fid, ignore_photo=True)
    assert _names(data['results'], ids) == _names(text_only.json()['results'], ids)


def test_unknown_file_id_is_404(env):
    _app, _db, _manual, _ids, client = env
    assert _search(client, 999999).status_code == 404


def test_photo_page_renders_and_find_by_text_button_replaces_static_span(env):
    """/photo's find-split pill: the old purely-decorative <span class="is-static">
    is gone, replaced by a real clickable .find-by-text-btn segment."""
    _app, _db, _manual, ids, client = env
    r = client.get(f"/photo/{ids['subject'][0]}")
    assert r.status_code == 200, r.text[:500]
    assert 'find-by-text-btn' in r.text
    assert 'find-by-text-form' in r.text
    assert 'find-by-text-ignore-photo' in r.text
    # "Ignore photo" is unticked by default: the photo's own embedding is blended in.
    assert re.search(r'id="find-by-text-ignore-photo"\s*>', r.text), 'checkbox must not be checked'
    assert 'split-seg is-static' not in r.text


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
