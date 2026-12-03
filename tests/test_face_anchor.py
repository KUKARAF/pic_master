"""Anchor padlock on /photo/{file_id} — POST /api/faces/{ref}/anchor.

Toggles exactly one face's trust-3 "anchor" status (see person_cleanup.py) without
touching its identity or any sibling face of the same person: the same trust state
/person/{name}/cleanup's anchor picker flips (ManualDB.set_cleanup_anchors), just
scoped to one face at a time (ManualDB.set_face_anchor).

Run: python tests/test_face_anchor.py   (or python -m pytest tests/test_face_anchor.py)
"""
import os
import tempfile

import numpy as np
from fastapi.testclient import TestClient

from media_manager import person_cleanup as pc
from media_manager.web import create_app


def run():
    root = tempfile.mkdtemp()
    os.makedirs(os.path.join(root, '.media'), exist_ok=True)
    app = create_app(root)
    manual = app.state.dbs[2]
    client = TestClient(app)
    emb = np.ones(512, dtype=np.float32).tobytes()

    def face(name, trust, origin, favorite=0):
        fid = manual.add_manual_face('cs%d' % fid_counter[0], (0, 0, 10, 10), emb, 100, 100)
        fid_counter[0] += 1
        manual.conn.execute(
            'UPDATE faces SET identity = ?, trust = ?, origin = ?, favorite = ? WHERE id = ?',
            (name, trust, origin, favorite, fid))
        manual.conn.commit()
        return fid
    fid_counter = [0]

    # --- An ordinary auto-matched face (trust 1): toggle to anchor and back. ---
    auto_face = face('Ann', pc.TRUST_AUTO, 'auto')
    ref = 'manual:%d' % auto_face
    assert pc.face_trust(manual.get_face(auto_face)) == pc.TRUST_AUTO

    r = client.post('/api/faces/%s/anchor' % ref, json={'anchor': True})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body == {'face_id': ref, 'trust': 3, 'is_anchor': True, 'locked': False, 'changed': True}
    row = manual.get_face(auto_face)
    assert row['trust'] == 3 and row['origin'] == 'human'
    # cleanup_person.html's own logic (person_cleanup.face_trust) agrees.
    assert pc.face_trust(row) == 3

    r = client.post('/api/faces/%s/anchor' % ref, json={'anchor': False})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body == {'face_id': ref, 'trust': 1, 'is_anchor': False, 'locked': False, 'changed': True}
    row = manual.get_face(auto_face)
    assert row['trust'] == 1 and row['origin'] == 'auto'          # restored exactly

    # Un-picking again (already not an anchor) is a no-op, not an error.
    r = client.post('/api/faces/%s/anchor' % ref, json={'anchor': False})
    assert r.status_code == 200
    assert r.json()['changed'] is False and r.json()['trust'] == 1

    # --- Toggling one face never touches a sibling face of the same identity. ---
    sibling = face('Ann', pc.TRUST_AUTO, 'auto')
    client.post('/api/faces/manual:%d/anchor' % auto_face, json={'anchor': True})
    assert manual.get_face(sibling)['trust'] == pc.TRUST_AUTO
    client.post('/api/faces/manual:%d/anchor' % auto_face, json={'anchor': False})

    # --- A hand-set anchor that was never "picked" (named directly) is locked: can be
    # confirmed as an anchor (no-op, already one) but not un-anchored here, exactly
    # like the locked faces on /person/{name}/cleanup. ---
    direct = manual.add_manual_face('cs-direct', (0, 0, 10, 10), emb, 100, 100)
    manual.assign_identity(direct, 'Ann')   # default trust=3, no person_cleanup_anchors record
    dref = 'manual:%d' % direct
    assert manual.get_face(direct)['trust'] == 3

    r = client.post('/api/faces/%s/anchor' % dref, json={'anchor': True})
    assert r.json() == {'face_id': dref, 'trust': 3, 'is_anchor': True, 'locked': False, 'changed': False}

    r = client.post('/api/faces/%s/anchor' % dref, json={'anchor': False})
    assert r.json() == {'face_id': dref, 'trust': 3, 'is_anchor': True, 'locked': True, 'changed': False}
    assert manual.get_face(direct)['trust'] == 3       # untouched

    # --- A favorited pick keeps its anchor status even when un-picked (mirrors
    # test_picking_promotes_and_unpicking_demotes in test_person_cleanup.py). ---
    picked = face('Ann', pc.TRUST_AUTO, 'auto')
    client.post('/api/faces/manual:%d/anchor' % picked, json={'anchor': True})
    manual.bump_face_favorite(picked, 1)
    r = client.post('/api/faces/manual:%d/anchor' % picked, json={'anchor': False})
    assert r.json()['locked'] is True and r.json()['changed'] is False
    assert manual.get_face(picked)['trust'] == 3

    # --- An unnamed face has no identity to anchor: rejected, not silently accepted. ---
    unnamed = manual.add_manual_face('cs-unnamed', (0, 0, 10, 10), emb, 100, 100)
    r = client.post('/api/faces/manual:%d/anchor' % unnamed, json={'anchor': True})
    assert r.status_code == 400, r.text

    # Auto-detected (never-named) refs and malformed refs are rejected too.
    assert client.post('/api/faces/auto:1/anchor', json={'anchor': True}).status_code == 400
    assert client.post('/api/faces/nope/anchor', json={'anchor': True}).status_code == 400

    # --- /photo/{file_id} renders the padlock only for named faces, closed/open to
    # match is_anchor. ---
    db = app.state.dbs[0]
    checksum = 'cs%d' % fid_counter[0]
    fid_counter[0] += 1
    file_id = db.upsert_file_path('photo.jpg', checksum, size=100)
    db.conn.commit()
    face_named = manual.add_manual_face(checksum, (0, 0, 10, 10), emb, 100, 100)
    manual.assign_identity(face_named, 'Ann')   # trust 3 -> closed padlock
    face_unknown = manual.add_manual_face(checksum, (20, 20, 30, 30), emb, 100, 100)
    page = client.get('/photo/%d' % file_id)
    assert page.status_code == 200
    assert 'face-anchor-btn' in page.text and '🔒' in page.text
    # The unnamed face's chip still renders, just without an anchor button.
    assert 'manual:%d' % face_unknown in page.text

    print('OK  toggling a named face to anchor and back changes the stored trust (person_cleanup.face_trust agrees)')
    print('OK  toggling one face never touches a sibling face of the same identity')
    print('OK  a directly hand-set anchor is locked: can be confirmed, not un-set')
    print('OK  a favorited pick stays an anchor when un-picked')
    print('OK  an unnamed/auto/malformed face ref is rejected (400), not silently accepted')
    print('OK  /photo renders the padlock only for named faces')
    print('ALL ASSERTIONS PASSED')


def test_face_anchor():
    run()


if __name__ == '__main__':
    run()
