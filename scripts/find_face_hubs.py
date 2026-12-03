#!/usr/bin/env python3
"""List suspected face 'hubs': faces similar (cosine > --threshold) to unusually many
faces across many distinct files and identities. Garbage embeddings (wrong-orientation
reads, unaligned fallbacks) behave like this and catch everything in bulk matching.

Read-only. Usage:
    scripts/find_face_hubs.py /path/to/.media/media.db [--manual PATH] [--threshold 0.55] [--top 40]

media.db holds the auto-detected faces; manual.db (default: next to media.db) holds
the named/hand-made faces with their trust tier. Both are loaded and compared together.
"""
import argparse
import json
import os
import sqlite3
import sys

import numpy as np


def _ro(path):
    return sqlite3.connect(f'file:{path}?mode=ro', uri=True)


def load(media_db, manual_db):
    rows = []  # dict per face
    con = _ro(media_db)
    for fid, cs, bbox, emb, det, ident, angle, nv in con.execute(
            'SELECT f.id, fl.checksum, f.bbox, f.embedding, f.det_score, f.identity, f.angle, f.norm_version '
            'FROM faces f JOIN files fl ON fl.id = f.file_id'):
        x1, y1, x2, y2 = json.loads(bbox)
        rows.append(dict(ref=f'auto:{fid}', file=cs, emb=emb, det=det, ident=ident, angle=angle,
                         nv=nv, area=(x2 - x1) * (y2 - y1), trust=None))
    con.close()
    if manual_db and os.path.exists(manual_db):
        con = _ro(manual_db)
        cols = {r[1] for r in con.execute('PRAGMA table_info(faces)')}
        trust = 'trust' if 'trust' in cols else '0'
        for fid, cs, ident, x1, y1, x2, y2, emb, tr in con.execute(
                f'SELECT id, checksum, identity, x1, y1, x2, y2, embedding, {trust} '
                'FROM faces WHERE rejected = 0'):
            rows.append(dict(ref=f'manual:{fid}', file=cs, emb=emb, det=None, ident=ident, angle=None,
                             nv=None, area=(x2 - x1) * (y2 - y1), trust=tr))
        con.close()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('media_db')
    ap.add_argument('--manual', help='manual.db path (default: sibling of media_db)')
    ap.add_argument('--threshold', type=float, default=0.55)
    ap.add_argument('--top', type=int, default=40)
    a = ap.parse_args()
    manual = a.manual or os.path.join(os.path.dirname(os.path.abspath(a.media_db)), 'manual.db')
    rows = load(a.media_db, manual)
    rows = [r for r in rows if r['emb'] and len(r['emb']) % 4 == 0]
    if not rows:
        sys.exit('no faces found')
    dim = len(rows[0]['emb']) // 4
    rows = [r for r in rows if len(r['emb']) == dim * 4]
    mat = np.stack([np.frombuffer(r['emb'], np.float32) for r in rows])
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
    files = np.array([r['file'] for r in rows])
    idents = np.array([r['ident'] or '' for r in rows])
    stats = []
    for s in range(0, len(rows), 2048):
        sims = mat[s:s + 2048] @ mat.T
        for k in range(sims.shape[0]):
            i = s + k
            m = sims[k] > a.threshold
            m[i] = False
            n = int(m.sum())
            if n:
                stats.append((n, len({*files[m]}), len({*idents[m]} - {''}), i))
    stats.sort(reverse=True)
    print(f'{len(rows)} faces, threshold {a.threshold}; top {a.top} by neighbour count')
    print(f'{"ref":<14}{"nbrs":>6}{"files":>6}{"ids":>5}{"det":>6}{"area":>8}{"angle":>7}{"nv":>4}  identity (trust)')
    for n, nf, ni, i in stats[:a.top]:
        r = rows[i]
        det = '-' if r['det'] is None else f"{r['det']:.2f}"
        ang = '-' if r['angle'] is None else f"{r['angle']:.0f}"
        nv = '-' if r['nv'] is None else r['nv']
        who = (r['ident'] or '(unnamed)') + (f" (t{r['trust']})" if r['trust'] is not None else '')
        print(f"{r['ref']:<14}{n:>6}{nf:>6}{ni:>5}{det:>6}{r['area']:>8.0f}{ang:>7}{nv:>4}  {who}")


if __name__ == '__main__':
    main()
