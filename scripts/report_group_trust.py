#!/usr/bin/env python3
"""READ-ONLY report of faces that sit at trust 2 and look like they came from face-group
approval (or the other paths that promote at trust 2 without setting reviewed_ok).

Usage:
    scripts/report_group_trust.py /path/to/.media/manual.db [--media PATH] [--min-det 0.5]
                                  [--min-px 40] [--top 40]

Opens both databases with mode=ro; changes nothing, migrates nothing.

Heuristic ("looks group-approved"): trust = 2, origin 'human', bbox_source 'auto',
reviewed_ok = 0, not favorite / profile picture, has a source_face_id (promoted from a
media.db auto face). No column records WHICH path set trust 2, so face-group approve is
INDISTINGUISHABLE from the bulk confirm-above-threshold and other promote_auto_face(trust=2)
callers: treat the numbers as an upper bound. Swipe approvals set reviewed_ok = 1 and are
excluded from the suspect set (counted separately).

--media (default: media.db next to manual.db) supplies det_score for the source face; when
it cannot be opened, only the box-size check is applied.
"""
import argparse
import os
import sqlite3
import sys
from collections import defaultdict


def _ro(path):
    return sqlite3.connect(f'file:{path}?mode=ro', uri=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('manual_db')
    ap.add_argument('--media')
    ap.add_argument('--min-det', type=float, default=0.5)
    ap.add_argument('--min-px', type=float, default=40)
    ap.add_argument('--top', type=int, default=40)
    a = ap.parse_args(argv)

    media_path = a.media or os.path.join(os.path.dirname(os.path.abspath(a.manual_db)), 'media.db')
    con = _ro(a.manual_db)
    cols = {r[1] for r in con.execute('PRAGMA table_info(faces)')}
    if 'trust' not in cols:
        print('faces.trust does not exist in this database (pre-trust schema): nothing to report')
        return 0
    reviewed = 'reviewed_ok' if 'reviewed_ok' in cols else '0'
    fav = 'favorite' if 'favorite' in cols else '0'
    prof = 'profile_at' if 'profile_at' in cols else 'NULL'
    rows = con.execute(
        f"SELECT id, identity, x1, y1, x2, y2, source_face_id, {reviewed}, {fav}, {prof} FROM faces "
        "WHERE trust = 2 AND identity IS NOT NULL AND rejected = 0 AND origin = 'human' "
        "AND bbox_source = 'auto'").fetchall()

    det = {}
    try:
        mcon = _ro(media_path)
        src = [r[6] for r in rows if r[6] is not None]
        for i in range(0, len(src), 500):
            ch = src[i:i + 500]
            for fid, d in mcon.execute(
                    f"SELECT id, det_score FROM faces WHERE id IN ({','.join('?' * len(ch))})", ch):
                det[fid] = d
    except sqlite3.Error as e:
        print(f'(media.db not usable, det_score checks skipped: {e})', file=sys.stderr)

    per = defaultdict(lambda: [0, 0])   # identity -> [suspected group-approved, low quality]
    low = []
    swiped = 0
    for fid, ident, x1, y1, x2, y2, sfid, rev, fv, pa in rows:
        if rev:
            swiped += 1
            continue
        if fv or pa or sfid is None:
            continue
        per[ident][0] += 1
        px = min((x2 or 0) - (x1 or 0), (y2 or 0) - (y1 or 0))
        d = det.get(sfid)
        why = []
        if d is not None and d < a.min_det:
            why.append(f'det={d:.2f}')
        if px < a.min_px:
            why.append(f'box={px:.0f}px')
        if why:
            per[ident][1] += 1
            low.append((ident, fid, ', '.join(why)))

    total = sum(v[0] for v in per.values())
    print(f'trust-2 human auto-source faces: {len(rows)}  (swipe-approved, reviewed_ok=1: {swiped})')
    print(f'suspected group-approved (indistinguishable from bulk confirm): {total} '
          f'across {len(per)} identities; low quality: {len(low)}')
    print('\nPer identity (suspected / low-quality), largest first:')
    for ident, (n, lq) in sorted(per.items(), key=lambda kv: -kv[1][0])[:a.top]:
        print(f'  {ident!r:40} {n:6d} {lq:6d}')
    if low:
        print(f'\nLow det_score / small box (first {a.top}):')
        for ident, fid, why in low[:a.top]:
            print(f'  face {fid:8d} {ident!r:30} {why}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
