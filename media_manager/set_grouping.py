"""Collapse swipe-suggestion candidates that share a set into ONE set card.

Pure logic (no DB): web.py's `_group_cards_by_set` feeds it the candidate cards, a
{file_id: [{'id','name','studio'}, ...]} membership map and a member counter.

Contract for the cards it returns (every swipe page that groups relies on this):
  * an individual card is passed through UNCHANGED (ref, score, ...);
  * a set card is {'kind': 'set', 'ref': 'set:<id>', 'set_id', 'set_name', 'studio',
    'member_count' (photos approval will touch, supplied by the caller),
    'candidate_count', 'candidate_file_ids' (best score first, deterministic),
    'preview_file_ids' (<= PREVIEW_MAX of them), 'file_id' (the representative =
    best-scoring candidate, used for the image/meta), 'score'}.
    `score` is the MAX candidate score of the set: one great photo is enough to
    surface the whole shoot, and it stays comparable with individual cards' scores
    so mixed cards keep ranking by score.
  * approving a set card writes in bulk, so the auto-approve helper
    (app.js wireSwipeAutoControls) must never fire on cards with kind == 'set'.
"""
PREVIEW_MAX = 4


def group_cards_by_set(cards, sets_by_file, member_count=None, min_candidates=2):
    """Group `cards` (dicts with 'file_id' and 'score') by set.

    A photo in several sets goes to the set where it has the most candidate
    companions; ties break on the highest candidate score, then the lowest set id
    (greedy, largest sets first, so the result is deterministic). A set that ends up
    with fewer than `min_candidates` candidates stays as ordinary individual cards,
    as do photos in no set. Returns the mixed list sorted by score (desc), stable.
    """
    per_set = {}   # set_id -> {'info': {...}, 'cards': [card, ...]}
    for c in cards:
        for s in sets_by_file.get(c['file_id'], []):
            per_set.setdefault(s['id'], {'info': s, 'cards': []})['cards'].append(c)

    def key(sid):
        grp = per_set[sid]['cards']
        return (-len(grp), -max(c['score'] for c in grp), sid)

    taken = {}   # file_id -> set_id
    chosen = {}  # set_id -> [cards]
    for sid in sorted(per_set, key=key):
        members = [c for c in per_set[sid]['cards'] if c['file_id'] not in taken]
        if len(members) < min_candidates:
            continue
        for c in members:
            taken[c['file_id']] = sid
        chosen[sid] = members

    out = [c for c in cards if c['file_id'] not in taken]
    for sid, members in chosen.items():
        members = sorted(members, key=lambda c: (-c['score'], c['file_id']))
        info = per_set[sid]['info']
        ids = [c['file_id'] for c in members]
        out.append({
            'kind': 'set',
            'ref': f'set:{sid}',
            'set_id': sid,
            'set_name': info.get('name'),
            'studio': info.get('studio'),
            'member_count': member_count(sid) if member_count else len(ids),
            'candidate_count': len(ids),
            'candidate_file_ids': ids,
            'preview_file_ids': ids[:PREVIEW_MAX],
            'file_id': ids[0],
            'score': members[0]['score'],
        })
    out.sort(key=lambda c: -c['score'])
    return out
