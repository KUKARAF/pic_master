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


# ---------------------------------------------------------------------------
# DISPLAY grids ("Group sets" on photo grids: tag page, and the pages that follow it)
# ---------------------------------------------------------------------------
# HOW A GRID PAGE HOOKS IN (tag page = reference: web.py search_page + search.html):
#   backend:  1. build the FULL ordered list of photo cards (before any paging!);
#             2. entries = web.py `_collapse_grid_cards(cards, ...)`, which wraps the pure
#                `collapse_photos_by_set` below and returns the cards with set cards
#                ({'kind':'set','id','name','studio','image_count','total_count','thumb_id',
#                'people'}) mixed in; 3. only THEN slice for pagination, so grouping never
#                depends on which page you are on (a set card sits where its first photo was).
#   template: render `macros.grid_group_sets_toggle(prefix)` (checkbox id
#             {prefix}-grid-group-sets, TICKED by default) and for set entries
#             `macros.grid_set_card(s)`; JS-built grids use `window.gridSetCardHtml(s)` and
#             `window.wireGridGroupSets({prefix, kind, onChange})` (app.js; remembers the
#             choice in localStorage per `kind`, default ON, exposes .enabled()/.query()
#             -> '&group_sets=true|false' for an API).
#   selection: a set card has no .card-select-checkbox, so bulk actions (Select many,
#             Shift-range, add-to-set, bulk remove) only ever touch photos the user sees
#             as photo cards. Selecting "a set" does not select its photos; untick the
#             box to act on individual photos.
#   Display only: nothing is written when grouping.

def collapse_photos_by_set(items, sets_by_item, key=lambda it: it['id'], multi_set=False, min_group=2):
    """Collapse an ORDERED list of grid items into photo / set entries (pure, no DB).

    `items`: the full ordered result list (any objects); `sets_by_item`:
    {key(item): [{'id','name','studio'}, ...]}.
    Returns a list in the input order of
      {'kind': 'photo', 'item': it}  and
      {'kind': 'set', 'set_id', 'name', 'studio', 'items': [it, ...]}
    where a set entry sits at the position of its FIRST member.

    multi_set=False (default, tag-style grids): each photo ends up under at most ONE set
        (greedy: largest set first, ties -> earliest first member, then lowest set id), so a
        photo never appears under two cards; a set left with fewer than `min_group`
        photos stays as plain photo cards. Same rule as the swipe grouping.
    multi_set=True (person-style): a photo in several sets is counted in EACH of them and
        is not shown as a plain photo; use min_group=1 to match the person page (any set
        with >= 1 of the photos collapses).
    """
    per_set = {}   # set_id -> {'info', 'idx': [positions, ascending]}
    for i, it in enumerate(items):
        for s in sets_by_item.get(key(it), []):
            per_set.setdefault(s['id'], {'info': s, 'idx': []})['idx'].append(i)

    chosen = {}    # set_id -> [positions]
    if multi_set:
        for sid, g in per_set.items():
            if len(g['idx']) >= min_group:
                chosen[sid] = g['idx']
    else:
        taken = set()
        for sid in sorted(per_set, key=lambda s: (-len(per_set[s]['idx']), per_set[s]['idx'][0], s)):
            members = [i for i in per_set[sid]['idx'] if i not in taken]
            if len(members) < min_group:
                continue
            taken.update(members)
            chosen[sid] = members

    grouped = {i for idx in chosen.values() for i in idx}
    starts = {}    # position -> [set ids whose first member is there]
    for sid, idx in chosen.items():
        starts.setdefault(idx[0], []).append(sid)
    out = []
    for i, it in enumerate(items):
        for sid in sorted(starts.get(i, [])):
            info = per_set[sid]['info']
            out.append({'kind': 'set', 'set_id': sid, 'name': info.get('name'),
                        'studio': info.get('studio'), 'items': [items[j] for j in chosen[sid]]})
        if i not in grouped:
            out.append({'kind': 'photo', 'item': it})
    return out
