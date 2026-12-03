"""Pick a representative "cover" photo for a set, category, or folder: the
member whose DINOv2 whole-image embedding is most central to the group,
instead of an arbitrary member_ids[0] / next(iter(...)) pick.

Exception: a member categorized COVER_OVERRIDE_CATEGORY ('Collage') always
wins over the DINOv2 pick (see pick_cover) -- a collage/contact-sheet image is
a deliberately-curated "this represents the whole group" summary, a better
cover than whatever the embedding space happens to find most central.
"""
import numpy as np

from .similarity import most_central_index

COVER_OVERRIDE_CATEGORY = 'Collage'


def cover_override_checksums(manual):
    """Checksums categorized COVER_OVERRIDE_CATEGORY, as a set -- pass to
    pick_cover's `override_checksums` param. Empty (not None) when the
    category doesn't exist yet, so callers can compute this once per request
    and pass it unconditionally rather than special-casing "no such category"
    at every call site."""
    cat = manual.find_category(COVER_OVERRIDE_CATEGORY)
    if cat is None:
        return set()
    return set(manual.get_example_checksums_for_category(cat['id'], limit=100000))


def pick_cover(db, member_file_ids, member_checksums=None, override_checksums=None, fallback_id=None):
    """Most-central member of `member_file_ids` by DINOv2 cosine-to-centroid.
    Falls back to `fallback_id` (or the smallest file_id) when fewer than 2
    members have a DINOv2 embedding -- centrality is meaningless over 0 or 1
    vectors, and sets/folders routinely contain not-yet-indexed files.

    member_checksums (optional, same order/length as member_file_ids) +
    override_checksums (optional set, e.g. cover_override_checksums()):
    when given, any member whose checksum is in override_checksums wins
    immediately, bypassing the DINOv2 pick entirely -- the smallest such
    file_id, for a stable choice across calls. Omit either to skip this
    check (e.g. no manual db handle in scope at this call site)."""
    ids = sorted(set(int(i) for i in member_file_ids))
    if not ids:
        return fallback_id
    fallback_id = fallback_id if fallback_id is not None else ids[0]
    if override_checksums and member_checksums is not None:
        overridden = sorted(int(fid) for fid, cs in zip(member_file_ids, member_checksums)
                            if cs in override_checksums)
        if overridden:
            return overridden[0]
    fids, _checksums, matrix = db.get_dino_embeddings_matrix()
    if matrix.shape[0] == 0:
        return fallback_id
    idx = np.flatnonzero(np.isin(fids, np.asarray(ids, dtype=np.int64)))
    if len(idx) < 2:
        return fallback_id
    center = most_central_index(matrix[idx])
    return int(fids[idx[center]])
