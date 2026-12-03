"""Pick a representative "cover" photo for a set, category, or folder: the
member whose DINOv2 whole-image embedding is most central to the group,
instead of an arbitrary member_ids[0] / next(iter(...)) pick."""
import numpy as np

from .similarity import most_central_index


def pick_cover(db, member_file_ids, fallback_id=None):
    """Most-central member of `member_file_ids` by DINOv2 cosine-to-centroid.
    Falls back to `fallback_id` (or the smallest file_id) when fewer than 2
    members have a DINOv2 embedding -- centrality is meaningless over 0 or 1
    vectors, and sets/folders routinely contain not-yet-indexed files."""
    ids = sorted(set(int(i) for i in member_file_ids))
    if not ids:
        return fallback_id
    fallback_id = fallback_id if fallback_id is not None else ids[0]
    fids, _checksums, matrix = db.get_dino_embeddings_matrix()
    if matrix.shape[0] == 0:
        return fallback_id
    idx = np.flatnonzero(np.isin(fids, np.asarray(ids, dtype=np.int64)))
    if len(idx) < 2:
        return fallback_id
    center = most_central_index(matrix[idx])
    return int(fids[idx[center]])
