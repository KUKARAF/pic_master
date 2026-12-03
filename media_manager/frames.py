"""Frame extraction for multi-frame image formats (animated GIF / WEBP).

Every ML pipeline in this codebase (face_detector.py's cv2.imread, indexer.py's
PIL.Image.open, detector.py's Ultralytics predict) only ever reads frame 0 of a
multi-frame file — there's no other frame-reading code anywhere else in the project.
This module is the one shared place that knows how to look past frame 0.
"""
from PIL import Image

from .broken_finder import is_infra_error


def get_frame_count(path) -> int:
    """Return how many frames `path` has. 1 for any non-animated (or single-frame)
    image. Pillow's n_frames only reads the file's frame directory — but a
    TRUNCATED animation can make even that raise (struct.error /
    UnidentifiedImageError), and a directory that survives truncation can still
    point at frames that don't fully exist. So count by actually walking the
    frames with seek(): a decode error part-way through means the frames after
    the cut don't exist — return how many read fine (0 if none), matching
    extract_frame's None-on-error contract. Infra errors (EMFILE, OOM) are ours,
    not the file's — those re-raise so callers retry instead of caching a bogus
    count."""
    count = 0
    try:
        with Image.open(path) as img:
            while True:
                try:
                    img.seek(count)
                except (EOFError, OSError, ValueError, IndexError):
                    break
                count += 1
    except Exception as exc:  # hook-allow: broad — classified: infra re-raises, decode → 0
        # Covers Image.open itself raising on a header too truncated to parse
        # (UnidentifiedImageError) — no frames were readable.
        if is_infra_error(exc):
            raise
        return 0
    return count


def extract_frame(path, frame_index: int):
    """Return frame `frame_index` of `path` as an RGB PIL.Image, or None if that
    frame doesn't exist / the file can't be read."""
    try:
        with Image.open(path) as img:
            img.seek(frame_index)
            return img.convert('RGB')
    except (EOFError, OSError, ValueError):
        return None


def frame_time_ms(path, frame_index: int) -> int:
    """Cumulative display time (ms) of the frames before `frame_index`, summed
    from each frame's GIF/WEBP `duration`. Animated images have a real (if coarse)
    timeline, so this gives a captured still a meaningful '@ Xs' label and a stable
    sort order in the Frames strip. Returns 0 when durations aren't available."""
    try:
        total = 0
        with Image.open(path) as img:
            n = getattr(img, 'n_frames', 1)
            for i in range(min(frame_index, n)):
                img.seek(i)
                total += int(img.info.get('duration', 0) or 0)
        return total
    except (EOFError, OSError, ValueError):
        return 0
