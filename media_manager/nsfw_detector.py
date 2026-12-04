"""NSFW scoring from NudeNet 3.x body-part detections (torch-free: onnxruntime + cv2).

Two halves, deliberately separate:

* **Detection** (`NsfwDetector`) — runs the bundled NudeNet 320n ONNX model and returns the RAW
  detections ``[(label, confidence, x, y, w, h), ...]``. This is the only part that needs the
  ``nudenet`` package, so it lives on the worker (or locally when no worker is configured).
* **Scoring** (`score_detections`) — pure Python: collapses raw detections into one 0..1 value.
  The host stores the raw detections next to the score, so re-tuning ``LABEL_WEIGHTS`` is a
  cheap recompute (`rescore`) with no re-scan of the library.

Score = max over detections of ``confidence * weight(label)``. Exposed genitalia / anus /
female breast / buttocks weigh 1.0; the *covered* variants (underwear, swimwear) weigh far
less — that's the "slightly NSFW" band — and neutral classes (faces, feet, armpits) weigh 0.
"""
from __future__ import annotations

import threading

MODEL_ID = 'nudenet-3.4-320n'

LABEL_WEIGHTS = {
    'FEMALE_GENITALIA_EXPOSED': 1.0,
    'MALE_GENITALIA_EXPOSED': 1.0,
    'ANUS_EXPOSED': 1.0,
    'FEMALE_BREAST_EXPOSED': 1.0,
    'BUTTOCKS_EXPOSED': 0.9,
    'FEMALE_BREAST_COVERED': 0.35,
    'FEMALE_GENITALIA_COVERED': 0.4,
    'BUTTOCKS_COVERED': 0.3,
    'ANUS_COVERED': 0.3,
    'MALE_BREAST_EXPOSED': 0.1,
    'BELLY_EXPOSED': 0.1,
}


def score_detections(detections) -> float:
    """Raw detections -> 0..1. Accepts dicts ({'class','score'}) or NudeNet-wire lists
    ([label, score, ...]). No detections -> 0.0."""
    best = 0.0
    for d in detections or ():
        if isinstance(d, dict):
            label, conf = d.get('class') or d.get('label'), d.get('score', 0.0)
        else:
            label, conf = d[0], d[1]
        w = LABEL_WEIGHTS.get(label, 0.0)
        if w:
            best = max(best, float(conf) * w)
    return round(min(best, 1.0), 4)


def top_label(detections):
    """The label that drove the score (for review UI: "why was this flagged"), or None."""
    best, best_label = 0.0, None
    for d in detections or ():
        label, conf = (d.get('class'), d.get('score', 0.0)) if isinstance(d, dict) else (d[0], d[1])
        v = float(conf) * LABEL_WEIGHTS.get(label, 0.0)
        if v > best:
            best, best_label = v, label
    return best_label


# Longest side the image is shrunk to before inference — the model resizes to 320x320 anyway,
# this only saves decode/pad cost on 24 MP originals.
MAX_SIDE = 960


class NsfwDetector:
    """Lazy, thread-safe wrapper around nudenet.NudeDetector (one ORT session, serialized —
    the 320n model is ~70 ms/image on CPU so a lock costs nothing)."""

    def __init__(self):
        self._det = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._det is None:
            from nudenet import NudeDetector  # hook-allow: lazy — optional dep (nudenet)
            self._det = NudeDetector()
        return self._det

    @staticmethod
    def _to_bgr(src):
        """bytes | path | file object -> upright BGR uint8 ndarray (HEIC/EXIF-rotated safe,
        via the project's own decoder), shrunk to MAX_SIDE."""
        import io
        import numpy as np  # hook-allow: lazy — heavy dep
        from . import formats
        if isinstance(src, (bytes, bytearray)):
            src = io.BytesIO(src)
        img = formats.open_upright_rgb(src)
        if max(img.size) > MAX_SIDE:
            img.thumbnail((MAX_SIDE, MAX_SIDE))
        return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])

    def detect(self, src):
        """Raw detections for one image: [[label, conf, x, y, w, h], ...] (JSON/msgpack-safe)."""
        mat = self._to_bgr(src)
        with self._lock:
            dets = self._ensure().detect(mat)
        return [[d['class'], float(d['score']), *[int(v) for v in d['box']]] for d in dets]


_shared = None
_shared_lock = threading.Lock()


def get_detector() -> NsfwDetector:
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = NsfwDetector()
        return _shared
