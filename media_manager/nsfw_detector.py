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

import os
import threading

# Which NudeNet weights to run. MEDIA_NSFW_MODEL = '640m' (default: YOLOv8m @ 640 px, ~104 MB,
# self-downloads once into WEIGHTS_DIR; much better recall on small / partial regions, meant for
# the worker's GPU) | '320n' (the nano model bundled in the nudenet wheel, CPU-friendly) | a path
# to any NudeNet-compatible .onnx (resolution is read from the model's input shape).
MODEL_ENV = 'MEDIA_NSFW_MODEL'
DEFAULT_MODEL = '640m'
WEIGHTS_DIR = os.path.expanduser('~/.cache/media_manager/weights')
# The plain github.com/.../releases/download/... link now 302s anonymous clients to a login page
# (a script gets a ~45 KB HTML file), so fetch the same release asset through the API endpoint,
# which serves it anonymously when asked for application/octet-stream.
MODEL_URLS = {
    '640m': 'https://api.github.com/repos/notAI-tech/NudeNet/releases/assets/176832019',
}
MODEL_SHA256 = {'640m': '04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb'}
_MODEL_BYTES = {'640m': 103_538_690}  # exact release asset size; anything else is a bad download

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


def model_choice() -> str:
    return (os.environ.get(MODEL_ENV) or DEFAULT_MODEL).strip()


def model_id(choice=None) -> str:
    c = choice or model_choice()
    return f'nudenet-3.4-{c}' if c in ('640m', '320n') else f'nudenet-custom-{os.path.basename(c)}'


MODEL_ID = model_id(DEFAULT_MODEL)  # default; the live id is NsfwDetector.model_id


def ensure_model_file(choice=None, log=print) -> str | None:
    """Local path of the weights for `choice`, downloading the 640m on first use (atomic: a
    partial download never leaves a half file behind). None = use the wheel's bundled 320n."""
    c = choice or model_choice()
    if c == '320n':
        return None
    if c != '640m':
        if not os.path.isfile(c):
            raise FileNotFoundError(f'{MODEL_ENV}={c!r} is not 640m, 320n or an existing .onnx file')
        return c
    path = os.path.join(WEIGHTS_DIR, '640m.onnx')
    if os.path.isfile(path) and os.path.getsize(path) == _MODEL_BYTES['640m']:
        return path
    import hashlib
    import urllib.request
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    tmp = path + '.part'
    url = MODEL_URLS['640m']
    log(f'[nsfw] downloading NudeNet 640m ({url}) -> {path} ...')
    manual = (f'Download 640m.onnx from https://github.com/notAI-tech/NudeNet/releases/tag/v3.4-weights '
              f'and put it at {path} (expected {_MODEL_BYTES["640m"]} bytes), or set {MODEL_ENV} to its path.')
    req = urllib.request.Request(url, headers={'Accept': 'application/octet-stream',
                                               'User-Agent': 'media-manager'})
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, 'wb') as out:  # noqa: S310 (fixed GitHub API URL)
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                digest.update(chunk)
    except OSError as exc:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise RuntimeError(f'NudeNet 640m download failed ({exc}). {manual}') from exc
    got = os.path.getsize(tmp)
    if got != _MODEL_BYTES['640m'] or digest.hexdigest() != MODEL_SHA256['640m']:
        os.unlink(tmp)
        raise RuntimeError(f'NudeNet 640m download is wrong ({got} bytes, expected '
                           f'{_MODEL_BYTES["640m"]}; sha256 mismatch) — usually an HTML error/login '
                           f'page instead of the model. {manual}')
    os.replace(tmp, path)
    return path


class NsfwAcceleratorError(RuntimeError):
    """The accelerator onnxruntime session could not be created / is not the one in use.
    Deliberately NOT swallowed into a CPU fallback — a silent CPU run of the 640m model is ~50x
    slower and would just look like a hung job."""


def _providers():
    """(providers, expected_first). The project's device choice via compute.onnx_providers()
    (Intel Arc -> OpenVINO GPU, NVIDIA -> CUDA); on a torch-free host (compute probes torch) sniff
    the accelerator EP this onnxruntime build ships. CPU only when explicitly asked for
    (MEDIA_DEVICE=cpu) — otherwise a missing accelerator is an error, not a fallback."""
    if os.environ.get('MEDIA_DEVICE', '').strip().lower() == 'cpu':
        return ['CPUExecutionProvider'], 'CPUExecutionProvider'  # explicit opt-in only
    dev = None
    try:
        from . import compute  # hook-allow: lazy
        dev = compute.torch_device()  # 'cpu' here means "no GPU found" -> falls to the error below
    except ImportError:
        pass  # torch absent: sniff the EPs below
    import onnxruntime as ort  # hook-allow: lazy
    have = set(ort.get_available_providers())
    if dev == 'cuda' or (dev is None and 'CUDAExecutionProvider' in have):
        want = 'CUDAExecutionProvider'
        chain = [want]
    elif dev == 'xpu' or (dev is None and 'OpenVINOExecutionProvider' in have):
        want = 'OpenVINOExecutionProvider'
        chain = [(want, {'device_type': 'GPU'})]
    else:
        raise NsfwAcceleratorError(
            f'No GPU execution provider for NSFW scanning (device={dev!r}, onnxruntime offers '
            f'{sorted(have)}). Install onnxruntime-openvino (Intel Arc) or onnxruntime-gpu (NVIDIA) '
            'on this host, or set MEDIA_DEVICE=cpu to run on CPU on purpose.')
    if want not in have:
        raise NsfwAcceleratorError(
            f'{want} is not available in this onnxruntime build (has {sorted(have)}): install '
            f'{"onnxruntime-openvino" if "OpenVINO" in want else "onnxruntime-gpu"} in place of '
            'plain onnxruntime, or set MEDIA_DEVICE=cpu to run on CPU on purpose.')
    return chain + ['CPUExecutionProvider'], want


class NsfwDetector:
    """Lazy, thread-safe wrapper around nudenet.NudeDetector (one ORT session, serialized so the
    GPU never sees concurrent runs of this model)."""

    def __init__(self, choice=None):
        self._choice = choice or model_choice()
        self.model_id = model_id(self._choice)
        self._det = None
        self._lock = threading.Lock()

    def load(self):
        """Build the session now (downloads weights / initialises the accelerator). Raises
        NsfwAcceleratorError / ImportError / OSError on failure — call before a batch so a broken
        setup fails the whole request loudly instead of becoming N per-image errors."""
        self._ensure()
        return self

    def _ensure(self):
        if self._det is None:
            from nudenet import NudeDetector  # hook-allow: lazy — optional dep (nudenet)
            import onnxruntime as ort  # hook-allow: lazy
            path = ensure_model_file(self._choice)
            if path is None:  # bundled 320n
                det = NudeDetector()
                res = 320
            else:
                det = NudeDetector(model_path=path)
                shape = det.onnx_session.get_inputs()[0].shape
                res = int(shape[2]) if isinstance(shape[2], int) else 640
            # NudeDetector builds its session with ORT's default (CPU) providers; rebuild it on the
            # accelerator and VERIFY it took — ORT itself silently drops to the next provider when
            # an EP fails to initialise, so check what is actually active.
            providers, want = _providers()
            try:
                det.onnx_session = ort.InferenceSession(
                    path or os.path.join(os.path.dirname(__import__('nudenet').__file__), '320n.onnx'),
                    providers=providers)
            except Exception as exc:  # hook-allow: broad -- re-raised as the loud, specific error
                raise NsfwAcceleratorError(f'{want} session failed to initialise: {exc}') from exc
            used = det.onnx_session.get_providers()
            if not used or used[0] != want:
                raise NsfwAcceleratorError(
                    f'{want} was requested but onnxruntime is running on {used} — the accelerator '
                    'failed to initialise (check the GPU runtime / drivers); refusing to scan on CPU. '
                    'Set MEDIA_DEVICE=cpu to run on CPU on purpose.')
            det.input_width = det.input_height = res
            print(f'[nsfw] {self.model_id} @ {res}px on {used}', flush=True)
            self._det = det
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
