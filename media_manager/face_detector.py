"""InsightFace-based face detector and embedder."""
import os
import math
import sys
import threading
import traceback
import numpy as np

from .formats import IMAGE_EXTENSIONS as SUPPORTED_EXTENSIONS
import time
from . import compute
from .broken_finder import is_infra_error
from .face_timing import FaceTimings, tadd

# OpenCV refuses WebP files over 64 MiB by default (animated WebPs from uploads
# easily exceed it). Raise the cap before cv2 loads; setdefault so an explicit
# env override still wins.
os.environ.setdefault('OPENCV_IMGCODECS_WEBP_MAX_FILE_SIZE', str(1 << 30))


def _read_bgr(path):
    """cv2.imread with a Pillow fallback (frame 0 only, like every other
    pipeline here) for files OpenCV's codecs reject (oversized/odd WebP etc.)."""
    import cv2  # hook-allow: lazy — heavy dep (cv2)
    try:
        img = cv2.imread(path)
    except Exception as exc:  # hook-allow: broad — any imread failure, classified below
        # OpenCV 5 RAISES on truncated/corrupt files (4.x returned None) — most
        # notably cv2.error on a cut-off GIF: 'can't read header: Unexpected end
        # of input stream'. That is a decoder verdict on the bytes, not a crash:
        # fall through to the Pillow fallback exactly as a None return would, so
        # the per-image error contract (PIL's own decode error surfaces when both
        # decoders fail) is preserved. Our-side failures (EMFILE, out of memory)
        # say nothing about the file and must NOT be misread as bad data — those
        # propagate, same contract as broken_finder.verify_image.
        if is_infra_error(exc):
            raise
    else:
        if img is not None:
            return img
    from PIL import Image
    with Image.open(path) as pil:
        rgb = pil.convert('RGB')
    return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)

# Longest image side (px) fed to detection. Bigger photos are shrunk first (JPEGs via the
# decoder's cheap DCT-domain 1/2 scaling when they are at least twice the cap), and the
# resulting boxes are mapped back to ORIGINAL-image coordinates. SCRFD letterboxes to
# 640x640 anyway, and PCN's smallest face is ~28px, so a generous cap costs nothing
# measurable on faces worth indexing while saving a lot of decode + PCN time on
# 20-50 MP photos. 0 disables (full-resolution, the old behaviour).
FACE_MAX_SIDE = int(os.environ.get('MEDIA_FACE_MAX_SIDE', 3200))


def _read_bgr_capped(path, max_side=None):
    """(bgr image, scale): `scale` >= 1.0 is original_long_side / returned_long_side, so
    multiply returned-image coordinates by it to get original coordinates. 1.0 when the
    image was not shrunk."""
    import cv2  # hook-allow: lazy — heavy dep (cv2)
    cap = FACE_MAX_SIDE if max_side is None else max_side
    if not cap or cap <= 0:
        return _read_bgr(path), 1.0
    orig_long = 0
    try:
        from PIL import Image
        with Image.open(path) as pil:
            orig_long = max(pil.size)
    except Exception:  # hook-allow: broad — header probe only; fall back to a full read
        orig_long = 0
    img = None
    if orig_long >= 2 * cap and path.lower().endswith(('.jpg', '.jpeg')):
        # OpenCV 5 raises where 4.x returned None (see _read_bgr) — a raised
        # REDUCED_COLOR_2 read is just a decode refusal, so fall through to the
        # full read below; an infra failure propagates untouched.
        try:
            img = cv2.imread(path, cv2.IMREAD_REDUCED_COLOR_2)
        except Exception as exc:  # hook-allow: broad — classified by is_infra_error
            if is_infra_error(exc):
                raise
    if img is None:
        img = _read_bgr(path)
    long_now = max(img.shape[:2])
    orig_long = orig_long or long_now
    if long_now > cap:
        k = cap / float(long_now)
        img = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))),
                         interpolation=cv2.INTER_AREA)
        long_now = max(img.shape[:2])
    return img, (orig_long / float(long_now) if long_now and orig_long > long_now else 1.0)


# --- Angle convention: the single source of truth for the whole app -----------
# Every face dict carries 'angle' = the in-plane roll of the face AS IT SITS IN
# THE SOURCE IMAGE, measured CLOCKWISE from upright, folded into (-180, 180].
# 0.0 means upright / nothing was corrected. To render such a face upright you
# rotate its region COUNTER-clockwise by `angle` (PIL: region.rotate(angle,
# expand=True); cv2: getRotationMatrix2D(center, angle, 1) — both read positive
# degrees as counter-clockwise).
#
# This is the NEGATION of PCN's own Window.angle: pcn_detect.crop_face warps a
# face upright by re-rotating its corners through `-angle`, which in image
# coordinates (y down) makes PCN's angle the COUNTER-clockwise roll. Verified
# end to end in tests/test_pcn_rotation.py — rotate a real photo 90 deg
# counter-clockwise and detection reports angle = -90. The negation happens here,
# once, at the only place PCN's frame is ever visible, so no consumer (DB, web,
# templates) has to think about it.

# --- Rotation normalization ----------------------------------------------------
# InsightFace's SCRFD is trained on roughly-upright faces. On an in-plane-rotated
# face it either misses it outright (a recall hole) or — worse — finds the box and
# fits sloppy landmarks, so the aligned 112x112 patch it hands ArcFace is
# distorted: a confident-looking detection with a near-useless embedding.
# Measured on a 6-face photo, cosine similarity of each face's embedding against
# the same face upright: ~1.00 unrotated, 0.93-0.99 at 40 deg, 0.70-0.99 at
# 90 deg, 0.37-0.84 upside down — while det_score stays as high as 0.85. Hence:
# det_score alone never tells us the embedding is broken, so PCN (which is
# rotation-invariant) supplies the angle and we re-embed from an upright warp,
# which measured 0.98+ similarity at every rotation.
#
# Arm 1 (RECOVER) — a PCN face no InsightFace box overlaps. Nothing corroborates
# it and a false positive becomes a permanent DB row, so the floor stays high;
# PCN stage-3 is precise enough for that to still find faces.
PCN_MIN_CONF = 0.98
# Arm 2 (CORRECT) — a PCN face that DOES overlap an InsightFace box: the
# mis-aligned case above. A lower floor is safe here because InsightFace
# independently agrees a face is there; PCN only has to supply the angle.
PCN_CORRECT_MIN_CONF = 0.90
# Below this |angle| we leave the face alone. PCN's angle carries ~25 deg of noise
# (upright faces in the measurement above were reported anywhere in -13..+24), so
# a lower gate would burn a recognition call per face on nothing.
PCN_CORRECT_MIN_ANGLE = 20.0
# A PCN face overlapping an InsightFace one (by IoU) is the same face.
PCN_DEDUP_IOU = 0.3
# Backstop on how many faces we re-embed per image, correction and recovery
# together (a pathological crowd photo shouldn't fan out into dozens of extra
# recognition calls).
PCN_MAX_RECOVER = 30
# SCRFD needs CONTEXT around a face: it is an anchor-based detector and a face
# filling the whole frame falls outside its scale range. Measured on the same
# photo, warping PCN's bare face square found 0 faces out of 6 at any crop size;
# growing the square by PCN_WARP_PAD before the warp found 6 out of 6 at 0.77-0.87
# det_score. (This is why the previous zero-pad recovery arm silently recovered
# nothing.) The crop is rendered large enough that the face itself still lands at
# ~145px, comfortably above ArcFace's 112px input.
PCN_WARP_PAD = 1.2
PCN_WARP_SIZE = 320
# Context manufactured around an already-tight crop in embed_bbox's PCN tier, as
# a fraction of the crop's long side. Measured: a bare face crop is invisible to
# PCN, the same crop with this much replicated border is found at conf 1.0.
PCN_CROP_BORDER = 0.4
# Same story for the axis-aligned re-crop the quarter-turn sweep uses: at 0.1 pad
# the padded crop detected nothing, at 0.5 it matched the whole-image score.
ROTATION_TTA_PAD = 0.5
# Never swap an embedding for a re-detected one unless it CLEARLY beats the
# incumbent: a tie means we only shuffled noise, and without the margin the
# rotation paths would flip-flop between runs instead of converging — which is
# also what makes normalize_faces idempotent.
ROTATION_CORRECT_MARGIN = 0.05
# The score guardrail alone is not enough, and the measurement says why: an
# upside-down face can keep a 0.88 whole-image score AND a 0.88 un-rotated warp
# score while its embedding sits at 0.41 similarity to the same face upright. What
# does separate the two is the incumbent read's OWN landmarks: whenever they sat
# more than this far off upright, ArcFace's similarity-transform alignment had
# degraded (0.37-0.84), while the PCN upright warp measured 0.98+ at every
# rotation. So a materially-rotated incumbent alignment is grounds to adopt the
# rotated re-embed even without a score win. Above PCN's own ~25 deg angle noise,
# so a merely tilted head never trips it.
ROTATION_ALIGN_TOLERANCE = 45.0
# Quarter-turn sweep trigger. A face SCRFD reports confidently is *located* well,
# so the sweep would mostly re-confirm it at real cost; a weak detection is the
# signature of a rotated or badly framed face — including ones PCN itself missed.
ROTATION_TTA_TRIGGER = 0.72
# ALWAYS-ON orientation gate. The det_score trigger above misses the confident but
# rotated face (an upside-down face can keep a 0.88 score while its embedding is
# garbage), so every face created ALSO carries the roll its own InsightFace
# landmarks imply (free: the keypoints are already computed). Past this |roll| the
# guarded quarter-turn read runs no matter how confident the detection was; at or
# below it an upright confident face costs ZERO extra model calls. Deliberately well
# under ROTATION_ALIGN_TOLERANCE (45, where ArcFace's alignment measurably degrades)
# yet above PCN's ~25 deg angle noise and an ordinary head tilt.
ROTATION_GATE_ROLL = 30.0
# Rotation of a face that the upright read could not see at all is the riskiest
# adoption (a non-face texture read at four angles gets four chances to look like
# a face, and the resulting garbage vector then matches everything). So it needs a
# real score, and a detection too weak or too tiny is never rotated at all.
ROTATION_MIN_ADOPT_SCORE = 0.6
ROTATION_MIN_DET_SCORE = 0.3
ROTATION_MIN_FACE_PX = 24
# Slack around a user-drawn box in embed_bbox. Unchanged default: it is enough for
# SCRFD to re-find the face (measured 0.77-0.85) while staying tight enough that a
# neighbouring face in a crowd shot doesn't wander into the crop.
FACE_CROP_PAD_RATIO = 0.3
# A re-detect inside a padded crop must be the face we cropped FOR, not a
# neighbour that came along with the padding. The target is centred by
# construction, so accept only detections whose centre is within this fraction of
# the crop's short side from the crop centre.
CROP_CENTER_TOLERANCE = 0.25


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def _norm_angle(deg):
    """Fold a rotation into (-180, 180] so -10 and 350 are the same tilt and the
    |angle| thresholds above mean what they read like."""
    a = float(deg) % 360.0
    if a > 180.0:
        a -= 360.0
    return a


def _kps_angle(kps):
    """In-plane roll, in our convention, implied by InsightFace's own 5 landmarks:
    the eye-centre -> mouth-centre vector points straight down on an upright face.
    Built from midpoints so a left/right swap in the landmark order — which is
    exactly what SCRFD does on a rotated face — can't flip the result."""
    k = np.asarray(kps, dtype=np.float64)
    if k.shape[0] < 5:
        return 0.0
    vx, vy = ((k[3] + k[4]) - (k[0] + k[1])) / 2.0
    if abs(vx) < 1e-6 and abs(vy) < 1e-6:
        return 0.0
    return _norm_angle(math.degrees(math.atan2(-vx, vy)))


def _alignment_rank(face):
    """Sort key for choosing between reads of the same face at different
    rotations. We are choosing an ALIGNMENT, not a detection: a read whose own
    landmarks come out upright beats a higher-scoring one that doesn't, and score
    only breaks ties inside each group."""
    return (abs(_kps_angle(face.kps)) >= ROTATION_ALIGN_TOLERANCE,
            -float(face.det_score))


def _padded_crop(img, bbox, pad_ratio):
    """Crop `bbox` with `pad_ratio` slack, clamped to the image. Returns
    (crop, x_offset, y_offset) so a detection inside the crop can be mapped back
    to original-image coordinates; the crop is empty for a degenerate box."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = bbox
    px, py = (x2 - x1) * pad_ratio, (y2 - y1) * pad_ratio
    cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    cx2, cy2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    return img[cy1:cy2, cx1:cx2], cx1, cy1


def _inflate_square(bbox, pad_ratio):
    """Grow a box about its own centre. The centre must not move: it is the pivot
    PCN's warp rotates around, so shifting it would rotate the wrong point."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = (x2 - x1) / 2.0 * (1.0 + pad_ratio)
    return [cx - half, cy - half, cx + half, cy + half]


class PCNUnavailable(RuntimeError):
    """normalize_faces was asked to run but the PCN rotation detector can't load."""


class FaceDetector:
    # Class-level so instances built without __init__ (tests) still work.
    _pcn_lock = threading.RLock()
    _pcn_errors = 0
    # Per-thread GPU lock: the worker's concurrent face path sets it (via detect_image)
    # so only the InsightFace/GPU calls serialize, while decode and the CPU PCN cascade
    # of different images overlap. Unset everywhere else (callers that already hold the
    # GPU lock through models.lock).
    _tl = threading.local()
    # Cumulative per-stage timings of detect_faces() (see face_timing.py); read by the
    # local-detector job status. Per-instance in __init__; None for __init__-less test doubles.
    face_timing = None
    transport_mode = 'local'
    flight = None
    # Bounds how many images run the CPU PCN cascade at once (see _pcn_slots).
    _pcn_sem = None

    def __init__(self, model_name='buffalo_l', det_thresh=0.5, ctx_id=None):
        from insightface.app import FaceAnalysis  # hook-allow: lazy — heavy optional dep (insightface)
        self.det_thresh = det_thresh
        self._model_name = model_name
        # Central onnxruntime provider pick: CUDA (NVIDIA), OpenVINO GPU (Intel
        # Arc), else CPU — was a hardcoded ['CUDAExecutionProvider', 'CPU...']
        # list that silently ran on CPU on any non-NVIDIA box. FaceAnalysis wants
        # a name list plus an aligned provider_options list (not the (name, opts)
        # tuples a raw InferenceSession takes), so compute splits them for us.
        providers, provider_options = compute.insightface_providers()
        if ctx_id is None:
            ctx_id = compute.insightface_ctx_id()
        fa_kwargs = {'name': model_name, 'providers': providers}
        if provider_options is not None:
            fa_kwargs['provider_options'] = provider_options
        # Only the two modules whose output we use. buffalo_l also ships landmark_3d_68,
        # landmark_2d_106 and genderage, which app.get() would otherwise run on EVERY
        # detected face of EVERY call (full image, PCN warps, quarter-turn crops) for
        # attributes nothing reads; the embedding comes from detection (kps) + recognition,
        # so the output is bit-identical. MEDIA_FACE_ALL_MODULES=1 restores the full set.
        if os.environ.get('MEDIA_FACE_ALL_MODULES', '').strip().lower() not in ('1', 'true', 'yes'):
            fa_kwargs['allowed_modules'] = ['detection', 'recognition']
        self.app = FaceAnalysis(**fa_kwargs)
        self.app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        print(f"[faces] providers={providers} ctx_id={ctx_id}", flush=True)
        self._pcn = None
        self._pcn_failed = False
        self.face_timing = FaceTimings()

    def _get_pcn(self):
        """Lazily construct the PCN rotation-invariant detector (onnxruntime, no
        torch). If it can't load, disable it and fall back to InsightFace-only
        detection — PCN is a supplementary recall boost for detection, never a hard
        requirement there. The failure is reported loudly (once) so a silently
        degraded pipeline can't masquerade as a healthy one; normalize_faces, which
        cannot do its job without PCN, refuses to run (see pcn_available)."""
        if self._pcn is None and not self._pcn_failed:
            with self._pcn_lock:
                if self._pcn is None and not self._pcn_failed:
                    try:
                        from media_manager.pcn import PCNDetector  # hook-allow: lazy — optional PCN; load failure disables it
                        self._pcn = PCNDetector()
                        print(f"[faces] PCN rotation detector on "
                              f"{'GPU' if self._pcn.on_gpu else 'CPU'}", flush=True)
                    except Exception as exc:  # hook-allow: broad — optional PCN, any load failure falls back to InsightFace-only
                        self._pcn_failed = True
                        print(f"[faces] PCN rotation detector failed to load — rotated faces will NOT "
                              f"be corrected/recovered: {type(exc).__name__}: {exc}",
                              file=sys.stderr, flush=True)
                        traceback.print_exc()
        return self._pcn

    def _pcn_gpu_fatal(self, exc) -> bool:
        """PCN raised a GPU-fatal error (e.g. CL_OUT_OF_RESOURCES). It is an OPTIONAL
        pass, so it must not take the job down: if it was on the GPU, rebuild it on the
        CPU and carry on (returns True: retry); otherwise disable it for the rest of the
        process (returns False). Logged once, loudly."""
        with self._pcn_lock:
            cur = self._pcn
            if cur is not None and getattr(cur, 'on_gpu', False):
                try:
                    from media_manager.pcn import PCNDetector  # hook-allow: lazy — optional PCN
                    self._pcn = PCNDetector(device='cpu')
                    print(f"[faces] PCN hit a GPU-fatal error ({str(exc).splitlines()[0][:160] if str(exc) else exc!r}) "
                          f"— PCN switched to CPU for the rest of this process", file=sys.stderr, flush=True)
                    return True
                except Exception:  # hook-allow: broad — fall through to disabling PCN
                    pass
            if not self._pcn_failed:
                print(f"[faces] PCN hit a GPU-fatal error ({str(exc).splitlines()[0][:160] if str(exc) else exc!r}) "
                      f"— PCN rotation correction DISABLED for the rest of this process; "
                      f"InsightFace-only detection continues", file=sys.stderr, flush=True)
            self._pcn, self._pcn_failed = None, True
            return False

    def _pcn_slots(self):
        """Process-wide semaphore bounding concurrent CPU PCN cascades (None = unbounded).
        Every concurrent request runs PCN with `pcn_threads()` intra-op threads, so N
        requests would otherwise oversubscribe the cores (and starve decode / the GPU
        feeder threads); pure scheduling, the results are identical."""
        if self._pcn_sem is None:
            with self._pcn_lock:
                if self._pcn_sem is None:
                    from media_manager.pcn import pcn_detect as _pd  # hook-allow: lazy — cv2/onnxruntime
                    n = _pd.pcn_concurrency()
                    FaceDetector._pcn_sem = threading.Semaphore(n) if n > 0 else False
        return self._pcn_sem or None

    def _pcn_detect(self, pcn, img):
        """pcn.detect(img): under the per-thread GPU lock if PCN is on the GPU, else under a
        PCN slot (CPU). Wait and run time are accounted separately."""
        t = getattr(self._tl, 'timings', None)
        lock = getattr(self._tl, 'gpu_lock', None)
        if getattr(pcn, 'on_gpu', False):
            if lock is None:
                return pcn.detect(img)
            t0 = time.perf_counter()
            with lock:
                t1 = time.perf_counter()
                try:
                    return pcn.detect(img)
                finally:
                    tadd(t, 'lock_wait_s', t1 - t0)
                    tadd(t, 'pcn_s', time.perf_counter() - t1)
        sem = self._pcn_slots()
        t0 = time.perf_counter()
        if sem is not None:
            sem.acquire()
        t1 = time.perf_counter()
        try:
            return pcn.detect(img)
        finally:
            if sem is not None:
                sem.release()
            tadd(t, 'pcn_wait_s', t1 - t0)
            tadd(t, 'pcn_s', time.perf_counter() - t1)

    def _app_get(self, img, stage='rec'):
        """InsightFace app.get(img), serialized on the per-thread GPU lock when one is set.
        `stage` ('scrfd' = the one full-image pass, 'rec' = warped / crop re-reads) only
        selects which timing bucket the time inside the lock lands in."""
        t = getattr(self._tl, 'timings', None)
        lock = getattr(self._tl, 'gpu_lock', None)
        if t is None and lock is None:
            return self.app.get(img)
        t0 = time.perf_counter()
        if lock is not None:
            lock.acquire()
        t1 = time.perf_counter()
        try:
            return self.app.get(img)
        finally:
            t2 = time.perf_counter()
            if lock is not None:
                lock.release()
            tadd(t, 'lock_wait_s', t1 - t0)
            tadd(t, stage + '_s', t2 - t1)
            tadd(t, 'app_get_calls', 1)
            if stage == 'rec':
                tadd(t, 'rec_calls', 1)

    def pcn_available(self) -> bool:
        """True when the PCN rotation detector is loaded (loading it on first call).
        Without it rotation normalization is a no-op, so callers that exist only to
        normalize (the re-normalization backfill) must abort rather than stamp faces
        as normalized."""
        return self._get_pcn() is not None

    def detect_faces(self, paths: list, gpu_lock=None, timings=None) -> list:
        """Run detection + embedding on a list of image paths.

        Returns list of (path, faces, error):
          faces = [{'bbox': [x1,y1,x2,y2], 'embedding': np.ndarray,
                    'det_score': float, 'angle': float}]
          angle = in-plane roll in degrees, clockwise from upright (module header);
                  0.0 when the face needed no rotation correction
          error = None on success, str on failure

        `timings` (optional dict) receives the summed per-stage wall times of this call
        (keys in face_timing.TIMING_KEYS); they are also added to self.face_timing.
        """
        results = []
        t = {}
        for path in paths:
            ext = os.path.splitext(path)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                results.append((path, [], 'unsupported extension'))
                continue
            t_img = time.perf_counter()
            try:
                img, scale = _read_bgr_capped(path)
                tadd(t, 'decode_s', time.perf_counter() - t_img)
                results.append((path, self.detect_image(img, scale, gpu_lock, timings=t), None))
            except Exception as exc:  # hook-allow: broad — per-image resilience, error reported in result
                results.append((path, [], str(exc)))
            tadd(t, 'images', 1)
            tadd(t, 'total_s', time.perf_counter() - t_img)
        if timings is not None:
            for k, v in t.items():
                tadd(timings, k, v)
        if self.face_timing is not None:
            self.face_timing.add(t)
        return results

    def detect_image(self, img, scale=1.0, gpu_lock=None, timings=None) -> list:
        """Faces for one decoded BGR image (the body of :meth:`detect_faces`). `scale`
        (>= 1) maps `img` coordinates back to the original photo's (see
        _read_bgr_capped); boxes are returned in ORIGINAL coordinates. When `gpu_lock` is
        given, only the GPU-bound InsightFace calls hold it (decode and the CPU PCN
        cascade run unlocked, so concurrent images overlap)."""
        prev = getattr(self._tl, 'gpu_lock', None)
        prev_t = getattr(self._tl, 'timings', None)
        self._tl.gpu_lock = gpu_lock
        self._tl.timings = timings
        try:
            faces = []
            rolls = []  # landmark roll per face, aligned with `faces` (None = unknown)
            for face in self._app_get(img, 'scrfd'):
                if face.det_score < self.det_thresh:
                    continue
                kps = getattr(face, 'kps', None)
                rolls.append(None if kps is None else _kps_angle(kps))
                faces.append({
                    'bbox': [float(v) for v in face.bbox],
                    # normed_embedding, not embedding — InsightFace's raw .embedding
                    # is NOT unit length, so a plain dot product isn't cosine
                    # similarity (scores can exceed 1, thresholds become meaningless).
                    'embedding': face.normed_embedding.astype(np.float32),
                    'det_score': float(face.det_score),
                    'angle': 0.0,
                })
            self._normalize_in_place(img, faces, rolls=rolls)
            if scale and scale != 1.0:
                for f in faces:
                    f['bbox'] = [float(v) * scale for v in f['bbox']]
            return faces
        finally:
            self._tl.gpu_lock = prev
            self._tl.timings = prev_t

    def normalize_faces(self, img, faces):
        """Given a full-size BGR image and existing face dicts (bbox/embedding/
        det_score/angle, e.g. re-hydrated from the DB), re-run in-plane rotation
        normalization on each and return a NEW list with corrected 'embedding' +
        'angle'. Runs the exact same normalization detect_faces does, so it is
        deterministic and idempotent: a weak or unaligned vector is recomputed
        through the upright path, a face the pipeline considers correctly aligned
        comes back byte-identical, and a second pass changes nothing. Backs the
        re-normalization backfill job.

        Raises PCNUnavailable when the PCN detector can't load: normalizing without
        it would return every face unchanged and the backfill would stamp them all
        as done while repairing nothing.

        Same length and order as `faces` (the backfill maps results back to DB rows
        positionally), and the input dicts are never mutated. Faces InsightFace
        originally missed are NOT discovered here — inventing rows is detection's
        job; the backfill can only rewrite the rows it was handed.
        """
        if not self.pcn_available():
            raise PCNUnavailable('PCN rotation detector failed to load (see stderr) — '
                                 'cannot normalize faces')
        working = []
        for face in faces:
            emb = face.get('embedding')
            working.append({
                'bbox': [float(v) for v in face['bbox']],
                # Left alone when no arm fires: every decision below is taken
                # against the image, not against the stored vector, so a face the
                # pipeline considers correct must come back byte-identical — that
                # is what makes re-running the backfill a no-op.
                'embedding': None if emb is None else np.asarray(emb, dtype=np.float32),
                'det_score': float(face.get('det_score') or 0.0),
                'angle': _norm_angle(face.get('angle') or 0.0),
            })
        return self._normalize_in_place(img, working, recover=False)

    def _normalize_in_place(self, img, faces, recover=True, rolls=None):
        """THE in-plane rotation normalization pass: PCN correct+recover, then the
        orientation gate (quarter-turn sweep) for every face PCN did not claim whose
        detection is weak OR whose own landmarks say it is not upright. detect_faces
        and normalize_faces both route through here so the live pipeline and the
        backfill cannot drift into two different normalizations. `rolls` = the
        landmark roll of each face in `faces` as detected (None: unknown, as for
        stored rows, which the gate then measures itself). Mutates and returns
        `faces`."""
        claimed = self._pcn_correct_and_recover(img, faces, recover=recover)
        self._quarter_turn_backstop(img, faces, claimed, rolls=rolls)
        return faces

    def _pcn_correct_and_recover(self, img, faces, recover=True):
        """One PCN pass that CORRECTS mis-aligned faces and RECOVERS missed ones.

        PCN sees faces at any in-plane rotation, so each of its candidates lands in
        one of two arms:

        * Overlaps an InsightFace box (IoU >= PCN_DEDUP_IOU) and is materially
          rotated -> InsightFace found the face but aligned it badly, so its
          embedding is distorted. Re-embed from PCN's upright warp and REPLACE
          embedding/det_score/angle in place, keeping InsightFace's bbox: SCRFD
          located the face correctly, only the alignment was wrong, and PCN's box
          is the looser axis-aligned bound of a rotated square.
        * Overlaps nothing -> a face InsightFace missed entirely; append it.

        Mutates `faces` (corrections in place, recoveries appended when `recover`)
        and returns the set of indices it CLAIMED — every face a candidate overlaps,
        adopted or not. The quarter-turn sweep skips those: PCN already has an
        opinion about them, and a blind 90-degree sweep that disagrees with it
        writes a confidently WRONG angle (measured: it turned an upside-down face
        into a "+90" one, which then renders wrong everywhere). Best-effort by
        design: any failure (PCN unavailable, a bad crop) leaves normal detection
        standing.
        """
        claimed = set()
        try:
            pcn = self._get_pcn()
            if pcn is None:
                return claimed
            # One floor per arm, so the corroborated correction arm isn't held to
            # the high bar the uncorroborated recovery arm needs.
            floor = min(PCN_MIN_CONF, PCN_CORRECT_MIN_CONF) if recover else PCN_CORRECT_MIN_CONF
            try:
                found = self._pcn_detect(pcn, img)
            except Exception as exc:  # hook-allow: broad — classify below, re-raise anything else
                if not compute.is_gpu_fatal(exc):
                    raise
                if not self._pcn_gpu_fatal(exc):
                    return claimed
                pcn = self._get_pcn()
                found = self._pcn_detect(pcn, img) if pcn is not None else []
            candidates = [c for c in found if c['conf'] >= floor]
            # Highest-confidence first so the per-image cap keeps the best faces.
            candidates.sort(key=lambda c: c['conf'], reverse=True)
            for cand in candidates:
                if len(claimed) >= PCN_MAX_RECOVER:
                    break
                angle = _norm_angle(-cand['angle'])  # PCN's frame -> ours
                hit = -1
                for i, face in enumerate(faces):
                    if _iou(cand['bbox'], face['bbox']) >= PCN_DEDUP_IOU:
                        hit = i
                        break
                if hit >= 0:
                    self._correct_face(pcn, img, cand, angle, faces, hit, claimed)
                    claimed.add(hit)
                    continue
                if not recover or cand['conf'] < PCN_MIN_CONF:
                    continue
                got = self._embed_warped(pcn, img, cand, cand['angle'])
                if got is None:
                    continue
                # Original-image bbox = axis-aligned bounds of PCN's rotated square.
                xs = [p[0] for p in cand['points']]
                ys = [p[1] for p in cand['points']]
                faces.append({
                    'bbox': [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))],
                    'embedding': got['embedding'],
                    'det_score': got['det_score'],
                    'angle': angle,
                })
                claimed.add(len(faces) - 1)
            return claimed
        except Exception as exc:  # hook-allow: broad — PCN pass is best-effort by design, but never silent
            self._pcn_errors += 1
            first = (str(exc).splitlines() or [''])[0][:200]
            print(f"[faces] PCN correct/recover pass failed — keeping InsightFace-only "
                  f"results for this image: {type(exc).__name__}: {first}",
                  file=sys.stderr, flush=True)
            if self._pcn_errors == 1:  # full traceback once; per-image tracebacks are just spam
                traceback.print_exc()
            return claimed

    def _correct_face(self, pcn, img, cand, angle, faces, hit, claimed):
        """Correction arm for one PCN candidate that overlaps `faces[hit]`. Returns
        True when the face's embedding/det_score/angle were replaced."""
        if hit in claimed:
            return False  # two candidates on one face: the confident one already won
        if cand['conf'] < PCN_CORRECT_MIN_CONF:
            return False
        if abs(angle) < PCN_CORRECT_MIN_ANGLE:
            return False  # near-upright: SCRFD's own alignment is fine
        rotated = self._embed_warped(pcn, img, cand, cand['angle'])
        if rotated is None:
            return False  # PCN has no recognition model; if ArcFace's detector
            # can't see a face in the upright warp we must not trust PCN alone
        # Guardrail (the one the original rotation TTA had): the rotated read must
        # clearly beat the un-rotated one. Measured against the SAME warped region
        # rather than the stored det_score, because a whole-image SCRFD score and a
        # tight-crop score are not comparable — an upside-down face keeps a 0.85
        # whole-image score while its un-rotated warp is often not detected at all,
        # so comparing against the stored number would reject exactly the
        # corrections this exists to make. Un-rotated non-detection scores 0.0: the
        # incumbent alignment can't even be reproduced, so it cannot be defended.
        flat = self._embed_warped(pcn, img, cand, 0.0)
        baseline = flat['det_score'] if flat is not None else 0.0
        if rotated['det_score'] < baseline + ROTATION_CORRECT_MARGIN:
            # Second chance: the incumbent read's own landmarks betray it. If they
            # sit materially off upright, the embedding we'd be defending came out
            # of a heavily rotated alignment — the regime where ArcFace measurably
            # falls apart — so a score tie is no reason to keep it.
            if flat is None or abs(_kps_angle(flat['kps'])) < ROTATION_ALIGN_TOLERANCE:
                return False
        faces[hit]['embedding'] = rotated['embedding']
        faces[hit]['det_score'] = rotated['det_score']
        faces[hit]['angle'] = angle
        return True

    def _embed_warped(self, pcn, img, cand, pcn_angle):
        """Warp the padded region around a PCN candidate so `pcn_angle` (PCN's own
        frame) becomes upright, then re-run InsightFace on it so the embedding
        comes from real, correctly-oriented landmarks. `pcn_angle=0.0` gives the
        un-rotated read of the very same region, which is the only fair baseline
        for the guardrail. Returns {'embedding', 'det_score', 'kps'} or None."""
        win = {'bbox': _inflate_square(cand['bbox'], PCN_WARP_PAD),
               'angle': pcn_angle, 'conf': cand['conf']}
        crop = pcn.upright_crop(img, win, PCN_WARP_SIZE)
        if crop is None or crop.size == 0:
            return None
        face = self._centered_face(self._app_get(crop), crop.shape)
        if face is None:
            return None
        return {
            'embedding': face.normed_embedding.astype(np.float32),
            'det_score': float(face.det_score),
            # Carried so the caller can ask what roll this read's own landmarks
            # imply — the only runtime evidence of a bad alignment we get for free.
            'kps': face.kps,
        }

    def _quarter_turn_reads(self, crop, upright):
        """Re-detect `crop` at 0/90/180/270 degrees: [(k, face)] for each quarter
        turn (clockwise count k) that yields a central face. `upright` is the
        already-taken k=0 read (or None), so it is never repeated."""
        import cv2  # hook-allow: lazy — heavy dep (cv2)
        reads = [] if upright is None else [(0, upright)]
        for k, code in ((1, cv2.ROTATE_90_CLOCKWISE), (2, cv2.ROTATE_180),
                        (3, cv2.ROTATE_90_COUNTERCLOCKWISE)):
            rot = cv2.rotate(crop, code)
            got = self._centered_face(self._app_get(rot), rot.shape)
            if got is not None:
                reads.append((k, got))
        return reads

    @staticmethod
    def _choose_orientation(upright, reads, incumbent_score):
        """Pick the read to adopt among `reads` of one crop, or None to keep the
        incumbent. Chooses by landmark uprightness (_alignment_rank), NOT score.
        A rotation is adopted only if its OWN landmarks come out upright, and then
        only if it beats the upright read of the same crop by ROTATION_CORRECT_MARGIN
        (same region, size and detector: a fair comparison) or that upright read's
        landmarks are themselves materially rotated, i.e. its alignment cannot be
        defended. An upright read that clearly beats the incumbent is also adopted
        (how embed_bbox's unaligned det_score-0.0 vector gets recomputed). Returns
        (k, face)."""
        if not reads:
            return None
        best_k, best = min(reads, key=lambda r: _alignment_rank(r[1]))
        flat_score = float(upright.det_score) if upright is not None else 0.0
        if best_k:
            if abs(_kps_angle(best.kps)) >= ROTATION_ALIGN_TOLERANCE:
                return None  # every read is sideways: flipping would only guess
            if upright is None and (
                    float(best.det_score) < ROTATION_MIN_ADOPT_SCORE
                    or float(best.det_score) < incumbent_score + ROTATION_CORRECT_MARGIN):
                # Nothing upright to compare with: the rotated read must clear an
                # absolute floor AND beat the incumbent, else keep the incumbent.
                return None
            tilted = (upright is None
                      or abs(_kps_angle(upright.kps)) >= ROTATION_ALIGN_TOLERANCE)
            if not tilted and float(best.det_score) < flat_score + ROTATION_CORRECT_MARGIN:
                return None
        elif flat_score < incumbent_score + ROTATION_CORRECT_MARGIN:
            return None
        elif (abs(_kps_angle(best.kps)) >= ROTATION_ALIGN_TOLERANCE
              and incumbent_score > 0.0):
            # Nothing came out upright at any rotation: a re-read that is just as
            # rotated is noise, not a repair. (Only the unaligned det_score-0.0
            # vector is worth replacing by any aligned read.)
            return None
        return best_k, best

    def _quarter_turn_backstop(self, img, faces, claimed, rolls=None):
        """THE orientation gate for faces PCN did not claim (it has its own recall
        holes; a sideways face SCRFD half-saw used to keep its distorted vector
        forever). Faces in `claimed` are PCN's call, not ours.

        A face enters the gate when its detection is weak (det_score <
        ROTATION_TTA_TRIGGER) OR its own landmarks say it is more than
        ROTATION_GATE_ROLL off upright (`rolls[i]`; a confident upside-down face
        used to slip through). A confident face whose landmarks are upright —
        nearly every face — costs nothing. With `rolls` unknown (stored rows in
        normalize_faces) a confident face costs ONE read of its padded crop to
        learn its roll; if that read finds nothing the alignment cannot be judged
        and the stored vector is kept.

        Gated faces are re-cropped on their own (so they fill more of the frame)
        and re-detected at 0/90/180/270; _choose_orientation applies the adoption
        guardrails. Reading by score alone once stamped a confidently wrong "+90"
        on an upside-down face, which is why uprightness decides."""
        import cv2  # hook-allow: lazy — heavy dep (cv2)
        for i, face in enumerate(faces):
            if i in claimed:
                continue
            if 0.0 < face['det_score'] < ROTATION_MIN_DET_SCORE:
                continue  # too weak to be worth rotating: likely not a face at all
                # (0.0 is the unaligned-fallback marker: that one IS repaired)
            fb = face['bbox']
            if min(fb[2] - fb[0], fb[3] - fb[1]) < ROTATION_MIN_FACE_PX:
                continue
            confident = face['det_score'] >= ROTATION_TTA_TRIGGER
            roll = rolls[i] if rolls is not None and i < len(rolls) else None
            if confident and roll is not None and abs(roll) < ROTATION_GATE_ROLL:
                continue
            try:
                crop, _x, _y = _padded_crop(img, face['bbox'], ROTATION_TTA_PAD)
                if crop.size == 0:
                    continue
                upright = self._centered_face(self._app_get(crop), crop.shape)
                if confident and roll is None:
                    if upright is None or abs(_kps_angle(upright.kps)) < ROTATION_GATE_ROLL:
                        continue
                pick = self._choose_orientation(
                    upright, self._quarter_turn_reads(crop, upright), face['det_score'])
                if pick is None:
                    continue
                best_k, best = pick
                face['embedding'] = best.normed_embedding.astype(np.float32)
                face['det_score'] = float(best.det_score)
                # We rotated the crop CLOCKWISE by 90*best_k to bring the face
                # upright, so in the source image the face is rolled
                # counter-clockwise by 90*best_k, i.e. clockwise by -90*best_k —
                # which is exactly what 'angle' reports.
                face['angle'] = _norm_angle(-90.0 * best_k)
                claimed.add(i)
            except (cv2.error, ValueError, IndexError):
                continue  # one bad crop must not cost us the rest of the image
            except Exception as exc:  # hook-allow: broad — unexpected per-crop error: log loudly, keep going
                print(f"[faces] quarter-turn sweep: unexpected error on face {i}: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                traceback.print_exc()
                continue

    def _centered_face(self, got, shape):
        """Pick the detection a padded crop was made FOR: the target sits at the
        centre by construction, so a face off in a corner is a neighbour that the
        padding dragged in, and adopting it would write one person's vector onto
        another person's row. Returns None when nothing central clears
        det_thresh."""
        if not got:
            return None
        h, w = shape[:2]
        cx, cy = w / 2.0, h / 2.0
        limit = CROP_CENTER_TOLERANCE * min(h, w)
        best, best_dist = None, None
        for face in got:
            if face.det_score < self.det_thresh:
                continue
            bx1, by1, bx2, by2 = face.bbox
            dist = (((bx1 + bx2) / 2.0 - cx) ** 2 + ((by1 + by2) / 2.0 - cy) ** 2) ** 0.5
            if dist <= limit and (best_dist is None or dist < best_dist):
                best, best_dist = face, dist
        return best

    def embed_bbox(self, img, bbox: list, pad_ratio: float = FACE_CROP_PAD_RATIO,
                   auto_orient: bool = True) -> dict:
        """Given a full-size BGR numpy image and a user-drawn bbox [x1,y1,x2,y2],
        crop with padding, re-run detection on the crop (so the detector gets a
        second chance now the face fills more of the frame + proper landmarks
        for alignment), and return an embedding translated back to original
        image coordinates (bbox=None in the result signals "use the caller's
        original bbox"). Tiers, best first:

          1. InsightFace finds the face in the padded crop -> aligned embedding.
             If its own landmarks say it is more than ROTATION_GATE_ROLL off
             upright, the same orientation gate as detection (_orient_embed_crop)
             tries the quarter turns and adopts an upright read; an upright face
             costs no extra call.
          2. It doesn't, but PCN does -> the face is in-plane rotated, so warp it
             upright and re-detect; we still get real landmarks, plus the angle.
          3. Neither -> the quarter-turn sweep of the crop, picked by landmark
             uprightness (a sideways face SCRFD can't see as-is).
          4. Still nothing -> an unaligned resize, which is barely an embedding.

        `auto_orient=False` embeds the region exactly as handed over (tiers 1, 2, 4
        as before): the manual "rotate" control and the rotation retries WANT the
        literal orientation they asked for. 'angle' is clockwise from upright.
        """
        crop, cx1, cy1 = _padded_crop(img, bbox, pad_ratio)

        raw_faces = self._app_get(crop) if crop.size else None
        face = max(raw_faces, key=lambda f: f.det_score) if raw_faces else None
        if face is not None:
            fx1, fy1, fx2, fy2 = [float(v) for v in face.bbox]
            result = {
                'bbox': [fx1 + cx1, fy1 + cy1, fx2 + cx1, fy2 + cy1],
                'embedding': face.normed_embedding.astype(np.float32),
                'det_score': float(face.det_score),
                'angle': 0.0,
            }
            kps = getattr(face, 'kps', None)
            if auto_orient and kps is not None and abs(_kps_angle(kps)) >= ROTATION_GATE_ROLL:
                result = self._orient_embed_crop(crop, face) or result
            return result

        rotated = self._embed_rotated_crop(crop, cx1, cy1) if crop.size else None
        if rotated is not None:
            return rotated

        if auto_orient and crop.size:
            fixed = self._orient_embed_crop(crop, None)
            if fixed is not None:
                return fixed

        import cv2  # hook-allow: lazy — heavy dep (cv2)
        # LAST RESORT: an UNALIGNED 112x112 resize straight into ArcFace. With no
        # landmarks the face is never warped onto the canonical template, so this
        # vector is only loosely comparable to properly aligned ones — it exists so
        # a hand-drawn box still yields *something*, not because it is any good.
        resized = cv2.resize(crop, (112, 112))
        feat = self.app.models['recognition'].get_feat(resized)
        feat = np.asarray(feat, dtype=np.float32).reshape(-1)
        feat = feat / np.linalg.norm(feat)  # get_feat() is raw too — normalize to unit length
        return {
            'bbox': None,  # caller falls back to the user-drawn bbox
            'embedding': feat,
            'det_score': 0.0,
            'angle': 0.0,
        }

    def _orient_embed_crop(self, crop, incumbent):
        """Orientation gate for embed_bbox: re-read `crop` at the quarter turns and
        return a face dict whose embedding comes from the upright read, or None to
        keep what the caller has. `incumbent` is the crop's own read when tier 1
        found a face (it doubles as the k=0 read, so nothing is read twice), None
        when tier 1 found nothing. Always bbox=None: the user's box stays."""
        try:
            got = self._choose_orientation(
                incumbent, self._quarter_turn_reads(crop, incumbent),
                float(incumbent.det_score) if incumbent is not None else 0.0)
        except Exception:  # hook-allow: broad — best-effort orientation fix, None keeps the caller's read
            return None
        if got is None or got[0] == 0:
            return None
        k, best = got
        return {
            'bbox': None,
            'embedding': best.normed_embedding.astype(np.float32),
            'det_score': float(best.det_score),
            'angle': _norm_angle(-90.0 * k),
        }

    def _embed_rotated_crop(self, crop, cx1, cy1):
        """Tier 2 of embed_bbox: let PCN look for an in-plane-rotated face inside a
        crop InsightFace saw nothing in, then embed it from the upright warp. This
        is what keeps the manual "rotate and re-score" path off the unaligned
        fallback. Returns a face dict in original-image coordinates, or None."""
        try:
            import cv2  # hook-allow: lazy — heavy dep (cv2)
            pcn = self._get_pcn()
            if pcn is None:
                return None
            # A face that fills its whole frame is invisible to BOTH detectors
            # (measured: PCN found nothing in a bare face crop, and found it with
            # conf 1.0 once the crop had a border). web.py's rotate-and-rescore
            # path hands us exactly such a crop — the padded re-detect above has
            # no room to pad — so manufacture the missing context. Replicated
            # edges, not black: the detectors respond to them far better.
            b = max(1, int(max(crop.shape[:2]) * PCN_CROP_BORDER))
            padded = cv2.copyMakeBorder(crop, b, b, b, b, cv2.BORDER_REPLICATE)
            cands = [c for c in self._pcn_detect(pcn, padded) if c['conf'] >= PCN_CORRECT_MIN_CONF]
            if not cands:
                return None
            cand = max(cands, key=lambda c: c['conf'])
            got = self._embed_warped(pcn, padded, cand, cand['angle'])
            if got is None:
                return None
            # PCN's rotated square -> axis-aligned bounds, out of the border's
            # frame and back into the original image's.
            h, w = crop.shape[:2]
            xs = [min(max(p[0] - b, 0), w) for p in cand['points']]
            ys = [min(max(p[1] - b, 0), h) for p in cand['points']]
            return {
                'bbox': [float(min(xs)) + cx1, float(min(ys)) + cy1,
                         float(max(xs)) + cx1, float(max(ys)) + cy1],
                'embedding': got['embedding'],
                'det_score': got['det_score'],
                'angle': _norm_angle(-cand['angle']),
            }
        except Exception:  # hook-allow: broad — best-effort rotated embed, None means fallback
            return None

    @staticmethod
    def model_id(model_name='buffalo_l') -> str:
        return f'insightface-{model_name}'
