"""
FastAPI web server for media_manager — gallery UI with SigLIP 2 / DINOv2 search, tags, and similar-image discovery.
"""
from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import errno
import gc
import hashlib
import html
import io
import json
import logging
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import warnings
from itertools import combinations
from urllib.parse import quote
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import xxhash
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from PIL import Image as PILImage
from PIL import UnidentifiedImageError
from pydantic import BaseModel

from media_manager import (
    body_index, broken_finder, compute, czkawka, exif_reader, face_clusters, face_timing, file_inventory, folder_ml, frames, geonames, gpu_search,
    location_mask, location_place, near_dup, nsfw_detector, object_index, person_cleanup, pattern_deep, pattern_dino, phasher, region_index, remote_index_builder,
    scan_status, set_image, set_render, set_video, video_decode, worker_client,
    worker_config,
)
from media_manager.age_estimator import MODEL_ID, AgeGenderEstimator
from media_manager.body_index import crop_bodies, match_face_to_body
from media_manager.broken_finder import is_decode_error
from media_manager.embedding_tag_classifier import (
    DEFAULT_SPACE as TAG_DEFAULT_SPACE, LEGACY_CLIP_DIR_KIND, MIN_EXAMPLES_PER_CLASS, NeedsRetrain, SPACES as TAG_SPACES,
    classifier_dir, current_embedding_model, score_matrix, slugify, space_kind,
    weights_state, write_status,
)
from media_manager.database import FACE_NORM_VERSION, Database, ThreadLocalDB
from media_manager.detector import DEFAULT_VOCAB, YOLOWorldDetector, load_vocab_from_file, merge_vocab
from media_manager.error_log import ErrorLog
from media_manager.face_detector import FaceDetector, _norm_angle
from media_manager.formats import (
    IMAGE_EXTENSIONS,
    TRANSCODE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    VIDEO_MIME_TYPES,
    open_rgb,
    open_upright_rgb,
)
from media_manager.gen_service import ComfyUIClient
from media_manager.hasher import FileHasher
from media_manager.ignore import IgnoreRules
from media_manager.manual_db import AUTO_MATCH_THRESHOLD, FACE_SAME_BOX_IOU, ManualDB, _bbox_iou, include_ai_enabled, is_placeholder_identity_name
from media_manager.media_manager import MediaManager, _parse_query, scan_folder
from media_manager.object_encoder import ObjectEncoder
from media_manager.remote_tag_trainer import _downscale_jpeg
from media_manager import cover_photo
from media_manager.set_grouping import group_cards_by_set, collapse_photos_by_set
from media_manager.similarity import adjusted_centroid, fuse_zscores, mean_normalized_centroid, top_k_indices
from media_manager.swipe_support import bias_reorder
from media_manager import job_queue
from media_manager.worker_client import WorkerError
from media_manager.yolo_tag_classifier import MIN_BOXES
from media_manager.category_resolver import (
    get_category_counts,
    get_resolved_checksums_for_category,
    resolve_categories_for_checksums,
    resolve_categories_for_file,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

THUMB_SIZE = (400, 400)
# Bulk "try rotations": a rotated re-embed gets three more chances to look like a
# match, so it must clear the match threshold by this much, and must come from a
# real aligned detection (det_score at least ROTATION_MATCH_MIN_DET; 0.0 is
# embed_bbox's unaligned-resize last resort, a near-random vector).
ROTATION_MATCH_MARGIN = 0.05
ROTATION_MATCH_MIN_DET = 0.5
# Face-group review quality floor (see Database.list_face_group_candidates): same det_score
# floor as the rotation match, and a minimum shorter box side in pixels.
FACE_GROUP_MIN_DET = ROTATION_MATCH_MIN_DET
FACE_GROUP_MIN_FACE_PX = 40

# /near-duplicates scan tolerance → czkawka similar-images max hamming difference (at
# hash size 16) and similar-videos tolerance.
SIMILAR_TOLERANCE = {'strict': 2, 'normal': 6, 'loose': 12}
VIDEO_TOLERANCE = {'strict': 4, 'normal': 10, 'loose': 16}

# Applied to /thumb, /image, /face-crop, /body-crop's successful responses only
# (never the gray-placeholder fallbacks) — each of those is served from a path
# that's content-addressed by file_id/face_id/body_id and never mutated in
# place once written (a re-processed/edited photo gets a new checksum and thus
# a new file_id, never reuses the old id's cached thumbnail/crop), so it's safe
# to tell the browser to never re-request it.
IMMUTABLE_CACHE_HEADERS = {'Cache-Control': 'public, max-age=31536000, immutable'}

_HERE = Path(__file__).parent

# Request body models. These must live at module level, not inside create_app():
# web.py uses `from __future__ import annotations`, which turns every annotation
# into a string; FastAPI/Pydantic resolve those forward refs against the module's
# globals when building the OpenAPI schema, and classes defined inside create_app()
# aren't visible there — the route silently stops accepting the JSON body.
class EmbedSpeedtestBody(BaseModel):
    sample: int = 64
    include_trashed: bool = False


class TagBody(BaseModel):
    tag: str
    polarity: str = 'positive'
    # Set when confirming (or rejecting) an auto-detected class: also delete the
    # detection row so the gray candidate chip doesn't linger next to the new tag.
    remove_detection: bool = False

class SetBody(BaseModel):
    name: Optional[str] = None
    studio: Optional[str] = None
    set_id: Optional[int] = None
    confirm_merge: bool = False
    confirm_studio_merge: bool = False

class FmTrackBody(BaseModel):
    path: str = ''   # library folder to track, relative to data_root ('' = root)


class AddFolderBody(BaseModel):
    path: str

class FmMLBody(BaseModel):
    path: str = ''                       # library folder ('' = root), recursive
    stages: Optional[List[str]] = None   # stage keys; None = every required stage with work

class ReorderBody(BaseModel):
    file_ids: List[int]

class FaceGroupApproveBody(BaseModel):
    name: str
    face_ids: List[int] = []
    # True when `name` is the untouched prefill (auto-approve or a default the user
    # never edited). Only then may approve replace a placeholder name that is already
    # taken; a typed name is always used exactly as typed.
    auto: bool = False
    # Optional: one of `face_ids` (a media.db face id) to also make an ANCHOR (the same
    # hand-set trust-3 state as the /photo padlock). Group approval alone never does.
    anchor_face_id: Optional[int] = None


class FaceGroupRejectBody(BaseModel):
    face_ids: List[int] = []


class IdentityBody(BaseModel):
    name: Optional[str] = None
    # Absolute quarter-turns (0..3, clockwise) the user rotated the face to before
    # naming it — persisted so the crop renders upright and the embedding is
    # re-computed at this orientation. 0 == unchanged.
    rotate: Optional[int] = 0
    # How the user arrived at this name: 'swipe' = approved through a swipe-style review
    # (trust 2); anything else is a hand-set name (trust 3, an anchor). See person_cleanup.
    via: Optional[str] = None

class CleanupAnchorsBody(BaseModel):
    refs: List[str] = []


class CleanupApplyBody(BaseModel):
    keep: float = person_cleanup.DEFAULT_KEEP
    remove: float = person_cleanup.DEFAULT_REMOVE
    confirm: bool = False
    # The count the user saw in the preview; a mismatch (faces arrived/changed since)
    # aborts with 409 instead of silently removing a different set.
    expected_remove: Optional[int] = None


class CleanupDecideBody(BaseModel):
    ref: str
    action: str  # 'keep' | 'remove'
    include_approved: bool = False
    group: bool = False   # also apply to the other uncertain frames of the same video
    keep: float = person_cleanup.DEFAULT_KEEP
    remove: float = person_cleanup.DEFAULT_REMOVE


class ConfirmAboveThresholdBody(BaseModel):
    threshold: float

class ManualFaceBody(BaseModel):
    bbox: List[float]
    base_filter: str = ''   # body-search only: unified-syntax filter

class BodyLabelBody(BaseModel):
    bbox: List[float]
    # Optional person to link this body crop to (datalist on the photo view). Blank/
    # omitted keeps the old anonymous-crop behavior (searchable, but credited to nobody).
    name: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None

class SpatialTagBody(BaseModel):
    label: str
    bbox: List[float]
    polarity: str = 'positive'
    # Optional: the client can supply the original image dimensions (it already knows
    # them — img.naturalWidth/Height) so the server needn't re-open the file. This lets
    # a region tag be recorded even when the file isn't reachable on disk (e.g. an
    # offline drive), which the whole-image tag path never required.
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    # Swipe suggestions carry a normalized (0..1) bbox (resolution-independent). When
    # true, the server scales it to pixels using the resolved image dimensions before
    # storing — lets the tag-swipe confirm persist the proposed box without the client
    # doing the conversion. Hand-labeled regions (which already supply pixel coords)
    # leave this false.
    normalized: Optional[bool] = False
    # When rejecting an auto-detected object as a region negative, also delete the
    # detection row at the source (parity with the old whole-image reject path), so the
    # rejected class doesn't linger in non-negation-aware detection consumers.
    remove_detection: bool = False

class FavoriteBody(BaseModel):
    # Favorites are a counter now: the client sends a signed delta (+1 on
    # left-click, -1 on right-click) and the endpoint returns the new count.
    delta: int = 1

class AnchorBody(BaseModel):
    # True = pick as anchor (trust 3), False = un-pick back to its prior tier. Same
    # trust state cleanup_person.html's anchor picker flips, just for one face at a
    # time — see ManualDB.set_face_anchor.
    anchor: bool = True

class TrashBody(BaseModel):
    # Move a file's content into the trash (soft-delete). reason: why ('duplicate',
    # 'low_quality','damaged','manual', ...); kept_checksum: the survivor it was merged
    # into, for provenance. Nothing is deleted here — see ManualDB.add_to_trash.
    reason: Optional[str] = None
    kept_checksum: Optional[str] = None
    note: Optional[str] = None

class BulkQueueBody(BaseModel):
    key: str
    label: str
    start_url: str
    status_url: Optional[str] = None


class DupScanBody(BaseModel):
    # Similar-duplicate czkawka scan options. tolerance: strict | normal | loose.
    images: bool = True
    videos: bool = True
    tolerance: str = 'normal'


class ExactDupTrashBody(BaseModel):
    # Trash some tracked paths of one exact-duplicate file (same bytes), or keep all.
    file_id: int
    trash: List[str] = []


class SimilarDupResolveBody(BaseModel):
    # One human decision on a similar group: trash these member file ids (the rest
    # are kept). Empty trash = "not duplicates" (dismiss, keep all).
    group_id: int
    trash: List[int] = []
    carry_labels: bool = True


class NearDupResolveBody(BaseModel):
    # Resolve one near-duplicate group. action: merge (keep keeper_file_id, trash the
    # rest, union their labels) | keep (mark not-a-duplicate, keep all) | link (add all
    # members to set_id + mark not-a-duplicate).
    group_id: int
    action: str
    keeper_file_id: Optional[int] = None
    set_id: Optional[int] = None

class FeedQueueBody(BaseModel):
    # Ordered file ids for the watch-queue feed (/api/feed/queue).
    ids: List[int] = []

class FeedMoreBody(BaseModel):
    # Inject "more like this" into the /random feed. kind: identity|set|similar.
    kind: str
    value: str
    exclude: List[int] = []

class TagLabelBody(BaseModel):
    label: str

class RenameIdentityBody(BaseModel):
    name: str
    confirm_merge: bool = False

class StudioRenameBody(BaseModel):
    name: str

class IdentityAliasBody(BaseModel):
    alias: str

class SetAliasBody(BaseModel):
    alias: str

class UnassignIdentityBody(BaseModel):
    file_ids: List[int]

class AssignIdentitySetBody(BaseModel):
    set_id: int

class TitleBody(BaseModel):
    title: str

class AgeGenderBody(BaseModel):
    face_ref: str
    age: Optional[float] = None
    gender: Optional[str] = None

class CategoryBody(BaseModel):
    name: Optional[str] = None
    temperature: Optional[float] = None
    category_id: Optional[int] = None

class LocationBody(BaseModel):
    # Mirrors CategoryBody. gps_lat/gps_lon are optional and may be explicitly
    # null to CLEAR a location's stored coordinates on PUT — see api_update_location.
    name: Optional[str] = None
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None

class LocationAssignBody(BaseModel):
    location_id: int

class SetBulkDecisionBody(BaseModel):
    """POST /api/sets/{set_id}/bulk-decision — a swipe on a grouped 'set' card.
    kind 'tag' (key = label) | 'category' | 'studio' | 'location' (key = entity id); action 'confirm' |
    'reject' | 'undo-confirm' | 'undo-reject'. file_ids: for reject the CANDIDATE
    photos of the card; for the undo actions exactly what the original call
    returned in applied_file_ids. For confirm: ignored for tag/category (every member is
    approved), the directly-assigned candidates for studio/location."""
    kind: str
    key: str
    action: str
    file_ids: List[int] = []


class AdoptSetBody(BaseModel):
    """Body for POST /api/locations/{id}/adopt-set — the location swipe stack's
    `s` key. Identifies the photo whose set(s) should be placed at this location."""
    file_id: int

class StudioAssignBody(BaseModel):
    # Assign an existing studio by id, or create-and-assign a new one by name
    # (mirrors SetBody's set_id-or-name shape). At least one must be given.
    studio_id: Optional[int] = None
    name: Optional[str] = None

class CaptureFrameIndexBody(BaseModel):
    frame_index: int

class FileMetaBody(BaseModel):
    """Body for POST /api/files/meta — a list of file ids the client wants
    display metadata (name + set names) for. Used by the Space photo-grid
    overlay, which only carries file ids and fetches captions in one batch."""
    ids: List[int] = []

class ProfileFaceBody(BaseModel):
    ref: str  # 'manual:<face id>' — one of the person's own confirmed faces


class EntityPromptBody(BaseModel):
    prompt: str
    polarity: str = 'positive'


class EntityPromptUpdateBody(BaseModel):
    prompt: str
    polarity: Optional[str] = None


class SwipeExcludeBody(BaseModel):
    """Shared body for every swipe stack's buffer-refill endpoint. Sent as a
    POST body rather than a query-string `exclude` param because the client's
    exclude set is the full list of every card ever seen this session, which
    a long swiping session can grow past what a GET request line can hold
    (previously ~64KB / ~15000 refs) — a POST body has no such constraint at
    this scale, so it's just sent in full every time instead of being
    truncated. Truncating it (an earlier fix) caused a worse bug: the server
    would happily resurface already-seen top-ranked candidates that fell
    outside the truncated set, which the client silently re-discards as
    already-known, so the buffer would appear permanently stuck at 0 new
    cards even though plenty of fresh (or even the same, still-valid)
    candidates existed — exactly what a page reload (which resets the
    client's known-set to empty) would then reveal."""
    exclude: List[str] = []

class RegionSearchBody(BaseModel):
    bbox: list[float]
    base_filter: str = ''   # photo-view funnel: unified-syntax filter (search_query), see _apply_base_filter


class PatternSearchBody(RegionSearchBody):
    """Find-by-pattern request. `algo`: 'resnet' (default; pattern_deep texture windows), 'dino'
    (pattern_dino DINOv2-L cells) or 'fused' (z-score fusion of both). `dino_mode`: query mode
    for the DINO side ('mask'|'crop'|'both'); `dino_weight`: DINO share of a fused score."""
    algo: Optional[str] = None
    dino_mode: Optional[str] = None
    dino_weight: Optional[float] = None


class TextSimilaritySearchBody(BaseModel):
    """Find-split 🔍 segment: a free-text SigLIP 2 query, optionally blended with this
    photo's own whole-image embedding. `ignore_photo=False` (the "Ignore photo" checkbox's
    default, unticked) blends in the photo's own embedding via the standard CLIP-style
    combined-query trick: L2-normalize both vectors, sum, re-normalize. `True` is pure
    text search."""
    query: str
    ignore_photo: bool = False
    base_filter: str = ''


class UnifiedSearchBody(BaseModel):
    """POST /api/search/unified. `q` and `base_filter` use the media_manager.search_query
    language. `reference_file_id` (optional) blends/uses that photo's SigLIP 2 embedding."""
    q: str = ''
    base_filter: str = ''
    reference_file_id: Optional[int] = None
    limit: int = 50
    offset: int = 0


def _gray_placeholder() -> bytes:
    """Return a gray 400×400 JPEG as bytes (used when thumbnail generation fails)."""
    img = PILImage.new('RGB', (400, 400), color=(180, 180, 180))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=70)
    return buf.getvalue()


def _save_jpeg_atomic(img, dst_path: str, quality: int):
    """Save via a unique temp file + os.replace so dst_path only ever holds a
    complete JPEG. Concurrent requests for a not-yet-cached thumb/crop each
    generate it in parallel, and a plain in-place save lets one request stream
    a half-written file ('Response content shorter than Content-Length')."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp_path = f'{dst_path}.{os.getpid()}.{threading.get_ident()}.tmp'
    try:
        img.save(tmp_path, format='JPEG', quality=quality)
        os.replace(tmp_path, dst_path)
    except BaseException:  # hook-allow: broad — clean up temp file, then re-raise
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise


# _make_thumbnail / _make_video_thumbnail status (first element of their result).
# DAMAGED means the SOURCE's data is bad (→ mark broken); SAVE_FAILED means our side
# failed (writing the thumbs dir — ENOSPC/EACCES/EIO — or an infra/unexpected error
# reading the source): serve a placeholder, log it, and NEVER mark the source broken,
# so it's simply retried on the next request.
THUMB_OK = 'ok'
THUMB_DAMAGED = 'damaged'
THUMB_SAVE_FAILED = 'save_failed'


def _decode_failure(exc) -> tuple:
    """Map an exception raised while decoding a SOURCE to (status, message)."""
    if is_decode_error(exc):
        return THUMB_DAMAGED, str(exc)
    return THUMB_SAVE_FAILED, f'thumbnail: could not read source ({type(exc).__name__}): {exc}'


# Signatures of a DECODER verdict on the file's bytes — a message that says "these
# bytes cannot be decoded" rather than "our side failed while trying". Used by
# _decode_error_text() for the bulk-job paths (detect-faces / pair-embed writer)
# which, unlike the exception-based sites above, only ever hold the failure as a
# STRING: face_detector.detect_faces returns (path, faces, str(exc)) per image and
# embedders.embed_shared's `failed` list carries (path, str(exc)) — by the time the
# job loop sees it, the exception class is gone, so broken_finder.is_decode_error
# (which inspects the exception object) can't be applied. Changing those upstream
# contracts to return typed errors is out of scope here (face_detector's result
# shape is the worker protocol's wire format, pinned by its own tests); instead we
# recognise the text the decoders themselves emit, mirroring what broken_finder
# classifies by exception type. Probed on this repo's PIL / OpenCV 5.1:
#
#   PIL (truncated or corrupt stream):     'image file is truncated (N bytes not processed)'
#   PIL (nothing decodable in the bytes):  UnidentifiedImageError "cannot identify image file '<path>'"
#   PIL libjpeg (scan data cut short):     'broken data stream when reading image file' /
#                                           'Truncated File Read' / 'Premature end of JPEG file'
#   PNG (torn tail):                       'image file is truncated' (covered by the first)
#   OpenCV 5 (raises where 4.x returned None, incl. cv2.error):
#                                           "can't read header: ... Unexpected end of input stream",
#                                           'error: (-2:Unspecified error) Unexpected end of input stream ...'
#   libjpeg-turbo pixel-buffer guard:      'Decompressed Data Too Large'
#   decoded but no usable geometry:         'image has zero width'
#
# Exclusions are checked FIRST (an infra failure must never be read as bad data):
# the string forms of the OSErrors broken_finder.INFRA_ERRNOS names — [Errno 24/23]
# too many open files, [Errno 13/1] permission, [Errno 2] the file vanished,
# [Errno 28] no space, [Errno 5] I/O — plus MemoryError, ours too. Unknown text
# (a bug, a worker transport message like 'cannot read file: No such file or
# directory', 'no embedding returned', 'unsupported extension', GPU-fatal ONNX
# noise) also never marks: only a recognised decoder verdict does.
_DECODE_ERROR_TEXTS = (
    'image file is truncated',         # PIL: cut-off stream (GIF/JPEG/PNG) — the torn-write case
    'cannot identify image file',      # PIL UnidentifiedImageError: nothing decodable in the bytes
    'truncated file read',             # PIL/libjpeg read() hit EOF mid-scan
    'premature end of jpeg',           # libjpeg scan ended before the decoder's fill buffer
    'broken data stream',              # PIL: corrupt-but-partial stream, read() refused
    "can't read header",               # OpenCV 5: header-level decode refusal (raised cv2.error)
    'unexpected end of input stream',  # OpenCV 5 bitstream reader: ran out of input
    'decompressed data too large',     # libjpeg-turbo buffer guard (corrupt dimensions table)
    'image has zero width',            # a decoded file with no usable geometry
    'cv2.error',                       # OpenCV 5's raised decode errors ('cv2.error: ...')
)

_INFRA_ERROR_TEXTS = (
    'too many open files',     # EMFILE / ENFILE — fd exhaustion is ours, not the file's
    'permission denied',       # EACCES / EPERM
    'no such file',            # ENOENT — vanished mid-job (also 'cannot read file: No such file or directory')
    'no space left',           # ENOSPC
    'input/output error',      # EIO
    'memoryerror',             # OOM: our-side, never a verdict on the bytes
)


def _decode_error_text(msg) -> str:
    """The decoder-failure text of a per-image error message STRING, or None when
    the message is an infra/our-side failure or unrecognised (→ the caller must
    only log it, never mark the file damaged). The string-form twin of
    broken_finder.decode_failure_reason: jobs that receive per-image failures as
    text (face_detector.detect_faces' (path, faces, error) rows, the embedders'
    failed=[(path, msg)] entries) route their mark decision through this — see the
    WHY comment above _DECODE_ERROR_TEXTS for the signature list and provenance."""
    if not msg:
        return None
    low = str(msg).lower()
    # Infra FIRST: an OSError errno text never marks, even when it also happens to
    # carry a word a decode signature would otherwise match on.
    for sig in _INFRA_ERROR_TEXTS:
        if sig in low:
            return None
    for sig in _DECODE_ERROR_TEXTS:
        if sig in low:
            return str(msg)
    return None


def _resize_and_save_thumb(img, dst_path: str) -> tuple:
    """Shared tail: resize a decoded PIL image to 400 px wide and atomically save it.
    Anything failing here is on our side (the source already decoded)."""
    try:
        w, h = img.size
        new_w = 400
        new_h = max(1, int(h * new_w / w))
        img = img.resize((new_w, new_h), PILImage.LANCZOS)
        _save_jpeg_atomic(img, dst_path, quality=80)
    except Exception as exc:  # hook-allow: broad — save side; never blamed on the source
        return THUMB_SAVE_FAILED, f'thumbnail: could not save ({type(exc).__name__}): {exc}'
    return THUMB_OK, None


def _make_thumbnail(src_path: str, dst_path: str) -> tuple:
    """Resize src to 400 px wide, save as JPEG at dst_path.
    Returns (status, message), status one of THUMB_OK / THUMB_DAMAGED /
    THUMB_SAVE_FAILED (see above). message is a non-fatal decoder warning (e.g.
    corrupt-but-recoverable JPEG data) with THUMB_OK, the failure text otherwise,
    or None when there's nothing to report."""
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            img = open_rgb(src_path)   # full decode; lenient on PNG metadata (formats.open_rgb)
        if img.size[0] == 0:
            return THUMB_DAMAGED, 'image has zero width'
    except Exception as exc:  # hook-allow: broad — classified by _decode_failure
        return _decode_failure(exc)
    status, message = _resize_and_save_thumb(img, dst_path)
    if status == THUMB_OK and caught:
        message = '; '.join(str(w.message) for w in caught)
    return status, message


def _make_video_thumbnail(src_path: str, dst_path: str) -> tuple:
    """Poster-frame thumbnail for a video: grab a frame with OpenCV (via
    video_decode, so the Arc media engine decodes it when available — unlike
    broken_finder, which stays on software decode on purpose), then reuse the image
    thumbnail's resize-to-400px + atomic-JPEG-save tail. Seeks ~1s in so the poster
    isn't a black/leading frame, falling back to frame 0. Returns (status, message)
    with the same contract as _make_thumbnail so serve_thumb treats them identically."""
    try:
        cap = video_decode.open_capture(src_path)
        # isOpened() check lives INSIDE the try so the finally always releases: FFmpeg
        # can partially open a corrupt file (grabs the fd, then fails), leaving
        # isOpened() False with a handle still held — returning before release() there
        # leaks an fd on every uncached /thumb of a damaged video.
        try:
            if not cap.isOpened():
                return THUMB_DAMAGED, 'could not open video'
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000)
            ok, frame = cap.read()
            if not ok or frame is None:
                # Seeking past a very short clip's end leaves nothing to read —
                # rewind and take the first frame instead.
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if not ok or frame is None:
                return THUMB_DAMAGED, 'could not read a video frame'
        finally:
            cap.release()
        img = PILImage.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if img.size[0] == 0:
            return THUMB_DAMAGED, 'video frame has zero width'
    except Exception as exc:  # hook-allow: broad — classified by _decode_failure
        return _decode_failure(exc)
    return _resize_and_save_thumb(img, dst_path)


# Bulk jobs abort after this many CONSECUTIVE failures that look like our side
# (dead estimator/GPU/runtime) rather than per-file data — so a broken environment
# stops the job with a clear message instead of churning through the whole library.
MAX_CONSECUTIVE_FAILURES = 5


def _never():
    """Default should_stop for the per-file stage functions the /bulk jobs and the file
    manager's folder ML job share: never stop early."""
    return False


def _cancel_check(job):
    """should_stop hook for a bulk job's state dict: True once /bulk queue (or anything
    else) set job['cancel_requested']; reset to False by each job's start."""
    return lambda: bool(job.get('cancel_requested'))


def _split_age_results(results):
    """Split estimator results into (good, failed). A result carrying 'error' is an
    inference failure (the worker's per-face/body catch), NOT an estimate: saving it
    would store a NULL row that marks the photo done forever. A None age WITHOUT
    'error' (e.g. an unusable crop) is a genuine answer and stays in `good`."""
    good, failed = [], []
    for r in results or []:
        (failed if r.get('error') else good).append(r)
    return good, failed


# Per-image DATA errors in the face re-normalization backfill: the image or a stored
# row is bad, so the faces are stamped done (or the job re-picks them forever). cv2
# is guarded because headless tests stub it with a MagicMock, not an exception type.
_RENORM_DATA_ERRORS = (ValueError, json.JSONDecodeError, UnidentifiedImageError) + (
    (cv2.error,) if isinstance(getattr(cv2, 'error', None), type) else ())


def _is_renorm_data_error(exc) -> bool:
    """True for a known per-image data error (see _RENORM_DATA_ERRORS), or the one
    source file having vanished (ENOENT). Anything else is ours — don't stamp."""
    if isinstance(exc, _RENORM_DATA_ERRORS):
        return True
    return isinstance(exc, OSError) and exc.errno == errno.ENOENT


# Remote-worker offload. `_worker_client` is set by create_app() to the
# process-global WorkerClient for this data_root; it stays None on code paths that
# never build an app (getters then behave exactly as before — local only).
#
# Choice is by is_configured() (cheap: worker enabled + address, NO network probe),
# NOT is_available(): when a worker is CONFIGURED the web process ALWAYS uses the
# remote proxy and NEVER builds a local model — even if the worker is momentarily
# down (the proxy retries and then raises, which the caller surfaces). Building a
# local model here is exactly what OOMs a memory-constrained web process. Only with
# no worker configured does a getter build the real local model.
_worker_client = None

_face_detector_local = None
_face_detector_remote = None


def _get_face_detector():
    global _face_detector_local, _face_detector_remote
    if _worker_client is not None and _worker_client.is_configured():
        if _face_detector_remote is None:
            _face_detector_remote = worker_client.RemoteFaceDetector(_worker_client)
        _face_detector_remote.data_root = _embed_data_root  # shared-disk mode when the worker sees it
        return _face_detector_remote
    if _face_detector_local is None:
        _face_detector_local = FaceDetector()
    return _face_detector_local


_object_detector_local = None
_object_detector_remote = None


def _get_object_detector():
    # Local YOLOWorldDetector() defaults its vocab to detector.DEFAULT_VOCAB; build
    # the remote proxy with the SAME default so it is never left with vocab=None.
    # Callers that need a different vocab (reindex, body_index person-only pass) call
    # .set_vocab(...) after getting it — the proxy stores + forwards that, same as
    # the local model.
    global _object_detector_local, _object_detector_remote
    if _worker_client is not None and _worker_client.is_configured():
        if _object_detector_remote is None:
            _object_detector_remote = worker_client.RemoteYOLODetector(
                _worker_client, vocab=list(DEFAULT_VOCAB))
        return _object_detector_remote
    if _object_detector_local is None:
        _object_detector_local = YOLOWorldDetector()
    return _object_detector_local


_siglip_embedder_local = None
_dino_embedder_local = None
_siglip_embedder_remote = None
_dino_embedder_remote = None


def _get_siglip_embedder():
    """SigLIP 2 (text<->image) embedder: the worker's when one is configured, else the
    local GPU-only SigLIP2Embedder. A local machine without a usable accelerator makes
    the constructor raise RuntimeError, which propagates (500 / job error) -- never
    swallowed, never a silent CPU fallback."""
    global _siglip_embedder_local, _siglip_embedder_remote
    if _worker_client is not None and _worker_client.is_configured():
        if _siglip_embedder_remote is None:
            _siglip_embedder_remote = worker_client.RemoteSigLIPEmbedder(_worker_client)
        return _siglip_embedder_remote
    if _siglip_embedder_local is None:
        from media_manager.embedders import SigLIP2Embedder  # hook-allow: lazy -- pulls in torch/open_clip
        _siglip_embedder_local = SigLIP2Embedder()
    return _siglip_embedder_local


def _get_dino_embedder():
    """DINOv2 (image<->image) embedder; same remote/local rules as _get_siglip_embedder."""
    global _dino_embedder_local, _dino_embedder_remote
    if _worker_client is not None and _worker_client.is_configured():
        if _dino_embedder_remote is None:
            _dino_embedder_remote = worker_client.RemoteDINOEmbedder(_worker_client)
        return _dino_embedder_remote
    if _dino_embedder_local is None:
        from media_manager.embedders import DINOv2Embedder  # hook-allow: lazy -- pulls in torch
        _dino_embedder_local = DINOv2Embedder()
    return _dino_embedder_local


def _embed_body_crops(crops):
    """body_index.embed_crops with worker failures turned into clean JSON errors:
    WorkerUnavailable -> 503, WorkerError / RuntimeError (transport, HTTP 500 from the
    worker, wrong-model vectors) / ValueError (a crop the worker could not embed) -> 502.
    Without this they escape as a bare unhandled 500."""
    try:
        return body_index.embed_crops(_get_body_embedder(), crops)
    except worker_client.WorkerUnavailable as exc:
        raise HTTPException(status_code=503, detail=f'Body embedding worker unavailable: {exc}')
    except (WorkerError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f'Body embedding failed: {exc}')


def _get_body_embedder():
    """Embedder for body (person-crop) vectors: DINOv2-L by default, SigLIP 2 with
    MEDIA_BODY_MODEL=siglip (see body_index)."""
    return _get_dino_embedder() if body_index.model_key() == 'dino' else _get_siglip_embedder()


def _local_embed_shared(embedders, paths, stats=None):
    """Local one-decode-pass SigLIP+DINO (embedders.embed_shared). Isolated so tests can fake it.
    `stats` (dict) is filled with decode/gpu/lock-wait seconds by the real implementation."""
    from media_manager.embedders import embed_shared  # hook-allow: lazy -- pulls in torch
    return embed_shared(embedders, paths, stats=stats)


def _local_pattern_dino_index(embedder, paths, stats=None):
    """Local DINOv2-L cell descriptors (pattern_dino.describe_files). Isolated so tests can fake it."""
    return pattern_dino.describe_files(embedder, paths, stats=stats)


def _local_pattern_dino_query(embedder, rgb, box, mode, rots):
    """Local DINOv2-L query vectors (pattern_dino.describe_query). Isolated so tests can fake it."""
    return pattern_dino.describe_query(embedder, rgb, box, mode=mode, rots=rots)


def _pattern_dino_rots():
    """Query-crop rotations (quarter turns) from $MEDIA_PATTERN_DINO_ROTS, e.g. '0,1,2,3'. Default
    '0': more rotations = more query vectors = more rotated-pattern recall but more false positives
    (let bench/bench_pattern_dino.py decide)."""
    try:
        r = tuple(sorted({int(x) % 4 for x in os.environ.get('MEDIA_PATTERN_DINO_ROTS', '0').split(',') if x.strip()}))
    except ValueError:
        r = (0,)
    return r or (0,)


def _pattern_dino_chunk(paths):
    """DINOv2-L cells for `paths` -- worker (shared-disk paths or upload) when configured, else the
    local GPU-only embedder (raises on a machine without a GPU; never a CPU fallback). Returns
    (cells, errors, timing, mode): aligned lists (int8 (n, dim) | None, str | None), a dict of
    decode/gpu/lock-wait seconds or None, and the transport mode. A stale worker raises WorkerError."""
    paths = list(paths)
    algo = pattern_dino.algo_tag()
    if _worker_client is not None and _worker_client.is_configured():
        embedder = _get_dino_embedder()
        res = worker_client.pattern_dino_index(
            _worker_client, paths, algo, batch_size=getattr(embedder, 'batch_size', 16),
            workers=getattr(embedder, 'workers', 3), data_root=_embed_data_root)
        timing = {'decode_seconds': res.decode_seconds, 'gpu_seconds': res.gpu_seconds,
                  'lock_wait_seconds': res.lock_wait_seconds, 'workers': res.workers}
        return list(res.cells), list(res.errors), timing, res.mode
    stats = {}
    cells, errs = _local_pattern_dino_index(_get_dino_embedder(), paths, stats)
    return list(cells), list(errs), (dict(stats, workers=1) if stats else None), 'local'


# Set by create_app (like _worker_client); lets _embed_pair_chunk hand the data root to the worker
# client for shared-disk mode. _last_transport records the mode of the most recent chunk.
_embed_data_root = None
_last_transport = {'mode': None, 'timing': None}


def _speedtest_breakdown(wall, transport_mode, gpu_s, timing):
    """Speed-test breakdown. gpu_seconds is time inside forward passes under the (single) GPU
    lock, so gpu_busy = gpu_seconds / wall is a true fraction (<= 1). decode_seconds is summed
    over decode THREADS (it overlaps itself and the GPU), so it is reported as an average thread
    count (decode_threads_avg = decode_seconds / wall), not as a share of wall."""
    out = {'wall_seconds': round(wall, 3), 'transport_mode': transport_mode,
           'gpu_seconds': round(gpu_s, 3) if gpu_s is not None else None,
           'decode_transport_seconds': round(max(wall - gpu_s, 0.0), 3) if gpu_s is not None else None,
           'gpu_busy_pct': None, 'decode_seconds': None, 'decode_threads_avg': None,
           'lock_wait_seconds': None, 'verdict': None}
    if gpu_s is None or not timing:
        return out
    gpu_busy = min(gpu_s / wall, 1.0)
    dec = timing.get('decode_seconds') or 0.0
    out.update(gpu_busy_pct=round(100 * gpu_busy, 1), decode_seconds=round(dec, 3),
               decode_threads_avg=round(dec / wall, 2),
               lock_wait_seconds=round(timing.get('lock_wait_seconds') or 0.0, 3))
    if gpu_busy >= 0.8:
        out['verdict'] = f'GPU-bound (GPU busy {gpu_busy * 100:.0f}% of wall)'
    elif dec > gpu_s:
        out['verdict'] = (f'decode-bound (GPU busy only {gpu_busy * 100:.0f}%; '
                          f'~{dec / wall:.1f} decode threads busy on average)')
    else:
        out['verdict'] = (f'neither decode nor GPU saturated (GPU busy {gpu_busy * 100:.0f}%, '
                          f'~{dec / wall:.1f} decode threads): look at disk IO / transport / request ramp-up')
    return out


def _masked_embed_chunk(items):
    """SigLIP 2 + DINOv2 vectors of person-masked images for location_mask's stage 2:
    items = [(abs_path, normalised boxes)] -> (pairs, errors, models) aligned with `items`
    (pairs[i] = (siglip, dino) | None). Worker (shared-disk paths or upload) when configured,
    else the local GPU embedders. Raises location_mask.MaskUnavailable for an unreachable or
    un-redeployed worker / a machine with no accelerator -- never falls back to CPU."""
    items = list(items)
    if _worker_client is not None and _worker_client.is_configured():
        try:
            res = worker_client.embed_masked(_worker_client, items, data_root=_embed_data_root)
        except worker_client.WorkerUnavailable as exc:
            raise location_mask.MaskUnavailable('worker_unavailable', str(exc)) from exc
        except worker_client.WorkerError as exc:
            kind = 'worker_outdated' if 'needs redeploy' in str(exc) else 'worker_unavailable'
            raise location_mask.MaskUnavailable(kind, str(exc)) from exc
        pairs = [(res.siglip[i], res.dino[i]) if res.siglip[i] is not None and res.dino[i] is not None
                 else None for i in range(len(items))]
        models = (res.siglip_model, res.dino_model) if res.siglip_model else None
        return pairs, list(res.errors), models
    pairs, errs, imgs, where = [None] * len(items), [None] * len(items), [], []
    for i, (path, boxes) in enumerate(items):
        try:
            img, cov = location_mask.decode_masked(path, boxes)
        except (OSError, ValueError) as exc:
            errs[i] = f'decode failed: {exc}'
            continue
        if cov > location_mask.MASK_MAX_COVERAGE:
            errs[i] = f'mask covers {cov:.0%} of the frame'
            continue
        imgs.append(img)
        where.append(i)
    if imgs:
        try:
            sig, dino = _get_siglip_embedder(), _get_dino_embedder()
            (sm, dm), failed = _local_embed_shared([sig, dino], imgs)
        except RuntimeError as exc:
            raise location_mask.MaskUnavailable('worker_unavailable', f'no accelerator for local embedding: {exc}') from exc
        bad = {id(lbl): msg for lbl, msg in failed}
        k = 0
        for img, i in zip(imgs, where):
            if id(img) in bad:
                errs[i] = bad[id(img)]
            else:
                pairs[i] = (sm[k], dm[k])
                k += 1
    return pairs, errs, None


def _embed_pair_chunk(sig, dino, paths):
    """Embed `paths` with BOTH models in one decode pass -- the single code path used by the
    bulk job AND the speed test. Returns (pairs, errors, gpu_seconds, models):
    pairs[i] = (siglip_vec, dino_vec) or None, errors[i] = message or None (aligned with
    `paths`), gpu_seconds = worker-reported inference time (None locally), models =
    (siglip_model_id, dino_model_id) when the worker reported them else None. A transport /
    no-GPU failure raises (WorkerError / RuntimeError); only per-image failures are isolated."""
    paths = list(paths)
    if _worker_client is not None and _worker_client.is_configured():
        res = worker_client.embed_both(_worker_client, paths, batch_size=sig.batch_size,
                                       workers=sig.workers, data_root=_embed_data_root)
        _last_transport['mode'] = res.mode
        _last_transport['timing'] = {
            'decode_seconds': res.decode_seconds, 'gpu_seconds': res.gpu_seconds,
            'lock_wait_seconds': res.lock_wait_seconds, 'workers': res.workers}
        pairs = [(res.siglip[i], res.dino[i]) if res.siglip[i] is not None and res.dino[i] is not None
                 else None for i in range(len(paths))]
        models = (res.siglip_model, res.dino_model) if res.siglip_model else None
        return pairs, list(res.errors), res.gpu_seconds, models
    _last_transport['mode'] = 'local'
    stats = {}
    (sig_mat, dino_mat), failed = _local_embed_shared([sig, dino], paths, stats)
    _last_transport['timing'] = dict(stats, workers=1) if stats else None
    failed_msgs = dict(failed)
    pairs, errs, k = [], [], 0
    for p in paths:
        if p in failed_msgs:
            pairs.append(None)
            errs.append(failed_msgs[p])
        else:
            pairs.append((sig_mat[k], dino_mat[k]))
            errs.append(None)
            k += 1
    return pairs, errs, (stats.get('gpu_seconds') if stats else None), None


# A video is embedded as the L2-normalised mean of this many frames spread across it
# (10%..90%) -- one vector per model, in the same space as photos, stored at the video's
# own file id (frame_index 0).
VIDEO_EMBED_FRAMES = 5
_VIDEO_GROUP = 16  # videos whose frames go to the embedders in one call


def _sample_video_frames(abs_path):
    """VIDEO_EMBED_FRAMES RGB PIL frames spread across the video (a single frame for a clip
    shorter than that). Raises ValueError when no frame decodes."""
    cap = video_decode.open_capture(abs_path)
    frames = []
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        positions = ([int(count * (0.1 + 0.8 * i / (VIDEO_EMBED_FRAMES - 1)))
                      for i in range(VIDEO_EMBED_FRAMES)] if count > VIDEO_EMBED_FRAMES else [None])
        for pos in positions:
            if pos is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()
    if not frames:
        raise ValueError('no decodable frames')
    return frames


def _mean_unit(vecs):
    """L2-normalised mean of float32 vectors (the vectors themselves when norm is 0)."""
    mean = np.asarray(vecs, dtype=np.float32).mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 0 else mean


def _embed_pair_files(sig, dino, paths):
    """_embed_pair_chunk for a mix of images and videos (same return shape, aligned with
    `paths`). Images go straight through; each video is sampled into VIDEO_EMBED_FRAMES
    temporary JPEGs, ALL frames of a group of videos are embedded in one _embed_pair_chunk
    call and averaged per video per model. A video with no decodable frame gets an error."""
    paths = list(paths)
    vids = [i for i, p in enumerate(paths) if os.path.splitext(p)[1].lower() in VIDEO_EXTENSIONS]
    if not vids:
        return _embed_pair_chunk(sig, dino, paths)
    n = len(paths)
    pairs, errs = [None] * n, [None] * n
    gpu, models = None, None

    def _add_gpu(g):
        nonlocal gpu
        if g is not None:
            gpu = (gpu or 0.0) + g

    vset = set(vids)
    imgs = [i for i in range(n) if i not in vset]
    if imgs:
        p, e, g, m = _embed_pair_chunk(sig, dino, [paths[i] for i in imgs])
        for k, i in enumerate(imgs):
            pairs[i], errs[i] = p[k], e[k]
        _add_gpu(g)
        models = m or models
    with tempfile.TemporaryDirectory(prefix='mm-vframes-') as tmp:
        for g0 in range(0, len(vids), _VIDEO_GROUP):
            flat, owner = [], []
            for i in vids[g0:g0 + _VIDEO_GROUP]:
                try:
                    frames = _sample_video_frames(paths[i])
                except (ValueError, OSError, cv2.error) as exc:
                    errs[i] = f'video embedding: {exc}'
                    continue
                for k, fr in enumerate(frames):
                    fp = os.path.join(tmp, f'{i}_{k}.jpg')
                    fr.convert('RGB').save(fp, format='JPEG', quality=92)
                    flat.append(fp)
                    owner.append(i)
            if not flat:
                continue
            p, e, g, m = _embed_pair_chunk(sig, dino, flat)
            _add_gpu(g)
            models = m or models
            ok = {}
            for k, i in enumerate(owner):
                if p[k] is not None:
                    ok.setdefault(i, []).append(p[k])
                elif errs[i] is None:
                    errs[i] = e[k] or 'frame embedding failed'
            for i, got in ok.items():
                pairs[i] = (_mean_unit([x[0] for x in got]), _mean_unit([x[1] for x in got]))
                errs[i] = None
            for fp in flat:
                with contextlib.suppress(OSError):
                    os.remove(fp)
    return pairs, errs, gpu, models


_age_estimator = None
_age_estimator_remote = None


def _get_age_estimator():
    """Experimental — see age_estimator.py. Runs in a separate, isolated venv (MiVOLO
    pins an old timm/ultralytics that conflict with this app's own detector/indexer),
    so this lazy singleton is a thin subprocess client, not a loaded model. When a
    worker is configured, offload it too (the worker runs MiVOLO in ITS .age-venv) —
    same is_configured() gating as the other model getters, worker-only with no local
    fallback so the low-RAM host never runs MiVOLO."""
    global _age_estimator, _age_estimator_remote
    if _worker_client is not None and _worker_client.is_configured():
        if _age_estimator_remote is None:
            _age_estimator_remote = worker_client.RemoteAgeEstimator(_worker_client)
        return _age_estimator_remote
    if _age_estimator is None:
        _age_estimator = AgeGenderEstimator()
    return _age_estimator


def _ml_device_label():
    """Device label for the torch bulk jobs' status, so /bulk shows GPU vs CPU
    live. These offload to the worker when one is configured (so the compute isn't
    local at all); otherwise they run on this host's torch accelerator."""
    if _worker_client is not None and _worker_client.is_configured():
        return 'worker (offloaded)'
    return compute.accelerator_label()


_object_encoder = None


def _get_object_encoder(data_root):
    """Local DINOv2 region/crop encoder for the object-region index (object_encoder.py).
    B70-local (runs where the GPU is), not offloaded. Lazy singleton."""
    global _object_encoder
    if _object_encoder is None:
        _object_encoder = ObjectEncoder(data_root=data_root)
    return _object_encoder


def _make_body_crop(src_path: str, bbox_json: str, dst_path: str, height: int = 260) -> bool:
    """Crop a person from src_path using bbox JSON, save JPEG to dst_path. Unlike
    _make_face_crop this preserves aspect ratio — body boxes are tall, and squashing
    them square makes outfits (the thing find-by-body compares) unrecognizable."""
    try:
        bbox = json.loads(bbox_json)
        if not bbox or len(bbox) < 4:
            return False
        x1, y1, x2, y2 = [int(v) for v in bbox]
        with PILImage.open(src_path) as img:
            img = img.convert('RGB')
            w, h = img.size
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                return False
            body = img.crop((x1, y1, x2, y2))
            new_w = max(1, int(body.width * height / body.height))
            body = body.resize((new_w, height), PILImage.LANCZOS)
            _save_jpeg_atomic(body, dst_path, quality=85)
            return True
    except Exception:  # hook-allow: broad — bad bbox/decode -> no crop
        return False


def _make_face_crop(src_path: str, bbox_json: str, dst_path: str, size: int = 200,
                    rotation: int = 0, angle: float = 0.0, frame_index=None) -> bool:
    """Crop a face from src_path using bbox JSON, save JPEG to dst_path. Two separate
    in-plane corrections, both meaning "show this face upright": `rotation` is
    quarter-turns clockwise (0..3) that a user picked by hand, `angle` is the free
    rotation in degrees the detector measured — the face's CLOCKWISE roll in the source
    image (see the angle convention in face_detector.py) — so undoing it means rotating
    COUNTER-clockwise by `angle`, which is PIL's positive direction. Returns True on
    success."""
    try:
        bbox = json.loads(bbox_json)
        if not bbox or len(bbox) < 4:
            return False
        x1, y1, x2, y2 = [int(v) for v in bbox]
        # A face found on frame N of an animated file has its box in THAT frame's pixels.
        frame_img = frames.extract_frame(src_path, frame_index) if frame_index else None
        if frame_index and frame_img is None:
            return False
        with (contextlib.nullcontext(frame_img) if frame_img is not None else PILImage.open(src_path)) as img:
            img = img.convert('RGB')
            w, h = img.size
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                return False
            if angle:
                # Rotating about the face centre pulls in pixels from OUTSIDE the box,
                # so crop the circle the box sweeps through (half-diagonal radius)
                # first — rotating the bare box instead leaves every corner black.
                # Rotate the bigger region, then centre-crop the face back out of it.
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                fw, fh = x2 - x1, y2 - y1
                radius = math.hypot(fw, fh) / 2.0
                ex1, ey1 = max(0, int(cx - radius)), max(0, int(cy - radius))
                ex2, ey2 = min(w, int(cx + radius)), min(h, int(cy + radius))
                region = img.crop((ex1, ey1, ex2, ey2))
                region = region.rotate(angle, resample=PILImage.BICUBIC,
                                       center=(cx - ex1, cy - ey1))
                face = region.crop((int(cx - ex1 - fw / 2), int(cy - ey1 - fh / 2),
                                    int(cx - ex1 + fw / 2), int(cy - ey1 + fh / 2)))
            else:
                face = img.crop((x1, y1, x2, y2))
            if rotation % 4:
                # PIL rotates counter-clockwise; negate for clockwise quarter-turns.
                face = face.rotate(-90 * (rotation % 4), expand=True)
            face = face.resize((size, size), PILImage.LANCZOS)
            _save_jpeg_atomic(face, dst_path, quality=85)
            return True
    except Exception:  # hook-allow: broad — bad bbox/decode -> no crop
        return False


def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres between two (lat, lon) points
    (standard haversine formula). Used by the /search distance sort to rank
    photos by how close their EXIF GPS is to a target point."""
    r = 6371.0  # Earth mean radius, km
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def _read_rss_bytes():
    """Resident set size of THIS process in bytes, from Linux /proc/self/status
    (VmRSS). None on non-Linux / when unavailable. No psutil dependency — prod is
    Linux and single-process, so this reflects the actual served process."""
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) * 1024  # value is in kB
    except (OSError, ValueError, IndexError):
        return None
    return None


def _read_open_fds():
    """Number of open file descriptors this process holds (Linux: count /proc/self/fd).
    Pairs with _read_rss_bytes as a leak canary — a value that climbs and never plateaus
    under steady use means fds are being leaked. None on non-Linux / when unavailable."""
    try:
        return len(os.listdir('/proc/self/fd'))
    except OSError:
        return None


def _raise_fd_limit(target=65536):
    """Raise this process's soft open-file limit toward `target` (capped at the hard
    limit) at startup, so a long-running server launched from a plain shell doesn't
    inherit the default (often 1024) and start failing every open() with '[Errno 24] Too
    many open files'. This is headroom, not a cure — connections are still reaped
    deterministically (ThreadLocalDB.reap_dead_thread_connections) and the count is
    visible on /stats (open_fds). Returns the new soft limit, or None if unchanged/
    unsupported."""
    try:
        import resource  # hook-allow: lazy — Unix-only, probed best-effort
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if soft != resource.RLIM_INFINITY and soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            return want
    except Exception:  # hook-allow: broad — best-effort probe; unsupported -> no-op
        pass
    return None


def _start_fd_reaper(dbs, interval=90.0):
    """Periodically close DB connections whose owning threadpool thread has retired
    (see ThreadLocalDB.reap_dead_thread_connections), so their fds don't accumulate to
    the open-file limit over a long-running process."""
    def _loop():
        while True:
            time.sleep(interval)
            for d in dbs:
                try:
                    d.reap_dead_thread_connections()
                except Exception:  # hook-allow: broad — background loop must not die
                    pass
    threading.Thread(target=_loop, daemon=True, name='fd-reaper').start()


def _start_malloc_trimmer(interval=60.0):
    """Periodically hand freed heap memory back to the OS via glibc malloc_trim.

    The search / suggestion / index paths allocate large transient numpy matrices
    (a whole-library embedding matrix is hundreds of MB). glibc's per-thread malloc
    arenas cache the freed pages instead of returning them, so with the request
    threadpool RSS ratchets upward and 'never comes back down' even though nothing
    is actually leaked. A low-frequency background trim keeps RSS tracking live
    memory. No-op on non-glibc platforms (malloc_trim absent)."""
    try:
        libc = ctypes.CDLL(ctypes.util.find_library('c') or 'libc.so.6')
        trim = libc.malloc_trim
    except Exception:  # hook-allow: broad — optional glibc probe
        return  # not glibc / no malloc_trim — nothing to do

    def _loop():
        while True:
            time.sleep(interval)
            try:
                trim(0)
            except Exception:  # hook-allow: broad — background loop must not die
                return

    threading.Thread(target=_loop, daemon=True, name='malloc-trim').start()



class WorkerStatusAccessFilter(logging.Filter):
    """Drop successful (HTTP 200) /api/worker/status lines from uvicorn's access log.

    Every open tab polls that endpoint, so it would otherwise flood the log. Non-200
    responses are kept. If the record's args are not uvicorn's usual
    (client, method, full_path, http_version, status) tuple, the record is kept."""

    PATH = '/api/worker/status'

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 5:
            return True
        full_path, status = args[2], args[4]
        if not isinstance(full_path, str):
            return True
        if full_path.split('?', 1)[0] == self.PATH and status == 200:
            return False
        return True


def _install_worker_status_access_filter() -> None:
    """Attach WorkerStatusAccessFilter to 'uvicorn.access' once (idempotent)."""
    logger = logging.getLogger('uvicorn.access')
    if not any(isinstance(f, WorkerStatusAccessFilter) for f in logger.filters):
        logger.addFilter(WorkerStatusAccessFilter())


def create_app(data_root: str) -> FastAPI:
    """Create and return the FastAPI application rooted at data_root."""
    data_root = os.path.abspath(data_root)
    media_dir = os.path.join(data_root, '.media')

    # Raise the soft open-file limit before anything opens fds — a server started from a
    # plain shell inherits the default (often 1024), which a long-running process with
    # per-thread WAL DB connections will eventually exhaust ([Errno 24]). Headroom only;
    # the real bound is the fd reaper + request lifecycle below.
    _new_fd_limit = _raise_fd_limit()
    if _new_fd_limit:
        print(f"[web] raised open-file soft limit to {_new_fd_limit}", flush=True)

    # Wire the process-global worker client for this data_root so the model getters
    # can offload to a remote worker when one is configured + reachable. Cheap: no
    # RNS init and no network until is_available() is first called (and that pays
    # nothing when no worker is configured).
    global _worker_client, _embed_data_root
    _worker_client = worker_client.get_client(data_root)
    _embed_data_root = data_root

    # Return freed heap back to the OS periodically (see _start_malloc_trimmer):
    # the big transient embedding matrices otherwise ratchet RSS upward.
    _start_malloc_trimmer()

    # Deduplication + damaged-file scanning are powered by the external czkawka CLI
    # (find-only — we never let it delete). Detect it once; if it's missing, log and
    # disable those features rather than crash. Similar-videos + broken-video checks
    # additionally need ffmpeg.
    _czkawka = czkawka.info()
    _ffmpeg = czkawka.has_ffmpeg()
    if _czkawka is None:
        print("[web] czkawka not found, deduplication will not be available", flush=True)
    else:
        print(f"[web] czkawka {_czkawka['version']} (ffmpeg: {'yes' if _ffmpeg else 'no'})", flush=True)

    if not os.path.isdir(media_dir):
        raise RuntimeError(
            f"No media repository found at '{data_root}'. "
            "Run 'media init' inside that directory first."
        )

    db_path = os.path.join(media_dir, 'media.db')
    thumbs_dir = os.path.join(media_dir, 'thumbs')
    os.makedirs(thumbs_dir, exist_ok=True)

    db = Database(db_path)
    errors = ErrorLog(os.path.join(media_dir, 'error.db'))
    manual = ManualDB(os.path.join(media_dir, 'manual.db'))

    # Reap DB connections left behind by retired threadpool threads so their WAL fds
    # (~3 per connection × 3 DBs per thread) don't accumulate to the open-file limit.
    _start_fd_reaper([db, errors, manual])

    def _spawn_job(target):
        """Run a bulk-job body in a daemon thread, then close that thread's per-thread
        sqlite connections. db/manual/errors are ThreadLocalDB (one connection per
        thread); a one-shot job thread would otherwise leave its connections open and
        Python emits 'unclosed database' when the thread is collected. close() only
        affects the calling (job) thread's connections."""

        def _wrapped():
            try:
                target()
            finally:
                # Most bulk jobs write pipeline-stage rows; drop the file manager's
                # cached stage snapshot so its colours catch up right away instead of
                # after scan_status.CACHE_TTL.
                scan_status.invalidate()
                db.close()
                manual.close()
                errors.close()
        threading.Thread(target=_wrapped, daemon=True).start()

    # On-disk inventory behind the /files file manager's recursive folder rollups (see
    # file_inventory.py). First start on a library: walk it once in the background —
    # stat only, no hashing — so the rollups have data without anyone asking.
    file_inventory.ensure_schema(db.conn)
    inventory_job = file_inventory.InventoryJob(db, data_root)
    if inventory_job.should_autostart():
        inventory_job.start(_spawn_job)

    app = FastAPI(title='media gallery')
    app.state.dbs = (db, errors, manual)  # observability / manual-reap hook (see _start_fd_reaper)

    # Every route on this app is hit by fetch()-based JS that always does
    # `await res.json()` on the response, success or failure (see static/app.js).
    # Without this handler, an unhandled exception (e.g. a face-detection model
    # failing to load, a corrupt onnxruntime cache, ...) falls through to
    # Starlette's default plain-text "Internal Server Error" body, which isn't
    # JSON — the frontend's .json() call then throws its own unrelated
    # "JSON.parse: unexpected character..." error, masking the real failure.
    # This does not swallow anything: the exception is still logged (with full
    # traceback) and the response is still a 500 — just JSON instead of text/plain,
    # so callers see the actual error message.
    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception):
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={'detail': f'{exc.__class__.__name__}: {exc}' if str(exc) else exc.__class__.__name__},
        )

    # Static files and templates
    static_dir = _HERE / 'static'
    templates_dir = _HERE / 'templates'

    class _RevalidatingStatic(StaticFiles):
        """Serve /static with Cache-Control: no-cache so the browser REVALIDATES every
        load (cheap 304 via the ETag StaticFiles already sends) instead of silently
        running a stale cached app.js/CSS across a redeploy. Without this, a changed
        app.js can keep running the old version until the browser's heuristic cache
        expires — which is exactly how JS fixes 'don't take' after a deploy."""
        async def get_response(self, path, scope):
            resp = await super().get_response(path, scope)
            resp.headers['Cache-Control'] = 'no-cache'
            return resp

    app.mount('/static', _RevalidatingStatic(directory=str(static_dir)), name='static')
    templates = Jinja2Templates(directory=str(templates_dir))

    # ------------------------------------------------------------------
    # Internal helpers bound to this app instance
    # ------------------------------------------------------------------

    def _file_or_404(file_id: int):
        row = db.get_file_by_id(file_id)
        if row is None:
            raise HTTPException(status_code=404, detail='File not found')
        return row

    def _live_abs_path(file_id: int, primary_rel_path: str):
        """Resolve a content record to a path that actually exists on disk. Tries the
        primary (most-recently-seen) path first, then falls back to any other known
        path for the same content — e.g. the primary path was one of several
        duplicate copies and that particular copy got deleted, but the content is
        still available at another tracked location. Returns None if nothing's live."""
        primary_abs = os.path.join(data_root, primary_rel_path)
        if os.path.isfile(primary_abs):
            return primary_abs
        for other_path, _ in db.get_paths_for_file(file_id):
            if other_path == primary_rel_path:
                continue
            other_abs = os.path.join(data_root, other_path)
            if os.path.isfile(other_abs):
                return other_abs
        return None

    def _batch_abs_paths(batch):
        """Absolute paths for a bulk-job batch of (file_id, rel_path): each file's live
        copy (_live_abs_path — another tracked copy if the primary one was moved or
        deleted), else its primary path, so the model reports that one file as an error
        and the job carries on (a missing file is not damaged — it's never marked
        broken). Raises when the library folder itself is gone (unmounted drive): then
        every file would fail, so stop with a message that says why."""
        if not os.path.isdir(data_root):
            raise RuntimeError(f'library folder {data_root} is not available — is the drive mounted?')
        return [_live_abs_path(fid, rel) or os.path.join(data_root, rel) for fid, rel in batch]

    def _match_existing_face(existing_rows, bbox, min_iou=None):
        """Best primary-frame row in `existing_rows` (from get_all_faces_for_checksum)
        whose box overlaps `bbox` at/above the same-face IoU, or None. Lets a re-detect
        recognise a face the human already saved instead of cloning it."""
        thresh = FACE_SAME_BOX_IOU if min_iou is None else min_iou
        best, best_iou = None, thresh
        for r in existing_rows:
            if r['frame_index'] is not None:
                continue
            iou = _bbox_iou(bbox, (r['x1'], r['y1'], r['x2'], r['y2']))
            if iou >= best_iou:
                best, best_iou = r, iou
        return best

    def _combined_faces_for_file(file_id, checksum):
        """Merge manual.db's rows for this file (hand-drawn + promoted/named, keyed by
        checksum) with media.db's auto-detected rows that haven't been named yet
        (keyed by file_id, since those live entirely inside this one media.db)."""
        manual_rows = manual.get_faces_for_file(checksum)
        promoted = {r['source_face_id'] for r in manual_rows if r['source_face_id']}
        # trust (person_cleanup.face_trust) feeds the /photo padlock: only a named
        # (manual) face can be an anchor, so is_anchor is always False for auto rows below.
        out = [{'ref': f"manual:{r['id']}", 'bbox': [r['x1'], r['y1'], r['x2'], r['y2']],
                'identity': r['identity'], 'frame_index': r['frame_index'],
                'favorite': r['favorite'], 'rotation': r['rotation'], 'angle': 0.0,
                'trust': person_cleanup.face_trust(r), 'is_anchor': person_cleanup.face_trust(r) >= 3}
               for r in manual_rows]
        for r in db.get_faces_for_file(file_id):
            if r['id'] in promoted:
                continue
            # An auto row's upright correction is the detector's measured angle;
            # `rotation` is 0 because a manual quarter-turn only exists once the face
            # has been named into manual.db. Hardcoding both to 0 (what this did
            # before) drew every rotation-corrected face sideways on the photo page.
            out.append({'ref': f"auto:{r['id']}", 'bbox': json.loads(r['bbox']),
                        'identity': None, 'frame_index': r['frame_index'], 'favorite': 0,
                        'rotation': 0, 'angle': float(r['angle'] or 0.0),
                        'trust': 0, 'is_anchor': False})

        # Display safety net: collapse boxes that land on the same face (same frame,
        # IoU >= same-face threshold) so a photo whose manual.db still holds pre-fix
        # duplicate rows never shows the same person twice. A named/manual entry always
        # wins over an unnamed auto one.
        deduped = []
        for face in out:
            dup = next((k for k in deduped
                        if k['frame_index'] == face['frame_index']
                        and _bbox_iou(k['bbox'], face['bbox']) >= FACE_SAME_BOX_IOU), None)
            if dup is None:
                deduped.append(face)
                continue
            keep_new = ((1 if face['identity'] else 0, face['favorite'], face['ref'].startswith('manual:'))
                        > (1 if dup['identity'] else 0, dup['favorite'], dup['ref'].startswith('manual:')))
            if keep_new:
                deduped[deduped.index(dup)] = face
        return deduped

    def _bodies_for_age(checksum, faces):
        """Named, hand-labelled bodies on this photo to age/gender-estimate from the
        body crop alone (MiVOLO body-only mode): manual.get_bodies_for_age minus any
        body that contains one of `faces` (same containment rule the worker uses to
        pair a face with its body) — that face's estimate already uses the body, so
        estimating it again would just be a second, worse guess for the same person.
        Returns [{'ref': 'body:{id}', 'bbox', 'identity'}, ...] — the estimator's
        input shape."""
        face_boxes = [f['bbox'] for f in faces if f.get('bbox')]
        out = []
        for b in manual.get_bodies_for_age(checksum):
            if any(body_index.match_face_to_body(fb, [b['bbox']]) is not None for fb in face_boxes):
                continue
            out.append({'ref': f"body:{b['id']}", 'bbox': b['bbox'], 'identity': b['identity']})
        return out

    def _parse_face_ref(face_id: str):
        if ':' not in face_id:
            raise HTTPException(status_code=400, detail='face id must be "auto:<id>" or "manual:<id>"')
        kind, _, raw = face_id.partition(':')
        if kind not in ('auto', 'manual'):
            raise HTTPException(status_code=400, detail='unknown face id prefix')
        try:
            return kind, int(raw)
        except ValueError:
            raise HTTPException(status_code=400, detail='invalid face id')

    def _row_to_dict(row, tags=None):
        return {
            'id': row['id'],
            'path': row['path'],
            'size': row['size'],
            'modified_time': row['modified_time'],
            'checksum': row['checksum'],
            'tags': tags if tags is not None else [],
            'favorite': manual.get_file_favorite_count(row['checksum']),
            'title': manual.get_file_title(row['checksum']),
        }

    def _enrich_rows(rows, scores=None, distances=None):
        """Add tags + favorite state + title + sets + recognized people to a list of
        (id, path, has_embedding, checksum) rows — the single shared card-building
        path for every photo-grid view (gallery, search results, set detail), so
        those views don't each duplicate the same batch of lookups.

        `scores` is an optional {file_id: score} map for search results ranked by
        similarity/relevance; when given, each card gets a 'score' key. `distances` is
        an optional {file_id: km} map for the distance sort; each card gets a
        'distance_km' key so the card can show how far it is from the search point."""
        checksums = [row[3] for row in rows]
        tag_map = manual.list_tags_for_checksums(checksums)
        favorite_counts = manual.get_favorite_counts(checksums)
        title_map = manual.get_titles_for_checksums(checksums)
        sets_map = manual.get_sets_for_checksums(checksums)
        _attach_set_people(sets_map.values())
        identities_map = _people_with_ages(manual.get_identities_for_checksums(checksums))
        category_map = resolve_categories_for_checksums(manual, db, [(row[0], row[3]) for row in rows])
        trashed = manual.get_trashed_checksums(checksums)  # mark, don't hide — see card badge
        ai_generated = db.get_ai_generated_checksums(checksums)  # AI badge, same idea
        result = []
        for row in rows:
            file_id = row[0]
            path = row[1]
            has_embedding = row[2] if len(row) > 2 else 0
            checksum = row[3]
            card_sets = sets_map.get(checksum, [])
            card = {
                'id': file_id,
                'path': path,
                'checksum': checksum,
                'filename': os.path.basename(path),
                'is_video': os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS,
                'has_embedding': bool(has_embedding),
                'tags': tag_map.get(checksum, []),
                'favorite': favorite_counts.get(checksum, 0),
                'title': title_map.get(checksum),
                'sets': card_sets,
                'people': _people_not_in_sets(identities_map.get(checksum, []), card_sets),
                'categories': category_map.get(checksum, []),
                'trashed': checksum in trashed,
                'ai_generated': checksum in ai_generated,
            }
            if scores is not None and file_id in scores:
                card['score'] = scores[file_id]
            if distances is not None and file_id in distances:
                card['distance_km'] = distances[file_id]
            result.append(card)
        return result

    def _distance_map(file_rows, sort, target_lat, target_lon):
        """{file_id: km} for a distance-sorted result set so each card can show its
        distance from the search point; None for any non-distance sort (so _enrich_rows
        adds no badge). Rows without EXIF GPS are simply omitted."""
        if sort != 'distance' or target_lat is None or target_lon is None:
            return None
        return {r['id']: round(_haversine(r['gps_lat'], r['gps_lon'], target_lat, target_lon), 1)
                for r in file_rows if r['gps_lat'] is not None and r['gps_lon'] is not None}

    def _people_not_in_sets(people, card_sets):
        """Drop anyone from a card's own 'recognized in this photo' people list
        who's already shown via one of the card's set chips (chip-set already
        renders every one of a set's people with an '@' prefix — see
        set_meta_line/_attach_set_people's get_all_people_for_sets). Without
        this, someone linked to (or detected in) a set this photo belongs to
        shows up twice on the same card: once as '@Name' inside the chip-set,
        once again as a bare 'Name' chip-person — same person, and often a
        different age since the two used to come from different queries."""
        if not card_sets:
            return people
        set_people_names = {p['name'] for s in card_sets for p in s.get('people', [])}
        return [p for p in people if p['name'] not in set_people_names]

    def _people_with_ages(identities_map):
        """Reshape a {checksum: [name, ...]} map (manual.get_identities_for_checksums'
        return shape) into {checksum: [{'name','age','gender'}, ...]} — one batched
        get_ages_for_identities_by_checksum call across every checksum involved.
        Age/gender here are THIS SPECIFIC PHOTO's own estimate for that person
        (same semantics as photo_page's own get_age_estimates_for_checksum), not a
        global "most recently estimated anywhere" value — so a card's people chip
        always agrees with what you'd see if you clicked into that exact photo.
        None when that identity has no estimate on this specific photo yet."""
        per_checksum_ages = manual.get_ages_for_identities_by_checksum(list(identities_map.keys()))
        return {
            checksum: [
                {
                    'name': name,
                    'age': per_checksum_ages.get(checksum, {}).get(name, {}).get('age'),
                    'gender': per_checksum_ages.get(checksum, {}).get(name, {}).get('gender'),
                }
                for name in names
            ]
            for checksum, names in identities_map.items()
        }

    def _attach_set_people(sets_lists):
        """Given an iterable of set-dict lists (e.g. a sets_map's values()), attaches
        a 'people' key to each set dict in place — one {'name', 'age', 'gender'}
        entry per identity actually present in that set: linked via
        link_identity_to_set, OR recognized via a real face or whole-photo
        assignment on one of the set's own photos (see get_all_people_for_sets) —
        a set's roster always shows everyone in it, not just whoever happened to
        be explicitly linked, matching the same "everyone" list the set's own
        People-present strip already used. Age/gender are that identity's average
        across only THIS set's own member photos (see
        get_average_ages_for_identities_in_sets) — not a global "most recently
        estimated anywhere" value — so a set's roster always reflects the people
        actually in that set, not some unrelated photo of the same person
        elsewhere in the library. None when that identity has no estimate within
        this set yet. Batches the set->identity lookup and the per-set age
        lookup across every set involved instead of querying per set (mirrors
        the batching _enrich_rows already does for tags/sets/people)."""
        all_sets = [s for lst in sets_lists for s in lst]
        set_ids = {s['id'] for s in all_sets}
        people_map = manual.get_all_people_for_sets(set_ids)
        ages_map = manual.get_average_ages_for_identities_in_sets(set_ids)
        for s in all_sets:
            s['people'] = [
                {'name': name, 'age': ages_map.get((s['id'], name), {}).get('age'), 'gender': ages_map.get((s['id'], name), {}).get('gender')}
                for name in people_map.get(s['id'], [])
            ]

    def _attach_set_people_names_only(sets_lists):
        """Cheaper sibling of _attach_set_people: same roster (get_all_people_for_sets),
        but skips get_average_ages_for_identities_in_sets entirely — every
        person gets age/gender None. For callers that only need to know WHO's
        in a set (e.g. the set-search picker's personAware "type a name to
        narrow the list" filter), not their age, this avoids the per-set
        face/estimate join that's real query cost with nothing to show for it
        in a text-only picker."""
        all_sets = [s for lst in sets_lists for s in lst]
        set_ids = {s['id'] for s in all_sets}
        people_map = manual.get_all_people_for_sets(set_ids)
        for s in all_sets:
            s['people'] = [{'name': name, 'age': None, 'gender': None} for name in people_map.get(s['id'], [])]

    def _attach_set_aliases(sets_lists):
        """Given an iterable of set-dict lists, attaches an 'aliases' key to each
        set dict in place — same batching shape as _attach_set_people, one query
        total across every set involved rather than one per set."""
        all_sets = [s for lst in sets_lists for s in lst]
        set_ids = {s['id'] for s in all_sets}
        aliases_map = manual.get_aliases_for_sets(set_ids)
        for s in all_sets:
            s['aliases'] = aliases_map.get(s['id'], [])

    def _favorites_highlight(limit=6):
        """Random mix of up to `limit` items drawn from favorited photos, favorited
        faces (people), and favorited sets — reshuffled on every call. Homepage
        'Favorites' teaser section. Each favorite kind is sampled with its own
        bounded/cheap query rather than the gallery's 'fetch everything then
        filter' pattern (which doesn't scale with library size)."""
        items = []

        photo_checksums = manual.get_random_favorite_checksums(limit=limit)
        if photo_checksums:
            rows = db.get_files_by_checksums(photo_checksums)
            if rows:
                cards = _enrich_rows([(r['id'], r['path'], 0, r['checksum']) for r in rows])
                items += [{'kind': 'photo', 'card': c} for c in cards]

        favorite_faces = manual.get_favorite_faces()
        if favorite_faces:
            sampled = random.sample(favorite_faces, min(limit, len(favorite_faces)))
            for row in sampled:
                file_row = db.get_file_by_checksum(row['checksum'])
                if file_row is None:
                    continue
                items.append({'kind': 'face', 'face': {
                    'ref': f"manual:{row['id']}",
                    'file_id': file_row['id'],
                    'identity': row['identity'],
                }})

        favorite_sets = manual.list_sets(favorite_only=True)
        if favorite_sets:
            collage_checksums = cover_photo.cover_override_checksums(manual)
            sampled = random.sample(favorite_sets, min(limit, len(favorite_sets)))
            set_dicts = []
            for r in sampled:
                thumb_id = None
                member_checksums = manual.get_files_by_set(r['id'])
                if member_checksums:
                    thumb_rows = db.get_files_by_checksums(member_checksums)
                    if thumb_rows:
                        thumb_id = cover_photo.pick_cover(
                            db, [row['id'] for row in thumb_rows],
                            member_checksums=[row['checksum'] for row in thumb_rows],
                            override_checksums=collage_checksums, fallback_id=thumb_rows[0]['id'])
                set_dicts.append({
                    'id': r['id'], 'name': r['name'], 'studio': r['studio'],
                    'image_count': r['image_count'], 'favorite': True, 'thumb_id': thumb_id,
                })
            _attach_set_people([set_dicts])
            items += [{'kind': 'set', 'set': s} for s in set_dicts]

        random.shuffle(items)
        return items[:limit]

    def _needs_love_highlight(limit=6, candidate_cap=200, batch_size=50):
        """Up to `limit` photos with no manual tags, no category (manual or
        auto-matched), no set membership, AND at least one still-unidentified
        face on that specific photo — checked via cheap per-candidate queries
        against a random sample, not a full-library scan (mirrors the per-file
        'unidentified face' check _unpromoted_auto_faces does library-wide).
        Stops once `limit` qualify or `candidate_cap` candidates have been
        examined, whichever comes first — can legitimately return fewer than
        `limit` items, including zero, on a well-curated or barely-started
        library."""
        set_member_checksums = manual.get_all_set_member_checksums()
        promoted_ids = manual.get_promoted_source_ids()

        found = []
        examined = 0
        seen_ids = set()
        while examined < candidate_cap and len(found) < limit:
            batch = db.get_random_files(limit=batch_size)
            if not batch:
                break
            new_in_batch = 0
            for row in batch:
                file_id, path, checksum = row[0], row[1], row[2]
                if file_id in seen_ids:
                    continue
                seen_ids.add(file_id)
                new_in_batch += 1
                examined += 1
                if examined > candidate_cap:
                    break
                if checksum in set_member_checksums:
                    continue
                if manual.list_tags_for_checksums([checksum]).get(checksum):
                    continue
                if resolve_categories_for_checksums(manual, db, [(file_id, checksum)]).get(checksum):
                    continue
                unidentified = [f for f in db.get_faces_for_file(file_id) if f[0] not in promoted_ids]
                if not unidentified:
                    continue
                found.append((file_id, path, checksum))
                if len(found) >= limit:
                    break
            if new_in_batch == 0:
                # RANDOM() sampling has cycled back over an already-fully-seen
                # pool (the library has fewer distinct files than candidate_cap)
                # — stop instead of spinning forever re-fetching the same rows.
                break

        if not found:
            return []
        rows = [(fid, path, 0, checksum) for fid, path, checksum in found]
        return _enrich_rows(rows)

    def _category_checksums_by_name():
        """{category_name: set(checksums)} for every category, resolved once —
        manual assignments plus unsuppressed auto-matches, mirroring
        get_resolved_checksums_for_category's own manual-wins-over-auto logic but
        computed in a single pass over the whole auto-match table instead of one
        full-table scan per category. get_resolved_checksums_for_category does its
        own fresh db.get_all_file_category_matches() scan every call — fine for a
        single lookup, but the search palette calls this once per category
        *candidate* while ranking suggestions, so re-scanning per category turned
        one keystroke into O(categories) full-library scans. The manual-assignment
        and exclusion lookups below are similarly batched (get_all_category_checksums/
        get_all_category_exclusions, one query each for the whole library) instead
        of one query per category — that residual N+1 survived the first fix above."""
        checksums_by_category_id = manual.get_all_category_checksums()
        exclusions_by_category_id = manual.get_all_category_exclusions()
        by_name = {}
        excluded_by_category = {}
        for row in manual.list_categories():
            by_name[row['name']] = set(checksums_by_category_id.get(row['id'], set()))
            excluded_by_category[row['name']] = exclusions_by_category_id.get(row['id'], set())
        for _file_id, checksum, name, _score in db.get_all_file_category_matches():
            if checksum in by_name.get(name, ()):
                continue
            if checksum in excluded_by_category.get(name, ()):
                continue
            by_name.setdefault(name, set()).add(checksum)
        return by_name

    def _tag_checksums_by_label():
        """{label: set(checksums)} for every positive tag, one query total. Same
        reasoning as _category_checksums_by_name: get_files_by_tag is a cheap,
        indexed single-tag query, but calling it once per tag *candidate* while
        ranking suggestions still means one query per tag on every keystroke —
        for a library with hundreds of tags that's hundreds of round trips just
        to render a dropdown."""
        cur = manual.conn.cursor()
        cur.execute("SELECT checksum, label FROM file_tags_with_label WHERE polarity = 'positive'")
        by_label = {}
        for checksum, label in cur.fetchall():
            by_label.setdefault(label, set()).add(checksum)
        return by_label

    def _set_checksums_by_id():
        """{set_id: set(checksums)} for every set, one query total — same
        reasoning as _tag_checksums_by_label, for get_files_by_set."""
        cur = manual.conn.cursor()
        cur.execute('SELECT checksum, set_id FROM file_sets')
        by_id = {}
        for checksum, set_id in cur.fetchall():
            by_id.setdefault(set_id, set()).add(checksum)
        return by_id

    def _identity_checksums_by_name(set_map):
        """{identity: set(checksums)} — own (named, non-rejected) faces, plus
        whole-photo assignments, plus sets linked to that identity (expanded via
        the already-computed set_map) — a handful of queries total instead of
        ~2-4 queries per identity *candidate*. get_files_by_face_identity in
        particular does a LOWER(identity) LIKE '%...%' scan with no usable index;
        calling that once per identity on every keystroke was the single biggest
        cost in ranking suggestions once the category scan was fixed."""
        cur = manual.conn.cursor()
        still_parents = manual.get_all_frame_capture_parents()  # still -> source video
        by_name = {}
        cur.execute('SELECT DISTINCT checksum, identity FROM faces WHERE identity IS NOT NULL AND rejected = 0')
        for checksum, identity in cur.fetchall():
            # A face on a captured still credits the SOURCE video in search, never
            # the hidden frame still (frame and video are indistinguishable).
            by_name.setdefault(identity, set()).add(still_parents.get(checksum, checksum))
        cur.execute('SELECT checksum, identity FROM identity_photo_assignments')
        for checksum, identity in cur.fetchall():
            by_name.setdefault(identity, set()).add(checksum)
        cur.execute('SELECT set_id, identity FROM identity_set_assignments')
        for set_id, identity in cur.fetchall():
            by_name.setdefault(identity, set()).update(set_map.get(set_id, ()))
        return by_name

    def _checksums_for_chip(chip, category_map=None, tag_map=None, set_map=None, identity_map=None):
        """Resolve one search-palette/multi-filter chip ({'type', 'value'}) to the
        set of checksums it matches. 'face' replicates the union search_page's
        person branch already does inline (own faces + whole-photo assignments +
        photos in sets linked to this identity) so the palette and /search share one
        definition instead of drifting apart. The `*_map` args, when given (the
        search palette precomputes all four once per request), avoid re-resolving
        from scratch per call — see _category_checksums_by_name and friends above;
        omitted (the /search f= path's case — a handful of chips, not a per-
        keystroke ranking loop) falls back to the plain per-chip queries."""
        t, v = chip['type'], chip['value']
        if t == 'category':
            if category_map is not None:
                return set(category_map.get(v, ()))
            cat = manual.find_category(v)
            if cat is None:
                return set()
            return set(get_resolved_checksums_for_category(manual, db, cat['id'], cat['name'], limit=500))
        if t == 'tag':
            if tag_map is not None:
                return set(tag_map.get(v, ()))
            return set(manual.get_files_by_tag(v, limit=1000))
        if t == 'face':
            if identity_map is not None:
                return set(identity_map.get(v, ()))
            still_parents = manual.get_all_frame_capture_parents()  # still -> source video
            checksums = {still_parents.get(cs, cs)
                         for cs in manual.get_files_by_face_identity(v, limit=1000)}
            checksums |= set(manual.get_photos_assigned_to_identity(v, limit=1000))
            for s in manual.get_sets_linked_to_identity(v):
                checksums |= set(manual.get_files_by_set(s['id'], limit=1000))
            return checksums
        if t == 'set':
            if set_map is not None:
                return set(set_map.get(int(v), ()))
            return set(manual.get_files_by_set(int(v), limit=1000))
        if t == 'location':
            # value 'any' == "has any location metadata": EXIF-geotagged files
            # unioned with files that carry at least one manual location
            # assignment; otherwise a specific location id's assigned files.
            if v == 'any':
                return db.get_geotagged_checksums() | manual.get_checksums_with_any_location()
            return set(manual.get_checksums_for_location(int(v)))
        if t == 'studio':
            # Items (photos/videos) directly assigned this studio, unioned with the
            # members of every SET under this studio — so a studio search spans both
            # the per-item assignments and the older set-level studio.
            checksums = set(manual.get_checksums_for_studio(int(v)))
            studio = manual.get_studio(int(v))
            if studio is not None:
                for s in manual.list_sets(studio=studio['name']):
                    checksums |= set(manual.get_files_by_set(s['id'], limit=1000))
            return checksums
        if t == 'city':
            # value = a GeoNames city id; photos reverse-geocoded to that city (see
            # the 'Match cities' job). Lets you filter by place NAME, not coordinates.
            return db.get_checksums_for_city(int(v))
        if t == 'file':
            return {row[2] for row in db.search_by_path_substring(v, limit=200)}
        if t == 'nsfw':
            # value = minimum NSFW score 0..1 (e.g. f=nsfw:0.5); see the /nsfw page.
            try:
                lo = float(v)
            except ValueError:
                return set()
            return {cs for cs, sc in manual.get_nsfw_scores().items() if sc >= lo}
        return set()

    def _intersect_chips(chips, category_map=None, tag_map=None, set_map=None, identity_map=None):
        """None means 'no restriction' (caller decides what that means); an empty
        chip list always means None, never an empty set, so a chip-less query isn't
        mistaken for 'matches nothing'."""
        if not chips:
            return None
        sets = [
            _checksums_for_chip(c, category_map=category_map, tag_map=tag_map,
                                 set_map=set_map, identity_map=identity_map)
            for c in chips
        ]
        return set.intersection(*sets) if sets else set()

    def _attach_file_meta(cards, file_id_field='file_id'):
        """Merge filename/tags/sets/category/people onto swipe-suggestion cards that
        weren't already built via _enrich_rows (faces/categories/tags suggestions —
        sets suggestions already go through _enrich_rows and don't need this).
        Reuses the exact same batched lookups as _enrich_rows so this doesn't
        become a second, divergent way of assembling the same information."""
        file_rows = {r['id']: r for r in db.get_files_by_ids([c[file_id_field] for c in cards])}
        checksums = [r['checksum'] for r in file_rows.values()]
        tag_map = manual.list_tags_for_checksums(checksums)
        sets_map = manual.get_sets_for_checksums(checksums)
        _attach_set_people(sets_map.values())
        identities_map = _people_with_ages(manual.get_identities_for_checksums(checksums))
        category_map = resolve_categories_for_checksums(
            manual, db, [(r['id'], r['checksum']) for r in file_rows.values()]
        )
        for card in cards:
            row = file_rows.get(card[file_id_field])
            if row is None:
                continue
            checksum = row['checksum']
            card_sets = sets_map.get(checksum, [])
            card['filename'] = os.path.basename(row['path'])
            # Original pixel dims (may be NULL until a dedup scan backfills them) so a
            # tag-swipe confirm can turn the card's normalized bbox into a stored region
            # tag without the client re-opening the image. NULL → confirm falls back to
            # a whole-image tag.
            cols = row.keys()
            card['image_width'] = row['width'] if 'width' in cols else None
            card['image_height'] = row['height'] if 'height' in cols else None
            card['tags'] = tag_map.get(checksum, [])
            card['sets'] = card_sets
            card['people'] = _people_not_in_sets(identities_map.get(checksum, []), card_sets)
            card['categories'] = category_map.get(checksum, [])
        return cards

    def _chunked(items, size=500):
        """SQLite has a hard cap on bound parameters per query (varies by build,
        often as low as 999) — any `WHERE x IN (...)` lookup built from an
        *unbounded* candidate pool (e.g. every file clearing a similarity
        threshold across a whole library, not just a fixed-size page) needs to
        be split into chunks like this rather than bound in one query, or it
        raises 'too many SQL variables' once the library is large enough."""
        items = list(items)
        for i in range(0, len(items), size):
            yield items[i:i + size]

    def _deprioritize_files_with_named_face(candidates, file_id_key):
        """Stable-sort (score order preserved within each group) so candidates
        whose photo already has at least one identified person come after ones
        from photos with no identified face yet — a UI toggle (on by default)
        for the face-suggestion stream, matching _find_similar_files_for_set's
        avoid_existing for sets: surface still-unidentified photos first
        without hard-excluding ones that already have someone named.
        `file_id_key` is whatever indexes the file id on a candidate (a tuple
        position, or a dict key for the already-assembled review cards)."""
        if not candidates:
            return candidates
        file_ids = list({c[file_id_key] for c in candidates})
        file_rows = {}
        for chunk in _chunked(file_ids):
            for r in db.get_files_by_ids(chunk):
                file_rows[r['id']] = r
        named_checksums = manual.get_all_checksums_with_named_face()

        def has_named_face(c):
            row = file_rows.get(c[file_id_key])
            return bool(row is not None and row['checksum'] in named_checksums)

        candidates.sort(key=has_named_face)
        return candidates

    def _sort_cards_by_age(cards, order):
        """Sort already-enriched cards by their average estimated age (see
        manual.get_average_ages_for_checksums). Cards with no age estimate at all
        keep their existing relative order and always sort to the end, regardless of
        direction — there's no meaningful age to rank them by."""
        age_map = manual.get_average_ages_for_checksums([c['checksum'] for c in cards])
        with_age = [c for c in cards if c['checksum'] in age_map]
        without_age = [c for c in cards if c['checksum'] not in age_map]
        with_age.sort(key=lambda c: age_map[c['checksum']], reverse=(order != 'asc'))
        return with_age + without_age

    def _sort_file_rows(file_rows, sort, order, target_lat=None, target_lon=None):
        """Sort raw files_with_path rows (has first_seen/modified_time/checksum) by
        the 'added'/'modified' timestamp columns — used by the checksum-driven views
        (search by tag/person, set detail) which don't paginate via SQL. 'age' isn't
        handled here since it needs manual.db and enriched cards; see _sort_cards_by_age.

        'distance' ranks by haversine distance from (target_lat, target_lon):
        `order='asc'` is nearest-first, `order='desc'` (the default) is farthest-first.
        Rows with no EXIF GPS (gps_lat is None) always sort LAST in either direction
        (mirrors the 'age'-with-no-estimate 'sort to end' pattern). If a distance sort
        is requested without a target point, it falls back to the default 'added' sort."""
        reverse = (order != 'asc')
        if sort == 'distance':
            if target_lat is None or target_lon is None:
                return sorted(file_rows, key=lambda r: r['first_seen'], reverse=True)
            with_gps = [r for r in file_rows if r['gps_lat'] is not None and r['gps_lon'] is not None]
            without_gps = [r for r in file_rows if r['gps_lat'] is None or r['gps_lon'] is None]
            with_gps.sort(key=lambda r: _haversine(r['gps_lat'], r['gps_lon'], target_lat, target_lon),
                          reverse=(order == 'desc'))
            return with_gps + without_gps
        if sort == 'filename':
            return sorted(file_rows, key=lambda r: os.path.basename(r['path']).lower(), reverse=reverse)
        if sort == 'modified':
            return sorted(file_rows, key=lambda r: r['modified_time'] or 0, reverse=reverse)
        if sort == 'date':
            # EXIF capture date; undated (no EXIF) rows always sort LAST, either direction
            # (same 'sort to end' pattern as age/distance).
            dated = [r for r in file_rows if r['taken_at'] is not None]
            undated = [r for r in file_rows if r['taken_at'] is None]
            dated.sort(key=lambda r: r['taken_at'], reverse=reverse)
            return dated + undated
        if sort == 'nsfw':
            # NSFW score (see /nsfw); unscanned rows always sort LAST, either direction.
            scores = manual.get_nsfw_scores([r['checksum'] for r in file_rows])
            scored = [r for r in file_rows if r['checksum'] in scores]
            unscored = [r for r in file_rows if r['checksum'] not in scores]
            scored.sort(key=lambda r: scores[r['checksum']], reverse=reverse)
            return scored + unscored
        if sort == 'favorites':
            counts = manual.get_favorite_counts([r['checksum'] for r in file_rows])
            return sorted(file_rows, key=lambda r: counts.get(r['checksum'], 0), reverse=reverse)
        return sorted(file_rows, key=lambda r: r['first_seen'], reverse=reverse)

    def _ordered_rows(checksums, sort, order, target_lat=None, target_lon=None):
        """Resolve a checksum set to files_with_path rows ordered by sort/order.
        Shared by the search palette (preview + open-as-queue). 'age' ranks by the
        checksum age map at the row level (no enrichment needed); everything else
        goes through _sort_file_rows. Rows with no age sort last."""
        if not checksums:
            return []
        rows = db.get_files_by_checksums(list(checksums))
        if sort == 'age':
            age_map = manual.get_average_ages_for_checksums([r['checksum'] for r in rows])
            with_age = [r for r in rows if r['checksum'] in age_map]
            without_age = [r for r in rows if r['checksum'] not in age_map]
            with_age.sort(key=lambda r: age_map[r['checksum']], reverse=(order != 'asc'))
            return with_age + without_age
        return _sort_file_rows(rows, sort or 'added', order, target_lat=target_lat, target_lon=target_lon)

    # ------------------------------------------------------------------
    # Thumbnail / image serving
    # ------------------------------------------------------------------

    def _mark_decode_failure(file_id, path, reason):
        """A file that exists on disk but can't be decoded is damaged — mark it broken
        (so it shows up in the Damaged bucket) and log why. Shared by every decode site
        so 'can't decode at any point' consistently lands in Damaged. Safe: the broken
        flag does NOT hide the file from browsing (see get_broken_files semantics).
        The same reason text is persisted to files.broken_reason so the Damaged
        bucket can show WHY without digging through .media/error.db (which is keyed
        by path and loses track the moment the file moves or a copy is repointed)."""
        errors.log(path, f'decode failed → marked damaged: {reason}')
        db.mark_broken(file_id, reason=reason)

    @app.get('/thumb/{file_id}')
    def serve_thumb(file_id: int):
        row = db.get_file_by_id(file_id)
        if row is None:
            return Response(content=_gray_placeholder(), media_type='image/jpeg', status_code=404)

        rel_path = row['path']
        ext = os.path.splitext(rel_path)[1].lower()
        is_video = ext in VIDEO_EXTENSIONS
        if ext not in IMAGE_EXTENSIONS and not is_video:
            return Response(content=_gray_placeholder(), media_type='image/jpeg')

        # Videos get a poster frame cached to the same {file_id}.jpg path as image
        # thumbnails (still served as image/jpeg), so the gallery's <img> works unchanged.
        thumb_path = os.path.join(thumbs_dir, f'{file_id}.jpg')

        if not os.path.isfile(thumb_path):
            if row['broken'] is not None:
                # Already known un-decodable (a prior thumb attempt marked it damaged).
                # Don't re-run the decoder on every /thumb hit — that per-request decode
                # is what churned CPU and, for videos, leaked an fd per request. Serve the
                # placeholder; a rescan / mark-healthy clears `broken` and re-enables it.
                return Response(content=_gray_placeholder(), media_type='image/jpeg')
            abs_path = _live_abs_path(file_id, rel_path)
            if abs_path is None:
                return Response(content=_gray_placeholder(), media_type='image/jpeg')
            make_thumb = _make_video_thumbnail if is_video else _make_thumbnail
            status, message = make_thumb(abs_path, thumb_path)
            if status == THUMB_DAMAGED:
                # abs_path resolved (file IS on disk) but its pixels won't decode →
                # it's damaged, not merely missing. Mark it so browsing the library
                # naturally surfaces broken media into the Damaged bucket.
                _mark_decode_failure(file_id, rel_path, message or 'thumbnail decode failed')
                return Response(content=_gray_placeholder(), media_type='image/jpeg')
            if status != THUMB_OK:
                # Our side failed (thumbs dir unwritable/full, fd exhaustion, ...): the
                # source may be perfectly healthy, so log and serve the placeholder
                # WITHOUT marking it broken — the next request retries.
                errors.log(rel_path, message or 'thumbnail generation failed')
                return Response(content=_gray_placeholder(), media_type='image/jpeg')
            if message:
                errors.log(rel_path, message)

        return FileResponse(thumb_path, media_type='image/jpeg', headers=IMMUTABLE_CACHE_HEADERS)

    @app.get('/image/{file_id}')
    def serve_image(file_id: int):
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='Image file not found on disk')
        ext = os.path.splitext(abs_path)[1].lower()
        media_type = VIDEO_MIME_TYPES.get(ext)   # None for images → FileResponse guesses
        return FileResponse(abs_path, media_type=media_type, headers=IMMUTABLE_CACHE_HEADERS)

    # Browser-playable fallback for videos the <video> element can't decode (HEVC,
    # ProRes, odd audio, ...): transcode once to H.264/AAC mp4 into .media/playable/
    # and serve that (FileResponse gives it Range/seek support). Jobs run one at a time.
    playable_dir = os.path.join(media_dir, 'playable')
    playable_jobs = {}   # file_id -> {'state': 'running'|'error', 'progress': 0..1, 'error': str}
    playable_lock = threading.Lock()      # guards playable_jobs
    playable_run_lock = threading.Lock()  # serialises the ffmpeg runs

    def _playable_path(file_id: int, abs_path: str) -> str:
        st = os.stat(abs_path)
        return os.path.join(playable_dir, f'{file_id}-{int(st.st_mtime)}-{st.st_size}.mp4')

    def _transcode_playable(file_id: int, abs_path: str, out_path: str):
        job = playable_jobs[file_id]
        tmp_path = out_path + '.part.mp4'
        try:
            with playable_run_lock:
                duration = 0.0
                try:
                    probe = subprocess.run(
                        ['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                         '-of', 'default=nw=1:nk=1', abs_path],
                        capture_output=True, text=True, timeout=60)
                    duration = float(probe.stdout.strip() or 0)
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
                os.makedirs(playable_dir, exist_ok=True)
                cmd = ['ffmpeg', '-v', 'error', '-y', '-nostdin', '-i', abs_path,
                       '-map', '0:v:0', '-map', '0:a:0?', '-sn',
                       '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p',
                       '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                       '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart',
                       '-progress', 'pipe:1', tmp_path]
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for line in proc.stdout:
                    if duration and line.startswith('out_time_us='):
                        try:
                            job['progress'] = min(0.99, int(line.split('=')[1]) / 1e6 / duration)
                        except ValueError:
                            pass
                err = proc.stderr.read()
                if proc.wait() != 0:
                    raise RuntimeError(err.strip()[-300:] or f'ffmpeg exited {proc.returncode}')
                os.replace(tmp_path, out_path)
            with playable_lock:
                playable_jobs.pop(file_id, None)
        except Exception as exc:  # hook-allow: broad — logged + surfaced via the job's error state
            errors.log(abs_path, f'playable transcode: {exc}')
            job.update(state='error', error=str(exc))
            with contextlib.suppress(OSError):
                os.remove(tmp_path)

    @app.post('/api/files/{file_id}/playable')
    def api_playable(file_id: int):
        """Ensure a browser-playable H.264 copy of a video exists; starts a background
        transcode if needed. Poll the same URL (GET) for state/progress."""
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None or not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='File not found on disk')
        if not _ffmpeg:
            raise HTTPException(status_code=501, detail='ffmpeg is not installed on the server.')
        out_path = _playable_path(file_id, abs_path)
        if os.path.isfile(out_path):
            return {'state': 'ready', 'progress': 1.0}
        with playable_lock:
            job = playable_jobs.get(file_id)
            if job is None or job['state'] == 'error':   # (re)start; errors are retryable
                job = playable_jobs[file_id] = {'state': 'running', 'progress': 0.0}
                threading.Thread(target=_transcode_playable, args=(file_id, abs_path, out_path),
                                 daemon=True).start()
            return dict(job)

    @app.get('/api/files/{file_id}/playable')
    def api_playable_status(file_id: int):
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None or not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='File not found on disk')
        if os.path.isfile(_playable_path(file_id, abs_path)):
            return {'state': 'ready', 'progress': 1.0}
        with playable_lock:
            return dict(playable_jobs.get(file_id) or {'state': 'none', 'progress': 0.0})

    @app.get('/playable/{file_id}')
    def serve_playable(file_id: int):
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None or not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='File not found on disk')
        out_path = _playable_path(file_id, abs_path)
        if not os.path.isfile(out_path):
            raise HTTPException(status_code=404, detail='No playable copy yet.')
        return FileResponse(out_path, media_type='video/mp4', headers=IMMUTABLE_CACHE_HEADERS)

    @app.get('/download/{file_id}')
    def download_file(file_id: int):
        """The original file as an attachment under its own filename — the /photo
        view's ⬇ Download button (/image serves it inline for <img>/<video>)."""
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='File not found on disk')
        ext = os.path.splitext(abs_path)[1].lower()
        return FileResponse(abs_path, media_type=VIDEO_MIME_TYPES.get(ext),
                            filename=os.path.basename(abs_path))

    @app.get('/api/files/{file_id}/neighbors')
    def api_file_neighbors(file_id: int):
        _file_or_404(file_id)
        prev_id, next_id = db.get_neighbor_ids(file_id)
        return {'prev': prev_id, 'next': next_id}

    # ------------------------------------------------------------------
    # HTML pages
    # ------------------------------------------------------------------

    def _cards_for_checksums(checksums):
        """Enrich a small, specific set of checksums into cards — never the whole
        library. Order follows get_files_by_checksums (arbitrary); callers re-sort."""
        checksums = list(checksums)
        if not checksums:
            return []
        rows = db.get_files_by_checksums(checksums)
        return _enrich_rows([(r['id'], r['path'], False, r['checksum']) for r in rows])

    def _random_set_cards(limit=6):
        """A random handful of sets as light cards {id, name, image_count, favorite,
        thumb_id} for the home 'Random sets' section."""
        sets = manual.list_sets()
        if not sets:
            return []
        collage_checksums = cover_photo.cover_override_checksums(manual)
        cards = []
        for s in random.sample(sets, min(limit, len(sets))):
            member_cs = manual.get_files_by_set(s['id'])
            rows = db.get_files_by_checksums(member_cs) if member_cs else []
            thumb_id = (cover_photo.pick_cover(db, [r['id'] for r in rows],
                                               member_checksums=[r['checksum'] for r in rows],
                                               override_checksums=collage_checksums,
                                               fallback_id=rows[0]['id'])
                       if rows else None)
            cards.append({'id': s['id'], 'name': s['name'], 'image_count': s['image_count'],
                          'favorite': s['favorite'], 'thumb_id': thumb_id})
        return cards

    @app.get('/', response_class=HTMLResponse)
    def gallery_page(request: Request):
        """A fast, curated landing page — small sections, each enriching only a few cards
        (never the whole library): random, new photos, new videos, favorites (top 6),
        random sets, and 'needs love' (least-viewed untouched photos)."""
        def _cards(rows):   # ordered enriched cards from (id, path, checksum) rows
            return _enrich_rows([(r['id'], r['path'], False, r['checksum']) for r in rows])

        random_cards = _cards_for_checksums(db.get_random_file_checksums(6))
        new_photos = _cards(db.get_recent_files(6, IMAGE_EXTENSIONS))
        new_videos = _cards(db.get_recent_files(6, VIDEO_EXTENSIONS))
        random_sets = _random_set_cards(6)

        # Favorites — top 6, most-favorited first.
        fav = manual.get_top_favorite_checksums(limit=6)
        fav_rank = {cs: i for i, (cs, _c) in enumerate(fav)}
        favorites = _cards_for_checksums(fav_rank.keys())
        favorites.sort(key=lambda c: fav_rank.get(c['checksum'], 1 << 30))

        # Needs love: least-viewed photos that are still untouched — no NAME
        # (neither a named face nor a whole-photo assignment), no set, no positive tag,
        # no category. A photo with an UNNAMED face IS shown (it needs a name). The
        # candidate pool is least-viewed-first (get_least_viewed_files); eligibility is
        # the union of manual.db exclusion sets (checksum-keyed) filtered in Python,
        # since view_count is media.db id-keyed — no single cross-DB join.
        excluded = (
            manual.get_all_checksums_with_named_face()
            | manual.get_all_photo_identity_checksums()
            | manual.get_all_set_member_checksums()
            | manual.get_checksums_with_manual_tags()
            | set().union(*manual.get_all_category_checksums().values() or [set()])
        )
        needs = []
        for _fid, cs in db.get_least_viewed_files(limit=400):
            if cs in excluded:
                continue
            needs.append(cs)
            if len(needs) >= 6:
                break
        needs_attention = _cards_for_checksums(needs)

        return templates.TemplateResponse(request, 'gallery.html', {
            'random_cards': random_cards,
            'new_photos': new_photos,
            'new_videos': new_videos,
            'favorites': favorites,
            'random_sets': random_sets,
            'needs_attention': needs_attention,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
            'homepage_stats': _homepage_stats(),
        })

    @app.get('/browse/{kind}', response_class=HTMLResponse)
    def browse_page(request: Request, kind: str, limit: int = 120, sort: str = ''):
        """A random grid of one library slice — the clickable home stat tiles land here.
        kind: 'photos' | 'videos' | 'without-set'. (Known people → /faces, unknown faces
        → /find_all_faces, sets → /sets, tags → /tags are their own pages.)
        sort='recent' (photos/videos only) shows most-recently-added first — the 'see more'
        target of the home 'New photos'/'New videos' sections."""
        titles = {'photos': '📷 Photos', 'videos': '🎬 Videos', 'without-set': '🗂 Without a set',
                  'broken': '💥 Damaged / broken'}
        if kind not in titles:
            raise HTTPException(status_code=404, detail='unknown browse kind')
        recent = sort == 'recent'
        if kind == 'photos':
            rows = (db.get_recent_files(limit, IMAGE_EXTENSIONS) if recent
                    else db.get_random_files_by_ext(list(IMAGE_EXTENSIONS), limit))
        elif kind == 'videos':
            rows = (db.get_recent_files(limit, VIDEO_EXTENSIONS) if recent
                    else db.get_random_files_by_ext(list(VIDEO_EXTENSIONS), limit))
        elif kind == 'broken':
            rows = db.get_broken_files(limit)
        else:  # without-set: random files not in any set
            members = manual.get_all_set_member_checksums()
            rows = [r for r in db.get_random_files_by_ext(list(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS), limit * 5)
                    if r['checksum'] not in members][:limit]
        files = _enrich_rows([(r['id'], r['path'], False, r['checksum']) for r in rows])
        title = titles[kind]
        if recent and kind in ('photos', 'videos'):
            title = '🆕 New ' + ('photos' if kind == 'photos' else 'videos')
        return templates.TemplateResponse(request, 'browse.html', {
            'title': title, 'files': files, 'kind': kind,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    # Sorts the /videos grid offers (macros.sort_controls with filename + favorites).
    # SQL-ordered ones page via LIMIT/OFFSET; the rest need manual.db or basenames, so
    # they rank the whole (already filtered) video set in Python and slice after.
    _VIDEO_SQL_SORTS = {'added', 'modified', 'date', 'size'}
    _VIDEO_SORTS = _VIDEO_SQL_SORTS | {'age', 'filename', 'favorites'}
    VIDEO_PAGE_SIZE = 60

    def _video_page(sort, order, offset, limit):
        """(cards, total) for one page of the Videos tab: non-hidden video files minus
        the trash, filtered BEFORE pagination so every page is full."""
        trashed = manual.get_trashed_checksums()
        if sort in _VIDEO_SQL_SORTS:
            rows = db.list_files_by_ext(VIDEO_EXTENSIONS, limit=limit, offset=offset,
                                        sort=sort, order=order, exclude_checksums=trashed)
        else:
            every = db.list_files_by_ext(VIDEO_EXTENSIONS, exclude_checksums=trashed)
            rows = _ordered_rows([r['checksum'] for r in every], sort, order)[offset:offset + limit]
        total = db.count_files_by_ext(VIDEO_EXTENSIONS, exclude_checksums=trashed)
        return _enrich_rows([(r['id'], r['path'], False, r['checksum']) for r in rows]), total

    def _video_sort_args(sort, order):
        return (sort if sort in _VIDEO_SORTS else 'added'), (order if order in ('asc', 'desc') else 'desc')

    @app.get('/videos', response_class=HTMLResponse)
    def videos_page(request: Request, sort: str = 'added', order: str = 'desc'):
        """The Videos nav tab: every video in the library as a sortable grid. The first
        page renders here; videos.html infinite-scrolls the rest from /api/videos."""
        sort, order = _video_sort_args(sort, order)
        files, total = _video_page(sort, order, 0, VIDEO_PAGE_SIZE)
        return templates.TemplateResponse(request, 'videos.html', {
            'files': files, 'total': total, 'sort': sort, 'order': order,
            'page_size': VIDEO_PAGE_SIZE,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/api/videos')
    def api_videos(offset: int = 0, limit: int = VIDEO_PAGE_SIZE, sort: str = 'added', order: str = 'desc'):
        """One infinite-scroll page of the Videos grid: the cards pre-rendered through the
        same macros.card markup as the first page (so escaping, the ▶ badge the hover
        frame rotation keys on, and selection checkboxes all stay identical), plus the
        ids for callers that only need those."""
        sort, order = _video_sort_args(sort, order)
        files, total = _video_page(sort, order, max(offset, 0), max(1, min(limit, 500)))
        html = templates.get_template('_card_items.html').render(files=files, selectable=True)
        return {'html': html, 'ids': [f['id'] for f in files], 'count': len(files), 'total': total}

    @app.get('/ai', response_class=HTMLResponse)
    def ai_page(request: Request, limit: int = 500):
        """All AI-generated items (morph videos now, generated images later), newest
        first — kept out of the normal gallery but collected here, each AI-badged."""
        rows = db.get_ai_generated_files(limit=limit)  # (id, path, has_embedding, checksum)
        files = _enrich_rows(rows)
        return templates.TemplateResponse(request, 'ai.html', {
            'title': '🤖 AI-generated', 'files': files,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.post('/api/ai/{file_id}/delete')
    def api_ai_delete(file_id: int):
        """Permanently delete an AI-generated item — its bytes AND every DB row.
        Refuses anything not ai_generated: real photos are never byte-deleted (they
        use the reversible trash). This is the one true-delete path in the app."""
        row = _file_or_404(file_id)
        checksum = row['checksum']
        if checksum not in db.get_all_ai_generated_checksums():
            raise HTTPException(status_code=403,
                                detail='Only AI-generated items can be deleted.')
        _ck, paths = db.delete_file_completely(file_id)      # media.db rows
        for p in paths:
            manual.delete_generated_artifact_by_path(p)      # provenance row(s)
        manual.remove_all_for_checksum(checksum)             # manual.db rows
        for p in paths:                                      # bytes (last)
            try:
                os.remove(os.path.join(data_root, p))
            except OSError:
                pass
        return {'deleted': True}

    @app.post('/api/files/{file_id}/generate')
    def api_file_generate(file_id: int, kind: str = 'image', prompt: str = ''):
        """Generate a new AI image or video FROM a single photo (the /photo 🙌
        button). kind=image → image workflow; kind=video → image-to-video workflow.
        Async; poll .../generate/status. Result → generated/ + the AI tab."""
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='File not found on disk')
        if kind not in ('image', 'video'):
            raise HTTPException(status_code=400, detail="kind must be 'image' or 'video'")
        if generate_photo_job['running']:
            return {'started': False, 'message': 'A generation is already running.'}
        gen = ComfyUIClient()
        if not gen.is_available():
            return {'started': False,
                    'message': f'Generation service not reachable at {gen.base_url}. '
                               'Start the ComfyUI service on the GPU box.'}
        ext = 'mp4' if kind == 'video' else 'jpg'
        out = set_render.output_path(data_root, 'photo-' + str(file_id), kind, ext)
        generate_photo_job.update(running=True, file_id=file_id, kind=kind,
                                  error=None, artifact_id=None)

        def _run():
            try:
                if kind == 'video':
                    set_video.image_to_video(abs_path, out, gen=gen, data_root=data_root,
                                             params={'prompt': prompt})
                    media_type = 'video/mp4'
                else:
                    set_image.image_from_set([abs_path], out, gen=gen, data_root=data_root,
                                             params={'prompt': prompt})
                    media_type = 'image/jpeg'
                _fid, _ck, aid = set_render.register_generated_file(
                    db, manual, data_root, out, set_id=None, kind=kind, origin='ai',
                    media_type=media_type, model='comfyui',
                    params={'source_file_id': file_id, 'prompt': prompt})
                generate_photo_job['artifact_id'] = aid
                print(f"[web] photo {file_id} {kind} done: {out} (artifact {aid})", flush=True)
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                traceback.print_exc()
                generate_photo_job['error'] = compute.job_error_text(exc)
                print(f"[web] photo {file_id} {kind} generation FAILED: {exc}", flush=True)
            finally:
                generate_photo_job['running'] = False

        _spawn_job(_run)
        return {'started': True}

    @app.get('/api/files/{file_id}/generate/status')
    def api_file_generate_status(file_id: int):
        j = generate_photo_job
        mine = (j['file_id'] == file_id)
        return {'running': j['running'] and mine,
                'busy_other': j['running'] and not mine,
                'kind': j['kind'] if mine else None,
                'error': j['error'] if mine else None,
                'artifact_id': j['artifact_id'] if mine else None}

    # ------------------------------------------------------------------
    # /files file manager: every file on disk, coloured by tracking/scan state
    # ------------------------------------------------------------------

    def _library_path(rel):
        """Shared realpath jail for every library path a request names. `rel` is
        relative to data_root ('' = the root). Refuses absolute paths, NULs, anything
        resolving outside data_root (../, symlink escapes) and the app's own .media
        store. Returns (abs_path, rel_posix) with rel_posix normalized ('' for the
        root, '/'-separated like file_paths.path). Existence is NOT checked."""
        rel = rel or ''
        if '\x00' in rel or os.path.isabs(rel):
            raise HTTPException(status_code=400, detail='Path must be relative to the library')
        root = os.path.realpath(data_root)
        target = os.path.realpath(os.path.join(root, rel))
        if target != root and not target.startswith(root + os.sep):
            raise HTTPException(status_code=400, detail='Path is outside the library')
        rel_posix = '' if target == root else os.path.relpath(target, root).replace(os.sep, '/')
        if rel_posix.split('/', 1)[0] == '.media':
            raise HTTPException(status_code=400, detail="Paths inside .media are off limits")
        return target, rel_posix

    FM_COUNT_KEYS = ('untracked', 'tracked', 'partial', 'scanned', 'broken', 'missing', 'trashed',
                     'ignored')
    # Untracked files: classify_path category → file-manager state.
    FM_UNTRACKED_STATE = {'media': 'untracked', 'system': 'ignored', 'ignored': 'ignored',
                          'other': 'other'}
    FM_STAGES = {kind: [{'key': k, 'label': label, 'required': req} for k, label, req in stages]
                 for kind, stages in scan_status.STAGES.items()}

    def _fm_tracked_under(rel):
        """{path: row} for every tracked path anywhere under folder `rel` — one GLOB
        range scan on file_paths' path index (the whole table at the root)."""
        sql = ('SELECT fp.path, fp.file_id, fp.modified_time, fp.last_seen_at, '
               'f.hidden, f.checksum, f.size FROM file_paths fp JOIN files f ON f.id = fp.file_id')
        if rel:
            cur = db.conn.execute(sql + ' WHERE fp.path GLOB ?',
                                  (f'{file_inventory.glob_escape(rel)}/*',))
        else:
            cur = db.conn.execute(sql)
        return {r['path']: r for r in cur}

    def fm_listing(rel_folder='', show_other=False, hide_with_face=False, hide_with_set=False):
        """One folder of the file manager (shape documented on GET /api/fm/list).

        Files come from a live scandir of the folder; folder rollups from the
        disk_files inventory (recursive, possibly stale) joined with tracking. Hidden
        tracked files (captured stills, AI output) are listed with their scan state
        but card=None, since the photo grid has never shown them; every other tracked
        file (missing ones too) gets its grid card. A tracked file
        that's in neither the live listing nor the inventory is 'missing' — except,
        in rollups, one tracked after the last walk (last_seen_at > refreshed_at),
        which the inventory simply hasn't seen yet. hide_with_face / hide_with_set
        drop matching tracked files from `files` only (counts stay unfiltered).
        Query count is fixed: one file_paths range scan, one disk_files range scan,
        one direct-children sync, one scan_status batch, one card batch."""
        abs_dir, rel = _library_path(rel_folder)
        conn = db.conn
        live_dirs, live_files = file_inventory.list_folder_live(data_root, rel, conn=conn)
        tracked = _fm_tracked_under(rel)
        statuses = scan_status.status_for_files(
            db, manual, {r['file_id']: p for p, r in tracked.items()}.items())
        rules = IgnoreRules(data_root)
        inv_at = file_inventory.refreshed_at(conn)
        trashed_paths = manual.get_trashed_paths_under(rel)  # untracked duplicate copies

        def _join(name):
            return f'{rel}/{name}' if rel else name

        def _untracked_state(path):
            if path in trashed_paths:
                return 'trashed'
            return FM_UNTRACKED_STATE[file_inventory.classify_path(path, rules)[0]]

        def _tracked_state(row):
            st = statuses.get(row['file_id'])
            return st['state'] if st else 'tracked'

        base = len(rel) + 1 if rel else 0
        direct_tracked, child_tracked = {}, {}
        for path, r in tracked.items():
            rest = path[base:]
            slash = rest.find('/')
            if slash < 0:
                direct_tracked[path] = r
            else:
                child_tracked.setdefault(rest[:slash], {})[path] = r

        # --- this folder's own files: live disk ∪ tracked-but-missing ---
        counts = dict.fromkeys(FM_COUNT_KEYS + ('other',), 0)
        files = []

        def _entry(name, path, size, mtime, state, row):
            st = statuses.get(row['file_id']) if row is not None else None
            return {'name': name, 'path': path,
                    'kind': file_inventory.media_kind(path) or 'other',
                    'size': size, 'mtime': mtime, 'state': state,
                    'file_id': row['file_id'] if row is not None else None,
                    'stages': st['stages'] if st else None,
                    'missing': st['missing'] if st else [], 'card': None}

        live_paths = set()
        for f in live_files:
            path = _join(f['name'])
            live_paths.add(path)
            row = direct_tracked.get(path)
            state = _tracked_state(row) if row is not None else _untracked_state(path)
            counts[state] += 1
            if state == 'other' and not show_other:
                continue
            files.append(_entry(f['name'], path, f['size'], f['mtime'], state, row))
        for path, row in direct_tracked.items():
            if path not in live_paths:
                counts['missing'] += 1
                files.append(_entry(path[base:], path, row['size'], row['modified_time'],
                                    'missing', row))

        if hide_with_face or hide_with_set:
            drop = set()
            if hide_with_face:
                drop |= db.get_all_checksums_with_face() | manual.get_all_checksums_with_named_face()
            if hide_with_set:
                drop |= manual.get_all_set_member_checksums()
            files = [f for f in files if f['file_id'] is None
                     or direct_tracked[f['path']]['checksum'] not in drop]

        # Grid cards for every tracked, non-hidden file — 'missing' ones included, as
        # the tracked-only grid always showed them — in one _enrich_rows batch.
        card_files = [f for f in files if f['file_id'] is not None
                      and not direct_tracked[f['path']]['hidden']]
        cards = _enrich_rows([(f['file_id'], f['path'], False, direct_tracked[f['path']]['checksum'])
                              for f in card_files])
        for f, card in zip(card_files, cards):
            f['card'] = card
        files.sort(key=lambda f: (f['name'].lower(), f['name']))

        # --- immediate subfolders, with recursive rollups ---
        disk_children = (file_inventory.subfolder_media_paths(conn, rel)
                         if inv_at is not None else {})
        live_dir_set = set(live_dirs)
        collage_checksums = cover_photo.cover_override_checksums(manual)
        folders = []
        for name in sorted(live_dir_set | set(child_tracked), key=lambda n: (n.lower(), n)):
            c = dict.fromkeys(FM_COUNT_KEYS, 0)
            on_disk = name in live_dir_set
            ctracked = child_tracked.get(name, {})
            disk_paths = disk_children.get(name, ()) if on_disk else ()
            for path in disk_paths:
                row = ctracked.get(path)
                state = _tracked_state(row) if row is not None else _untracked_state(path)
                if state in c:
                    c[state] += 1
            disk_set = set(disk_paths)
            for path, row in ctracked.items():
                if path in disk_set:
                    continue
                if on_disk and (inv_at is None or row['last_seen_at'] > inv_at):
                    c[_tracked_state(row)] += 1     # inventory can't vouch either way
                else:
                    c['missing'] += 1
            # Cover = most DINOv2-central non-hidden file tracked anywhere under this
            # subfolder (ctracked is already the recursive {path: row} map built above),
            # capped so one huge folder can't turn a listing into an unbounded scan.
            # Same "always show something, prefer the central one" convention as
            # sets/categories; None only for an empty folder (files.html's emoji then).
            members = [(row['file_id'], row['checksum']) for row in ctracked.values() if not row['hidden']][:500]
            cover_id = (cover_photo.pick_cover(db, [m[0] for m in members],
                                               member_checksums=[m[1] for m in members],
                                               override_checksums=collage_checksums,
                                               fallback_id=members[0][0])
                       if members else None)
            folders.append({'name': name, 'path': _join(name), 'counts': c,
                            'total': sum(c.values()), 'cover_id': cover_id,
                            'system': not rel and name in file_inventory.SYSTEM_DIRS})

        return {
            'path': rel,
            'parent': None if not rel else (rel.rsplit('/', 1)[0] if '/' in rel else ''),
            'inventory': {
                'refreshed_at': inv_at,
                'running': inventory_job.state['running'],
                'stale': inv_at is None or time.time() - inv_at > file_inventory.STALE_AFTER,
            },
            'stages': FM_STAGES,
            'folders': folders,
            'files': files,
            'counts': counts,
        }

    @app.get('/api/fm/list')
    def api_fm_list(path: str = '', show_other: bool = False,
                    hide_with_face: bool = False, hide_with_set: bool = False):
        """The file manager's folder listing:
          {path, parent ('' = root, None at the root itself),
           inventory: {refreshed_at|None, running, stale},
           stages: {'image'|'video': [{key, label, required}]},
           folders: [{name, path, counts: {untracked, tracked, partial, scanned, broken,
                      missing, ignored}, total, system}],
           files: [{name, path, kind: image|video|other, size, mtime,
                    state: untracked|tracked|partial|scanned|broken|missing|ignored|other,
                    file_id|None, stages|None, missing: [labels], card|None}],
           counts: {state: n} for this folder's direct files ('other' always counted,
                   listed only with show_other)}
        404 when the folder is neither on disk nor has anything tracked under it."""
        fm = fm_listing(path, show_other=show_other, hide_with_face=hide_with_face,
                        hide_with_set=hide_with_set)
        if not fm['files'] and not fm['folders'] and not any(fm['counts'].values()) \
                and not os.path.isdir(_library_path(path)[0]):
            raise HTTPException(status_code=404, detail='Folder not found')
        return fm

    @app.post('/api/fm/inventory/start')
    def api_fm_inventory_start():
        """Start the background full disk walk (no-op if one is already running)."""
        started = inventory_job.start(_spawn_job)
        return {'started': started, **inventory_job.status()}

    @app.get('/api/fm/inventory/status')
    def api_fm_inventory_status():
        """{running, done, total, error, started_at, finished_at, refreshed_at}."""
        return inventory_job.status()

    # --- "Track this folder": the CLI's `media add <folder>` as a background job ---
    # Runs media_manager.scan_folder — the exact body of MediaManager.start_scan, so the
    # same find → .mediaignore/system-dir gate → xxh64 → duplicates-not-tracked rules
    # and folder markers — with a progress callback instead of pv. Duplicates (bytes
    # already tracked at another path) go into the path-level trash (see /trash)
    # instead of the CLI's duplicates.txt; nothing is deleted. One at a time; allowed alongside the inventory walk (that is
    # stat + short batched disk_files writes; the scan writes file_paths in one final
    # transaction and busy_timeout covers the overlap).
    track_lock = threading.Lock()
    track_job = {'running': False, 'path': None, 'phase': None, 'done': 0, 'total': 0,
                 'added': 0, 'already': 0, 'duplicates': 0, 'relinked': 0, 'ignored': 0,
                 'error': None, 'started_at': None, 'finished_at': None}

    def _track_refresh_inventory(abs_dir, rel):
        """Bring disk_files up to date for the scanned subtree (upsert what's on disk,
        drop rows under it that vanished) so the folder rollups reflect the scan."""
        stamp = int(time.time())
        entries = [(f'{rel}/{p}' if rel else p, size, mtime)
                   for p, size, mtime in file_inventory.walk_media_files(abs_dir)]
        conn = db.conn
        for i in range(0, len(entries), 2000):
            file_inventory.record_files(conn, entries[i:i + 2000])
            conn.commit()
        if rel:
            conn.execute('DELETE FROM disk_files WHERE path GLOB ? AND seen_at < ?',
                         (f'{file_inventory.glob_escape(rel)}/*', stamp))
        else:
            conn.execute('DELETE FROM disk_files WHERE seen_at < ?', (stamp,))
        conn.commit()

    @app.post('/api/fm/track/start')
    def api_fm_track_start(body: FmTrackBody):
        """Track every untracked media file under {"path": rel folder, '' = root},
        recursively. {"started": true, ...status}; 409 while a track job runs."""
        abs_dir, rel = _library_path(body.path or '')
        if not os.path.isdir(abs_dir):
            raise HTTPException(status_code=404, detail='Folder not found on disk')
        with track_lock:
            if track_job['running']:
                raise HTTPException(status_code=409,
                                    detail=f"Already tracking '{track_job['path'] or '/'}'")
            track_job.update(running=True, path=rel, phase='listing', done=0, total=0,
                             added=0, already=0, duplicates=0, relinked=0, ignored=0, error=None,
                             started_at=int(time.time()), finished_at=None)

        def _progress(fields):
            track_job.update(fields)

        def _run():
            try:
                scan_folder(db, manual, data_root, rel, recursive=True, progress=_progress,
                            use_pv=False, on_duplicates=manual.add_trashed_paths)
                _track_refresh_inventory(abs_dir, rel)
                track_job['phase'] = 'done'
            except Exception as exc:  # hook-allow: broad — reported via the job's error field
                traceback.print_exc()
                track_job['error'] = compute.job_error_text(exc) or exc.__class__.__name__
            finally:
                scan_status.invalidate()
                track_job['finished_at'] = int(time.time())
                track_job['running'] = False
        _spawn_job(_run)
        return {'started': True, **track_job}

    @app.get('/api/fm/track/status')
    def api_fm_track_status():
        """{running, path, phase: listing|hashing|saving|markers|done|None, done, total,
        added, already, duplicates, ignored, error, started_at, finished_at}."""
        return dict(track_job)

    fm_thumbs_dir = os.path.join(media_dir, 'fm_thumbs')

    @app.get('/api/fm/preview')
    def api_fm_preview(path: str = Query(...)):
        """400 px JPEG preview for an image by library path — meant for UNTRACKED
        images, which have no file_id and so no /thumb. Cached under
        .media/fm_thumbs/<sha1[:2]>/<sha1(path)>_<mtime_ns>_<size>.jpg, so an edited
        file gets a fresh preview (its older cache entries are dropped). A file that
        won't decode gets the gray placeholder; nothing is ever marked broken here."""
        abs_path, rel = _library_path(path)
        if file_inventory.media_kind(rel) != 'image':
            raise HTTPException(status_code=400, detail='Previews are for images only')
        try:
            st = os.stat(abs_path)
        except OSError:
            raise HTTPException(status_code=404, detail='File not found on disk')
        if not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='File not found on disk')
        key = hashlib.sha1(rel.encode('utf-8')).hexdigest()
        shard = os.path.join(fm_thumbs_dir, key[:2])
        dst = os.path.join(shard, f'{key}_{st.st_mtime_ns}_{st.st_size}.jpg')
        if not os.path.isfile(dst):
            with contextlib.suppress(OSError):
                for old in os.listdir(shard):
                    if old.startswith(key + '_'):
                        os.remove(os.path.join(shard, old))
            if _make_thumbnail(abs_path, dst)[0] != THUMB_OK:
                return Response(_gray_placeholder(), media_type='image/jpeg',
                                headers={'Cache-Control': 'no-store'})
        return FileResponse(dst, media_type='image/jpeg',
                            headers={'Cache-Control': 'private, max-age=300'})

    @app.get('/files', response_class=HTMLResponse)
    @app.get('/files/{subpath:path}', response_class=HTMLResponse)
    def files_page(request: Request, subpath: str = '',
                   hide_with_face: bool = False, hide_with_set: bool = False,
                   q: str = ''):
        """Browse the library as a folder tree. `subpath` (via the {path} converter,
        so it may contain slashes) is the current folder relative to data_root; ''
        is the root. `fm` is the file manager listing (see fm_listing / GET
        /api/fm/list) — every file on disk, not just tracked ones; the older
        `subfolders` / `files` keys are derived from it for the tracked-only grid.

        Two independent listing filters (off by default, toggled from the toolbar
        and reloaded via ?hide_with_face=1 / ?hide_with_set=1): drop any file that
        has at least one face (auto-detected in media.db OR named/hand-drawn in
        manual.db), and/or any file that belongs to at least one set. The two
        library-wide checksum sets are fetched once and filtered in-memory — same
        shape as the /unloved feed's exclusion filter, no per-file queries.

        ?q= switches the page from folder browsing to a library-wide regex
        search over full relative paths (db.search_by_path_regex — see its
        docstring for why the match runs in Python, not SQL). The search is
        deliberately NOT scoped to subpath (a match anywhere is what you're
        after) and the fm listing is skipped entirely: no scandir, no rollups
        for a query that ignores the folder. The two toolbar filters apply to
        the matches via the same in-memory checksum sets, so the toggles keep
        meaning exactly what they say in either mode. A bad regex renders this
        same page with an error box instead of a 500 — the pattern is free-form
        user input, so a typo must be recoverable from. cap+1 rows are fetched
        so search_truncated can tell 'exactly cap matches' from 'cap and more'.
"""
        cap = 500
        search_query = q.strip() or None
        if search_query:
            search_error, results, truncated = None, [], False
            try:
                rows = db.search_by_path_regex(search_query, limit=cap + 1)
            except ValueError as exc:
                search_error = str(exc)
            else:
                truncated = len(rows) > cap
                rows = rows[:cap]
                if hide_with_face or hide_with_set:
                    # Same drop sets as fm_listing (one query each, filtered in
                    # memory) — kept identical so a toggle behaves the same in
                    # search mode as in folder mode.
                    drop = set()
                    if hide_with_face:
                        drop |= db.get_all_checksums_with_face() | manual.get_all_checksums_with_named_face()
                    if hide_with_set:
                        drop |= manual.get_all_set_member_checksums()
                    rows = [r for r in rows if r[2] not in drop]
                # Dedup by file_id: any of a file's tracked paths may match, but
                # the grid shows a file once (first matching row wins) — the
                # folder grid below dedups fm['files'] the same way.
                seen_ids = set()
                deduped = []
                for row in rows:
                    if row[0] not in seen_ids:
                        seen_ids.add(row[0])
                        deduped.append(row)
                # _enrich_rows: the shared card builder, so the search grid
                # renders identically to every other grid (tags/sets/people/
                # favorite/title badges included).
                results = _enrich_rows([(fid, path, False, cs)
                                        for fid, path, cs in deduped])
            # 'Group sets' on the match grid (display only): the whole capped match list is
            # grouped (no paging here). None = nothing to group.
            grouped_results = None
            if results:
                collapsed = _collapse_grid_cards(results)
                if any(c.get('kind') == 'set' for c in collapsed):
                    grouped_results = collapsed
            return templates.TemplateResponse(request, 'files.html', {
                'folder': subpath.strip('/'),
                'subfolders': [],
                'files': [],
                'fm': None,
                'hide_with_face': hide_with_face,
                'hide_with_set': hide_with_set,
                'all_tags': manual.list_all_tags(),
                'all_categories': _all_categories_for_nav(),
                'search_query': search_query,
                'search_results': results,
                'grouped_search_results': grouped_results,
                'search_error': search_error,
                'search_truncated': truncated,
            })
        fm = fm_listing(subpath.strip('/'), hide_with_face=hide_with_face,
                        hide_with_set=hide_with_set)
        seen = set()
        files = []
        for f in fm['files']:
            if f['card'] is not None and f['file_id'] not in seen:
                seen.add(f['file_id'])
                files.append(f['card'])
        subfolders = [{'name': d['name'], 'path': d['path'],
                       'count': sum(d['counts'][k] for k in ('tracked', 'partial', 'scanned', 'broken'))}
                      for d in fm['folders']]
        return templates.TemplateResponse(request, 'files.html', {
            'folder': fm['path'],
            'subfolders': subfolders,
            'files': files,
            'fm': fm,
            'hide_with_face': hide_with_face,
            'hide_with_set': hide_with_set,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
            # Search keys are always passed (empty when browsing) so files.html
            # branches on them without undefined-name gymnastics.
            'search_query': None,
            'search_results': [],
            'search_error': None,
            'search_truncated': False,
        })

    UPLOAD_CHUNK = 1 << 20
    # Every upload lands under data_root/uploads/<2 hex>/ — 256 buckets keyed by the
    # first two hex digits of the content checksum, which spreads files evenly so no
    # single folder grows huge. Partial uploads stream into uploads/.incoming/ first
    # (a .part name the scanner ignores) and are only moved into a bucket once the
    # checksum is known not to be in the library already.
    UPLOADS_DIR = 'uploads'
    _upload_lock = threading.Lock()   # dedup check + move + track happen atomically

    def _unique_upload_name(target_dir, name):
        """`name`, or 'stem (1).ext', 'stem (2).ext', … — an upload never overwrites."""
        stem, ext = os.path.splitext(name)
        candidate, n = name, 0
        while os.path.exists(os.path.join(target_dir, candidate)):
            n += 1
            candidate = f'{stem} ({n}){ext}'
        return candidate

    def _index_uploads_in_background(items):
        """EXIF date/GPS + SigLIP 2 / DINOv2 embeddings for freshly uploaded files, off the request
        thread so a big batch returns immediately (both are what a scan would do)."""
        def _run():
            for file_id, abs_path, is_image in items:
                taken_at, gps_lat, gps_lon = exif_reader.extract_exif_metadata(abs_path)
                db.update_file_metadata(file_id, taken_at, gps_lat, gps_lon)
                _ensure_file_embedding(file_id, abs_path)   # images and videos; best-effort, logs
        threading.Thread(target=_run, daemon=True, name='upload-index').start()

    def _clean_upload_subdir(raw):
        """Sanitize a client-supplied relative folder ('a/b/c') to safe path parts, or
        None. Drops empty, '.', '..' and dot-prefixed parts so it can't escape uploads/."""
        parts = []
        for part in (raw or '').replace('\\', '/').split('/'):
            part = part.strip()
            if not part or part.startswith('.'):
                continue
            parts.append(part.replace('\0', ''))
        return parts or None

    @app.post('/api/files/upload')
    def api_upload_files(files: Optional[List[UploadFile]] = File(None),
                         file: Optional[List[UploadFile]] = File(None),
                         subdir: Optional[str] = Form(None)):
        """Upload media into uploads/<bucket>/ (see UPLOADS_DIR) — from the Files tab's
        ⬆ Upload, or straight from a shell:

            curl -F file=@photo.jpg  http://host:port/api/files/upload
            curl -F file=@a.jpg -F file=@b.mp4 http://host:port/api/files/upload
            curl -F subdir=trip/day1 -F file=@a.jpg http://host:port/api/files/upload

        With the optional `subdir` field, files are stored under uploads/<subdir>/
        (created as needed, folder structure preserved) instead of a hash bucket; it
        applies to every file in that request. (`files` works as the field name too.) Each file is hashed with the same
        full-file xxh64 a scan uses; content ALREADY in the library is rejected (not
        saved), as is a repeat within the same request. New files are tracked at once
        and EXIF/SigLIP 2+DINOv2-indexed in the background; non-media files are skipped.

        Response: {"saved": [{id, name, path}], "duplicates": [{name, existing_id,
        existing_path}], "skipped": [{name, reason}]}. Status 200 when anything was
        saved; otherwise 409 if every media file was a duplicate, else 400 — so
        `curl --fail` exits non-zero when nothing new was uploaded."""
        uploads = (files or []) + (file or [])
        if not uploads:
            raise HTTPException(status_code=400, detail="No files — send them as -F file=@path")
        uploads_root = os.path.join(data_root, UPLOADS_DIR)
        subdir_parts = _clean_upload_subdir(subdir)
        incoming = os.path.join(uploads_root, '.incoming')
        os.makedirs(incoming, exist_ok=True)
        saved, duplicates, skipped, to_index = [], [], [], []
        for up in uploads:
            # Browsers and curl send a '"' in a multipart filename as %22 (WHATWG form
            # encoding) — decode just that, so the stored name matches the original.
            raw = (up.filename or '').replace('%22', '"')
            name = os.path.basename(raw.replace('\\', '/')).strip()
            ext = os.path.splitext(name)[1].lower()
            if not name or name.startswith('.') or ext not in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS):
                skipped.append({'name': up.filename or '', 'reason': 'not an image or video'})
                continue
            tmp_path = os.path.join(incoming, f'{uuid.uuid4().hex}.part')
            hasher, size = xxhash.xxh64(), 0
            try:
                with open(tmp_path, 'wb') as out:
                    while (chunk := up.file.read(UPLOAD_CHUNK)):
                        hasher.update(chunk)
                        out.write(chunk)
                        size += len(chunk)
            except OSError as exc:
                with contextlib.suppress(OSError):
                    os.remove(tmp_path)
                skipped.append({'name': name, 'reason': f'could not save: {exc.strerror or exc}'})
                continue
            checksum = hasher.hexdigest()
            with _upload_lock:
                existing = db.get_file_by_checksum(checksum)
                if existing is not None:
                    with contextlib.suppress(OSError):
                        os.remove(tmp_path)
                    duplicates.append({'name': name, 'existing_id': existing['id'],
                                       'existing_path': existing['path']})
                    continue
                bucket = '/'.join(subdir_parts) if subdir_parts else checksum[:2]
                target_dir = os.path.join(uploads_root, bucket)
                try:
                    os.makedirs(target_dir, exist_ok=True)
                    final_name = _unique_upload_name(target_dir, name)
                    abs_path = os.path.join(target_dir, final_name)
                    os.replace(tmp_path, abs_path)
                except OSError as exc:
                    with contextlib.suppress(OSError):
                        os.remove(tmp_path)
                    skipped.append({'name': name, 'reason': f'could not save: {exc.strerror or exc}'})
                    continue
                rel_path = f'{UPLOADS_DIR}/{bucket}/{final_name}'
                mtime = os.path.getmtime(abs_path)
                file_id = db.upsert_file_path(rel_path, checksum, size=size, modified_time=int(mtime))
                # Into the disk inventory too, so folder rollups count it before the next walk.
                file_inventory.record_files(db.conn, [(rel_path, size, mtime)])
                db.conn.commit()
            saved.append({'id': file_id, 'name': final_name, 'path': rel_path})
            to_index.append((file_id, abs_path, ext in IMAGE_EXTENSIONS))
        if to_index:
            _index_uploads_in_background(to_index)
            scan_status.invalidate()
        body = {'saved': saved, 'duplicates': duplicates, 'skipped': skipped}
        if saved:
            return body
        return JSONResponse(status_code=409 if duplicates else 400, content=body)

    # --- Phone-first swipe-down browse feeds (Unloved / Biggest / Random / Favorites) --
    def _feed_page(request, source, title, start_id=None, query=''):
        return templates.TemplateResponse(request, 'feed.html', {
            'source': source, 'feed_title': title, 'start_id': start_id, 'query': query,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/prompt-stream', response_class=HTMLResponse)
    def prompt_stream_feed_page(request: Request, q: str = ''):
        """🔮 Prompt stream as a swipe-up/down feed (same view as /random). The phrase
        rides in ?q=; feed.html pages it through /api/files/prompt-stream/next. Nothing
        is ever saved, so the feed has no favorite/heart controls."""
        return _feed_page(request, 'prompt', '🔮 Prompt stream', query=(q or '').strip())

    @app.get('/unloved', response_class=HTMLResponse)
    def unloved_page(request: Request):
        return _feed_page(request, 'unloved', '🤍 Unloved')

    @app.get('/biggest', response_class=HTMLResponse)
    def biggest_page(request: Request):
        return _feed_page(request, 'biggest', '📏 Biggest')

    @app.get('/random', response_class=HTMLResponse)
    def random_feed_page(request: Request):
        return _feed_page(request, 'random', '🎲 Random')

    @app.get('/favorites', response_class=HTMLResponse)
    def favorites_page(request: Request):
        return _feed_page(request, 'favorites', '⭐ Favorites')

    @app.get('/queue', response_class=HTMLResponse)
    def queue_feed_page(request: Request):
        """The watch-queue as a vertical TikTok feed. The id list + cursor come from
        sessionStorage (set by whatever grid/search opened it); feed.html reads them and
        pages captions via /api/feed/queue."""
        return _feed_page(request, 'queue', '')

    @app.get('/mobile-photo/{file_id}', response_class=HTMLResponse)
    def mobile_photo_page(request: Request, file_id: int):
        """The TikTok-style swipe view of a single photo, starting at file_id. This is
        the narrow-screen counterpart to /photo/{file_id} (the traditional editor); the
        grid/search entry points pick between them by screen width (see window.openPhoto
        in app.js). Reuses the queue feed: the id list + cursor come from the
        sessionStorage watch-queue when present, otherwise it shows just this photo."""
        return _feed_page(request, 'queue', '', start_id=file_id)

    def _feed_items(rows):
        """(file_id, path, checksum) rows → feed item dicts. Carries the photo's named
        people (with face bounding boxes), sets, and categories too, so the interactive
        /random feed can offer 'more like this person / set / category': tappable
        transparent squares over each face, swipe-right for the set, swipe-left for the
        category."""
        checksums = [cs for _i, _p, cs in rows]
        fav_counts = manual.get_favorite_counts(checksums)
        people_map = manual.get_identities_for_checksums(checksums)  # {cs: [name, ...]}
        faces_map = manual.get_named_faces_with_bbox_for_checksums(checksums)  # {cs: [{identity,x1..y2}]}
        sets_map = manual.get_sets_for_checksums(checksums)          # {cs: [{id,name,studio}]}
        cats_map = resolve_categories_for_checksums(               # {cs: [{name,source,score}]}
            manual, db, [(fid, cs) for fid, _p, cs in rows])
        return [{
            'file_id': fid, 'filename': os.path.basename(path), 'checksum': cs,
            'favorite': fav_counts.get(cs, 0),
            'is_video': os.path.splitext(path)[1].lower() in VIDEO_EXTENSIONS,
            'people': people_map.get(cs, []),
            'faces': faces_map.get(cs, []),
            'sets': [{'id': s['id'], 'name': s['name']} for s in sets_map.get(cs, [])],
            'categories': [{'name': c['name']} for c in cats_map.get(cs, [])],
        } for fid, path, cs in rows]

    @app.post('/api/feed/more')
    def api_feed_more(body: FeedMoreBody):
        """Inject more photos 'into the mix' for the interactive /random feed:
        kind='identity' (value=name) → that person's photos; kind='set' (value=set id)
        → the set's members; kind='category' (value=category name) → the category's
        resolved members; kind='similar' (value=file id) → visually-similar via the
        cached SigLIP 2 matrix. Excludes ids already in the feed; capped at 20."""
        exclude = set(body.exclude)
        rows = []
        if body.kind == 'identity':
            name = manual.resolve_identity_name(body.value)
            cs = {r[1] for r in manual.get_faces_for_identity(name)}
            cs |= set(manual.get_photos_assigned_to_identity(name, limit=1000))
            rows = [(r['id'], r['path'], r['checksum']) for r in db.get_files_by_checksums(list(cs))]
        elif body.kind == 'set':
            cs = manual.get_files_by_set(int(body.value), limit=500, manual_order=True)
            by = {r['checksum']: r for r in db.get_files_by_checksums(cs)}
            rows = [(by[c]['id'], by[c]['path'], c) for c in cs if c in by]
        elif body.kind == 'category':
            cat = manual.find_category(body.value)
            if cat is not None:
                cs = get_resolved_checksums_for_category(manual, db, cat['id'], cat['name'])
                rows = [(r['id'], r['path'], r['checksum']) for r in db.get_files_by_checksums(cs)]
        elif body.kind == 'similar':
            # SigLIP 2 neighbours (stills folded into their video, hidden/trashed dropped).
            for hit in _similar_in_space('siglip', int(body.value), 40)['results']:
                r = db.get_file_by_id(hit['file_id'])
                if r is not None:
                    rows.append((r['id'], r['path'], r['checksum']))
        else:
            raise HTTPException(status_code=400, detail=f'unknown kind {body.kind!r}')

        rows = [r for r in rows if r[0] not in exclude][:20]
        return {'items': _feed_items(rows)}

    @app.post('/api/feed/queue')
    def api_feed_queue(body: FeedQueueBody):
        """Feed items for an explicit ordered list of file ids (the watch queue).
        Order is preserved; ids that no longer exist are skipped."""
        rows = []
        for fid in body.ids:
            r = db.get_file_by_id(fid)
            if r is not None:
                rows.append((r['id'], r['path'], r['checksum']))
        return {'items': _feed_items(rows)}

    @app.get('/api/feed')
    def api_feed(source: str, offset: int = 0, limit: int = 8,
                 no_name: bool = True, no_set: bool = True, no_tag: bool = True,
                 no_category: bool = True):
        """One page of items for a swipe-down browse feed. Each source has its own
        ordering; `offset` paginates. Returns {items:[{file_id, filename, checksum,
        favorite, is_video}], has_more}. 'unloved' = files missing whichever of
        name/set/tag/category are ticked (least-viewed first)."""
        limit = max(1, min(limit, 30))
        rows = []  # (id, path, checksum)
        if source == 'biggest':
            rows = [(r['id'], r['path'], r['checksum']) for r in db.get_files_by_size(limit, offset)]
        elif source == 'random':
            found = db.get_files_by_checksums(db.get_random_file_checksums(limit))
            rows = [(r['id'], r['path'], r['checksum']) for r in found]
        elif source == 'favorites':
            favs = manual.get_top_favorite_checksums(limit=100000)  # [(checksum, count)] desc
            page_cs = [cs for cs, _c in favs[offset:offset + limit]]
            by = {r['checksum']: r for r in db.get_files_by_checksums(page_cs)}
            rows = [(by[cs]['id'], by[cs]['path'], cs) for cs in page_cs if cs in by]
        elif source == 'unloved':
            # Favorites are never "unloved" — always excluded, regardless of tickboxes.
            excluded = manual.get_all_favorite_checksums()
            if no_name:
                excluded |= manual.get_all_checksums_with_named_face()
                excluded |= manual.get_all_photo_identity_checksums()
            if no_set:
                excluded |= manual.get_all_set_member_checksums()
            if no_tag:
                excluded |= manual.get_checksums_with_manual_tags()
            if no_category:
                excluded |= set().union(*manual.get_all_category_checksums().values() or [set()])
            eligible = [(fid, cs) for fid, cs in db.get_least_viewed_files(limit=5000)
                        if cs not in excluded]
            page = eligible[offset:offset + limit]
            by = {r['checksum']: r for r in db.get_files_by_checksums([cs for _f, cs in page])}
            rows = [(by[cs]['id'], by[cs]['path'], cs) for _f, cs in page if cs in by]
        else:
            raise HTTPException(status_code=400, detail=f'unknown feed source {source!r}')

        return {'items': _feed_items(rows), 'has_more': len(rows) >= limit}

    @app.get('/photo/{file_id}', response_class=HTMLResponse)
    def photo_page(request: Request, file_id: int):
        row = _file_or_404(file_id)
        checksum = row['checksum']
        # Count this as a view — the true "user opened this photo" signal (thumbs/grid
        # loads and cache-served /image requests don't reach here). Feeds the home
        # "Needs attention" least-viewed-first ordering.
        db.increment_view_count(file_id)
        # One tag list — a region (bbox) tag is a tag that also has a location, not a
        # separate species (see _photo_tags). Every tag-mutation endpoint returns this
        # same shape so the client re-render never disagrees with the page.
        tags = _photo_tags(checksum)
        all_tags = manual.list_all_tags()
        negated = manual.get_negated_labels(checksum)
        detected_classes = [c for c in db.get_detected_classes(file_id) if c not in negated]
        detection_bboxes = db.get_detection_bboxes(file_id)
        # Classes with exactly one detected box — only these are safe to reject as a
        # region hard-negative at that box (a multi-instance class's top-confidence box
        # might be a true positive, so its reject falls back to a whole-image negative).
        _det_counts = db.get_detection_class_counts(file_id)
        single_detections = [c for c in detected_classes if _det_counts.get(c, 0) == 1]
        faces = _combined_faces_for_file(file_id, checksum)
        whole_photo_identities = manual.get_identities_assigned_to_photo(checksum)
        file_info = dict(row)
        file_info['filename'] = os.path.basename(file_info['path'])
        file_info['tags'] = tags
        ext = os.path.splitext(file_info['path'])[1].lower()
        file_info['is_image'] = ext in IMAGE_EXTENSIONS
        file_info['is_video'] = ext in VIDEO_EXTENSIONS
        file_info['needs_transcode'] = ext in TRANSCODE_EXTENSIONS
        frame_count = 1
        if file_info['is_image']:
            abs_path = _live_abs_path(file_id, file_info['path'])
            if abs_path is not None:
                try:
                    frame_count = frames.get_frame_count(abs_path)
                except Exception:  # hook-allow: broad — unreadable file -> treat as single frame
                    frame_count = 1
        file_info['frame_count'] = frame_count
        # Frame capture applies to videos and multi-frame (animated) images.
        file_info['can_capture'] = file_info['is_video'] or (file_info['is_image'] and frame_count > 1)
        file_info['favorite'] = manual.get_file_favorite_count(checksum)
        file_info['title'] = manual.get_file_title(checksum)
        current_sets = [
            {'id': s['id'], 'name': s['name'], 'studio': s['studio'], 'favorite': s['favorite']}
            for s in manual.get_sets_for_file(checksum)
        ]
        _attach_set_people([current_sets])
        file_info['categories'] = resolve_categories_for_file(manual, db, file_id, checksum)
        file_info['locations'] = manual.get_locations_for_checksum(checksum)
        file_info['studios'] = manual.get_studios_for_checksum(checksum)
        all_categories = _all_categories_for_nav()
        # Age/gender estimates (experimental — see age_estimator.py) are shown inline
        # next to each face's name, not as a separate section, so merge them directly
        # into the same `faces` list the template already iterates over.
        age_by_ref = {r['face_ref']: r for r in manual.get_age_estimates_for_checksum(checksum)}
        for face in faces:
            est = age_by_ref.get(face['ref'])
            face['age'] = est['age'] if est else None
            face['gender'] = est['gender'] if est else None
        # Face-less named bodies get their own chip (body-only estimate, see
        # _bodies_for_age); age/gender stay None until estimated.
        body_ages = []
        for b in _bodies_for_age(checksum, faces):
            est = age_by_ref.get(b['ref'])
            body_ages.append({'ref': b['ref'], 'identity': b['identity'],
                              'age': est['age'] if est else None,
                              'gender': est['gender'] if est else None})
        # Manually-captured stills of this video (for the Frames pod), and — when this
        # file is itself a captured still — a link back to its source video.
        captured_frames = []
        if file_info['can_capture']:
            for cap in manual.get_frame_captures_for(checksum):
                rows = db.get_files_by_checksums([cap['child_checksum']])
                if rows:
                    captured_frames.append({'id': rows[0]['id'], 'time_ms': cap['time_ms']})
        parent_capture = None
        sibling_frames = []
        pc = manual.get_parent_capture(checksum)
        if pc:
            prows = db.get_files_by_checksums([pc['parent_checksum']])
            if prows:
                parent_capture = {'id': prows[0]['id'], 'time_ms': pc['time_ms'],
                                  'filename': os.path.basename(prows[0]['path'])}
            # This still's siblings — every captured still of the same source video, in
            # capture-time order — so ←/→ can hop between them (includes this one, so
            # the client can find its own position). Few per video; a handful of reads.
            for cap in manual.get_frame_captures_for(pc['parent_checksum']):
                srows = db.get_files_by_checksums([cap['child_checksum']])
                if srows:
                    sibling_frames.append({'id': srows[0]['id'], 'time_ms': cap['time_ms']})
        # Nearest offline city for this photo's EXIF GPS (labeled by the 'Match cities'
        # job / metadata extraction) — shown as a place NAME in File-info. None when
        # untagged or the cities table was never fetched.
        city = db.get_city(row['city_id']) if 'city_id' in row.keys() else None
        return templates.TemplateResponse(request, 'photo.html', {
            'file': file_info,
            'detected_classes': detected_classes,
            'detection_bboxes': detection_bboxes,
            'single_detections': single_detections,
            'faces': faces,
            'body_ages': body_ages,
            'whole_photo_identities': whole_photo_identities,
            'all_tags': all_tags,
            'all_categories': all_categories,
            'current_sets': current_sets,
            'captured_frames': captured_frames,
            'parent_capture': parent_capture,
            'sibling_frames': sibling_frames,
            'city': city,
        })

    def _identity_instances(name):
        """Every individual APPEARANCE of this identity, not just every unique
        photo: one entry per real detected face (faces table, identity=name,
        rejected=0), so a photo where this person has two separate faces in it
        (e.g. a before/after collage) yields TWO entries, each carrying its own
        face_ref and therefore its own independently correct age estimate (see
        get_ages_for_face_refs / _apply_instance_ages) — rather than being
        silently collapsed into one card with an averaged or arbitrary age.
        Plus one entry per whole-photo manual assignment (no bbox, so no
        "instance" concept — always at most one per checksum) that isn't
        already covered by a face instance for this identity on that same
        checksum, to avoid double-counting the same photo from both sources.

        Deliberately does NOT expand into every member of a set linked to this
        identity — being linked to a set (see get_sets_linked_to_identity/
        link_identity_to_set) is a fact about the SET, not a claim that this
        person is recognizable in every one of that set's photos, so it must
        not fan out into fake per-photo matches on /person/{name}'s photo grid
        or count. Sets linked this way are still shown on the page as their
        own single roster entry (see person_page's linked_sets/sets_by_id) —
        just not exploded into individual "photos of this person" cards.

        Shared by /person/{name} and its /api/person/{name}/photos pagination
        endpoint (so it runs on every page load and every scroll-triggered
        page fetch)."""
        instances = []
        seen_face_checksums = set()

        def _source_video(cs):
            """If `cs` is a captured video still, return its SOURCE video checksum
            (so a person's video appearance shows/links to the video, never the
            hidden frame still); otherwise return `cs` unchanged."""
            cap = manual.get_parent_capture(cs)
            if cap and db.get_file_by_checksum(cap['parent_checksum']) is not None:
                return cap['parent_checksum']
            return cs

        collapsed_videos = set()  # source videos already emitted from a still
        for face_id, checksum, _embedding in manual.get_faces_for_identity(name):
            vid_cs = _source_video(checksum)
            if vid_cs != checksum:
                # A captured video still: collapse to the source video, one card
                # per video (multiple frames of the same person → a single video
                # entry), carrying the first frame's face_ref for its age chip.
                if vid_cs in collapsed_videos:
                    continue
                collapsed_videos.add(vid_cs)
                instances.append({'checksum': vid_cs, 'face_ref': f'manual:{face_id}'})
                seen_face_checksums.add(vid_cs)
            else:
                instances.append({'checksum': checksum, 'face_ref': f'manual:{face_id}'})
                seen_face_checksums.add(checksum)
        for checksum in manual.get_photos_assigned_to_identity(name, limit=1000):
            if checksum not in seen_face_checksums:
                instances.append({'checksum': checksum, 'face_ref': None})
                seen_face_checksums.add(checksum)
        # Body-only appearances: a photo/video where this person was identified by
        # their body (no recognizable face), collapsed to its source video like faces
        # above and de-duped against checksums already covered by a face/whole-photo
        # instance, so a body label on a photo that also has their face doesn't count twice.
        for checksum in manual.get_photos_with_body_identity(name):
            vid_cs = _source_video(checksum)
            if vid_cs not in seen_face_checksums:
                instances.append({'checksum': vid_cs, 'face_ref': None})
                seen_face_checksums.add(vid_cs)
        linked_sets = manual.get_sets_linked_to_identity(name)
        return instances, linked_sets

    def _apply_instance_ages(cards, instances, name, ages_by_ref):
        """Overrides each card's own entry for `name` in its people list with
        THIS SPECIFIC face instance's own age/gender (see _identity_instances
        and get_ages_for_face_refs) — _enrich_rows' generic per-checksum people
        list can't distinguish between two of this identity's own faces on the
        same photo, so without this override a photo with e.g. a before/after
        pair of this person would show the same (averaged, or arbitrarily
        picked) age on both cards instead of each face's own real estimate.

        Also re-adds `name`'s entry if it's missing entirely: _enrich_rows'
        _people_not_in_sets step strips a person from a card's own people chip
        when they're already shown via one of the card's set chips (avoiding a
        duplicate on generic gallery/set pages) — but /person/{name}'s whole
        point is showing THIS identity's own per-photo appearance, so it must
        always be present here even when a set chip elsewhere on the card also
        happens to mention them.

        `cards` and `instances` must be the same length and order (the cards
        were built from rows constructed directly from these instances)."""
        for card, inst in zip(cards, instances):
            card['face_ref'] = inst['face_ref']
            est = ages_by_ref.get(inst['face_ref']) if inst['face_ref'] else None
            age = est['age'] if est else None
            gender = est['gender'] if est else None
            matched = False
            for p in card['people']:
                if p['name'].lower() == name.lower():
                    p['age'] = age
                    p['gender'] = gender
                    matched = True
            if not matched:
                card['people'].append({'name': name, 'age': age, 'gender': gender})

    @app.get('/search', response_class=HTMLResponse)
    def search_page(request: Request, q: str = '', tag: str = '', start: str = '',
                     face_ref: str = '', category: str = '', sort: str = 'added', order: str = 'desc',
                     lat: float = None, lon: float = None,
                     f: List[str] = Query([])):
        # Distance sort needs a target point; without one, fall back to the default.
        if sort == 'distance' and (lat is None or lon is None):
            sort = 'added'
        files = []
        message = ''
        all_tags = manual.list_all_tags()
        all_categories = _all_categories_for_nav()
        similar_unknown_faces = []
        similar_faces = []
        queue_label = 'Search'

        if f:
            # Multi-facet AND search from the search palette — each entry is
            # "type:value" (built by the palette's chip list); resolved via the same
            # per-chip checksum resolver the /sets page shares, so the two never drift apart.
            chips = []
            for part in f:
                chip_type, _, chip_value = part.partition(':')
                if chip_type and chip_value:
                    chips.append({'type': chip_type, 'value': chip_value})
            checksums = _intersect_chips(chips) or set()
            if not checksums:
                message = 'No files match this combination of filters.'
            else:
                file_rows = _sort_file_rows(db.get_files_by_checksums(list(checksums)), sort, order,
                                            target_lat=lat, target_lon=lon)
                rows = [(r['id'], r['path'], False, r['checksum']) for r in file_rows]
                files = _enrich_rows(rows, distances=_distance_map(file_rows, sort, lat, lon))
                if sort == 'age':
                    files = _sort_cards_by_age(files, order)
            queue_label = 'Search: ' + ' + '.join(f'{c["type"]}:{c["value"]}' for c in chips)

        if f:
            pass
        elif tag:
            checksums = manual.get_files_by_tag(tag, limit=200)
            file_rows = _sort_file_rows(db.get_files_by_checksums(checksums), sort, order,
                                        target_lat=lat, target_lon=lon)
            rows = [(r['id'], r['path'], False, r['checksum']) for r in file_rows]
            files = _enrich_rows(rows, distances=_distance_map(file_rows, sort, lat, lon))
            if sort == 'age':
                files = _sort_cards_by_age(files, order)
            queue_label = f'Tag: {tag}'

        elif category:
            queue_label = f'Category: {category}'
            cat_row = manual.find_category(category)
            if cat_row is None:
                message = f'No category named "{category}".'
            else:
                checksums = get_resolved_checksums_for_category(manual, db, cat_row['id'], cat_row['name'], limit=500)
                if not checksums:
                    message = f'No files resolved to category "{category}" yet.'
                else:
                    file_rows = _sort_file_rows(db.get_files_by_checksums(checksums), sort, order,
                                                target_lat=lat, target_lon=lon)
                    rows = [(r['id'], r['path'], False, r['checksum']) for r in file_rows]
                    files = _enrich_rows(rows, distances=_distance_map(file_rows, sort, lat, lon))
                    if sort == 'age':
                        files = _sort_cards_by_age(files, order)

        elif q:
            queue_label = f'Search: {q}'
            # YOLO-World object detection search, plus a filename/path substring
            # search — both kinds of matches are merged into one results grid.
            try:
                tokens = _parse_query(q)

                class_rows = db.search_by_classes(tokens, limit=50) if tokens else []
                path_rows = db.search_by_path_substring(q, limit=50)

                if not tokens and not path_rows:
                    message = 'No searchable terms found in query.'
                elif not class_rows and not path_rows:
                    message = 'No matches found — run <code>media index</code> to detect objects first.'
                else:
                    scores = {file_id: round(score, 4) for file_id, _path, score, _checksum in class_rows}
                    seen_ids = set()
                    rows = []
                    for file_id, path, _score, checksum in class_rows:
                        seen_ids.add(file_id)
                        rows.append((file_id, path, True, checksum))
                    for file_id, path, checksum in path_rows:
                        if file_id in seen_ids:
                            continue
                        seen_ids.add(file_id)
                        rows.append((file_id, path, False, checksum))
                    files = _enrich_rows(rows, scores=scores)
            except Exception as exc:  # hook-allow: broad — report any search failure to the UI
                message = f'Search error: {exc}'

        elif sort == 'distance':
            # A bare distance search (?sort=distance&lat=&lon= with no chip/tag/etc.)
            # has no base set to rank, so it used to render empty. Seed it with every
            # geotagged photo (pure EXIF GPS, so every row is distance-rankable —
            # unlike location:any, which would drag in manual-location files that have
            # no coords) and let _sort_file_rows order them by distance. The top guard
            # guarantees lat/lon are present here.
            checksums = db.get_geotagged_checksums()
            if not checksums:
                message = 'No geotagged photos found — run <code>media metadata</code> to read EXIF GPS first.'
            else:
                file_rows = _sort_file_rows(db.get_files_by_checksums(list(checksums)), sort, order,
                                            target_lat=lat, target_lon=lon)
                rows = [(r['id'], r['path'], False, r['checksum']) for r in file_rows]
                files = _enrich_rows(rows, distances=_distance_map(file_rows, sort, lat, lon))
            queue_label = 'Near here'

        # Results 'Group sets' (display only), every search mode: the grid is not paginated
        # (tag fetch capped at 200 above, chip/category/distance/q results are full lists),
        # so the whole ordered result list is grouped. The template renders BOTH variants and
        # the checkbox flips between them client-side; None = nothing to group.
        grouped_files = None
        if files:
            collapsed = _collapse_grid_cards(files)
            if any(c.get('kind') == 'set' for c in collapsed):
                grouped_files = collapsed

        return templates.TemplateResponse(request, 'search.html', {
            'files': files,
            'grouped_files': grouped_files,
            'q': q,
            'tag': tag,
            'start': start,
            'category': category,
            'f': f,
            'message': message,
            'all_tags': all_tags,
            'all_categories': all_categories,
            'similar_unknown_faces': similar_unknown_faces,
            'sort': sort,
            'order': order,
            'queue_label': queue_label,
            **(_classifier_ui_state(tag) if tag else {}),
        })

    @app.get('/person/{name}', response_class=HTMLResponse)
    def person_page(request: Request, name: str):
        """Per-person profile page: common tags across their photos, sets they
        appear in, and (via person.html's own JS + /api/person/{name}/photos)
        a lazily-paginated grid of their photos. Replaces the old /search?person=
        branch, which dumped an unpaginated grid mixed with generic
        bulk-select/add-to-set controls and manual set/photo assignment tools
        that belong on the set-detail and photo-detail pages instead."""
        canonical = manual.resolve_identity_name(name)
        if canonical != name:
            return RedirectResponse(url=f'/person/{quote(canonical)}')
        instances, linked_sets = _identity_instances(name)
        checksums = {inst['checksum'] for inst in instances}
        message = ''
        tags = []
        sets = []
        # "Friends": people who co-occur in this person's photos/videos, most-shared
        # first, each with a representative face crop to click through to.
        rep_ids = manual.get_representative_face_ids()
        friends = [
            {'name': fname, 'count': shared,
             'ref': f"manual:{rep_ids[fname]}" if fname in rep_ids else None}
            for fname, shared in manual.get_cooccurring_identities(name, limit=12)
        ]
        if not checksums:
            message = f'No files found with person "{name}" — run <code>media faces</code> to detect faces first.'
        else:
            tag_map = manual.list_tags_for_checksums(checksums)
            tag_counts = {}
            for labels in tag_map.values():
                for label in labels:
                    tag_counts[label] = tag_counts.get(label, 0) + 1
            tags = sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))

            # Sets: everything directly linked to this identity, plus any set
            # that actually contains one of their photos (covers sets a photo
            # was added to individually, without the identity ever being
            # explicitly linked to that set).
            sets_by_id = {s['id']: {'id': s['id'], 'name': s['name'], 'studio': s['studio']} for s in linked_sets}
            for lst in manual.get_sets_for_checksums(list(checksums)).values():
                for s in lst:
                    sets_by_id.setdefault(s['id'], s)
            sets = sorted(sets_by_id.values(), key=lambda s: s['name'].lower())
            _attach_set_people([sets])

        # Header avatar: the picked profile picture, else the same newest-confirmed
        # face the /faces grid falls back to.
        profile_id = manual.get_profile_face_id(name)
        own_face_ids = [int(inst['face_ref'].split(':', 1)[1]) for inst in instances
                        if (inst['face_ref'] or '').startswith('manual:')]
        avatar_id = profile_id or (max(own_face_ids) if own_face_ids else None)

        return templates.TemplateResponse(request, 'person.html', {
            'name': name,
            'avatar_ref': f'manual:{avatar_id}' if avatar_id else None,
            'profile_picked': profile_id is not None,
            'message': message,
            'tags': tags,
            'sets': sets,
            'friends': friends,
            'aliases': manual.get_aliases_for_identity(name),
            'total': len(instances),
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    def _person_photos_collapsed(name, instances, file_rows, ages_by_ref, offset, limit, sort, order):
        """Collapse-to-set view: photos in a set become one set card (positioned by
        this-person's-slice averages — avg age of the person in the set, avg first_seen
        of the person's photos in it); set-less photos stay as photo cards. All mixed
        into one grid, sorted together by the page's active sort, then paged."""
        checksums = list(file_rows.keys())
        sets_by_cs = manual.get_sets_for_checksums(checksums)  # {cs: [{id,name,studio}]}

        # Group the person's in-set photos by set; keep set-less ones as photo items.
        set_group = {}   # set_id -> {'name','studio','checksums': set()}
        photo_insts = []
        for inst in instances:
            here = sets_by_cs.get(inst['checksum'])
            if here:
                for s in here:
                    g = set_group.setdefault(s['id'], {'name': s['name'], 'studio': s['studio'], 'checksums': set()})
                    g['checksums'].add(inst['checksum'])
            else:
                photo_insts.append(inst)

        # Per-(set, this person) average age — for positioning the set card under 'age'.
        age_in_set = manual.get_average_ages_for_identities_in_sets(list(set_group.keys())) if set_group else {}

        items = []
        for inst in photo_insts:
            r = file_rows[inst['checksum']]
            est = ages_by_ref.get(inst['face_ref']) if inst['face_ref'] else None
            items.append({'kind': 'photo', 'inst': inst, 'added': r['first_seen'],
                          'modified': r['modified_time'] or 0, 'age': est['age'] if est else None})
        for sid, g in set_group.items():
            members = list(g['checksums'])
            added_vals = [file_rows[cs]['first_seen'] for cs in members if cs in file_rows]
            avg_added = sum(added_vals) / len(added_vals) if added_vals else 0
            est = age_in_set.get((sid, name))
            items.append({'kind': 'set', 'set_id': sid, 'name': g['name'], 'studio': g['studio'],
                          'members': members, 'added': avg_added, 'modified': avg_added,
                          'age': est.get('age') if est else None})

        if sort == 'age':
            with_age = [it for it in items if it['age'] is not None]
            without_age = [it for it in items if it['age'] is None]
            with_age.sort(key=lambda it: it['age'], reverse=(order != 'asc'))
            items = with_age + without_age
        else:
            key = 'modified' if sort == 'modified' else 'added'
            items.sort(key=lambda it: it[key], reverse=(order != 'asc'))

        total = len(items)
        page = items[offset:offset + limit]

        # Enrich the page's photo items (batched, order-preserving); build set cards.
        photo_page = [it for it in page if it['kind'] == 'photo']
        rows = [(file_rows[it['inst']['checksum']]['id'], file_rows[it['inst']['checksum']]['path'],
                 False, it['inst']['checksum']) for it in photo_page]
        enriched = _enrich_rows(rows)
        _apply_instance_ages(enriched, [it['inst'] for it in photo_page], name, ages_by_ref)
        estimated = manual.get_estimated_checksums([c['checksum'] for c in enriched])
        for c in enriched:
            c['kind'] = 'photo'
            c['has_age_estimate'] = c['checksum'] in estimated

        set_cards = {}
        set_dicts = []
        for idx, it in enumerate(page):
            if it['kind'] != 'set':
                continue
            thumb_cs = it['members'][0] if it['members'] else None
            sd = {'kind': 'set', 'id': it['set_id'], 'name': it['name'], 'studio': it['studio'],
                  'image_count': len(it['members']),
                  'thumb_id': file_rows[thumb_cs]['id'] if thumb_cs and thumb_cs in file_rows else None}
            set_cards[idx] = sd
            set_dicts.append(sd)
        _attach_set_people([set_dicts])  # adds 'people' roster (with per-set ages)

        cards = []
        ei = iter(enriched)
        for idx, it in enumerate(page):
            cards.append(set_cards[idx] if it['kind'] == 'set' else next(ei))
        return {'cards': cards, 'total': total, 'offset': offset, 'limit': limit}

    @app.get('/api/person/{name}/photos')
    def api_person_photos(name: str, offset: int = 0, limit: int = 20, sort: str = 'added',
                          order: str = 'desc', collapse: bool = False):
        """Paginated card feed backing person.html's infinite-scroll photo list.
        Built from per-face-instance appearances (see _identity_instances), not
        unique photos — a photo where this person has two separate detected
        faces (e.g. a before/after collage) yields two cards, one per face,
        each showing that face's own independently correct age estimate (see
        _apply_instance_ages) rather than a card averaging (or, worse, mixing
        in unrelated people sharing the same photo — the bug behind ages that
        looked like random noise when sorting, since the old implementation
        sorted by manual.get_average_ages_for_checksums, a photo-wide average
        across EVERY face on that checksum regardless of identity).
        'age' needs every instance's age resolved before sorting/slicing since
        the ordering spans the whole list, not just one page; other sorts only
        need the page actually being returned enriched."""
        instances, _ = _identity_instances(name)
        if not instances:
            return {'cards': [], 'total': 0, 'offset': offset, 'limit': limit}

        checksums = list({inst['checksum'] for inst in instances})
        file_rows = {r['checksum']: r for r in db.get_files_by_checksums(checksums)}
        instances = [inst for inst in instances if inst['checksum'] in file_rows]

        face_refs = {inst['face_ref'] for inst in instances if inst['face_ref']}
        ages_by_ref = manual.get_ages_for_face_refs(face_refs)

        if collapse:
            return _person_photos_collapsed(name, instances, file_rows, ages_by_ref, offset, limit, sort, order)

        if sort == 'age':
            def age_key(inst):
                est = ages_by_ref.get(inst['face_ref']) if inst['face_ref'] else None
                return est['age'] if est else None
            with_age = [i for i in instances if age_key(i) is not None]
            without_age = [i for i in instances if age_key(i) is None]
            with_age.sort(key=age_key, reverse=(order != 'asc'))
            instances = with_age + without_age
        else:
            def timestamp_key(inst):
                r = file_rows[inst['checksum']]
                return (r['modified_time'] or 0) if sort == 'modified' else r['first_seen']
            instances.sort(key=timestamp_key, reverse=(order != 'asc'))

        page_instances = instances[offset:offset + limit]
        rows = [
            (file_rows[inst['checksum']]['id'], file_rows[inst['checksum']]['path'], False, inst['checksum'])
            for inst in page_instances
        ]
        page_cards = _enrich_rows(rows)
        _apply_instance_ages(page_cards, page_instances, name, ages_by_ref)

        # Lets person.html's "estimate all" button skip photos already estimated on a
        # prior (possibly interrupted) run instead of redoing them — see
        # get_estimated_checksums.
        estimated = manual.get_estimated_checksums([c['checksum'] for c in page_cards])
        for c in page_cards:
            c['has_age_estimate'] = c['checksum'] in estimated
        return {'cards': page_cards, 'total': len(instances), 'offset': offset, 'limit': limit}

    @app.get('/api/person/{name}/shared-with/{other}')
    def api_person_shared_with(name: str, other: str):
        """File ids for the photos/videos that both `name` and `other` appear in —
        seeds the browsable watch-queue behind the "N together" link in /person's
        Friends strip. Shared checksums (see ManualDB.get_shared_checksums) are
        resolved to current file rows; any whose file is gone is skipped."""
        checksums = manual.get_shared_checksums(name, other)
        file_ids = [r['id'] for r in db.get_files_by_checksums(checksums)]
        return {'file_ids': file_ids, 'count': len(file_ids)}

    @app.get('/find_all_faces', response_class=HTMLResponse)
    def find_all_faces_page(request: Request):
        """Face group review: the biggest groups of mutually similar, still-unnamed
        faces, biggest first — name a whole group at once, dismiss it, or drop single
        faces from it first (see /api/face-groups/*)."""
        return templates.TemplateResponse(request, 'find_all_faces.html', {
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/find-person/{name}', response_class=HTMLResponse)
    def find_person_page(request: Request, name: str):
        """Person-scoped face-suggestion swipe stream — 'is this <name>?' cards
        ranked by embedding similarity to their confirmed faces, same
        /api/face-suggestions/next stream as /faces but scoped via the
        `identity` param (see _next_face_suggestions' identity_filter). Split
        out from /person/{name} (which is a static profile: tags/sets/photos)
        so that page stays fast and this one can own the swipe/undo/threshold
        UI without cluttering the profile. Reachable via the 🔍 icon next to
        the name on /person/{name}."""
        canonical = manual.resolve_identity_name(name)
        if canonical != name:
            return RedirectResponse(url=f'/find-person/{quote(canonical)}')
        return templates.TemplateResponse(request, 'find_person.html', {
            'name': name,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/find-person/{name}/body', response_class=HTMLResponse)
    def find_person_body_page(request: Request, name: str):
        """Find a person by BODY — the swipe sibling of /find-person/{name}, ranking
        the unlabeled body pool against this person's confirmed body crops (see
        _next_body_suggestions). Deliberately leaner than the face page: no rotate /
        rival / calibrate, because body similarity is a coarser signal and those tools
        are face-specific. `anchor_count` lets the template tell the user to label a
        body first when there's nothing to rank against."""
        canonical = manual.resolve_identity_name(name)
        if canonical != name:
            return RedirectResponse(url=f'/find-person/{quote(canonical)}/body')
        anchor_count = len(manual.get_body_embeddings_for_identity(name))
        return templates.TemplateResponse(request, 'find_person_body.html', {
            'name': name,
            'anchor_count': anchor_count,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    # ------------------------------------------------------------------
    # Person cleanup (anchor-based). The user picks clear anchor faces; every other
    # machine-assigned face of the person is scored against the anchors' centroid and
    # banded KEEP / UNCERTAIN / REMOVE (see person_cleanup.py). Faces a human set are
    # never candidates (person_cleanup.eligibility, re-checked in manual_db on write).
    # ------------------------------------------------------------------

    @app.get('/person/{name}/cleanup', response_class=HTMLResponse)
    def cleanup_person_page(request: Request, name: str):
        canonical = manual.resolve_identity_name(name)
        if canonical != name:
            return RedirectResponse(url=f'/person/{quote(canonical)}/cleanup')
        return templates.TemplateResponse(request, 'cleanup_person.html', {
            'name': name,
            'default_keep': person_cleanup.DEFAULT_KEEP,
            'default_remove': person_cleanup.DEFAULT_REMOVE,
            'anchor_max': ANCHOR_MAX,
            'trust_titles': person_cleanup.TRUST_TITLES, 'trust_labels': person_cleanup.TRUST_LABELS,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    def _cleanup_rows(name):
        """Every face row of the person, INCLUDING faces captured from video frames
        (captured stills and per-frame faces of animated files). They are scored, banded
        and removable like any face; the UI labels them via _cleanup_frame_info and links
        to the video, never to the hidden still."""
        return list(manual.get_identity_face_rows(name))

    def _fmt_ms(ms):
        s_ = int(ms or 0) // 1000
        return '%02d:%02d' % (s_ // 60, s_ % 60) if s_ < 3600 else '%d:%02d:%02d' % (s_ // 3600, s_ // 60 % 60, s_ % 60)

    def _cleanup_frame_info(rows):
        """{manual face id: info} for faces that come from a video frame; absent for
        ordinary photo faces. kind 'still' = a captured still (own file row, linked to
        its video via frame_captures); kind 'frame' = a face found on frame N of the
        file itself (faces.frame_index). `group` is the source video/file checksum:
        every frame face of one video shares it. `link_checksum` is what the UI links
        to (the video, never the still)."""
        times = {c: t for c, t in manual.conn.execute('SELECT child_checksum, time_ms FROM frame_captures')}
        parents = manual.get_all_frame_capture_parents()
        out = {}
        for r in rows:
            cs = r['checksum']
            if cs in parents:
                grp, ms = parents[cs], times.get(cs, 0)
                out[int(r['id'])] = {'kind': 'still', 'group': grp, 'time_ms': ms,
                                     'label': 'video frame ' + _fmt_ms(ms)}
            elif r['frame_index']:
                out[int(r['id'])] = {'kind': 'frame', 'group': cs, 'time_ms': None,
                                     'frame_index': int(r['frame_index']),
                                     'label': 'frame %d' % int(r['frame_index'])}
        vids = {}
        for info in out.values():
            if info['group'] not in vids:
                vr = db.get_file_by_checksum(info['group'])
                vids[info['group']] = (vr['id'], os.path.basename(vr['path'])) if vr else (None, None)
            info['video_file_id'], info['video_name'] = vids[info['group']]
        return out

    ANCHOR_MAX = 20   # best-N hand-set faces (by quality) used as the anchor set

    def _cleanup_quality(rows):
        """{manual face id: quality 0..1} from the media.db detector data."""
        meta = {}
        srcs = [int(r['source_face_id']) for r in rows if r['source_face_id'] is not None]
        for chunk in _chunked(srcs):
            q = ','.join('?' * len(chunk))
            for m in db.conn.execute(f'SELECT id, det_score, angle FROM faces WHERE id IN ({q})', chunk):
                meta[int(m['id'])] = (m['det_score'], m['angle'])
        out = {}
        for r in rows:
            det, angle = meta.get(int(r['source_face_id']) if r['source_face_id'] is not None else -1, (None, 0.0))
            out[int(r['id'])] = person_cleanup.quality_score(det, r['x2'] - r['x1'], r['y2'] - r['y1'], angle)
        return out

    def _cleanup_analysis(name, keep, remove, include_approved):
        """Score every cleanup candidate of `name` against its anchors. Pure read.

        Anchors = the person's hand-set (trust 3) faces, best ANCHOR_MAX by quality; if
        there are none, the swipe-approved (trust 2) ones; if none, the user must pick.
        Candidates = automatic faces (trust 1), plus approved faces (trust 2) that are not
        close to the anchors when `include_approved` (swipe-only: flagged `approved`)."""
        keep, remove = person_cleanup.clamp_thresholds(keep, remove)
        rows = _cleanup_rows(name)
        tier = {int(r['id']): person_cleanup.face_trust(r) for r in rows}
        quality = _cleanup_quality(rows)
        frame_info = _cleanup_frame_info(rows)
        source, pool = 'none', []
        for t, label in ((3, 'manual'), (2, 'approved')):
            pool = [r for r in rows if tier[int(r['id'])] == t
                    and person_cleanup.parse_embedding(r['embedding']) is not None]
            if pool:
                source = label
                break
        total_anchors = len(pool)
        pool.sort(key=lambda r: (-quality[int(r['id'])], int(r['id'])))
        pool = pool[:ANCHOR_MAX]
        anchor_vecs, anchor_used = [], []
        dim = None
        for r in pool:
            v = person_cleanup.parse_embedding(r['embedding'])
            if dim is None:
                dim = v.shape[0]
            if v.shape[0] == dim:
                anchor_vecs.append(v)
                anchor_used.append(int(r['id']))
        out = {
            'keep': keep, 'remove': remove, 'total_faces': len(rows),
            'anchor_ids': anchor_used, 'anchor_source': source, 'anchors_total': total_anchors,
            'anchors_stale': 0, 'protected': 0, 'approved_skipped': 0, 'missing_embedding': 0,
            'candidates': [], 'needs_anchor': not anchor_vecs,
        }
        if not anchor_vecs:
            return out
        centroid = person_cleanup.unit_centroid(anchor_vecs)
        if centroid is None:
            out['needs_anchor'] = True  # anchors cancel out: not a usable reference
            return out
        amat = np.stack(anchor_vecs)
        anchor_set = set(anchor_used)
        for r in rows:
            fid = int(r['id'])
            if fid in anchor_set:
                continue
            elig = person_cleanup.eligibility(r)
            if elig == 'protected':
                out['protected'] += 1
                continue
            if elig == 'approved' and not include_approved:
                out['approved_skipped'] += 1
                continue
            v = person_cleanup.parse_embedding(r['embedding'], dim)
            if v is None:
                out['missing_embedding'] += 1
                continue
            sims = amat.dot(v)
            score = float(centroid.dot(v))
            band = person_cleanup.band_for(score, keep, remove)
            if elig == 'approved' and band == 'keep':
                continue    # close to the anchors: nothing to review
            out['candidates'].append({
                'face_id': fid, 'ref': f'manual:{fid}', 'score': score,
                'max_anchor_score': float(sims.max()),
                'nearest_anchor_ref': f'manual:{anchor_used[int(sims.argmax())]}',
                'source_face_id': r['source_face_id'], 'checksum': r['checksum'],
                'approved': elig == 'approved',
                'frame': frame_info.get(fid),
                'link_checksum': frame_info[fid]['group'] if fid in frame_info else r['checksum'],
                # approved faces are only ever reviewed one by one: never in the bulk REMOVE band
                'band': 'uncertain' if (elig == 'approved') else band,
            })
        return out

    def _cleanup_file_ids(cands):
        out = {}
        for c in cands:
            cs = c['link_checksum']   # a captured still links to its VIDEO
            if cs not in out:
                row = db.get_file_by_checksum(cs)
                out[cs] = row['id'] if row else None
        return out

    def _frame_json(info):
        if not info:
            return None
        return {k: info.get(k) for k in ('kind', 'label', 'time_ms', 'frame_index', 'video_file_id', 'video_name', 'group')}

    @app.get('/api/people/{name}/cleanup/faces')
    def api_cleanup_faces(name: str, limit: int = 60, offset: int = 0):
        """The person's faces ranked by how clearly visible they are (detector
        confidence, box size, upright), best first - the anchor picker. `trust` is the
        tier (3 anchor, 2 approved, 1 auto); `locked` = a hand-set anchor that cannot be
        un-picked here."""
        name = manual.resolve_identity_name(name)
        rows = _cleanup_rows(name)
        quality = _cleanup_quality(rows)
        frame_info = _cleanup_frame_info(rows)
        picked = set(manual.get_cleanup_anchor_ids(name))
        items = []
        for r in rows:
            fid = int(r['id'])
            t = person_cleanup.face_trust(r)
            items.append({'face_id': fid, 'ref': f'manual:{fid}', 'quality': round(quality[fid], 3),
                          'width': round(r['x2'] - r['x1']), 'trust': t,
                          'is_anchor': t >= 3, 'picked': fid in picked, 'locked': t >= 3 and fid not in picked,
                          'checksum': frame_info[fid]['group'] if fid in frame_info else r['checksum'],
                          'frame': _frame_json(frame_info.get(fid)),
                          'kind': person_cleanup.eligibility(r)})
        items.sort(key=lambda i: (-i['quality'], i['face_id']))
        page = items[offset:offset + max(1, min(limit, 500))]
        for it in page:
            frow = db.get_file_by_checksum(it['checksum'])
            it['file_id'] = frow['id'] if frow else None
            del it['checksum']
        return {'faces': page, 'total': len(items),
                'anchor_refs': sorted(f"manual:{i['face_id']}" for i in items if i['is_anchor']),
                'locked_refs': sorted(f"manual:{i['face_id']}" for i in items if i['locked'])}

    @app.put('/api/people/{name}/cleanup/anchors')
    def api_cleanup_set_anchors(name: str, body: CleanupAnchorsBody):
        """Set which faces the user picks as anchors. Picking confirms a face by hand
        (promotes it to trust 3); un-picking puts it back to the tier it had. Faces set by
        hand before are anchors anyway and are not changed."""
        name = manual.resolve_identity_name(name)
        ids = []
        for ref in body.refs:
            kind, raw = _parse_face_ref(ref)
            if kind != 'manual':
                raise HTTPException(status_code=400, detail='anchors must be manual:<id> refs')
            ids.append(raw)
        mine = {int(r['id']) for r in _cleanup_rows(name)}
        if not set(ids) <= mine:
            raise HTTPException(status_code=400, detail="some faces aren't this person's")
        res = manual.set_cleanup_anchors(name, ids)
        return {'ok': True, 'anchor_refs': [f'manual:{i}' for i in res['picked']],
                'demoted_refs': [f'manual:{i}' for i in res['demoted']]}

    @app.get('/api/people/{name}/cleanup/preview')
    def api_cleanup_preview(name: str, keep: float = person_cleanup.DEFAULT_KEEP,
                            remove: float = person_cleanup.DEFAULT_REMOVE,
                            include_approved: bool = False, limit: int = 120):
        """Dry run: band counts, score histogram and the lowest-scoring REMOVE faces.
        Writes nothing."""
        name = manual.resolve_identity_name(name)
        a = _cleanup_analysis(name, keep, remove, include_approved)
        cands = a['candidates']
        bands = {b: [c for c in cands if c['band'] == b and not c['approved']] for b in ('keep', 'uncertain', 'remove')}
        approved = [c for c in cands if c['approved']]
        sample = sorted(bands['remove'], key=lambda c: c['score'])[:max(0, min(limit, 500))]
        fids = _cleanup_file_ids(sample)
        # REMOVE-band frame faces grouped by source video (many consecutive frames of one
        # video give dozens of near-identical faces).
        groups = {}
        for c in bands['remove']:
            if c['frame']:
                g = groups.setdefault(c['frame']['group'], {'video_file_id': c['frame']['video_file_id'],
                                                           'video_name': c['frame']['video_name'], 'count': 0})
                g['count'] += 1
        remove_groups = sorted(groups.values(), key=lambda g: -g['count'])[:100]
        last = manual.get_last_cleanup_batch(name)
        last_info = None
        if last is not None:
            last_info = {'id': last['id'], 'created_at': last['created_at'],
                         'count': manual.conn.execute('SELECT COUNT(*) FROM person_cleanup_items WHERE batch_id = ?',
                                                      (last['id'],)).fetchone()[0]}
        return {
            'needs_anchor': a['needs_anchor'], 'anchor_refs': [f'manual:{i}' for i in a['anchor_ids']],
            'anchor_source': a['anchor_source'], 'anchors_total': a['anchors_total'], 'anchors_used': len(a['anchor_ids']),
            'anchors_stale': a['anchors_stale'],
            'keep': a['keep'], 'remove': a['remove'],
            'defaults': {'keep': person_cleanup.DEFAULT_KEEP, 'remove': person_cleanup.DEFAULT_REMOVE},
            'counts': {'total_faces': a['total_faces'], 'candidates': len(cands) - len(approved),
                       'keep': len(bands['keep']), 'uncertain': len(bands['uncertain']),
                       'remove': len(bands['remove']), 'protected': a['protected'],
                       'approved_skipped': a['approved_skipped'], 'approved_far': len(approved),
                       'missing_embedding': a['missing_embedding'],
                       'frame_faces': sum(1 for c in cands if c['frame'] and not c['approved']),
                       'frame_remove': sum(g['count'] for g in groups.values())},
            'remove_groups': remove_groups,
            'histogram': person_cleanup.histogram([c['score'] for c in cands if not c['approved']]),
            'remove_sample': [{'ref': c['ref'], 'file_id': fids.get(c['link_checksum']), 'score': round(c['score'], 3),
                               'frame': _frame_json(c['frame'])} for c in sample],
            'last_batch': last_info,
        }

    @app.post('/api/people/{name}/cleanup/apply')
    def api_cleanup_apply(name: str, body: CleanupApplyBody):
        """Remove the REMOVE band: un-assign from this person (back to the unknown pool)
        and write the per-identity negative. The set is recomputed server-side; only
        automatic faces (trust 1) can be removed in bulk (re-checked in manual_db)."""
        if not body.confirm:
            raise HTTPException(status_code=400, detail='confirm required')
        name = manual.resolve_identity_name(name)
        a = _cleanup_analysis(name, body.keep, body.remove, False)
        if a['needs_anchor']:
            raise HTTPException(status_code=400, detail='pick at least one anchor face first')
        ids = [c['face_id'] for c in a['candidates'] if c['band'] == 'remove' and not c['approved']]
        if body.expected_remove is not None and body.expected_remove != len(ids):
            raise HTTPException(status_code=409, detail=f'{len(ids)} faces would be removed now, not {body.expected_remove}; '
                                                       'review the preview again')
        res = manual.cleanup_remove_faces(name, ids, kind='bulk', protect_ids=a['anchor_ids'],
                                          params={'keep': a['keep'], 'remove': a['remove'],
                                                  'anchors': a['anchor_ids']})
        if res['removed']:
            db.mark_faces_handled([r['source_face_id'] for r in res['removed']], 0)
        return {'ok': True, 'batch_id': res['batch_id'], 'removed': len(res['removed']), 'skipped': res['skipped']}

    @app.post('/api/people/{name}/cleanup/undo')
    def api_cleanup_undo(name: str):
        """Undo the most recent not-yet-undone bulk cleanup of this person."""
        name = manual.resolve_identity_name(name)
        last = manual.get_last_cleanup_batch(name)
        if last is None:
            raise HTTPException(status_code=404, detail='nothing to undo')
        res = manual.undo_cleanup_batch(last['id'])
        if res is None:
            raise HTTPException(status_code=404, detail='nothing to undo')
        srcs = [r['source_face_id'] for r in res['restored'] if r['source_face_id'] is not None]
        if srcs:
            db.mark_faces_handled(srcs, 1)
        return {'ok': True, 'restored': len(res['restored']), 'skipped': res['skipped']}

    @app.post('/api/people/{name}/cleanup/uncertain')
    def api_cleanup_uncertain(name: str, body: SwipeExcludeBody, keep: float = person_cleanup.DEFAULT_KEEP,
                              remove: float = person_cleanup.DEFAULT_REMOVE, include_approved: bool = False,
                              count: int = 10):
        """Swipe feed: the UNCERTAIN band (most uncertain, score nearest the middle of
        the band, first) plus - only when `include_approved` - previously approved faces
        that look far from the anchors (flagged `approved`)."""
        name = manual.resolve_identity_name(name)
        a = _cleanup_analysis(name, keep, remove, include_approved)
        exclude = set(body.exclude)
        mid = (a['keep'] + a['remove']) / 2.0
        pool = [c for c in a['candidates'] if c['band'] == 'uncertain']
        cands = sorted((c for c in pool if c['ref'] not in exclude),
                       key=lambda c: abs(c['score'] - mid))[:max(1, min(count, 100))]
        fids = _cleanup_file_ids(cands)
        group_n = {}
        for c in pool:
            if c['frame']:
                group_n[c['frame']['group']] = group_n.get(c['frame']['group'], 0) + 1
        cards = [{'ref': c['ref'], 'file_id': fids[c['link_checksum']], 'score': round(c['score'], 3),
                  'anchor_ref': c['nearest_anchor_ref'], 'face_id': c['face_id'], 'approved': c['approved'],
                  'frame': _frame_json(c['frame']),
                  'group_count': group_n.get(c['frame']['group'], 0) if c['frame'] else 0}
                 for c in cands if fids.get(c['link_checksum']) is not None]
        return {'cards': _attach_file_meta(cards), 'remaining': len(pool)}

    @app.post('/api/people/{name}/cleanup/decide')
    def api_cleanup_decide(name: str, body: CleanupDecideBody):
        """One swipe: 'keep' (sticky: the face becomes swipe-approved, trust 2) or
        'remove' (un-assign + negative). Hand-set faces (trust 3) are refused; approved
        faces only with include_approved."""
        name = manual.resolve_identity_name(name)
        if body.action not in ('keep', 'remove'):
            raise HTTPException(status_code=400, detail="action must be 'keep' or 'remove'")
        kind, raw = _parse_face_ref(body.ref)
        if kind != 'manual':
            raise HTTPException(status_code=400, detail='manual:<id> ref required')
        ids = [raw]
        if body.group:
            # Explicit "apply to all N frames from this video": every OTHER currently
            # uncertain candidate of the same source video. Recomputed server-side;
            # eligibility is re-checked per face in manual_db, so hand-set faces can
            # never ride along.
            a = _cleanup_analysis(name, body.keep, body.remove, body.include_approved)
            me = next((c for c in a['candidates'] if c['face_id'] == raw), None)
            if me is not None and me['frame']:
                ids += [c['face_id'] for c in a['candidates']
                        if c['band'] == 'uncertain' and c['frame'] and c['face_id'] != raw
                        and c['frame']['group'] == me['frame']['group']]
        if body.action == 'remove':
            res = manual.cleanup_remove_faces(name, ids, include_approved=body.include_approved, kind='swipe_remove')
            if res['removed']:
                db.mark_faces_handled([r['source_face_id'] for r in res['removed']], 0)
            return {'ok': bool(res['removed']), 'skipped': res['skipped'], 'applied': len(res['removed'])}
        res = manual.cleanup_keep_faces(name, ids, include_approved=body.include_approved)
        return {'ok': bool(res['kept']), 'skipped': res['skipped'], 'applied': len(res['kept'])}

    @app.delete('/api/people/{name}/cleanup/decide/{face_id}')
    def api_cleanup_undo_decide(name: str, face_id: int):
        """Undo the latest swipe decision on this face (Ctrl+Z in the swipe stack)."""
        name = manual.resolve_identity_name(name)
        batch = manual.get_last_swipe_batch_for_face(name, face_id)
        if batch is None:
            raise HTTPException(status_code=404, detail='no swipe decision to undo')
        res = manual.undo_cleanup_batch(batch['id'])
        if res is None:
            raise HTTPException(status_code=404, detail='no swipe decision to undo')
        if batch['kind'] == 'swipe_remove':
            srcs = [r['source_face_id'] for r in res['restored'] if r['source_face_id'] is not None]
            if srcs:
                db.mark_faces_handled(srcs, 1)
        return {'ok': True, 'restored': len(res['restored']), 'skipped': res['skipped']}


    @app.get('/person/{name}/split', response_class=HTMLResponse)
    def split_person_page(request: Request, name: str, with_: str = Query('', alias='with')):
        """'Split' review: walks every real face currently assigned to `name`
        and lets the user confirm it's really them (↑, no-op) or move it to
        `with_` instead (↓, single reassign call) — see _next_split_candidates.
        Fixes the case where a batch of one person's photos got incorrectly
        assigned to another. Reachable via the ✂️ icon on /person/{name}."""
        canonical = manual.resolve_identity_name(name)
        if canonical != name:
            return RedirectResponse(url=f'/person/{quote(canonical)}/split?with={quote(with_)}')
        other = manual.resolve_identity_name(with_)
        known_identities = {n for n, _count in manual.get_all_identities()}
        error = None
        if not other:
            error = 'Pick a person to split against.'
        elif other.lower() == name.lower():
            error = f'Pick someone other than "{name}" to split against.'
        elif other not in known_identities:
            error = f'"{other}" isn\'t a known person yet.'
        return templates.TemplateResponse(request, 'split_person.html', {
            'name': name,
            'other': other,
            'error': error,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    def _next_split_candidates(name, other, exclude_refs, count):
        """Ranks `name`'s currently-assigned real faces by resemblance to
        `other`'s confirmed embeddings, best match first — the faces most
        likely to actually be `other` surface first, directly serving the
        "a batch of Joe's photos got tagged as Steve" case. Falls back to
        input order if `other` has no confirmed faces yet (nothing to rank
        against). Mirrors _next_face_suggestions' identity_filter branch."""
        other_embeddings = manual.get_embeddings_for_identity(other)
        faces = manual.get_faces_for_identity(name)
        matrix = (np.stack([np.frombuffer(e, dtype=np.float32) for e in other_embeddings])
                  if other_embeddings else None)
        candidates = []  # (score, ref, file_id)
        for face_id, checksum, emb_bytes in faces:
            ref = f'manual:{face_id}'
            if ref in exclude_refs:
                continue
            file_row = db.get_file_by_checksum(checksum)
            if file_row is None:
                continue
            if matrix is not None and emb_bytes:
                score = float(matrix.dot(np.frombuffer(emb_bytes, dtype=np.float32)).max())
            else:
                score = 0.0
            candidates.append((score, ref, file_row['id']))
        candidates.sort(key=lambda c: -c[0])
        return _attach_file_meta([
            {'ref': ref, 'file_id': file_id, 'score': round(score, 3)}
            for score, ref, file_id in candidates[:count]
        ])

    @app.post('/api/person/{name}/split-candidates')
    def api_split_candidates(name: str, body: SwipeExcludeBody, with_: str = Query(..., alias='with'), count: int = 10):
        exclude_refs = set(body.exclude)
        return {'cards': _next_split_candidates(name, with_, exclude_refs, count)}

    @app.get('/api/person/{name}/faces')
    def api_person_faces(name: str):
        """This person's own confirmed faces as selectable refs+crops — the picker the
        person page's face picker (profile picture) uses."""
        canonical = manual.resolve_identity_name(name)
        out = []
        trusts = {int(r['id']): person_cleanup.face_trust(r) for r in manual.get_identity_face_rows(canonical)}
        for face_id, checksum, _emb in manual.get_faces_for_identity(canonical):
            frow = db.get_file_by_checksum(checksum)
            out.append({'ref': f'manual:{face_id}', 'file_id': (frow['id'] if frow else None),
                        'trust': trusts.get(face_id, 1)})
        profile_id = manual.get_profile_face_id(canonical)
        return {'faces': out, 'profile_ref': f'manual:{profile_id}' if profile_id else None}

    @app.put('/api/person/{name}/profile-face')
    def api_set_profile_face(name: str, body: ProfileFaceBody):
        """Pick which of this person's faces is their profile picture — the crop shown
        for them on /faces, in friend lists, identity pickers and name suggestions."""
        canonical = manual.resolve_identity_name(name)
        kind, raw = _parse_face_ref(body.ref)
        if kind != 'manual' or not manual.set_profile_face(canonical, int(raw)):
            raise HTTPException(status_code=400, detail=f'Not one of {canonical}\'s confirmed faces')
        return {'ok': True, 'profile_ref': body.ref}

    @app.delete('/api/person/{name}/profile-face')
    def api_clear_profile_face(name: str):
        """Back to the automatic profile picture."""
        manual.clear_profile_face(manual.resolve_identity_name(name))
        return {'ok': True, 'profile_ref': None}

    @app.get('/similar/{file_id}', response_class=HTMLResponse)
    def similar_page(request: Request, file_id: int, model: str = 'siglip'):
        row = _file_or_404(file_id)
        if model not in ('siglip', 'dino'):
            model = 'siglip'   # also covers the removed legacy 'clip' view
        filename = os.path.basename(row['path'])
        files = []
        message = ''
        no_embedding = False
        source_is_video = os.path.splitext(row['path'])[1].lower() in VIDEO_EXTENSIONS
        all_tags = manual.list_all_tags()

        try:
            d = _similar_in_space(model, file_id, 20)
            files = d['cards']
            # No embedding yet -> the template offers "embed now" instead of a dead-end message.
            no_embedding = bool(d.get('no_embedding'))
        except HTTPException as exc:
            message = html.escape(str(exc.detail))  # template renders message |safe
        except Exception as exc:  # hook-allow: broad -- report any search failure to the UI
            message = html.escape(f'Similarity search error: {exc}')

        # 'Group sets' (display only): the 20 results are one full ranked list, grouped whole.
        grouped_files = None
        if files:
            collapsed = _collapse_grid_cards(files)
            if any(c.get('kind') == 'set' for c in collapsed):
                grouped_files = collapsed

        return templates.TemplateResponse(request, 'similar.html', {
            'source_file': dict(row),
            'source_filename': filename,
            'source_id': file_id,
            'files': files,
            'grouped_files': grouped_files,
            'message': message,
            'no_embedding': no_embedding,
            'model': model,
            'source_is_video': source_is_video,
            'all_tags': all_tags,
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/api/files/{file_id}/similar')
    def api_similar_files(file_id: int, limit: int = 50, model: str = 'siglip', base_filter: str = ''):
        """Whole-image similarity as JSON: file_ids ranked most-similar first (SigLIP 2 by
        default; ?model=dino for visual similarity).
        Lets the photo page's "distance" quick-action open the matches straight
        into the browsable watch-queue (same UX as find-by-face) instead of the
        /similar/{id} results page. Uses the cached embeddings matrix + a
        GIL-free argpartition top-K. Captured video stills are folded into their
        source video (never listed on their own)."""
        _file_or_404(file_id)
        if model == 'clip':
            raise HTTPException(status_code=400, detail=(
                'The CLIP model has been removed -- use model=siglip (SigLIP 2) or model=dino (DINOv2).'))
        if model not in ('siglip', 'dino'):
            raise HTTPException(status_code=400, detail=f'Unknown model {model!r}')
        return _similar_in_space(model, file_id, limit, base_filter)

    # Instance-level region search (region_index.py): DINOv2 windows + RootSIFT/MAGSAC.
    # Same offload shape as find-by-pattern — worker first, local fallback.
    def _region_index_payload(image_bytes, name):
        """(windows int8, sift pts f16, sift desc u8) for an image, or None if undecodable."""
        wc = _worker_client
        if wc is not None and wc.is_configured():
            try:
                return wc.region_index(image_bytes, region_index.ALGO_TAG, region_index.DIM, name)
            except Exception as exc:  # hook-allow: broad — remote worker can fail any way; fall back/report
                errors.log('region-index', f'worker unavailable, computing locally: {exc}')
        pil = region_index.load_pil(image_bytes)
        return None if pil is None else region_index.describe_image(pil)

    def _region_query_vectors(image_bytes, pil, box, name='<query>'):
        """float32 (3, DIM) DINO query vectors for the drawn box — worker first, local fallback."""
        wc = _worker_client
        if wc is not None and wc.is_configured():
            try:
                return wc.region_query(image_bytes, box, region_index.ALGO_TAG, name)
            except Exception as exc:  # hook-allow: broad — remote worker can fail any way; fall back/report
                errors.log('region-search', f'worker unavailable, computing locally: {exc}')
        return region_index.describe_query(pil, box)

    def _region_pending_files():
        from media_manager.formats import IMAGE_EXTENSIONS as SUPPORTED_EXTENSIONS
        return [(fid, rel) for fid, rel in db.get_unregion_indexed_files(region_index.ALGO_TAG)
                if os.path.splitext(rel)[1].lower() in SUPPORTED_EXTENSIONS]

    def _process_region_index(candidates, on_progress, should_stop=_never):
        """Region-index each (fid, abs_path) — the per-file loop shared by the /bulk job
        and the folder ML job. on_progress(done, failed) after each file, should_stop()
        before each. Returns (done, failed)."""
        done = failed = 0
        for fid, abs_path in candidates:
            if should_stop():
                break
            try:
                with open(abs_path, 'rb') as f:
                    image_bytes = f.read()
                payload = _region_index_payload(image_bytes, os.path.basename(abs_path))
                if payload is None:
                    _mark_decode_failure(fid, abs_path, 'could not decode image (region-index)')
                    failed += 1
                else:
                    db.insert_region_index(fid, *payload, region_index.ALGO_TAG)
            except Exception as exc:  # hook-allow: broad — per-item; one bad file must not sink the batch
                errors.log(abs_path, f'region-index: {exc}')
                failed += 1
            done += 1
            on_progress(done, failed)
        return done, failed

    @app.post('/api/region-index/start')
    def api_region_index_start(include_trashed: bool = False):
        """Build the instance-level region index: 35 int8 DINOv2 window descriptors + ~300
        RootSIFT features per image (the worker computes them; local fallback). Only files
        lacking the CURRENT algo are processed, so an ALGO_TAG bump re-indexes the library."""
        if region_index_job['running']:
            return {'started': False, 'message': 'Region matching index already running.'}
        candidates = _drop_trashed([
            (fid, os.path.join(data_root, rel)) for fid, rel in _region_pending_files()
        ], include_trashed)
        region_index_job.update(running=True, done=0, total=len(candidates), error=None,
                                cancel_requested=False)
        if (busy := _folder_ml_holds('region', region_index_job)):
            return {'started': False, 'message': busy}

        def _run():
            try:
                _process_region_index(candidates, lambda d, _f: region_index_job.update(done=d),
                                      should_stop=_cancel_check(region_index_job))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                region_index_job['error'] = compute.job_error_text(exc)
            finally:
                region_index_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': region_index_job['total']}

    @app.get('/api/region-index/status')
    def api_region_index_status():
        return {
            'running': region_index_job['running'],
            'done': region_index_job['done'],
            'total': region_index_job['total'],
            'error': region_index_job['error'],
            'pending': len(_region_pending_files()),
        }

    @app.post('/api/files/{file_id}/region-search')
    def api_region_search(file_id: int, body: RegionSearchBody, limit: int = 50):
        """'Search by region'. Instance-level: DINOv2 windows prefilter the library, then RootSIFT +
        MAGSAC homography verifies the top candidates against the drawn box (mode 'instance').
        Needs the region matching index (bulk -> Index region matching); while it is empty this
        answers 409 with that instruction (there is no semantic fallback). Opens matches in the
        watch-queue."""
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None or not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='Image file not found on disk')
        x1, y1, x2, y2 = [float(v) for v in body.bbox]
        if x2 - x1 < 2 or y2 - y1 < 2:
            raise HTTPException(status_code=400, detail='Region too small.')
        upright = open_upright_rgb(abs_path)  # box is in the EXIF-rotated frame
        if db.count_region_indexed(region_index.ALGO_TAG) == 0:
            raise HTTPException(status_code=409, detail=(
                'The region matching index is empty -- build it first: open Bulk and run '
                '"Index region matching", then search again.'))
        with open(abs_path, 'rb') as f:
            image_bytes = f.read()
        q = _region_query_vectors(image_bytes, upright, [x1, y1, x2, y2])
        qp, qd = region_index.query_sift(upright, [x1, y1, x2, y2])
        scored_fids, scored = [], []
        for file_ids, counts, matrix in db.iter_region_windows(region_index.ALGO_TAG, region_index.DIM):
            scored_fids.append(file_ids)
            scored.append(region_index.score_windows(matrix, counts, q))
        if not scored_fids:
            return {'mode': 'instance', 'results': []}
        fids, scores = np.concatenate(scored_fids), np.concatenate(scored)
        scores[fids == file_id] = -2.0   # never match the query photo itself
        fused, inliers = region_index.rerank(fids, scores, qp, qd, db.get_region_sift)
        order = top_k_indices(fused, min(len(fused), _search_pool(max(1, limit), body.base_filter) + 1))
        results = [{'file_id': int(fids[i]), 'score': round(float(fused[i]), 4),
                    'inliers': inliers.get(int(fids[i]), 0)}
                   for i in order if int(fids[i]) != file_id and scores[i] > -1.0]
        return {'mode': 'instance', 'results': _apply_base_filter(results, body.base_filter, limit)}

    # ------------------------------------------------------------------
    # Find-by-pattern: native-scale deep texture windows (see pattern_deep.py). The WORKER
    # does the compute (like the face offloads); the web only orchestrates + stores.
    # Falls back to local compute when the worker is unavailable or stale (surfaced in the
    # error log, per no-silent-failures).
    # ------------------------------------------------------------------
    def _pattern_index_windows(image_bytes, name):
        """int8 (n, DIM) window descriptors for an image — worker first, local fallback.
        Returns None (not an empty array) when the image can't be decoded at all, so the
        caller can mark it damaged; (0, DIM) means decoded-but-too-small."""
        wc = _worker_client
        if wc is not None and wc.is_configured():
            try:
                return wc.pattern_deep_index(image_bytes, pattern_deep.ALGO_TAG, pattern_deep.DIM, name)
            except Exception as exc:  # hook-allow: broad — remote worker can fail any way; fall back/report
                errors.log('pattern-index', f'worker unavailable, computing locally: {exc}')
        rgb = pattern_deep.load_rgb(image_bytes)
        return None if rgb is None else pattern_deep.describe_image(rgb)

    def _pattern_query_vectors(image_bytes, box, name='<query>'):
        """float32 (S, DIM) query vectors for one region — worker first, local fallback."""
        wc = _worker_client
        if wc is not None and wc.is_configured():
            try:
                return wc.pattern_deep_query(image_bytes, box, pattern_deep.ALGO_TAG, name)
            except Exception as exc:  # hook-allow: broad — remote worker can fail any way; fall back/report
                errors.log('pattern-search', f'worker unavailable, computing locally: {exc}')
        rgb = pattern_deep.load_rgb(image_bytes)
        return None if rgb is None else pattern_deep.describe_query(rgb, box)

    def _pattern_pending_files():
        """Image files with no current-algo pattern index (an ALGO_TAG bump re-queues all)."""
        from media_manager.formats import IMAGE_EXTENSIONS as SUPPORTED_EXTENSIONS
        return [(fid, rel) for fid, rel in db.get_unpattern_indexed_files(pattern_deep.ALGO_TAG)
                if os.path.splitext(rel)[1].lower() in SUPPORTED_EXTENSIONS]

    def _process_pattern_index(candidates, on_progress, should_stop=_never):
        """Pattern-index each (fid, abs_path) — the per-file loop shared by the /bulk job
        and the folder ML job. Same hooks/return as _process_region_index."""
        done = failed = 0
        for fid, abs_path in candidates:
            if should_stop():
                break
            try:
                with open(abs_path, 'rb') as f:
                    image_bytes = f.read()
                windows = _pattern_index_windows(image_bytes, os.path.basename(abs_path))
                if windows is None:
                    _mark_decode_failure(fid, abs_path, 'could not decode image (pattern-index)')
                    failed += 1
                else:
                    db.insert_pattern_windows(fid, windows, pattern_deep.ALGO_TAG)
            except Exception as exc:  # hook-allow: broad — per-item; one bad file must not sink the batch
                errors.log(abs_path, f'pattern-index: {exc}')
                failed += 1
            done += 1
            on_progress(done, failed)
        return done, failed

    @app.post('/api/pattern-index/start')
    def api_pattern_index_start(include_trashed: bool = False):
        """Build the find-by-pattern index: ~250 int8 deep-texture window descriptors per
        image. The worker computes them (web sends the image bytes); falls back to local
        compute if the worker is down. Only files lacking the CURRENT algo are processed,
        so a new ALGO_TAG re-indexes the library."""
        if pattern_index_job['running']:
            return {'started': False, 'message': 'Pattern indexing already running.'}
        candidates = _drop_trashed([
            (fid, os.path.join(data_root, rel)) for fid, rel in _pattern_pending_files()
        ], include_trashed)
        pattern_index_job.update(running=True, done=0, total=len(candidates), error=None,
                                 cancel_requested=False)
        if (busy := _folder_ml_holds('pattern', pattern_index_job)):
            return {'started': False, 'message': busy}

        def _run():
            try:
                _process_pattern_index(candidates, lambda d, _f: pattern_index_job.update(done=d),
                                       should_stop=_cancel_check(pattern_index_job))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                pattern_index_job['error'] = compute.job_error_text(exc)
            finally:
                pattern_index_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': pattern_index_job['total']}

    @app.get('/api/pattern-index/status')
    def api_pattern_index_status():
        return {
            'running': pattern_index_job['running'],
            'done': pattern_index_job['done'],
            'total': pattern_index_job['total'],
            'error': pattern_index_job['error'],
            'pending': len(_pattern_pending_files()),
        }

    # ---- Find-by-pattern, DINOv2-L cells (pattern_dino.py): the ALTERNATIVE, selectable algorithm.
    # Same job shape/diagnostics as the SigLIP+DINO embedding job (chunked, the DB write-back of
    # chunk N overlaps the worker's chunk N+1 on a writer thread, ONE commit per chunk), but a
    # separate pass: it needs the 448 px dense forward, the embedding pass is a 224 px CLS-only one.
    PATTERN_DINO_CHUNK = max(1, int(os.environ.get('MEDIA_PATTERN_DINO_CHUNK', 256)))
    PATTERN_DINO_TABLE = 'pattern_dino_cells'

    def _pattern_dino_pending_files():
        """Image files with no current-algo DINO-cell index (a refit / ALGO_BASE bump re-queues all)."""
        return [(fid, rel) for fid, rel in db.get_unpattern_indexed_files(
            pattern_dino.algo_tag(), table=PATTERN_DINO_TABLE)
            if os.path.splitext(rel)[1].lower() in IMAGE_EXTENSIONS]

    def _run_pattern_dino_index(candidates, job, on_progress=None, should_stop=_never):
        """Index `candidates` [(file_id, rel_path)] with DINOv2-L cells and write them back.
        `job` (shaped like pattern_dino_job) gets live done/failed/img_per_sec/eta_seconds/
        gpu_busy_pct/db_write_pct/decode_threads_avg; should_stop() is checked between chunks
        (embedded chunks are still written). Per-file failures are logged and counted. Returns
        (done, failed); raises the first transport / GPU / writer error after the writer drained."""
        import queue as _queue
        algo = pattern_dino.algo_tag()
        t0 = time.time()
        st = {'done': 0, 'failed': 0, 'db_s': 0.0, 'gpu_s': 0.0, 'decode_s': 0.0, 't_prev': t0, 'ema': None}
        lock = threading.Lock()
        wq = _queue.Queue(maxsize=2)   # embedding runs at most 2 chunks ahead of the DB
        werr = []

        def _store(item):
            rows, n_chunk, failed, timing = item
            t_db = time.perf_counter()
            try:
                db.insert_pattern_windows_batch([(fid, arr) for fid, arr, _ in rows], algo,
                                                table=PATTERN_DINO_TABLE)
            except Exception:  # hook-allow: broad -- batch rolled back; isolate per row
                traceback.print_exc()
                for fid, arr, abs_path in rows:
                    try:
                        db.insert_pattern_windows(fid, arr, algo, table=PATTERN_DINO_TABLE)
                    except Exception as exc2:  # hook-allow: broad -- per-item; one bad row must not sink the job
                        errors.log(abs_path, f'pattern-dino: store failed: {exc2}')
                        failed += 1
            db_s = time.perf_counter() - t_db
            now = time.time()
            with lock:
                st['failed'] += failed
                st['done'] += n_chunk
                st['db_s'] += db_s
                if timing:
                    st['gpu_s'] += timing.get('gpu_seconds') or 0.0
                    st['decode_s'] += timing.get('decode_seconds') or 0.0
                rate = n_chunk / max(now - st['t_prev'], 1e-9)
                st['t_prev'] = now
                # ETA from the recent speed (EMA), not the since-start average: that includes model load.
                st['ema'] = rate if st['ema'] is None else 0.8 * st['ema'] + 0.2 * rate
                wall = max(now - t0, 1e-9)
                job.update(
                    done=st['done'], failed=st['failed'], img_per_sec=round(st['ema'], 2),
                    eta_seconds=round((len(candidates) - st['done']) / st['ema'], 1) if st['ema'] > 0 else None,
                    db_write_pct=round(100 * min(st['db_s'] / wall, 1.0), 1),
                    gpu_busy_pct=round(100 * min(st['gpu_s'] / wall, 1.0), 1) if st['gpu_s'] else None,
                    decode_threads_avg=round(st['decode_s'] / wall, 2) if st['decode_s'] else None)
                if on_progress is not None:
                    on_progress(st['done'], st['failed'])

        def _writer():
            try:
                while True:
                    item = wq.get()
                    if item is None:
                        return
                    if werr:
                        continue   # writer already failed: drain so the producer never blocks
                    try:
                        _store(item)
                    except Exception as exc:  # hook-allow: broad -- surfaced via the job error
                        traceback.print_exc()
                        werr.append(exc)
            finally:
                db.close()   # this thread's per-thread sqlite connections
                errors.close()

        writer = threading.Thread(target=_writer, name='pattern-dino-writer', daemon=True)
        writer.start()
        err = None
        try:
            for i in range(0, len(candidates), PATTERN_DINO_CHUNK):
                chunk = candidates[i:i + PATTERN_DINO_CHUNK]
                if werr:
                    raise werr[0]
                if should_stop():
                    break
                live, failed = [], 0
                for fid, rel in chunk:
                    abs_path = _live_abs_path(fid, rel)
                    if abs_path is None:
                        errors.log(rel, 'pattern-dino: file not on disk')
                        failed += 1
                    else:
                        live.append((fid, abs_path))
                rows, timing = [], None
                if live:
                    cells, errs, timing, mode = _pattern_dino_chunk([p for _, p in live])
                    job['transport_mode'] = mode
                    for (fid, abs_path), c, e in zip(live, cells, errs):
                        if c is None:
                            errors.log(abs_path, f'pattern-dino: {e or "no cells returned"}')
                            failed += 1
                        else:
                            rows.append((fid, c, abs_path))
                wq.put((rows, len(chunk), failed, timing))
        except Exception as exc:  # hook-allow: broad -- re-raised below once the writer has drained
            traceback.print_exc()
            err = exc
        finally:
            wq.put(None)    # chunks already embedded still get written (resumability)
            writer.join()
        if err is None and werr:
            err = werr[0]
        if err is not None:
            raise err
        return st['done'], st['failed']

    @app.post('/api/pattern-dino-index/start')
    def api_pattern_dino_index_start(include_trashed: bool = False):
        """Build the DINOv2-L find-by-pattern index (alternative to 'Index patterns'). Resumable:
        only files lacking the CURRENT algo tag are processed, so refitting the projection or a
        pattern_dino.ALGO_BASE bump re-indexes the library."""
        if pattern_dino_job['running']:
            return {'started': False, 'message': 'DINOv2 pattern indexing already running.'}
        if not pattern_dino.projection_ready():
            # a normal reply (not an HTTP error) so the /bulk status line shows the instruction
            return {'started': False, 'message': (
                'DINOv2 pattern projection missing (media_manager/data/pattern_dino_proj.npz). Fit it on the '
                'GPU machine: bench/bench_pattern_dino.py --fit, commit the file, redeploy the worker.')}
        if _worker_client is None or not _worker_client.is_configured():
            _get_dino_embedder()   # local: a no-GPU RuntimeError is an immediate readable 500, not a dead job
        candidates = _drop_trashed(_pattern_dino_pending_files(), include_trashed)
        if not candidates:
            return {'started': False, 'total': 0, 'message': 'Nothing to index -- every photo already has the current DINOv2 pattern index.'}
        pattern_dino_job.update(running=True, done=0, total=len(candidates), failed=0, error=None,
                                img_per_sec=0.0, eta_seconds=None, transport_mode=None,
                                gpu_busy_pct=None, db_write_pct=None, decode_threads_avg=None,
                                cancel_requested=False)

        def _run():
            try:
                _run_pattern_dino_index(candidates, pattern_dino_job,
                                        should_stop=_cancel_check(pattern_dino_job))
            except Exception as exc:  # hook-allow: broad -- background job; error surfaced in job status
                pattern_dino_job['error'] = compute.job_error_text(exc)
            finally:
                pattern_dino_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': pattern_dino_job['total']}

    @app.get('/api/pattern-dino-index/status')
    def api_pattern_dino_index_status():
        out = {k: pattern_dino_job[k] for k in ('running', 'done', 'total', 'failed', 'error',
                                                'img_per_sec', 'eta_seconds', 'transport_mode',
                                                'gpu_busy_pct', 'db_write_pct', 'decode_threads_avg')}
        ready = pattern_dino.projection_ready()
        out.update(projection_ready=ready, algo=pattern_dino.algo_tag(), pending=None, stale=None)
        if ready and not pattern_dino_job['running']:
            out['pending'] = len(_pattern_dino_pending_files())
            # rows from an older projection/algo: they are ignored until re-indexed ("needs reindex")
            out['stale'] = db.count_pattern_stale(pattern_dino.algo_tag(), table=PATTERN_DINO_TABLE)
        return out

    @app.get('/api/pattern-search/algos')
    def api_pattern_search_algos():
        """Which pattern algorithms are searchable right now (for the UI selector)."""
        dino_ok = pattern_dino.projection_ready()
        return {'algos': {
            'resnet': {'indexed': db.count_pattern_indexed(pattern_deep.ALGO_TAG), 'algo': pattern_deep.ALGO_TAG},
            'dino': {'indexed': db.count_pattern_indexed(pattern_dino.algo_tag(), table=PATTERN_DINO_TABLE)
                     if dino_ok else 0, 'algo': pattern_dino.algo_tag(), 'projection_ready': dino_ok},
        }}

    def _pattern_dino_query_vectors(image_bytes, box, mode, name='<query>'):
        """float32 (S, dim) DINO query vectors for one region: worker when configured (a stale worker
        raises -> 503 upstream), else the local GPU-only embedder. None = region can't be described."""
        rots = _pattern_dino_rots()
        if _worker_client is not None and _worker_client.is_configured():
            return worker_client.pattern_dino_query(_worker_client, image_bytes, box, pattern_dino.algo_tag(),
                                                    mode=mode, rots=rots, name=name)
        rgb = pattern_deep.load_rgb(image_bytes)
        return None if rgb is None else _local_pattern_dino_query(_get_dino_embedder(), rgb, box, mode, rots)

    def _scan_pattern_scores(table, algo, dim, queries, scorer):
        """(file_ids, best-cell scores) over every current-algo row of `table`."""
        fids, scores = [], []
        for file_ids, counts, matrix in db.iter_pattern_windows(algo, dim, table=table):
            fids.append(file_ids)
            scores.append(scorer(matrix, counts, queries))
        if not fids:
            return np.zeros(0, np.int64), np.zeros(0, np.float32)
        return np.concatenate(fids), np.concatenate(scores)

    @app.post('/api/files/{file_id}/pattern-search')
    def api_pattern_search(file_id: int, body: PatternSearchBody, limit: int = 50):
        """Find-by-pattern: describe the drawn region and rank the library by each photo's BEST
        matching window/cell. Different mechanism from region-search -- this finds the
        same *pattern*, not the same *thing*. `algo` (body): 'resnet' (default; ResNet18 texture
        statistics at native pixel scale, needs 'Index patterns'), 'dino' (DINOv2-L dense cells,
        needs 'Index patterns (DINOv2)'), or 'fused' (z-score fusion of both)."""
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None or not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='Image file not found on disk')
        x1, y1, x2, y2 = [float(v) for v in body.bbox]
        if x2 - x1 < 2 or y2 - y1 < 2:
            raise HTTPException(status_code=400, detail='Region too small.')
        algo = (body.algo or 'resnet').lower()
        if algo not in ('resnet', 'dino', 'fused'):
            raise HTTPException(status_code=400, detail=f"Unknown pattern algo {body.algo!r} (resnet|dino|fused).")
        mode = (body.dino_mode or os.environ.get('MEDIA_PATTERN_DINO_MODE', 'both')).lower()
        if mode not in pattern_dino.QUERY_MODES:
            raise HTTPException(status_code=400, detail=f"Unknown dino_mode {mode!r} ({'|'.join(pattern_dino.QUERY_MODES)}).")
        use_resnet, use_dino = algo in ('resnet', 'fused'), algo in ('dino', 'fused')
        if use_resnet and db.count_pattern_indexed(pattern_deep.ALGO_TAG) == 0:
            raise HTTPException(status_code=400, detail='No pattern index yet — run "Index patterns" on /bulk.')
        if use_dino:
            if not pattern_dino.projection_ready():
                raise HTTPException(status_code=409, detail='DINOv2 pattern projection missing -- run bench/bench_pattern_dino.py --fit and redeploy.')
            if db.count_pattern_indexed(pattern_dino.algo_tag(), table=PATTERN_DINO_TABLE) == 0:
                raise HTTPException(status_code=400, detail='No DINOv2 pattern index for the current model yet — run "Index patterns (DINOv2)" on /bulk.')
        with open(abs_path, 'rb') as f:
            image_bytes = f.read()
        box = [x1, y1, x2, y2]
        comps, parts = [], {}
        if use_resnet:
            queries = _pattern_query_vectors(image_bytes, box)
            if queries is None:
                raise HTTPException(status_code=400, detail='Region too small to describe a texture.')
            parts['resnet'] = _scan_pattern_scores('pattern_windows', pattern_deep.ALGO_TAG, pattern_deep.DIM,
                                                   queries, pattern_deep.score_windows)
        if use_dino:
            try:
                dq = _pattern_dino_query_vectors(image_bytes, box, mode)
            except worker_client.WorkerError as exc:   # stale / mismatched worker: loud, no silent fallback
                raise HTTPException(status_code=503, detail=f'DINOv2 pattern search unavailable: {exc}')
            if dq is None:
                raise HTTPException(status_code=400, detail='Region too small to describe.')
            parts['dino'] = _scan_pattern_scores(PATTERN_DINO_TABLE, pattern_dino.algo_tag(), pattern_dino.dim(),
                                                 dq, pattern_dino.score_cells)
        if algo == 'fused':
            wd = body.dino_weight if body.dino_weight is not None else float(os.environ.get('MEDIA_PATTERN_FUSE_DINO_W', 0.5))
            wd = min(1.0, max(0.0, wd))
            fids, scores = pattern_dino.fuse_scores([(*parts['resnet'], 1.0 - wd), (*parts['dino'], wd)])
            floor = -np.inf
        else:
            fids, scores = parts['resnet' if algo == 'resnet' else 'dino']
            floor = -1.0
        if not len(fids):
            return {'mode': 'pattern', 'algo': algo, 'results': []}
        order = [i for i in top_k_indices(scores, min(len(scores), _search_pool(max(1, limit), body.base_filter) + 1))]
        results = [{'file_id': int(fids[i]), 'score': round(float(scores[i]), 4)}
                   for i in order if int(fids[i]) != file_id and scores[i] > floor]
        return {'mode': 'pattern', 'algo': algo,
                'results': _apply_base_filter(results, body.base_filter, limit)}

    # ------------------------------------------------------------------
    # Find-by-body: person re-ID by outfit/build (see body_index.py).
    # Web-only by design — the body index is built and queried from here,
    # never by a CLI command.
    # ------------------------------------------------------------------

    body_index_job = {'running': False, 'done': 0, 'total': 0, 'error': None}
    # Two more library-wide bulk jobs surfaced from the navbar's ⚡ menu, same
    # {running,done,total,error} shape as body_index_job (see the ⚡ dropdown in
    # base.html + runBulkAction in app.js). match_faces_job = match unnamed auto-detected faces
    # to known people (no model — pure embedding math, so it also carries a
    # 'matched' count). (The embedding job is pair_job, the SigLIP 2 + DINOv2 one below.)
    match_faces_job = {'running': False, 'done': 0, 'total': 0, 'matched': 0, 'rotated': 0, 'error': None}
    # DINOv2 region index for object-exemplar search (the library-wide candidate pool).
    object_index_job = {'running': False, 'done': 0, 'total': 0, 'error': None, 'device': None}
    # Face->body backfill: link every already-named face to its containing body crop.
    face_body_link_job = {'running': False, 'done': 0, 'total': 0, 'linked': 0, 'error': None}
    # Metadata (EXIF capture-time + GPS) extraction: same {running,done,total,error}
    # job shape; surfaced in the ⚡ menu as "Extract locations". Mirrors
    # MediaManager.extract_metadata but with progress (see api_metadata_start).
    metadata_job = {'running': False, 'done': 0, 'total': 0, 'error': None}
    # Reverse-geocode geotagged photos to their nearest offline GeoNames city; same
    # {running,done,total,error} job shape, surfaced in the ⚡ menu as "Match cities".
    cities_job = {'running': False, 'done': 0, 'total': 0, 'error': None}
    # One-off download+build of the offline GeoNames city table (⚡ "Download cities").
    # A single download has no per-row progress, so total is a placeholder (1) that
    # becomes the loaded city count on completion.
    fetch_cities_job = {'running': False, 'done': 0, 'total': 0, 'error': None}
    # Manual rebuild of the worker's in-memory search index ("imdb"): streams the
    # SigLIP 2+face matrices to the worker over RNS (see remote_index_builder). Tracks the
    # live rows-sent + per-kind timings so /stats-style UI can show the ~1 GB transfer.
    imdb_build_job = {'running': False, 'kind': None, 'rows_sent': 0, 'total': 0,
                      'seconds': 0.0, 'results': None, 'error': None}
    # Precompute each unidentified face's closest known person (for /find_all_faces).
    # 'scored' is how many faces the last run wrote.
    face_suggest_job = {'running': False, 'done': 0, 'total': 0, 'error': None, 'scored': 0}
    # Re-normalization backfill: re-embed already-detected faces through the current
    # in-plane rotation pipeline ('changed' = rows actually rewritten).
    renormalize_job = {'running': False, 'done': 0, 'total': 0, 'error': None, 'changed': 0,
                       'skipped_manual': 0}
    phash_job = {'running': False, 'done': 0, 'total': 0, 'error': None}
    capture_frames_job = {'running': False, 'done': 0, 'total': 0, 'error': None}
    video_face_scan_job = {'running': False, 'done': 0, 'total': 0, 'matched': 0, 'captured': 0, 'error': None}
    estimate_age_job = {'running': False, 'done': 0, 'total': 0, 'error': None, 'failed': 0}
    nsfw_scan_job = {'running': False, 'done': 0, 'total': 0, 'error': None, 'failed': 0, 'flagged': 0}
    detect_faces_job = {'running': False, 'done': 0, 'total': 0, 'matched': 0, 'error': None,
                        **face_timing.JOB_STAT_DEFAULTS}
    near_dup_job = {'running': False, 'done': 0, 'total': 0, 'groups': 0, 'error': None}
    broken_scan_job = {'running': False, 'done': 0, 'total': 0, 'marked': 0, 'error': None}
    pattern_index_job = {'running': False, 'done': 0, 'total': 0, 'error': None}
    pattern_dino_job = {'running': False, 'done': 0, 'total': 0, 'failed': 0, 'error': None,
                        'img_per_sec': 0.0, 'eta_seconds': None, 'transport_mode': None,
                        'gpu_busy_pct': None, 'db_write_pct': None, 'decode_threads_avg': None}
    region_index_job = {'running': False, 'done': 0, 'total': 0, 'error': None}
    # Set → morph video (Wan FLF2V). One generation at a time (heavy, minutes/clip);
    # 'done'/'total' are FLF2V pairs completed; 'artifact_id' is set on success.
    generate_video_job = {'running': False, 'set_id': None, 'done': 0, 'total': 0,
                          'error': None, 'artifact_id': None}
    # Set → a new generated image (ComfyUI image workflow). One at a time.
    generate_image_job = {'running': False, 'set_id': None, 'error': None,
                          'artifact_id': None}
    # Single photo → a new AI image or video (the /photo 🙌 button). One at a time.
    generate_photo_job = {'running': False, 'file_id': None, 'kind': None,
                          'error': None, 'artifact_id': None}
    # Folder → morph video (Wan FLF2V). Like generate_video_job but sourced from a
    # /files folder and ordered strictly BY FILENAME (not similarity). One at a
    # time; 'done'/'total' are FLF2V pairs; 'artifact_id' is set on success.
    folder_video_job = {'running': False, 'path': None, 'done': 0, 'total': 0,
                        'error': None, 'artifact_id': None}

    def _ensure_own_bodies(file_id: int, row) -> list:
        """Return this photo's non-sentinel body rows, embedding them on demand the
        first time find-by-body is opened for a not-yet-indexed photo. A photo with
        no stored person detections gets a lazy one-image YOLO-World pass (vocab
        pinned to 'person'; results are NOT written to the detections table — that
        would destructively replace the photo's real tag detections)."""

        tag = body_index.model_tag()
        state = db.body_file_state(file_id, tag)
        if state == 'fresh':
            return db.get_body_embeddings_for_file(file_id, tag)  # [] = sentinel "no people here"
        # 'none' or 'stale' (only old-space rows): (re)embed below

        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='Image file not found on disk')

        try:
            body_index.embed_bodies_for_file(
                db, _get_body_embedder(), file_id, abs_path, detector=_get_object_detector())
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=f'Person detection failed: {exc}')
        return db.get_body_embeddings_for_file(file_id, tag)

    def _body_search(query_row, exclude_file_id: int, limit: int = 40, threshold: float = None):
        """Cosine-rank all body crops against one query crop's embedding. Dedupes to
        the best crop per file (like search_by_face_image) and enriches each result
        with tags/sets/recognized people, same as every other card grid."""

        if threshold is None:
            threshold = body_index.threshold()
        query_emb = np.frombuffer(query_row[2], dtype=np.float32)
        # Cached, write-invalidated [N, D] body matrix of the CURRENT space only (stale
        # old-model rows are excluded) — no per-request full re-load + np.stack.
        body_ids_arr, file_ids_arr, _bboxes, matrix = db.get_body_embeddings_matrix(body_index.model_tag())
        if matrix.shape[0] == 0:
            return []
        scores = matrix.dot(query_emb)

        best_per_file = {}
        for i in np.argsort(-scores):
            i = int(i)
            score = float(scores[i])
            if score < threshold or len(best_per_file) >= limit:
                break
            fid = int(file_ids_arr[i])
            if fid == exclude_file_id or fid in best_per_file:
                continue
            best_per_file[fid] = (int(body_ids_arr[i]), score)

        body_ids = {}
        rows = []
        scores = {}
        for fid, (body_id, score) in best_per_file.items():
            file_row = db.get_file_by_id(fid)
            if file_row is None:
                continue
            body_ids[fid] = body_id
            rows.append((fid, file_row['path'], False, file_row['checksum']))
            scores[fid] = round(score, 4)

        results = _enrich_rows(rows, scores=scores)
        for card in results:
            card['body_id'] = body_ids[card['id']]
        results.sort(key=lambda item: item['score'], reverse=True)
        return results

    @app.get('/body-similar/{file_id}', response_class=HTMLResponse)
    def body_similar_page(request: Request, file_id: int, body_id: Optional[int] = None):
        """Page shell only — deliberately does NOT call _ensure_own_bodies/_body_search
        here. The first visit to this page for a not-yet-indexed photo needs a full
        YOLO-World + embedding pass (see _ensure_own_bodies), which is too slow to run
        inline in a page request; the template's JS fetches
        /api/files/{file_id}/body-similar after render instead, showing a loading
        state meanwhile (mirrors person.html's lazily-loaded photo grid)."""
        row = _file_or_404(file_id)
        return templates.TemplateResponse(request, 'body_similar.html', {
            'source_id': file_id,
            'source_filename': os.path.basename(row['path']),
            'body_id': body_id,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/api/files/{file_id}/body-similar')
    def api_body_similar(file_id: int, body_id: Optional[int] = None):
        """The actual find-by-body work (see body_similar_page's docstring for why
        it's not inline in the page route): ensures this photo's body crops are
        embedded (on-demand, first call only — see _ensure_own_bodies), then ranks
        every other photo's body crops against the chosen one."""
        row = _file_or_404(file_id)
        message = ''
        results = []
        selected_id = None

        try:
            own = _ensure_own_bodies(file_id, row)
        except HTTPException as exc:
            own = []
            message = str(exc.detail)

        crops = [{'id': r[0]} for r in own]
        no_people = False
        if not own and not message:
            message = 'No people detected in this photo.'
            no_people = True
        elif own:
            chosen = None
            if body_id is not None:
                chosen = next((r for r in own if r[0] == body_id), None)
                if chosen is None:
                    message = 'Unknown person crop for this photo.'
            elif len(own) == 1:
                chosen = own[0]
            if chosen is not None:
                selected_id = chosen[0]
                results = _body_search(chosen, file_id)

        return {
            'crops': crops,
            'selected_id': selected_id,
            'results': results,
            'message': message,
            'no_people': no_people,
        }

    @app.post('/api/files/{file_id}/body-reindex')
    def api_body_reindex(file_id: int):
        """Force a fresh person-only YOLO pass for ONE photo and (re)embed its body
        crops, overwriting any prior 'no people' result. Backs the find-by-body
        page's "Reindex now" button: the normal path reuses the general object index
        and only counts detections labeled exactly 'person', so a person YOLO-World
        labeled as child/crowd/group/selfie/portrait is missed — this re-runs
        detection with the vocab pinned to 'person' to recover it."""
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='Image file not found on disk')
        detector = _get_object_detector()
        detector.set_vocab(['person'])
        try:
            _, dets, err = detector.detect_images([abs_path])[0]
        except Exception as exc:  # hook-allow: broad — turn any failure into an HTTP error
            raise HTTPException(status_code=500, detail=f'Person detection failed: {exc}')
        if err:
            raise HTTPException(status_code=500, detail=f'Person detection failed: {err}')
        person_boxes = [[x1, y1, x2, y2]
                        for _cls, conf, x1, y1, x2, y2 in dets
                        if conf >= body_index.MIN_PERSON_CONFIDENCE]
        count = body_index.embed_bodies_for_file(
            db, _get_body_embedder(), file_id, abs_path, person_boxes=person_boxes)
        return {'bodies': count}

    @app.post('/api/files/{file_id}/bodies')
    def api_add_manual_body(file_id: int, body: BodyLabelBody):
        """Add one hand-drawn body box as a searchable body embedding (mirrors
        api_add_manual_face, but crops+embeds instead of face recognition).
        Backs the photo view's "Label person" region tool. If `name` is given, the
        crop is ALSO written as a ground-truth body label (manual.db body_identities)
        so the person is findable by body — otherwise it stays an anonymous crop,
        exactly as before."""
        if len(body.bbox) != 4:
            raise HTTPException(status_code=400, detail='bbox must be [x1, y1, x2, y2]')
        x1, y1, x2, y2 = body.bbox
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise HTTPException(status_code=400, detail='bbox must be finite numbers')
        if x2 <= x1 or y2 <= y1 or (x2 - x1) < 20 or (y2 - y1) < 20:
            raise HTTPException(status_code=400, detail='Region too small')
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='Image file not found on disk')
        pairs = body_index.crop_bodies(abs_path, [[int(x1), int(y1), int(x2), int(y2)]])
        if not pairs:
            raise HTTPException(status_code=400, detail='Region too small or out of bounds')
        tag = body_index.model_tag()
        embs = _embed_body_crops([crop for _, crop in pairs])
        used_bbox = pairs[0][0]
        emb_bytes = embs[0].astype('float32').tobytes()
        body_id = db.add_manual_body(file_id, used_bbox, emb_bytes, tag)
        identity = (body.name or '').strip()
        if identity:
            # Ground-truth label (survives a media.db rescan); source_body_id ties it
            # to the media.db row so the person's suggestion stream won't re-offer it.
            manual.add_body_label(row['checksum'], identity, used_bbox, emb_bytes,
                                  tag, image_width=body.image_width,
                                  image_height=body.image_height, source_body_id=body_id)
        return {'id': body_id, 'bbox': used_bbox, 'identity': identity or None}

    @app.post('/api/files/{file_id}/body-search')
    def api_body_search(file_id: int, body: ManualFaceBody, limit: int = 50):
        """Rank the library by how closely each indexed body matches a user-DRAWN box
        on this photo — crops + embeds exactly that region and searches the body
        index. Unlike /body-similar (which auto-detects the whole image and needs a
        pre-pick when several people share the frame), this searches the precise body
        the user selected, so a multi-person photo gives good results. The query crop
        is transient — embedded and ranked, never saved."""
        if len(body.bbox) != 4:
            raise HTTPException(status_code=400, detail='bbox must be [x1, y1, x2, y2]')
        x1, y1, x2, y2 = body.bbox
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            raise HTTPException(status_code=400, detail='bbox must be finite numbers')
        if x2 <= x1 or y2 <= y1 or (x2 - x1) < 20 or (y2 - y1) < 20:
            raise HTTPException(status_code=400, detail='Region too small')
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='Image file not found on disk')
        pairs = body_index.crop_bodies(abs_path, [[int(x1), int(y1), int(x2), int(y2)]])
        if not pairs:
            raise HTTPException(status_code=400, detail='Region too small or out of bounds')
        embs = _embed_body_crops([crop for _, crop in pairs])
        # _body_search reads query_row[2] as the embedding bytes; id/file_id unused here.
        query_row = (None, file_id, embs[0].astype('float32').tobytes())
        found = _body_search(query_row, exclude_file_id=file_id, limit=_search_pool(limit, body.base_filter))
        return {'results': _apply_base_filter(found, body.base_filter, limit, key='id')}

    @app.get('/body-crop/{body_id}')
    def serve_body_crop(body_id: int):
        rec = db.get_body_embedding(body_id)
        if rec is None:
            return Response(content=_gray_placeholder(), media_type='image/jpeg', status_code=404)
        b_file_id, bbox_json, _emb = rec
        file_row = db.get_file_by_id(b_file_id)
        if file_row is None:
            return Response(content=_gray_placeholder(), media_type='image/jpeg', status_code=404)
        crop_path = os.path.join(thumbs_dir, f'body_{body_id}.jpg')
        if not os.path.isfile(crop_path):
            src_path = _live_abs_path(b_file_id, file_row['path'])
            if src_path is None or not _make_body_crop(src_path, bbox_json, crop_path):
                return Response(content=_gray_placeholder(), media_type='image/jpeg')
        return FileResponse(crop_path, media_type='image/jpeg', headers=IMMUTABLE_CACHE_HEADERS)

    # ---- Find a person BY BODY: rank the unlabeled body pool against one person's
    # ---- confirmed body crops (the ground-truth anchors in manual.db body_identities).
    # Body similarity keys on clothing/pose/build, so this is a far weaker identity
    # signal than faces (same person, different outfit often won't match) — it is for
    # finding someone whose face isn't visible and for within-shoot propagation, not a
    # reliable cross-outfit identity. The UI says so; see find_person_body.html.

    def _next_body_suggestions(name, count, exclude_refs, threshold=None,
                               avoid_existing=True):
        """Up to `count` 'is this <name>'s body?' cards, best cosine first. Ranks every
        indexed body crop (db body matrix) against this person's confirmed body anchors
        and keeps the best-scoring crop per file. Excludes bodies already decided for
        this person (confirmed or rejected) and photos already carrying their body, plus
        whatever the client still holds (`exclude_refs`). Empty anchors → empty (there is
        nothing to rank against), same contract as the face stream's identity_filter."""
        tag = body_index.model_tag()
        if threshold is None:
            threshold = body_index.threshold()
        # Old-space anchors are re-embedded in place first; any that can't be
        # (photo gone) simply don't count -- anchors from another space are never mixed in.
        try:
            body_index.refresh_stale_labels(db, manual, _get_body_embedder(), data_root,
                                            identity=name, errors=errors)
        except Exception as exc:  # hook-allow: broad -- model inference; logged, best-effort
            errors.log(f'[body-suggestions] stale anchor refresh failed for {name}: {exc}')
        anchors = manual.get_body_embeddings_for_identity(name, tag)
        if not anchors:
            return []
        body_ids_arr, file_ids_arr, bboxes, matrix = db.get_body_embeddings_matrix(tag)
        if matrix.shape[0] == 0:
            return []
        anchor_mat = np.stack([np.frombuffer(a, dtype=np.float32) for a in anchors])
        # best anchor similarity per candidate body
        scores = matrix.dot(anchor_mat.T).max(axis=1)

        decided = manual.get_decided_body_source_ids(name)
        # Files already carrying a confirmed body of this person — don't re-offer them.
        excluded_files = set()
        for cs in manual.get_photos_with_body_identity(name):
            frow = db.get_file_by_checksum(cs)
            if frow is not None:
                excluded_files.add(int(frow['id']))

        best_per_file = {}  # file_id -> (body_id, score, bbox)
        for i in np.argsort(-scores):
            i = int(i)
            score = float(scores[i])
            if score < threshold:
                break
            body_id = int(body_ids_arr[i])
            fid = int(file_ids_arr[i])
            if body_id in decided or fid in excluded_files:
                continue
            if f"body:{body_id}" in exclude_refs or fid in best_per_file:
                continue
            best_per_file[fid] = (body_id, score, bboxes[i])
            if len(best_per_file) >= max(count * 5, count + 50):
                break

        cards = []
        for fid, (body_id, score, bbox_json) in best_per_file.items():
            try:
                bbox = json.loads(bbox_json)
            except (TypeError, ValueError):
                bbox = None
            cards.append({'ref': f"body:{body_id}", 'body_id': body_id, 'file_id': fid,
                          'identity': name, 'score': round(score, 3), 'bbox': bbox})
        cards.sort(key=lambda c: -c['score'])
        if avoid_existing:
            cards = _deprioritize_files_with_named_face(cards, 'file_id')
        cards = cards[:count]
        return _attach_file_meta(cards)

    @app.post('/api/body-suggestions/next')
    def api_next_body_suggestions(body: SwipeExcludeBody, count: int = 10,
                                   identity: str = '', avoid_existing: bool = True):
        """Background buffer for the find-person-by-body swipe (find_person_body.html).
        `identity` scopes the stream to one person's confirmed body crops; `body.exclude`
        is every body ref the client already holds so a refill never repeats a card."""
        name = manual.resolve_identity_name(identity) if identity else ''
        if not name:
            return {'cards': []}
        cards = _next_body_suggestions(name, count, set(body.exclude), avoid_existing=avoid_existing)
        return {'cards': cards}

    def _body_row_for_decision(body_id):
        """(checksum, bbox_list, embedding_bytes, model) for a media.db body row, or
        None — the shared read for confirm/reject of a body-suggestion card."""
        rec = db.get_body_embedding(body_id)
        if rec is None:
            return None
        b_file_id, bbox_json, emb = rec
        file_row = db.get_file_by_id(b_file_id)
        if file_row is None:
            return None
        cur = db.conn.cursor()
        cur.execute('SELECT model FROM body_embeddings WHERE id = ?', (body_id,))
        mrow = cur.fetchone()
        model = mrow[0] if mrow else ''
        try:
            bbox = json.loads(bbox_json)
        except (TypeError, ValueError):
            bbox = [0, 0, 0, 0]
        return file_row['checksum'], bbox, emb, model

    def _link_body_for_named_face(checksum, identity, face_bbox):
        """Auto-link the detected body that CONTAINS this named face to `identity`
        (source='face-link'), reusing that body's stored body embedding as a free
        search anchor — so naming a face makes the person findable by body with no
        manual body labeling. No-op when the photo has no detected body or none
        contains the face (match_face_to_body returns None), and it never clobbers a
        body a human already decided (a manual label or a reject wins). Returns the
        linked media.db body id, or None. Images only: videos have no body rows here."""
        frow = db.get_file_by_checksum(checksum)
        if frow is None:
            return None
        parsed = []
        for brow in db.get_body_embeddings_for_file(frow['id'], body_index.model_tag()):
            try:
                bb = json.loads(brow[1])
            except (TypeError, ValueError):
                continue
            if isinstance(bb, list) and len(bb) == 4:
                parsed.append((brow[0], bb, brow[2]))
        if not parsed:
            return None
        best = match_face_to_body(face_bbox, [p[1] for p in parsed])
        if best is None:
            return None
        match = next((p for p in parsed if p[1] == best), None)
        if match is None:
            return None
        bid, bb, emb = match
        existing = manual.get_body_label_by_source(bid)
        if existing is not None and existing['source'] != 'face-link':
            return None  # a human decision on this body wins
        info = _body_row_for_decision(bid)
        model = info[3] if info else ''
        manual.add_body_label(checksum, identity, bb, emb, model,
                              source_body_id=bid, source='face-link')
        return bid

    def _face_on_body_score(fbox, draw):
        """How strongly a face box belongs to a drawn body box, or None. A body box is
        usually drawn around the torso with the HEAD ABOVE it, so plain containment
        isn't enough. Two ways to belong, strongest first:
          • the face is inside the box (containment >= 0.5) -> 1 + containment;
          • the face sits on top of the body: horizontally over it (>=50% of the face
            width overlaps the box's x-span and the face's center-x is within it) and
            vertically head-like (within the box's top half, allowed to rise above the
            box top by up to its own height) -> the horizontal-overlap fraction.
        Returns a comparable score so the best-matching face wins; None if unrelated."""
        fx1, fy1, fx2, fy2 = fbox
        dx1, dy1, dx2, dy2 = draw
        ix = max(0.0, min(fx2, dx2) - max(fx1, dx1))
        iy = max(0.0, min(fy2, dy2) - max(fy1, dy1))
        face_area = max(1.0, (fx2 - fx1) * (fy2 - fy1))
        containment = (ix * iy) / face_area
        if containment >= 0.5:
            return 1.0 + containment
        fw = max(1.0, fx2 - fx1)
        xov = ix / fw
        fcx = (fx1 + fx2) / 2.0
        bh = max(1.0, dy2 - dy1)
        on_top = (xov >= 0.5 and dx1 <= fcx <= dx2
                  and fy1 <= dy1 + 0.5 * bh    # head is in the body's upper half...
                  and fy2 >= dy1 - bh)         # ...and not floating far above it
        return xov if on_top else None

    @app.post('/api/files/{file_id}/suggest-body-identity')
    def api_suggest_body_identity(file_id: int, body: ManualFaceBody):
        """Best guess for WHO a just-drawn body box is, so "Label person" can pre-fill
        the name. Signals, surest + cheapest first, stopping at the first hit:
          1. labeled-face: a face already named on THIS photo belongs to the box (see
             _face_on_body_score) — or, if nothing matches geometrically but the photo
             has exactly ONE named face, that person (single-subject shortcut);
          2. face-match: a DETECTED face on the box already has a precomputed
             suggested_identity (GPU-free), else recognize one by expanding the box up
             to include the head and matching against known people;
          3. body-match: rank the body crop against known body anchors.
        Returns {name, source, score} or {name: None}. A suggestion only — nothing is
        written here; the user still confirms in the modal."""
        if len(body.bbox) != 4:
            raise HTTPException(status_code=400, detail='bbox must be [x1,y1,x2,y2]')
        row = _file_or_404(file_id)
        draw = [float(v) for v in body.bbox]

        # 1) A face already named on this photo that belongs to the drawn body.
        named = manual.get_named_faces_for_checksum(row['checksum'])
        best_name, best_score = None, 0.0
        for identity, fbox in named:
            s = _face_on_body_score(fbox, draw)
            if s is not None and s > best_score:
                best_score, best_name = s, identity
        if best_name is not None:
            return {'name': best_name, 'source': 'labeled-face', 'score': 1.0}
        # Single-subject shortcut: one named face on the photo -> it's almost certainly
        # whose body this is, even if the box missed the head.
        distinct = {n for n, _ in named}
        if len(distinct) == 1:
            return {'name': next(iter(distinct)), 'source': 'labeled-face', 'score': 1.0}

        # 2a) A DETECTED (unnamed) face on the box whose identity was already guessed by
        #     the face-scoring job — reuse it, no GPU.
        cur = db.conn.cursor()
        cur.execute(
            "SELECT bbox, suggested_identity, suggested_score FROM faces "
            "WHERE file_id = ? AND suggested_identity IS NOT NULL "
            "AND (identity IS NULL OR identity != '__indexed__')", (file_id,))
        best_name, best_score, best_sugg = None, 0.0, None
        for bbox_json, sugg, sugg_score in cur.fetchall():
            try:
                fbox = json.loads(bbox_json)
            except (TypeError, ValueError):
                continue
            s = _face_on_body_score(fbox, draw)
            if s is not None and s > best_score:
                best_score, best_name, best_sugg = s, sugg, sugg_score
        if best_name is not None:
            return {'name': best_name, 'source': 'face-match',
                    'score': round(float(best_sugg or 0.0), 3)}

        abs_path = _live_abs_path(file_id, row['path'])

        # 2b) No precomputed guess — recognize a face by expanding the box UP to catch a
        #     head drawn above the torso, then match against known people.
        if abs_path is not None:
            try:
                img = cv2.imread(abs_path)
                if img is not None:
                    bh = draw[3] - draw[1]
                    up = [draw[0], max(0.0, draw[1] - 0.6 * bh), draw[2], draw[3]]
                    res = _get_face_detector().embed_bbox(img, up)
                    # det_score 0 == the unaligned last-resort fallback (no real face):
                    # don't match on that, it's barely an embedding.
                    if res.get('det_score', 0.0) > 0 and res.get('embedding') is not None:
                        name, score = manual.find_matching_identity(res['embedding'].astype('float32').tobytes())
                        if name:
                            return {'name': name, 'source': 'face-match', 'score': round(float(score), 3)}
            except Exception as exc:  # hook-allow: broad — model inference; logged, best-effort
                errors.log(f'[suggest-body-identity] face recognize failed on {file_id}: {exc}')

        # 3) Body match: the drawn crop vs known body anchors.
        if abs_path is not None:
            try:
                anchors = manual.get_all_body_label_embeddings(body_index.model_tag())
                pairs = crop_bodies(abs_path, [[int(draw[0]), int(draw[1]), int(draw[2]), int(draw[3])]])
                if anchors and pairs:
                    q = body_index.embed_crops(_get_body_embedder(), [pairs[0][1]])[0]
                    names = [a[0] for a in anchors]
                    mat = np.stack([np.frombuffer(a[1], dtype=np.float32) for a in anchors])
                    scores = mat.dot(q)
                    bi = int(scores.argmax())
                    if float(scores[bi]) >= body_index.threshold():
                        return {'name': names[bi], 'source': 'body-match', 'score': round(float(scores[bi]), 3)}
            except Exception as exc:  # hook-allow: broad — model inference; logged, best-effort
                errors.log(f'[suggest-body-identity] body match failed on {file_id}: {exc}')

        return {'name': None}

    @app.post('/api/bodies/{body_id}/identity')
    def api_assign_body_identity(body_id: int, body: IdentityBody):
        """Confirm an unlabeled body (from the swipe) as this person — writes a
        ground-truth body label tied to the media.db body row via source_body_id."""
        name = (body.name or '').strip()
        if not name:
            raise HTTPException(status_code=400, detail='name required')
        name = manual.resolve_identity_name(name)
        info = _body_row_for_decision(body_id)
        if info is None:
            raise HTTPException(status_code=404, detail='Body not found')
        checksum, bbox, emb, model = info
        manual.add_body_label(checksum, name, bbox, emb, model, source_body_id=body_id)
        return {'body_id': body_id, 'identity': name}

    @app.post('/api/bodies/{body_id}/reject')
    def api_reject_body_identity(body_id: int, body: IdentityBody):
        """'This body is NOT <name>' from the swipe — kept as a hard-negative row so
        the person's stream never offers it again."""
        name = (body.name or '').strip()
        if not name:
            raise HTTPException(status_code=400, detail='name required')
        name = manual.resolve_identity_name(name)
        info = _body_row_for_decision(body_id)
        if info is None:
            raise HTTPException(status_code=404, detail='Body not found')
        checksum, bbox, emb, model = info
        manual.reject_body_candidate(body_id, checksum, name, bbox, emb, model)
        return {'ok': True}

    @app.delete('/api/bodies/{body_id}/decision')
    def api_undo_body_decision(body_id: int):
        """Undo a body confirm/reject (Ctrl+Z) — returns the body to the pool."""
        manual.delete_body_decision_by_source(body_id)
        return {'ok': True}

    @app.post('/api/link-faces-to-bodies/start')
    def api_link_faces_to_bodies_start():
        """One-time backfill: for every already-named face, auto-link the detected
        body that contains it (see _link_body_for_named_face) so 'find by body' has
        anchors without hand-labeling. DB-only (reuses stored body embeddings), no
        GPU. Idempotent — re-running only fills faces whose body wasn't linked yet,
        and never touches a body a human decided. Background job; poll .../status."""
        if face_body_link_job['running']:
            return {'started': False, 'message': 'Face→body linking already running.'}
        faces = manual.get_named_face_boxes()
        face_body_link_job.update(running=True, done=0, total=len(faces), linked=0, error=None,
                                  cancel_requested=False)

        def _run():
            try:
                linked = 0
                for i, (checksum, identity, bbox) in enumerate(faces, 1):
                    if face_body_link_job.get('cancel_requested'):
                        break
                    try:
                        if _link_body_for_named_face(checksum, identity, bbox) is not None:
                            linked += 1
                    except Exception as exc:  # hook-allow: broad — one bad row must not abort the whole backfill
                        errors.log(f'[face-body-link] {identity} @ {checksum[:12]}: {exc}')
                    face_body_link_job.update(done=i, linked=linked)
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                traceback.print_exc()
                face_body_link_job['error'] = compute.job_error_text(exc)
                print(f'[face-body-link] FAILED: {exc}', flush=True)
            finally:
                face_body_link_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': face_body_link_job['total']}

    @app.get('/api/link-faces-to-bodies/status')
    def api_link_faces_to_bodies_status():
        return {
            'running': face_body_link_job['running'],
            'done': face_body_link_job['done'],
            'total': face_body_link_job['total'],
            'linked': face_body_link_job['linked'],
            'error': face_body_link_job['error'],
        }

    @app.post('/api/body-index/start')
    def api_body_index_start(include_trashed: bool = False, retry_empty: bool = False):

        if body_index_job['running']:
            return {'started': False, 'message': 'Body index build already running.'}
        # retry_empty clears prior 'no people' sentinels so files that an older build
        # wrongly skipped (people labeled portrait/selfie/child, not 'person') get
        # re-detected. Peopleless files are re-detected once and re-sentineled.
        cleared = db.clear_body_sentinels() if retry_empty else 0
        body_index_job.update(
            running=True, done=0, total=len(db.get_unbody_indexed_files(body_index.model_tag())),
            error=None, cancel_requested=False)
        # 'tags' too: both drive the shared YOLO-World detector's vocab.
        if (busy := _folder_ml_holds(('bodies', 'tags'), body_index_job)):
            return {'started': False, 'message': busy}

        def _run():
            try:
                def _progress(done, total):
                    body_index_job['done'] = done
                    body_index_job['total'] = total
                body_index.build_body_index(
                    db, errors, _get_body_embedder(), _get_object_detector(), data_root,
                    on_progress=_progress, manual=manual,
                    exclude_ids=(None if include_trashed else _trashed_file_ids()),
                    should_stop=_cancel_check(body_index_job))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                body_index_job['error'] = compute.job_error_text(exc)
            finally:
                body_index_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': body_index_job['total'], 'cleared_sentinels': cleared}

    @app.get('/api/body-index/status')
    def api_body_index_status():
        return {
            'running': body_index_job['running'],
            'done': body_index_job['done'],
            'total': body_index_job['total'],
            'error': body_index_job['error'],
            'pending': len(db.get_unbody_indexed_files(body_index.model_tag())),
            'empty': db.count_body_sentinels(),
            'device': _ml_device_label(),
        }

    # Legacy aliases of the old single-model "Index unindexed" bulk job: they start / report the
    # SigLIP 2 + DINOv2 job instead (old bookmarks and scripts keep working).
    @app.post('/api/index/start')
    def api_index_start(include_trashed: bool = False):
        return api_siglip_dino_start(include_trashed)

    @app.get('/api/index/status')
    def api_index_status():
        return api_siglip_dino_status()

    # ------------------------------------------------------------------
    # SigLIP 2 + DINOv2 embedding pipeline: bulk job, speed test, search.
    # One decode pass feeds both models (embed_shared locally, embed_both on the worker).
    # ------------------------------------------------------------------
    pair_job = {'running': False, 'done': 0, 'total': 0, 'failed': 0, 'error': None,
                'img_per_sec': 0.0, 'eta_seconds': None, 'transport_mode': None,
                'gpu_busy_pct': None, 'db_write_pct': None, 'decode_threads_avg': None}
    # Images per embed+write-back chunk. Big enough that the worker pipeline (several requests
    # in flight) stays full; the DB write-back of chunk N overlaps the embedding of chunk N+1
    # on a writer thread, and each chunk is ONE commit (still resumable per chunk).
    PAIR_CHUNK = max(1, int(os.environ.get('MEDIA_EMBED_CHUNK', 768)))

    def _pair_model_ids():
        """(siglip_id, dino_id) for the CURRENT config without loading local models
        (remote: the worker's cached/probed ids; local: the env-configured static ids)."""
        if _worker_client is not None and _worker_client.is_configured():
            return _get_siglip_embedder().model_id(), _get_dino_embedder().model_id()
        from media_manager.embedders import SigLIP2Embedder, DINOv2Embedder  # hook-allow: lazy -- torch
        return SigLIP2Embedder.model_id(), DINOv2Embedder.model_id()

    def _pair_candidates(sig_id, dino_id, include_trashed):
        """[(file_id, rel_path, need_siglip, need_dino)] for IMAGES and VIDEOS lacking either
        embedding under the current model ids (union), trashed dropped unless include_trashed.
        Captured video stills are hidden images and ARE embedded so a video can be found via
        its frames (search collapses them to the video); a video itself is embedded as the
        mean of VIDEO_EMBED_FRAMES sampled frames (see _embed_pair_files)."""
        need = {}
        exts = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
        for fid, rel in db.get_files_needing_siglip(sig_id):
            if os.path.splitext(rel)[1].lower() in exts:
                need[fid] = [rel, True, False]
        for fid, rel in db.get_files_needing_dino(dino_id):
            if os.path.splitext(rel)[1].lower() in exts:
                if fid in need:
                    need[fid][2] = True
                else:
                    need[fid] = [rel, False, True]
        rows = [(fid, v[0], v[1], v[2]) for fid, v in sorted(need.items())]
        return _drop_trashed(rows, include_trashed)

    def _library_image_rows(include_trashed):
        cur = db.conn.cursor()
        cur.execute('SELECT id, path FROM files_with_path')
        rows = [(fid, rel) for fid, rel in cur.fetchall()
                if os.path.splitext(rel)[1].lower() in IMAGE_EXTENSIONS]
        return _drop_trashed(rows, include_trashed)

    def _run_pair_embedding(candidates, sig, dino, job, on_progress=None, should_stop=_never):
        """Embed `candidates` [(file_id, rel_path, need_siglip, need_dino)] with SigLIP 2 + DINOv2
        in one decode pass per file and write them back -- THE pipeline behind both the /bulk
        job (/api/siglip-dino/start) and the folder "Run missing ML" embed stage. Chunks of
        PAIR_CHUNK: the embedder runs one chunk ahead of a writer thread that stores each chunk in
        ONE transaction, and path resolution runs one chunk ahead of the embedder. `job` (a
        dict shaped like pair_job) receives live stats; on_progress(done, failed) follows every
        stored chunk; should_stop() is checked between chunks (chunks already embedded are
        still written). Per-file failures are logged and counted. Returns (done, failed); raises
        the first transport / GPU / writer error after the writer has drained."""
        import queue as _queue
        from concurrent.futures import ThreadPoolExecutor
        sig_id, dino_id = sig.model_id(), dino.model_id()
        t0 = time.time()
        st = {'done': 0, 'failed': 0, 'db_s': 0.0, 'gpu_s': 0.0, 'decode_s': 0.0,
              't_prev': t0, 'ema': None}
        lock = threading.Lock()
        wq = _queue.Queue(maxsize=2)  # bounded: embedding can run at most 2 chunks ahead of the DB
        werr = []

        def _resolve(chunk):
            """Resolve on-disk paths for a chunk (runs one chunk ahead of the embedder)."""
            live, missing = [], []
            for fid, rel, need_s, need_d in chunk:
                abs_path = _live_abs_path(fid, rel)
                if abs_path is None:
                    missing.append(rel)
                else:
                    live.append((fid, abs_path, need_s, need_d))
            return live, missing

        def _store(item):
            """DB write-back of one chunk: ONE transaction/commit; on failure fall back to
            per-row so a single bad row only costs itself."""
            live, pairs, errs, missing, models, n_chunk, timing = item
            w_sig, w_dino = (models or (None, None))
            failed = 0
            for rel in missing:
                errors.log(rel, 'siglip+dino: file not on disk')
                failed += 1
            srows, drows, ok = [], [], []
            for (fid, abs_path, need_s, need_d), pair, err in zip(live, pairs, errs):
                if pair is None:
                    err = err or 'no embedding returned'
                    errors.log(abs_path, f'siglip+dino: {err}')
                    # Same doctrine as every other decode site: only a decoder verdict
                    # on the bytes marks the file damaged. err is a STRING (the embed
                    # path's failed=[(path, msg)]), so classify by signature; infra
                    # (EMFILE/ENOSPC/OOM, a vanished file, a transport message) and
                    # unknown text stay log-only, as before.
                    reason = _decode_error_text(err)
                    if reason is not None:
                        errors.log(abs_path, f'siglip+dino → marked damaged: {reason}')
                        db.mark_broken(fid, reason=f'siglip+dino: {reason}')
                    failed += 1
                    continue
                if need_s:
                    srows.append((fid, np.asarray(pair[0], dtype=np.float32).tobytes(), w_sig or sig_id))
                if need_d:
                    drows.append((fid, np.asarray(pair[1], dtype=np.float32).tobytes(), w_dino or dino_id))
                ok.append(abs_path)
            t_db = time.perf_counter()
            try:
                db.insert_pair_embeddings_batch(srows, drows)
            except Exception as exc:  # hook-allow: broad -- batch rolled back; isolate per row
                traceback.print_exc()
                for (fid, abs_path, need_s, need_d), pair, err in zip(live, pairs, errs):
                    if pair is None:
                        continue
                    try:
                        db.insert_pair_embeddings_batch(
                            [r for r in srows if r[0] == fid], [r for r in drows if r[0] == fid])
                    except Exception as exc2:  # hook-allow: broad -- per-item; one bad row must not sink the job
                        errors.log(abs_path, f'siglip+dino: store failed: {exc2}')
                        failed += 1
            db_s = time.perf_counter() - t_db
            now = time.time()
            with lock:
                st['failed'] += failed
                st['done'] += n_chunk
                st['db_s'] += db_s
                if timing:
                    st['gpu_s'] += timing.get('gpu_seconds') or 0.0
                    st['decode_s'] += timing.get('decode_seconds') or 0.0
                chunk_rate = n_chunk / max(now - st['t_prev'], 1e-9)
                st['t_prev'] = now
                # ETA from the recent speed, not the average since start: the average
                # includes model load/warm-up and overestimates the time left early on.
                st['ema'] = chunk_rate if st['ema'] is None else 0.8 * st['ema'] + 0.2 * chunk_rate
                wall = max(now - t0, 1e-9)
                ema = st['ema']
                job.update(
                    done=st['done'], failed=st['failed'], img_per_sec=round(ema, 2),
                    eta_seconds=round((len(candidates) - st['done']) / ema, 1) if ema > 0 else None,
                    db_write_pct=round(100 * min(st['db_s'] / wall, 1.0), 1),
                    gpu_busy_pct=round(100 * min(st['gpu_s'] / wall, 1.0), 1) if st['gpu_s'] else None,
                    decode_threads_avg=round(st['decode_s'] / wall, 2) if st['decode_s'] else None)
                if on_progress is not None:
                    on_progress(st['done'], st['failed'])

        def _writer():
            try:
                while True:
                    item = wq.get()
                    if item is None:
                        return
                    if werr:
                        continue  # writer already failed: drain so the producer never blocks
                    try:
                        _store(item)
                    except Exception as exc:  # hook-allow: broad -- surfaced via the job error
                        traceback.print_exc()
                        werr.append(exc)
            finally:
                db.close()  # this thread's per-thread sqlite connections
                errors.close()

        writer = threading.Thread(target=_writer, name='pair-writer', daemon=True)
        writer.start()
        resolver = ThreadPoolExecutor(max_workers=1, thread_name_prefix='pair-resolve')
        err = None
        try:
            chunks = [candidates[i:i + PAIR_CHUNK] for i in range(0, len(candidates), PAIR_CHUNK)]
            nxt = resolver.submit(_resolve, chunks[0]) if chunks else None
            for idx, chunk in enumerate(chunks):
                live, missing = nxt.result()
                nxt = resolver.submit(_resolve, chunks[idx + 1]) if idx + 1 < len(chunks) else None
                if werr:
                    raise werr[0]
                if should_stop():
                    break
                pairs, errs, models, timing = [], [], None, None
                if live:
                    pairs, errs, _gpu, models = _embed_pair_files(sig, dino, [x[1] for x in live])
                    job['transport_mode'] = _last_transport['mode']
                    timing = _last_transport.get('timing')
                wq.put((live, pairs, errs, missing, models, len(chunk), timing))
        except Exception as exc:  # hook-allow: broad -- re-raised below once the writer has drained
            traceback.print_exc()
            err = exc
        finally:
            # Chunks already embedded still get written (resumability); then join the writer.
            wq.put(None)
            writer.join()
            resolver.submit(db.close).result()
            resolver.shutdown()
        if err is None and werr:
            err = werr[0]
        if err is not None:
            raise err
        return st['done'], st['failed']

    @app.post('/api/siglip-dino/start')
    def api_siglip_dino_start(include_trashed: bool = False):
        """Bulk-embed every image and video missing a SigLIP 2 or DINOv2 embedding (for the
        current model ids) in ONE decode pass per file. Resumable: re-running just continues
        with what's still missing. Per-file failures are logged to the error log and skipped."""
        if pair_job['running']:
            return {'started': False, 'message': 'SigLIP 2 + DINOv2 indexing already running.'}
        # Constructed here (not in the thread) so a no-GPU RuntimeError / worker problem is
        # an immediate, readable 500 instead of a job that silently never starts.
        sig, dino = _get_siglip_embedder(), _get_dino_embedder()
        sig_id, dino_id = sig.model_id(), dino.model_id()
        candidates = _pair_candidates(sig_id, dino_id, include_trashed)
        if not candidates:  # nothing missing: don't spawn a thread (a back-to-back start would race it)
            return {'started': False, 'total': 0, 'message': 'Nothing to index — all photos already have SigLIP 2 + DINOv2 embeddings.'}
        pair_job.update(running=True, done=0, total=len(candidates), failed=0, error=None,
                        img_per_sec=0.0, eta_seconds=None, transport_mode=None,
                        gpu_busy_pct=None, db_write_pct=None, decode_threads_avg=None,
                        cancel_requested=False)
        if (busy := _folder_ml_holds('embed', pair_job)):
            return {'started': False, 'message': busy}

        def _run():
            try:
                _run_pair_embedding(candidates, sig, dino, pair_job,
                                    should_stop=_cancel_check(pair_job))
            except Exception as exc:  # hook-allow: broad -- background job; error surfaced in job status
                pair_job['error'] = f'{exc.__class__.__name__}: {exc}'
            finally:
                pair_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': pair_job['total']}

    @app.get('/api/siglip-dino/status')
    def api_siglip_dino_status():
        out = {k: pair_job[k] for k in ('running', 'done', 'total', 'failed', 'error',
                                         'img_per_sec', 'eta_seconds', 'transport_mode',
                                         'gpu_busy_pct', 'db_write_pct', 'decode_threads_avg')}
        out['device'] = _ml_device_label()
        out['pending'] = None
        if not pair_job['running']:
            try:  # best-effort: a missing GPU / unreachable worker must not break the poll
                sig_id, dino_id = _pair_model_ids()
                out['pending'] = len(_pair_candidates(sig_id, dino_id, True))
            except Exception as exc:  # hook-allow: broad -- status probe is advisory
                out['pending_error'] = f'{exc.__class__.__name__}: {exc}'
        return out

    @app.get('/api/embed-stats')
    def api_embed_stats():
        """Row counts / dims / matrix bytes for the SigLIP 2 and DINOv2 spaces (+ how much
        of each is currently resident in RAM), for the /bulk page."""
        emb = db.embedding_stats()
        return {
            'spaces': {k: emb[k] for k in ('siglip', 'dino')},
            'loaded_bytes': db.loaded_matrix_bytes(),
            'library_images': len(_library_image_rows(False)),
        }

    @app.post('/api/embed-speedtest')
    def api_embed_speedtest(body: Optional[EmbedSpeedtestBody] = None):
        """Throughput probe through the SAME path as the real job (remote upload+decode+infer, or
        local decode+infer). Random indexable library images; one warm-up batch (excluded from
        timing); NO database writes. Returns images/sec, GPU-only images/sec (worker only),
        and total/remaining time estimates for the library."""
        body = body or EmbedSpeedtestBody()
        if pair_job['running']:
            raise HTTPException(status_code=409, detail='Indexing job is running; speed test would be skewed.')
        n = max(1, min(int(body.sample), 2000))
        sig, dino = _get_siglip_embedder(), _get_dino_embedder()
        sig_id, dino_id = sig.model_id(), dino.model_id()
        rows = _library_image_rows(body.include_trashed)
        if not rows:
            raise HTTPException(status_code=404, detail='No indexable images in the library.')
        order = random.sample(rows, len(rows)) if len(rows) <= 5000 else random.sample(rows, 5000)
        live = []
        for fid, rel in order:
            ap = _live_abs_path(fid, rel)
            if ap is not None:
                live.append(ap)
            if len(live) >= n + 16:
                break
        if not live:
            raise HTTPException(status_code=404, detail='None of the sampled images exist on disk.')
        warm_n = min(16, len(live))
        warm = live[:warm_n]
        # Prefer images the warm-up didn't touch; a tiny library reuses warm ones to fill the sample.
        sample = (live[warm_n:] + live)[:min(n, len(live))]
        _embed_pair_chunk(sig, dino, warm)  # warm-up: model/CUDA-graph/connection setup, untimed
        t0 = time.perf_counter()
        pairs, _errs, gpu_s, models = _embed_pair_chunk(sig, dino, sample)
        transport_mode = _last_transport['mode']
        timing = _last_transport.get('timing')
        wall = max(time.perf_counter() - t0, 1e-9)
        ok = sum(1 for p in pairs if p is not None)
        if ok == 0:
            raise HTTPException(status_code=502, detail=f'All {len(sample)} sample images failed to embed: {_errs[:2]}')
        ips = ok / wall
        gpu_ips = (ok / gpu_s) if gpu_s else None
        total = len(rows)
        remaining = len(_pair_candidates(sig_id, dino_id, body.include_trashed))
        return {
            'sample': len(sample), 'ok': ok, 'failed': len(sample) - ok,
            'warmup': len(warm),
            'images_per_sec': round(ips, 2),
            'gpu_images_per_sec': round(gpu_ips, 2) if gpu_ips else None,
            'library_total': total, 'remaining': remaining,
            'est_seconds_total': round(total / ips, 1),
            'est_seconds_remaining': round(remaining / ips, 1),
            'device': _ml_device_label(),
            'transport_mode': transport_mode,
            'models': {'siglip': (models[0] if models else None) or sig_id,
                       'dino': (models[1] if models else None) or dino_id},
            'breakdown': _speedtest_breakdown(wall, transport_mode, gpu_s, timing),
        }

    # ---- search over the SigLIP 2 / DINOv2 spaces ----------------------------------

    def _score_space(space, query):
        """(file_ids, checksums, scores) for a query vector against a space's resident matrix
        (fp16-resident in VRAM via gpu_search when a GPU is present, numpy BLAS otherwise)."""
        from media_manager import gpu_search  # hook-allow: lazy -- numpy/torch GPU path
        ver = getattr(db, f'_{space}_ver')  # read BEFORE the matrix: a stale tag only costs a re-upload
        file_ids, checksums, matrix = getattr(db, f'get_{space}_embeddings_matrix')()
        if matrix.shape[0] == 0:
            return file_ids, checksums, np.empty(0, dtype=np.float32)
        q = np.asarray(query, dtype=np.float32)
        if q.shape[0] != matrix.shape[1]:
            raise HTTPException(status_code=409, detail=(
                f'Query dim {q.shape[0]} != indexed {space} dim {matrix.shape[1]}: the model changed; '
                f're-run "Index SigLIP 2 + DINOv2".'))
        scores = gpu_search.matvec(space, ver, matrix, q, half=True)
        if scores is None:
            scores = matrix.dot(q)
        return file_ids, checksums, scores

    def _rank_space_results(file_ids, checksums, scores, limit, exclude_ids=()):
        """Top-`limit` [{'file_id','score'}] best-first. Hidden files are dropped, EXCEPT captured
        video stills, which are remapped to their SOURCE video (frame and video are one item;
        a still never surfaces on its own). One entry per file/video (best score wins);
        trashed files are skipped."""
        n = int(scores.shape[0])
        if n == 0:
            return []
        still_parents = manual.get_all_frame_capture_parents()
        trashed = _trashed_file_ids()
        exclude = set(exclude_ids)
        k = min(n, max(1, limit) * 4 + 16)
        while True:
            results, seen = [], set(exclude)
            for i in top_k_indices(scores, k):
                cs = checksums[i]
                fid = int(file_ids[i])
                if cs in still_parents:
                    vrow = db.get_file_by_checksum(still_parents[cs])
                    if vrow is None:
                        continue
                    fid = int(vrow['id'])
                else:
                    row = db.get_file_by_id(fid)
                    if row is None or row['hidden']:
                        continue
                if fid in seen or fid in trashed:
                    continue
                seen.add(fid)
                results.append({'file_id': fid, 'score': round(float(scores[i]), 4)})
                if len(results) >= limit:
                    return results
            if k >= n:
                return results
            k = min(n, k * 4)

    NO_EMB_HINT = 'Run "Index SigLIP 2 + DINOv2" on /bulk first.'

    def _cards_for_results(results):
        """Enriched grid cards (the same dicts the palette/gallery/macros use, plus 'score')
        for [{'file_id','score'}] results, in order. Additive: callers keep 'results'."""
        rows, scoremap = [], {}
        for r in results:
            fr = db.get_file_by_id(r['file_id'])
            if fr is None:
                continue
            rows.append((fr['id'], fr['path'], True, fr['checksum']))
            scoremap[fr['id']] = r['score']
        return _enrich_rows(rows, scores=scoremap)

    # Text-search models selectable on /semantic. Add more here: key -> (label, embed(q) -> vec, space).
    TEXT_MODELS = {
        'siglip2': ('SigLIP 2', lambda q: _get_siglip_embedder().embed_text(q), 'siglip'),
    }

    def _text_search(model, q, limit, offset):
        """Shared by the JSON endpoint and the /semantic page. Returns the response dict
        ('results' = this page only, plus 'cards', 'has_more', 'offset'); raises HTTPException."""
        q = (q or '').strip()
        if not q:
            raise HTTPException(status_code=400, detail='Empty query.')
        if model not in TEXT_MODELS:
            raise HTTPException(status_code=400, detail=f'Unknown text model {model!r}.')
        limit, offset = max(1, min(int(limit), 500)), max(0, int(offset))
        _label, embed, space = TEXT_MODELS[model]
        try:
            query = np.asarray(embed(q), dtype=np.float32)
        except HTTPException:
            raise
        except Exception as exc:  # hook-allow: broad -- worker down / no GPU / model load: surface the message
            raise HTTPException(status_code=502, detail=f'Could not embed the query: {exc}')
        file_ids, checksums, scores = _score_space(space, query)
        if scores.shape[0] == 0:
            return {'results': [], 'cards': [], 'offset': offset, 'has_more': False,
                    'no_embedding': True, 'message': f'No {space} embeddings exist yet. {NO_EMB_HINT}'}
        ranked = _rank_space_results(file_ids, checksums, scores, offset + limit + 1)
        page = ranked[offset:offset + limit]
        return {'results': page, 'cards': _cards_for_results(page), 'offset': offset,
                'has_more': len(ranked) > offset + limit}

    # ---- "Prompt stream" — /files toolbar's free-text swipe explorer ----------------
    # Pure exploration: a free-text phrase ranks the whole library via the SigLIP 2
    # space (same embed-and-score path as /semantic), and each swipe just biases the
    # NEXT batch's ordering for this session (see the bias block below) — nothing is
    # ever written to the database. There's no label, no "decided" set, no persistence
    # at all, which is what makes this the simplest swipe stream in the app: no
    # onConfirm/onReject/onUndo, just a ranking that nudges itself as you go.

    def _next_prompt_stream_cards(query, count, exclude_ids, bias_file_id=None, bias=None):
        """Rank the whole library against a free-text SigLIP 2 query, best first.
        [{'ref', 'file_id', 'score', ...meta}], same shape every other swipe card gets
        via _attach_file_meta. No bbox: nothing here is ever tagged, so there's nothing
        to highlight.

        Bias mirrors _next_tag_suggestions's single-most-recent-swipe adjustment: the
        last confirmed/rejected card's OWN embedding is dotted against each candidate
        and added to (confirm) or subtracted from (reject) its plain query score, then
        the pool is re-sorted — a lightweight session-only Rocchio nudge, never stored,
        gone the moment the page is closed."""
        try:
            query_vec = np.asarray(_get_siglip_embedder().embed_text(query), dtype=np.float32)
        except HTTPException:
            raise
        except Exception as exc:  # hook-allow: broad -- worker down / no GPU / model load: surface the message
            raise HTTPException(status_code=502, detail=f'Could not embed the query: {exc}')
        file_ids, checksums, scores = _score_space('siglip', query_vec)
        if scores.shape[0] == 0:
            return []
        limit = count * 3 if bias_file_id else count
        pool = _rank_space_results(file_ids, checksums, scores, limit, exclude_ids=exclude_ids)
        if bias_file_id is not None and bias in ('confirm', 'reject'):
            bias_rows = db.get_space_embeddings_for_files('siglip', [bias_file_id])
            if bias_rows:
                bias_vec = np.frombuffer(bias_rows[0][1], dtype=np.float32)
                sign = 1.0 if bias == 'confirm' else -1.0
                ids_, _cs, matrix = db.get_siglip_embeddings_matrix()
                pos = {int(f): i for i, f in enumerate(ids_)}
                # A candidate can be a captured-still's PARENT video (see
                # _rank_space_results' remap) that has no embedding of its own in this
                # matrix — unlike _tag_space_pick, which simply skips those, so the
                # lookup here can't assume every pool id is present. Missing -> no bias
                # contribution for that one candidate, plain query score still applies.
                pool.sort(key=lambda r: r['score'] + (
                    sign * float(matrix[pos[r['file_id']]].dot(bias_vec)) if r['file_id'] in pos else 0.0
                ), reverse=True)
        cards = [{'ref': str(r['file_id']), 'file_id': r['file_id'], 'score': r['score']}
                 for r in pool[:count]]
        return _attach_file_meta(cards)

    @app.post('/api/files/prompt-stream/next')
    def api_next_prompt_stream(body: SwipeExcludeBody, query: str = '', count: int = 10,
                                bias_file_id: str = '', bias: str = ''):
        query = (query or '').strip()
        if not query:
            raise HTTPException(status_code=400, detail='query must not be empty')
        exclude_ids = {int(x) for x in body.exclude if x.isdigit()}
        bias_id = int(bias_file_id) if bias_file_id.strip().isdigit() else None
        cards = _next_prompt_stream_cards(query, max(1, min(int(count), 50)), exclude_ids,
                                           bias_id, bias or None)
        return {'cards': cards}

    def _similar_in_space(space, file_id, limit, base_filter=''):
        row = _file_or_404(file_id)
        file_ids, checksums, matrix = getattr(db, f'get_{space}_embeddings_matrix')()
        hits = np.flatnonzero(file_ids == file_id) if matrix.shape[0] else []
        if len(hits):
            query = matrix[int(hits[0])]
        else:
            # A video not embedded itself yet but with captured stills: query by the mean of
            # its stills' vectors (frame and video are one item).
            query = None
            if os.path.splitext(row['path'])[1].lower() in VIDEO_EXTENSIONS:
                kids = [c['child_checksum'] for c in manual.get_frame_captures_for(row['checksum'])]
                kid_ids = [r['id'] for r in db.get_files_by_checksums(kids)] if kids else []
                vecs = [np.frombuffer(e, dtype=np.float32)
                        for _fid, e in db.get_space_embeddings_for_files(space, kid_ids)]
                if vecs:
                    query = _mean_unit(vecs)
            if query is None:
                return {'results': [], 'cards': [], 'no_embedding': True,
                        'message': f'This photo has no {space} embedding yet. {NO_EMB_HINT}'}
        file_ids, checksums, scores = _score_space(space, query)
        results = _rank_space_results(file_ids, checksums, scores, _search_pool(limit, base_filter),
                                      exclude_ids=(file_id,))
        results = _apply_base_filter(results, base_filter, limit)
        return {'results': results, 'cards': _cards_for_results(results)}

    @app.get('/api/files/{file_id}/similar-dino')
    def api_similar_dino(file_id: int, limit: int = 50):
        """Image -> image similarity in the DINOv2 space (visual/instance similarity)."""
        return _similar_in_space('dino', file_id, limit)

    @app.get('/api/files/{file_id}/similar-siglip')
    def api_similar_siglip(file_id: int, limit: int = 50):
        """Image -> image similarity in the SigLIP 2 space (semantic similarity)."""
        return _similar_in_space('siglip', file_id, limit)

    @app.post('/api/files/{file_id}/text-similarity-search')
    def api_text_similarity_search(file_id: int, body: TextSimilaritySearchBody, limit: int = 50):
        """Find-split 🔍 segment: hybrid text + image-similarity search. `ignore_photo`
        (checked by default in the UI) does plain text -> image search, same ranking math
        as the /semantic page. Unchecked, the query vector blends this photo's own
        SigLIP 2 embedding with the typed text's embedding (normalize(normalize(photo) +
        normalize(text)) -- the standard CLIP-style combined-query trick) so results lean
        toward both "looks like this photo" and the typed phrase. Either way the whole
        library is ranked and the current photo excluded from its own results. Same
        response shape as _similar_in_space/_text_search: 'results' + 'cards', plus
        'no_embedding'/'message' when the space is empty or (blended mode) this photo
        has no embedding yet to blend in."""
        _file_or_404(file_id)
        q = (body.query or '').strip()
        if not q:
            raise HTTPException(status_code=400, detail='Empty query.')
        try:
            text_vec = np.asarray(_get_siglip_embedder().embed_text(q), dtype=np.float32)
        except HTTPException:
            raise
        except Exception as exc:  # hook-allow: broad -- worker down / no GPU / model load: surface the message
            raise HTTPException(status_code=502, detail=f'Could not embed the query: {exc}')
        message = ''
        query = text_vec
        if not body.ignore_photo:
            photo_bytes = db.get_space_embedding('siglip', file_id)
            if photo_bytes is None:
                message = (f'This photo has no siglip embedding yet; searched by text alone. '
                            f'{NO_EMB_HINT}')
            else:
                photo_vec = np.frombuffer(photo_bytes, dtype=np.float32)
                if photo_vec.shape[0] != text_vec.shape[0]:
                    raise HTTPException(status_code=409, detail=(
                        f'Photo embedding dim {photo_vec.shape[0]} != text embedding dim '
                        f'{text_vec.shape[0]}: the model changed; re-run "Index SigLIP 2 + DINOv2".'))
                pnorm, tnorm = float(np.linalg.norm(photo_vec)), float(np.linalg.norm(text_vec))
                photo_unit = photo_vec / pnorm if pnorm > 0 else photo_vec
                text_unit = text_vec / tnorm if tnorm > 0 else text_vec
                query = _mean_unit([photo_unit, text_unit])
        file_ids, checksums, scores = _score_space('siglip', query)
        if scores.shape[0] == 0:
            return {'results': [], 'cards': [], 'no_embedding': True,
                    'message': f'No siglip embeddings exist yet. {NO_EMB_HINT}'}
        results = _rank_space_results(file_ids, checksums, scores, _search_pool(limit, body.base_filter),
                                      exclude_ids=(file_id,))
        results = _apply_base_filter(results, body.base_filter, limit)
        return {'results': results, 'cards': _cards_for_results(results),
                'no_embedding': False, 'message': message}

    def _unified_resolve_names(names, lookup, fuzzy=True):
        """names -> (checksum_sets, resolved, unresolved). `lookup` = {name: set(checksums)}.
        Case-insensitive exact match (several names differing only in case are unioned);
        failing that, a UNIQUE substring match; otherwise the name is unresolved."""
        lower = {}
        for name, cs in lookup.items():
            lower.setdefault(name.lower(), []).append((name, cs))
        sets, resolved, unresolved = [], [], []
        for want in names:
            w = want.strip().lower()
            hits = lower.get(w)
            if hits is None and fuzzy:
                partial = [k for k in lower if w and w in k]
                hits = lower[partial[0]] if len(partial) == 1 else None
            if not hits:
                unresolved.append(want)
                continue
            resolved.append({'query': want, 'name': hits[0][0]})
            sets.append(set().union(*(cs for _n, cs in hits)))
        return sets, resolved, unresolved

    def _unified_filter(parsed, maps):
        """Apply a ParsedQuery's include/exclude filters. Returns (include_set|None,
        exclude_set, resolved{kind:[..]}, unresolved{kind:[..]}). Includes AND together
        (an unresolvable include makes the result empty); excludes are unioned."""
        category_map, tag_map, set_map, identity_map = maps
        set_names = {}
        for s in manual.list_sets():
            set_names.setdefault(s['name'], set()).update(set_map.get(s['id'], ()))
        lookups = {'people': identity_map, 'tags': tag_map, 'sets': set_names,
                   'categories': category_map}
        include, exclude = None, set()
        resolved, unresolved = {}, {}
        for kind, lookup in lookups.items():
            for side in ('include', 'exclude'):
                names = getattr(parsed, f'{kind}_{side}')
                if not names:
                    continue
                sets, res, unres = _unified_resolve_names(names, lookup)
                resolved.setdefault(kind, []).extend({**r, 'negated': side == 'exclude'} for r in res)
                if unres:
                    unresolved.setdefault(kind, []).extend(unres)
                if side == 'exclude':
                    for s in sets:
                        exclude |= s
                else:
                    for s in sets:
                        include = s if include is None else include & s
                    if unres:
                        include = set()
        return include, exclude, resolved, unresolved

    FILTERED_SEARCH_POOL = 500   # candidates ranked before a base_filter prunes them

    def _search_pool(limit, base_filter):
        """How many ranked candidates to fetch: when a base_filter will prune the list, rank
        deep (so enough survive), else just `limit`."""
        return max(limit, FILTERED_SEARCH_POOL) if (base_filter or '').strip() else limit

    def _apply_base_filter(results, base_filter, limit, key='file_id'):
        """Prune ranked `results` (dicts carrying a file id under `key`) with a unified-syntax
        base_filter (@person, #tag, category:x, set:x, `-`/not negation; free text ignored,
        same resolution as /api/search/unified), then cut to `limit`. No filters -> unchanged."""
        from media_manager.search_query import parse_query  # hook-allow: lazy -- pure module
        parsed = parse_query(base_filter or '')
        if not parsed.has_filters():
            return results[:limit]
        set_map = _set_checksums_by_id()
        maps = (_category_checksums_by_name(), _tag_checksums_by_label(), set_map,
                _identity_checksums_by_name(set_map))
        include, exclude, _res, _unres = _unified_filter(parsed, maps)
        ids = [r[key] for r in results]
        checksum_of = {}
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = ','.join('?' * len(chunk))
            for fid, cs in db.conn.execute(f'SELECT id, checksum FROM files_with_path WHERE id IN ({q})', chunk):
                checksum_of[fid] = cs
        kept = []
        for r in results:
            cs = checksum_of.get(r[key])
            if cs is None or cs in exclude or (include is not None and cs not in include):
                continue
            kept.append(r)
        return kept[:limit]

    @app.post('/api/search/unified')
    def api_search_unified(body: UnifiedSearchBody):
        """One query language for the nav search (see media_manager/search_query.py):
        `@person`, `#tag`, `category:x`, `set:x` (quote values with spaces), `not`/`-` to
        negate the next term, everything else = free-text SigLIP 2 query (negated free
        text steers AWAY from it).

        Request: {q, base_filter?, reference_file_id?, limit=50 (1..500), offset=0}.
          - base_filter: same syntax; ONLY its @/#/category:/set: filters are applied
            (ANDed with q's); its free text is ignored (it is a filter, not a ranker).
          - reference_file_id: use that photo's SigLIP 2 embedding as an image query,
            blended with q's text when present (hybrid, like /photo's find pill). The
            reference itself is excluded from results.
        Semantics: includes AND together, excludes are removed. Names resolve
        case-insensitively (exact, else a unique substring). An include that cannot be
        resolved yields NO results (listed in `unresolved`); an unresolved exclude is
        ignored (also listed). Ranking: semantic and/or reference -> by similarity;
        filters only -> newest added first. Hidden/trashed files never appear; captured
        stills surface as their source video. 400 when there is nothing to search.

        Response: {
          results: [{file_id, score|None}], cards: [...enriched grid cards], offset,
          has_more, total_candidates: int|None (files passing the filters; None when no
          filters), mode: 'semantic'|'filter'|'hybrid',  # hybrid = filters + ranking
          interpretation: {query: <ParsedQuery dict>, base: <ParsedQuery dict>|null,
            resolved: {people|tags|sets|categories: [{query, name, negated}]},
            unresolved: {kind: [names]}, reference_file_id},
          no_embedding: bool, message: str }
        ParsedQuery dict keys: {people,tags,categories,sets}_{include,exclude} (lists of
        str), semantic_positive, semantic_negative."""
        from media_manager.search_query import parse_query  # hook-allow: lazy -- pure module
        parsed, base = parse_query(body.q), parse_query(body.base_filter)
        merged = parse_query('')
        for kind in ('people', 'tags', 'categories', 'sets'):
            for side in ('include', 'exclude'):
                attr = f'{kind}_{side}'
                setattr(merged, attr, getattr(parsed, attr) + getattr(base, attr))
        limit, offset = max(1, min(int(body.limit), 500)), max(0, int(body.offset))
        pos, neg = parsed.semantic_positive, parsed.semantic_negative
        ref_id = body.reference_file_id
        if ref_id is not None:
            _file_or_404(ref_id)
        if merged.is_empty() and not pos and not neg and ref_id is None:
            raise HTTPException(status_code=400, detail='Empty query.')

        set_map = _set_checksums_by_id()
        maps = (_category_checksums_by_name(), _tag_checksums_by_label(), set_map,
                _identity_checksums_by_name(set_map))
        include, exclude, resolved, unresolved = _unified_filter(merged, maps)
        has_filters = merged.has_filters()
        interpretation = {'query': parsed.to_dict(), 'base': base.to_dict() if body.base_filter.strip() else None,
                          'resolved': resolved, 'unresolved': unresolved, 'reference_file_id': ref_id}

        def respond(page, has_more, mode, total, message='', no_embedding=False):
            return {'results': page, 'cards': _cards_for_results(page), 'offset': offset,
                    'has_more': has_more, 'total_candidates': total, 'mode': mode,
                    'interpretation': interpretation, 'no_embedding': no_embedding,
                    'message': message}

        candidates = None
        if has_filters:
            candidates = (include if include is not None else None)
            if candidates is None:
                # Exclude-only: every non-hidden file minus the excluded ones.
                candidates = {r[0] for r in db.conn.execute('SELECT checksum FROM files_with_path WHERE hidden = 0')}
            candidates = candidates - exclude
        total = len(candidates) if candidates is not None else None

        if not (pos or neg or ref_id is not None):
            rows = [r for r in _ordered_rows(candidates, 'added', 'desc') if not r['hidden']]
            trashed = _trashed_file_ids()
            rows = [r for r in rows if r['id'] not in trashed]
            page = [{'file_id': r['id'], 'score': None} for r in rows[offset:offset + limit]]
            return respond(page, len(rows) > offset + limit, 'filter', total)

        # ---- semantic / reference ranking ----
        def embed(text):
            try:
                v = np.asarray(_get_siglip_embedder().embed_text(text), dtype=np.float32)
            except HTTPException:
                raise
            except Exception as exc:  # hook-allow: broad -- worker down / no GPU / model load: surface the message
                raise HTTPException(status_code=502, detail=f'Could not embed the query: {exc}')
            n = float(np.linalg.norm(v))
            return v / n if n > 0 else v

        message = ''
        parts = []
        if pos:
            parts.append(embed(pos))
        if ref_id is not None:
            ref_bytes = db.get_space_embedding('siglip', ref_id)
            if ref_bytes is None:
                message = f'The reference photo has no siglip embedding yet. {NO_EMB_HINT}'
            else:
                rv = np.frombuffer(ref_bytes, dtype=np.float32)
                n = float(np.linalg.norm(rv))
                parts.append(rv / n if n > 0 else rv)
        if parts:
            query = _mean_unit(parts)
            if neg:
                query = query - 0.5 * embed(neg)
        elif neg:
            query = -embed(neg)
        else:   # reference without embedding and no text: nothing to rank by
            return respond([], False, 'semantic', total, message, no_embedding=True)
        file_ids, checksums, scores = _score_space('siglip', query)
        if scores.shape[0] == 0:
            return respond([], False, 'semantic', total, f'No siglip embeddings exist yet. {NO_EMB_HINT}',
                           no_embedding=True)
        if candidates is not None:
            # A candidate video's captured stills carry its embedding too (see _rank_space_results).
            allowed = set(candidates)
            for still, parent in manual.get_all_frame_capture_parents().items():
                if parent in allowed:
                    allowed.add(still)
            keep = np.fromiter((c in allowed for c in checksums), dtype=bool, count=len(checksums))
            file_ids, scores = file_ids[keep], scores[keep]
            checksums = [c for c, k in zip(checksums, keep) if k]
        exclude_ids = (ref_id,) if ref_id is not None else ()
        ranked = _rank_space_results(file_ids, checksums, scores, offset + limit + 1, exclude_ids=exclude_ids)
        page = ranked[offset:offset + limit]
        return respond(page, len(ranked) > offset + limit, 'hybrid' if has_filters else 'semantic',
                       total, message)

    @app.get('/semantic', response_class=HTMLResponse)
    def semantic_page(request: Request, q: str = '', model: str = 'siglip2', page: int = 1):
        """Full results page for text -> image semantic search (palette 'Browse results')."""
        page = max(1, page)
        per_page = 60
        q = q.strip()
        files, message, no_embedding, has_more = [], '', False, False
        if model not in TEXT_MODELS:
            model = 'siglip2'
        if q:
            try:
                d = _text_search(model, q, per_page, (page - 1) * per_page)
                files, has_more = d['cards'], d['has_more']
                no_embedding, message = bool(d.get('no_embedding')), d.get('message', '')
            except HTTPException as exc:
                message = str(exc.detail)
        # 'Group sets' (display only), PER PAGE: _text_search returns one page of ranked
        # results (no full ordered list without re-ranking the whole pool), so a set whose
        # photos straddle two pages shows as a set card on each page with its partial count.
        grouped_files = None
        if files:
            collapsed = _collapse_grid_cards(files)
            if any(c.get('kind') == 'set' for c in collapsed):
                grouped_files = collapsed
        return templates.TemplateResponse(request, 'semantic.html', {
            'q': q, 'model': model, 'page': page, 'files': files, 'grouped_files': grouped_files,
            'message': message,
            'no_embedding': no_embedding, 'has_more': has_more,
            'models': [(k, v[0]) for k, v in TEXT_MODELS.items()],
            'all_categories': _all_categories_for_nav(),
        })

    def _unphashed_images():
        """(fid, rel_path) for IMAGES only — the phasher ignores videos (their frames
        come from the separate Capture-frames job)."""
        return [
            (fid, rel_path) for fid, rel_path in db.get_unphashed_files(limit=None)
            if os.path.splitext(rel_path)[1].lower() in IMAGE_EXTENSIONS
        ]

    def _phash_one(fid, rel_path):
        """pHash one image from its cached thumbnail (made if absent) + record the
        original's dimensions. True when the phash row was written."""
        abs_path = _live_abs_path(fid, rel_path)
        if abs_path is None:
            errors.log(rel_path, 'phash: file not on disk')
            return False
        try:
            thumb_path = os.path.join(thumbs_dir, f'{fid}.jpg')
            if not os.path.isfile(thumb_path):
                status, msg = _make_thumbnail(abs_path, thumb_path)
                if msg:
                    errors.log(rel_path, msg)
                if status == THUMB_DAMAGED:
                    # The thumbnail's decode verdict on the source: persist the flag
                    # WITH the reason so the Damaged bucket can say why (and the
                    # job loop's failed count already covers it). _make_thumbnail
                    # has already classified via _decode_failure / is_decode_error,
                    # so msg here IS the decoder's text — no re-classification.
                    reason = msg or 'phash: thumbnail decode failed'
                    errors.log(rel_path, f'phash → marked damaged: {reason}')
                    db.mark_broken(fid, reason=reason)
                    return False
                if status != THUMB_OK:
                    # THUMB_SAVE_FAILED: our side (ENOSPC/EACCES/EIO, an infra read
                    # error) — logged above, never marked, retried next run.
                    return False
            with PILImage.open(thumb_path) as im:
                ph, dh = phasher.compute_hashes(im)
            w = h = None
            try:
                with PILImage.open(abs_path) as orig:  # header-only, true dims
                    w, h = orig.width, orig.height
            except Exception:  # hook-allow: broad — header read is best-effort
                pass
            db.insert_phash(fid, ph.to_bytes(8, 'big'), dh.to_bytes(8, 'big'),
                            w, h, phasher.ALGO_TAG)
            return True
        except Exception as exc:  # hook-allow: broad — per-item; one bad file must not sink the batch
            errors.log(rel_path, f'phash: {exc}')
            return False

    def _process_phash(candidates, on_progress, should_stop=_never):
        """pHash each (fid, rel_path) — the loop shared by the /bulk job and the folder
        ML job. on_progress(done, failed) after each file, should_stop() before each.
        Returns (done, failed)."""
        done = failed = 0
        for fid, rel_path in candidates:
            if should_stop():
                break
            if not _phash_one(fid, rel_path):
                failed += 1
            done += 1
            on_progress(done, failed)
        return done, failed

    @app.post('/api/phash/start')
    def api_phash_start(include_trashed: bool = False):
        """Perceptual-hash every IMAGE with none yet (near-duplicate detection). Hashes
        the cached 400px thumbnail (cheap, plenty for pHash) and records the ORIGINAL
        pixel dimensions so a later merge can keep the highest-resolution copy. Ignores
        videos entirely — those are handled by the Capture-frames job, which this job
        then treats as already-present frames. CPU-only; no worker or model."""

        if phash_job['running']:
            return {'started': False, 'message': 'Perceptual hashing already running.'}
        candidates = _drop_trashed(_unphashed_images(), include_trashed)
        phash_job.update(running=True, done=0, total=len(candidates), error=None)
        if (busy := _folder_ml_holds('phash', phash_job)):
            return {'started': False, 'message': busy}

        def _run():
            try:
                _process_phash(candidates, lambda d, _f: phash_job.update(done=d))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                phash_job['error'] = compute.job_error_text(exc)
            finally:
                phash_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': phash_job['total']}

    @app.get('/api/phash/status')
    def api_phash_status():
        return {
            'running': phash_job['running'],
            'done': phash_job['done'],
            'total': phash_job['total'],
            'error': phash_job['error'],
            'pending': len(_unphashed_images()),
        }

    def _videos_needing_frames():
        """(fid, rel_path, checksum) for healthy videos with fewer than 3 captured stills."""
        counts = manual.get_capture_counts_by_parent()
        return [(fid, path, cs) for fid, path, cs in db.get_video_files(list(VIDEO_EXTENSIONS))
                if counts.get(cs, 0) < 3]

    def _process_capture_frames(candidates, on_progress, should_stop=_never):
        """Capture the stills of each (fid, rel_path) video — the loop shared by the
        /bulk job and the folder ML job. on_progress(done, failed) after each video
        (a missing, damaged or erroring one counts as failed), should_stop() before
        each. Returns (done, failed)."""
        done = failed = 0
        for fid, rel_path in candidates:
            if should_stop():
                break
            abs_path = _live_abs_path(fid, rel_path)
            if abs_path is None:
                errors.log(rel_path, 'capture-frames: file not on disk')
                done += 1; failed += 1; on_progress(done, failed); continue
            try:
                parent_row = db.get_file_by_id(fid)
                frames, all_ok = phasher.extract_video_frames(abs_path)
                for time_ms, jpeg in frames:
                    _save_captured_still(parent_row, jpeg, time_ms)
                if not all_ok:
                    # The same text errors.log gets, so the Damaged bucket can show
                    # it too (files.broken_reason) — see mark_broken.
                    db.mark_broken(fid, reason='capture-frames: video damaged — only '
                                   f'{len(frames)}/{len(phasher.VIDEO_FRACTIONS)} frames captured')
                    errors.log(rel_path, 'capture-frames: video damaged — only '
                               f'{len(frames)}/{len(phasher.VIDEO_FRACTIONS)} frames captured')
                    failed += 1
            except Exception as exc:  # hook-allow: broad — per-item; one bad file must not sink the batch
                errors.log(rel_path, f'capture-frames: {exc}')
                failed += 1
            done += 1
            on_progress(done, failed)
        return done, failed

    @app.post('/api/capture-frames/start')
    def api_capture_frames_start(include_trashed: bool = False):
        """Capture real still frames from every video at 10/25/50/75/90% of playback,
        saved through the existing frame-capture architecture (hidden JPEGs linked to the
        source video via frame_captures — same as the in-viewer capture button). The image
        phasher then hashes those stills like any photo; that's how videos join near-dup
        detection (incl. screenshot↔video), with no separate 'phash frame' concept. A video
        with >=3 captured stills is skipped; if any of the five fails to decode the video is
        flagged damaged (files.broken). CPU-only."""

        if capture_frames_job['running']:
            return {'started': False, 'message': 'Frame capture already running.'}
        candidates = _drop_trashed(_videos_needing_frames(), include_trashed)
        capture_frames_job.update(running=True, done=0, total=len(candidates), error=None,
                                  cancel_requested=False)
        if (busy := _folder_ml_holds('stills', capture_frames_job)):
            return {'started': False, 'message': busy}

        def _run():
            try:
                _process_capture_frames([(fid, rel) for fid, rel, _cs in candidates],
                                        lambda d, _f: capture_frames_job.update(done=d),
                                        should_stop=_cancel_check(capture_frames_job))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                capture_frames_job['error'] = compute.job_error_text(exc)
            finally:
                capture_frames_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': capture_frames_job['total']}

    @app.get('/api/capture-frames/status')
    def api_capture_frames_status():
        return {
            'running': capture_frames_job['running'],
            'done': capture_frames_job['done'],
            'total': capture_frames_job['total'],
            'error': capture_frames_job['error'],
            'pending': len(_videos_needing_frames()),
        }

    # Video-face-scan quality/dedup knobs. Video frames are far noisier than photos
    # (motion blur, tiny background faces, profile views), so the scan must be much
    # stricter than per-photo detection or it produces a flood of trash matches and
    # dozens of junk stills per video. The scan CLUSTERS faces across sampled frames and
    # only captures a person who RECURS — a real person appears in many frames; a
    # spurious one-frame detection doesn't.
    VIDEO_FACE_DET_MIN = 0.65        # min detection confidence (detector floors at 0.5)
    VIDEO_FACE_MIN_PX = 48           # min face box side in px — drop tiny background faces
    VIDEO_FACE_CLUSTER_SIM = 0.5     # cosine at/above which frames are the SAME person
    VIDEO_FACE_MIN_APPEARANCES = 3   # a person must recur in >= this many sampled frames
    VIDEO_FACE_MAX_CAPTURES = 12     # hard cap of new stills captured per video
    VIDEO_FACE_MAX_CLUSTERS = 200    # memory backstop for a pathological crowd video
    # Cosine at/above which a candidate is the same as someone ALREADY on the video.
    VIDEO_FACE_DEDUP_THRESHOLD = 0.5

    def _videos_needing_face_scan():
        """(fid, rel_path, checksum) for healthy videos NOT yet face-scanned by the bulk
        video-face job (skip list = video_frame_scans marker)."""
        scanned = manual.get_frame_scanned_video_checksums()
        return [(fid, path, cs) for fid, path, cs in db.get_video_files(list(VIDEO_EXTENSIONS))
                if cs not in scanned]

    def _known_people_for_video(video_cs):
        """Seed the per-video dedup: (known_identity_names:set, known_embeddings:list[np]).
        People already credited to the video (whole-photo assignments) + the faces on its
        existing captured stills, so a scan doesn't re-capture someone already found."""
        known_names = set(manual.get_identities_assigned_to_photo(video_cs))
        child_css = [c['child_checksum'] for c in manual.get_frame_captures_for(video_cs)]
        known_embs = []
        if child_css:
            for names in manual.get_identities_for_checksums(child_css).values():
                known_names.update(names)
            for ccs in child_css:
                frow = db.get_file_by_checksum(ccs)
                if frow is None:
                    continue
                for face in db.get_faces_for_file(frow['id']):
                    eb = db.get_face_embedding(face['id'])
                    if eb:
                        known_embs.append(np.frombuffer(eb, dtype=np.float32))
        return known_names, known_embs

    def _process_video_face_scan(candidates, detector, counters, on_progress, should_stop=_never,
                                 capture_unmatched=True, threshold=None):
        """Face-scan each (fid, rel_path, checksum) video — the per-video loop shared by
        the /bulk job and the folder ML job (see api_scan_video_faces_start for what a
        scan does). counters['matched'] / counters['captured'] are bumped per capture;
        on_progress(done, failed) after each video, should_stop() before each. A video
        is marked scanned only when its scan completed (or its file is gone). Returns
        (done, failed)."""
        done = failed = 0
        for fid, rel_path, video_cs in candidates:
            if should_stop():
                break
            abs_path = _live_abs_path(fid, rel_path)
            if abs_path is None:
                errors.log(rel_path, 'scan-video-faces: file not on disk')
                manual.mark_video_frame_scanned(video_cs)  # don't retry a missing file
                done += 1; failed += 1; on_progress(done, failed); continue
            try:
                video_row = db.get_file_by_id(fid)
                known_names, known_embs = _known_people_for_video(video_cs)

                # --- Pass 1: cluster quality faces across all sampled frames. ---
                # Each cluster tracks its count (recurrence) and keeps the SINGLE
                # best-quality frame as the representative to capture + match on.
                clusters = []  # {emb, count, best_score, jpeg, bbox, time_ms}

                def _add_face(f, jpeg, time_ms):
                    bbox = f['bbox']
                    if f['det_score'] < VIDEO_FACE_DET_MIN:
                        return  # weak/blurry detection
                    if min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < VIDEO_FACE_MIN_PX:
                        return  # tiny background face
                    vec = np.frombuffer(f['embedding'].tobytes(), dtype=np.float32)
                    best_i, best_sim = -1, VIDEO_FACE_CLUSTER_SIM
                    for i, c in enumerate(clusters):
                        sim = float(c['emb'].dot(vec))
                        if sim >= best_sim:
                            best_sim, best_i = sim, i
                    if best_i >= 0:
                        c = clusters[best_i]
                        c['count'] += 1
                        if f['det_score'] > c['best_score']:
                            c.update(emb=vec, best_score=f['det_score'], jpeg=jpeg,
                                     bbox=bbox, time_ms=time_ms)
                    elif len(clusters) < VIDEO_FACE_MAX_CLUSTERS:
                        clusters.append({'emb': vec, 'count': 1, 'best_score': f['det_score'],
                                         'jpeg': jpeg, 'bbox': bbox, 'time_ms': time_ms})

                batch = []  # (time_ms, jpeg, tmp_path)

                def _flush():
                    if not batch:
                        return
                    try:
                        results = detector.detect_faces([b[2] for b in batch])
                    finally:
                        for b in batch:
                            try: os.unlink(b[2])
                            except OSError: pass
                    for (t_ms, jpeg, _p), res in zip(batch, results):
                        _, faces, ferr = res
                        if ferr or not faces:
                            continue
                        for f in faces:
                            _add_face(f, jpeg, t_ms)
                    batch.clear()

                for time_ms, jpeg in phasher.iter_video_frames_sampled(abs_path):
                    tmp = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
                    tmp.write(jpeg); tmp.close()
                    batch.append((time_ms, jpeg, tmp.name))
                    if len(batch) >= 8:
                        _flush()
                _flush()

                # --- Pass 2: capture the recurring people, best cluster first. ---
                captured_here = 0
                for c in sorted(clusters, key=lambda c: (c['count'], c['best_score']), reverse=True):
                    if c['count'] < VIDEO_FACE_MIN_APPEARANCES:
                        continue  # one-frame blip → trash, skip
                    if captured_here >= VIDEO_FACE_MAX_CAPTURES:
                        break
                    emb_bytes = c['emb'].tobytes()
                    name, _score = manual.find_matching_identity(emb_bytes, threshold=threshold)
                    if name is not None:
                        if name in known_names:
                            continue  # already have this person on the video
                    else:
                        if not capture_unmatched:
                            continue
                        if any(float(e.dot(c['emb'])) >= VIDEO_FACE_DEDUP_THRESHOLD for e in known_embs):
                            continue  # same unknown person already on the video
                    child_id = _save_captured_still(video_row, c['jpeg'], c['time_ms'])
                    child = db.get_file_by_id(child_id)
                    face_db_id = db.add_manual_face(child_id, c['bbox'], emb_bytes, c['best_score'])
                    if name is not None:
                        manual.promote_auto_face(face_db_id, child['checksum'], c['bbox'],
                                                 emb_bytes, name, None, None, auto_matched=True)
                        # Keep media.db's handled mirror in step with the new
                        # decision (see _confirm_auto_face).
                        db.mark_faces_handled([face_db_id])
                        _link_face_match_to_video(child['checksum'], name)
                        known_names.add(name)
                        counters['matched'] += 1
                    known_embs.append(c['emb'])
                    captured_here += 1
                    counters['captured'] += 1

                manual.mark_video_frame_scanned(video_cs)
            except Exception as exc:  # hook-allow: broad — per-item; one bad file must not sink the batch
                errors.log(rel_path, f'scan-video-faces: {exc}')
                failed += 1
            done += 1
            on_progress(done, failed)
        return done, failed

    @app.post('/api/scan-video-faces/start')
    def api_scan_video_faces_start(include_trashed: bool = False, capture_unmatched: bool = True,
                                   threshold: float = None):
        """Sample every not-yet-scanned video at ~1 fps, then CLUSTER the detected faces
        across frames and capture a still only for a person who RECURS (>= a few frames) —
        so noisy one-frame detections and tiny/blurry background faces don't become junk
        stills or trash matches. Quality-gated (min detection confidence + min face size);
        each captured person uses their BEST-quality frame, which also makes the match more
        reliable. `capture_unmatched` (toggle): off = only clusters matching a known person
        are captured. `threshold` (confidence slider) is the auto-match cutoff. New people
        are deduped against those already on the video; captures are capped per video.
        Videos are marked scanned so re-runs skip them."""

        if video_face_scan_job['running']:
            return {'started': False, 'message': 'Video face scan already running.'}
        candidates = _drop_trashed(_videos_needing_face_scan(), include_trashed)
        video_face_scan_job.update(running=True, done=0, total=len(candidates),
                                   matched=0, captured=0, error=None, cancel_requested=False)
        if (busy := _folder_ml_holds('video_faces', video_face_scan_job)):
            return {'started': False, 'message': busy}

        def _run():
            try:
                _process_video_face_scan(
                    candidates, _get_face_detector(), video_face_scan_job,
                    lambda d, _f: video_face_scan_job.update(done=d),
                    capture_unmatched=capture_unmatched, threshold=threshold,
                    should_stop=_cancel_check(video_face_scan_job))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                video_face_scan_job['error'] = compute.job_error_text(exc)
            finally:
                video_face_scan_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': video_face_scan_job['total']}

    @app.get('/api/scan-video-faces/status')
    def api_scan_video_faces_status():
        return {
            'running': video_face_scan_job['running'],
            'done': video_face_scan_job['done'],
            'total': video_face_scan_job['total'],
            'matched': video_face_scan_job['matched'],
            'captured': video_face_scan_job['captured'],
            'error': video_face_scan_job['error'],
            'pending': len(_videos_needing_face_scan()),
        }

    def _faces_needing_age():
        """Checksums with a named face but no age estimate yet — the bulk age job's
        work list."""
        return manual.get_all_checksums_with_named_face() - manual.get_checksums_with_age_estimate()

    @app.post('/api/estimate-age/start')
    def api_estimate_age_start(include_trashed: bool = False):
        """Estimate age/gender for every photo that has a named face but no estimate yet
        (MiVOLO in its isolated venv, via subprocess — see age_estimator.py). One pass per
        photo; skips photos already estimated."""

        if estimate_age_job['running']:
            return {'started': False, 'message': 'Age estimation already running.'}
        candidates = list(_faces_needing_age())
        if not include_trashed:
            trashed = manual.get_trashed_checksums()
            candidates = [cs for cs in candidates if cs not in trashed]
        estimate_age_job.update(running=True, done=0, total=len(candidates), error=None, failed=0,
                                cancel_requested=False)

        def _run():
            try:
                estimator = _get_age_estimator()
                done = 0
                consecutive_failures = 0
                for checksum in candidates:
                    if estimate_age_job.get('cancel_requested'):
                        break
                    row = db.get_file_by_checksum(checksum)
                    if row is None:
                        done += 1; estimate_age_job['done'] = done; continue
                    file_id = row['id']
                    abs_path = _live_abs_path(file_id, row['path'])
                    faces = _combined_faces_for_file(file_id, checksum)
                    if abs_path is None or not faces:
                        done += 1; estimate_age_job['done'] = done; continue
                    photo_failed = False
                    try:
                        results = estimator.estimate(abs_path, faces)
                        good, failed = _split_age_results(results)
                        for r in failed:
                            errors.log(row['path'], f"estimate-age {r.get('face_ref')}: {r['error']}")
                        # Only real estimates are saved: an errored face stays un-estimated
                        # and an all-error photo stays in _faces_needing_age for a retry.
                        if good:
                            manual.save_age_estimates(checksum, good, MODEL_ID)
                        photo_failed = bool(failed) and not good
                    except Exception as exc:  # hook-allow: broad — per-item; one bad file must not sink the batch
                        errors.log(row['path'], f'estimate-age: {exc}')
                        photo_failed = True
                    done += 1
                    estimate_age_job['done'] = done
                    if photo_failed:
                        estimate_age_job['failed'] += 1
                        consecutive_failures += 1
                        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                            raise RuntimeError(
                                f'Aborted: age estimation failed on {consecutive_failures} photos '
                                'in a row — the estimator looks broken (see errors.log). '
                                'Failed photos were not marked done and will be retried.')
                    else:
                        consecutive_failures = 0
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                estimate_age_job['error'] = compute.job_error_text(exc)
            finally:
                estimate_age_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': estimate_age_job['total']}

    @app.get('/api/estimate-age/status')
    def api_estimate_age_status():
        return {
            'running': estimate_age_job['running'],
            'done': estimate_age_job['done'],
            'total': estimate_age_job['total'],
            'error': estimate_age_job['error'],
            'failed': estimate_age_job['failed'],
            'pending': len(_faces_needing_age()),
        }

    # ------------------------------------------------------------------
    # NSFW scoring (nsfw_detector.py): NudeNet detections -> 0..1 per photo, stored in
    # manual.nsfw_scores. Runs on the worker when one is configured (torch-free ONNX), else
    # locally (needs the `nudenet` package). The raw detections are stored, so changing the
    # label weights + POST /api/nsfw-scan/rescore re-scores without re-scanning.
    # ------------------------------------------------------------------
    NSFW_FLAG_THRESHOLD = 0.5
    NSFW_BATCH = 16

    def _nsfw_candidates(include_trashed=False, rescan=False):
        """[(checksum, rel_path, file_id)] of non-hidden images still to scan (hidden = captured
        video stills / generated files — never offered, same rule as the library listings)."""
        done = set() if rescan else manual.get_nsfw_scanned_checksums()
        trashed = set() if include_trashed else manual.get_trashed_checksums()
        cur = db.conn.cursor()
        cur.execute('SELECT id, path, checksum FROM files_with_path WHERE hidden = 0')
        return [(cs, path, fid) for fid, path, cs in cur.fetchall()
                if cs and cs not in done and cs not in trashed
                and os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS]

    def _nsfw_prepare(abs_path):
        """Upright, shrunk JPEG bytes of a photo — small to upload (the model sees 320 px)."""
        import io
        img = open_upright_rgb(abs_path)
        if max(img.size) > 960:
            img.thumbnail((960, 960))
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=88)
        return buf.getvalue()

    def _nsfw_pending_count():
        return len(_nsfw_candidates())

    @app.post('/api/nsfw-scan/start')
    def api_nsfw_scan_start(include_trashed: bool = False, rescan: bool = False):
        """Score every not-yet-scanned image for NSFW content (rescan=true redoes all)."""
        if nsfw_scan_job['running']:
            return {'started': False, 'message': 'NSFW scan already running.'}
        candidates = _nsfw_candidates(include_trashed, rescan)
        nsfw_scan_job.update(running=True, done=0, total=len(candidates), error=None, failed=0,
                             flagged=0, cancel_requested=False)

        def _run():
            from concurrent.futures import ThreadPoolExecutor
            try:
                use_worker = _worker_client is not None and _worker_client.is_configured()
                local = None if use_worker else nsfw_detector.get_detector().load()
                consecutive_failures = 0

                def prep(item):
                    cs, rel, fid = item
                    abs_path = _live_abs_path(fid, rel)
                    if abs_path is None:
                        return item, None, 'file missing on disk'
                    try:
                        return item, _nsfw_prepare(abs_path), None
                    except Exception as exc:  # hook-allow: broad — per-item isolation
                        return item, None, f'decode failed: {exc}'

                with ThreadPoolExecutor(max_workers=4) as pool:
                    for i in range(0, len(candidates), NSFW_BATCH):
                        if nsfw_scan_job.get('cancel_requested'):
                            break
                        prepared = list(pool.map(prep, candidates[i:i + NSFW_BATCH]))
                        ok = [(it, data) for it, data, err in prepared if data is not None]
                        failed = 0
                        for it, data, err in prepared:
                            if data is None:
                                errors.log(it[1], f'nsfw-scan: {err}')
                                failed += 1
                        if ok:
                            if use_worker:
                                resp = _worker_client.nsfw_scan([(it[1], data) for it, data in ok])
                                results = resp['results']
                                model = resp.get('model') or nsfw_detector.MODEL_ID
                            else:
                                results = []
                                for it, data in ok:
                                    try:
                                        results.append({'detections': local.detect(data), 'error': None})
                                    except ImportError:
                                        raise
                                    except Exception as exc:  # hook-allow: broad — per-item
                                        results.append({'detections': [], 'error': str(exc)})
                                model = local.model_id
                            for (it, _data), r in zip(ok, results):
                                if r.get('error'):
                                    errors.log(it[1], f"nsfw-scan: {r['error']}")
                                    failed += 1
                                    continue
                                score = manual.save_nsfw_scan(it[0], r['detections'], model)
                                if score >= NSFW_FLAG_THRESHOLD:
                                    nsfw_scan_job['flagged'] += 1
                        nsfw_scan_job['done'] = min(len(candidates), i + NSFW_BATCH)
                        nsfw_scan_job['failed'] += failed
                        consecutive_failures = consecutive_failures + 1 if failed and failed == len(prepared) else 0
                        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                            raise RuntimeError(
                                f'Aborted: {consecutive_failures} batches in a row failed entirely '
                                '— the scanner looks broken (see errors.log). Failed photos were '
                                'not marked done and will be retried.')
            except ImportError as exc:
                nsfw_scan_job['error'] = (f'nudenet is not installed here ({exc}); install it '
                                          '(uv pip install nudenet) or configure the worker.')
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                nsfw_scan_job['error'] = compute.job_error_text(exc)
            finally:
                nsfw_scan_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': nsfw_scan_job['total']}

    @app.get('/api/nsfw-scan/status')
    def api_nsfw_scan_status():
        j = nsfw_scan_job
        out = {k: j[k] for k in ('running', 'done', 'total', 'error', 'failed', 'flagged')}
        out['cancelled'] = bool(j.get('cancel_requested')) and not j['running']
        # 'pending' re-reads every file row; the button polls every 1.5 s while running, so only
        # compute it when idle (while running the remaining work is just total - done).
        out['pending'] = max(0, j['total'] - j['done']) if j['running'] else _nsfw_pending_count()
        return out

    @app.post('/api/nsfw-scan/rescore')
    def api_nsfw_rescore():
        """Recompute all scores from the stored raw detections (after tuning LABEL_WEIGHTS)."""
        return {'rescored': manual.rescore_nsfw()}

    def _faceless_images():
        """(fid, rel_path) for IMAGES with no faces detected yet (excludes .noface).
        Captured video stills are hidden .jpgs and are INCLUDED here on purpose, so face
        detection runs on video frames too — get_unface_indexed_files doesn't filter
        hidden."""
        return [
            (fid, rel_path) for fid, rel_path in db.get_unface_indexed_files(limit=None)
            if os.path.splitext(rel_path)[1].lower() in IMAGE_EXTENSIONS
        ]

    def _trashed_file_ids():
        """file_ids currently in the trash — bulk jobs skip these by default (a trashed
        file is on its way out, no point re-processing it). Trash is small, so resolving
        each checksum→id is cheap; recomputed per job start."""
        ids = set()
        for cs in manual.get_trashed_checksums():
            r = db.get_file_by_checksum(cs)
            if r is not None:
                ids.add(r['id'])
        return ids

    def _drop_trashed(candidates, include_trashed, fid_pos=0):
        """Filter trashed file_ids out of a bulk-job candidate list unless include_trashed.
        `fid_pos` is the tuple index holding the file_id (0 for (fid, ...) rows)."""
        if include_trashed:
            return candidates
        tset = _trashed_file_ids()
        if not tset:
            return candidates
        return [c for c in candidates if c[fid_pos] not in tset]

    def _link_face_match_to_video(child_checksum, name):
        """If `child_checksum` is a captured video still, credit the match to the SOURCE
        video too: a whole-photo identity assignment on the parent's checksum. So a face
        matched in a frame labels the video itself, not just the hidden still."""
        cap = manual.get_parent_capture(child_checksum)
        if cap:
            manual.assign_identity_to_photo(cap['parent_checksum'], name)

    def _collapse_face_cards_to_video(cards):
        """Repoint face-suggestion cards that live on a captured video still to their
        SOURCE video (in place, by 'file_id') — the user reviews the frame's face crop
        (still keyed by the card's `ref`) but sees/links to the video, never the hidden
        still. Call BEFORE _attach_file_meta so filename/meta come from the video."""
        for c in cards:
            row = db.get_file_by_id(c['file_id'])
            if row is None:
                continue
            cap = manual.get_parent_capture(row['checksum'])
            if cap:
                vid = db.get_file_by_checksum(cap['parent_checksum'])
                if vid is not None:
                    c['file_id'] = vid['id']
                    if 'path' in c:
                        c['path'] = vid['path']
                    if 'filename' in c:
                        c['filename'] = os.path.basename(vid['path'])
        return cards

    def _canonical_checksum(checksum):
        """A captured video still is indistinguishable from its source video for
        the end user, so item-level actions (set membership, studios, …) operate
        on the VIDEO. Returns the source video's checksum when `checksum` is a
        captured still, else `checksum` unchanged."""
        cap = manual.get_parent_capture(checksum)
        if cap and db.get_file_by_checksum(cap['parent_checksum']) is not None:
            return cap['parent_checksum']
        return checksum

    def _process_detect_faces(candidates, detector, counters, on_progress, should_stop=_never,
                              threshold=None):
        """Detect + auto-match faces on each (fid, rel_path) -- the loop shared by the /bulk
        job and the folder ML job. counters['matched'] is bumped per auto-match;
        on_progress(done, failed) after each file; should_stop() before each batch and each
        file's write (the rest of a stopped batch stays undetected). Returns (done, failed).

        Batches are `detector.batch_size` files (8 for the local detector, larger for the
        worker, which keeps several requests in flight inside one detect_faces call). While
        a batch's results are being written, the NEXT batch is already being detected (one
        batch of read-ahead; a stop/error just discards it). A batch's face rows go into
        ONE transaction and the per-face embedding comes with the face query."""
        from concurrent.futures import ThreadPoolExecutor  # hook-allow: lazy -- stdlib, local use
        model_id = detector.model_id(detector._model_name)
        bsize = max(1, int(getattr(detector, 'batch_size', 8) or 8))
        done = failed = 0
        # Live diagnostics (img/s EMA, ETA, per-stage %, in-flight utilisation): the detector
        # aggregates the worker's per-stage timings; we add DB-write time and job wall.
        ft, fl = getattr(detector, 'face_timing', None), getattr(detector, 'flight', None)
        if ft is not None:
            ft.reset()
        if fl is not None:
            fl.reset()
        t_job = time.perf_counter()
        st = {'db_s': 0.0, 't_prev': t_job, 'n_prev': 0, 'ema': None}

        def _publish_stats():
            now = time.perf_counter()
            if done > st['n_prev']:
                rate = (done - st['n_prev']) / max(now - st['t_prev'], 1e-9)
                # recent-rate EMA: the since-start average carries model load / warm-up
                st['ema'] = rate if st['ema'] is None else 0.7 * st['ema'] + 0.3 * rate
                st['t_prev'], st['n_prev'] = now, done
            try:
                counters.update(face_timing.job_stats(
                    ft.snapshot() if ft is not None else {}, fl.snapshot() if fl is not None else None,
                    now - t_job, st['db_s'], done, len(candidates), st['ema']),
                    transport_mode=getattr(detector, 'transport_mode', None))
            except Exception:  # hook-allow: broad -- diagnostics must never break the job
                traceback.print_exc()

        def _write_and_match(pending):
            """Insert the pending (fid, faces) rows in one transaction, then auto-match each
            new face (same decisions as the old per-file loop, in the same order)."""
            if not pending:
                return
            t_db = time.perf_counter()
            try:
                _write_and_match_rows(pending)
            finally:
                st['db_s'] += time.perf_counter() - t_db

        def _write_and_match_rows(pending):
            db.insert_faces_many(pending, model_id)
            for fid, _faces in pending:
                row = None
                for face_row in db.get_faces_with_embeddings_for_file(fid):
                    emb = face_row['embedding']
                    if not emb:
                        continue
                    name, _score = manual.find_matching_identity(emb, threshold=threshold)
                    if name is None:
                        continue
                    if manual.is_face_negated(face_row['id'], name):
                        continue  # a human said this face is not this person
                    if row is None:
                        row = db.get_file_by_id(fid)
                    manual.promote_auto_face(face_row['id'], row['checksum'],
                                             json.loads(face_row['bbox']), emb, name, None, None,
                                             auto_matched=True)
                    db.mark_faces_handled([face_row['id']])
                    _link_face_match_to_video(row['checksum'], name)
                    counters['matched'] += 1

        batches = [candidates[i:i + bsize] for i in range(0, len(candidates), bsize)]

        def _detect(batch):
            return detector.detect_faces(_batch_abs_paths(batch))

        with ThreadPoolExecutor(max_workers=1) as ahead:
            nxt = None
            for k, batch in enumerate(batches):
                if should_stop():
                    break
                fut = nxt if nxt is not None else ahead.submit(_detect, batch)
                nxt = ahead.submit(_detect, batches[k + 1]) if k + 1 < len(batches) else None
                try:
                    results = fut.result()
                except BaseException:
                    if nxt is not None:
                        nxt.cancel()
                    raise
                pending = []
                for (fid, rel_path), (_p, faces, error) in zip(batch, results):
                    if should_stop():
                        _write_and_match(pending)
                        if nxt is not None:
                            nxt.cancel()
                        return done, failed
                    done += 1
                    if error:
                        errors.log(rel_path, f'detect-faces: {error}')
                        try:
                            compute.raise_if_gpu_fatal(error)
                        except BaseException:
                            _write_and_match(pending)  # files before it were already done
                            if nxt is not None:
                                nxt.cancel()
                            raise
                        # A decoder verdict on the bytes (truncated stream, unidentifiable
                        # file…) also flags the file damaged WITH its reason, so a torn
                        # write stops being re-picked by every job. AFTER the GPU-fatal
                        # check: an infra / our-side error (EMFILE, vanished, a model
                        # crash that isn't fatal) says nothing about the bytes and stays
                        # log-only, exactly as before.
                        reason = _decode_error_text(error)
                        if reason is not None:
                            errors.log(rel_path, f'detect-faces → marked damaged: {reason}')
                            db.mark_broken(fid, reason=f'detect-faces: {reason}')
                        failed += 1
                        on_progress(done, failed)
                        continue
                    on_progress(done, failed)
                    pending.append((fid, faces))
                _write_and_match(pending)
                _publish_stats()
            if nxt is not None:
                nxt.cancel()
        return done, failed

    @app.post('/api/detect-faces/start')
    def api_detect_faces_start(threshold: float = None, include_trashed: bool = False):
        """Run face detection (InsightFace) on every image that has no faces yet, then
        auto-match each detected face to a known identity above `threshold` (cosine;
        defaults to AUTO_MATCH_THRESHOLD). The library-wide, background version of the
        per-photo detect button. Uses the worker when configured."""

        if detect_faces_job['running']:
            return {'started': False, 'message': 'Face detection already running.'}
        candidates = _drop_trashed(_faceless_images(), include_trashed)
        detect_faces_job.update(running=True, done=0, total=len(candidates), matched=0, error=None,
                                cancel_requested=False, **face_timing.JOB_STAT_DEFAULTS)
        if (busy := _folder_ml_holds('faces', detect_faces_job)):
            return {'started': False, 'message': busy}

        def _run():
            try:
                _process_detect_faces(candidates, _get_face_detector(), detect_faces_job,
                                      lambda d, _f: detect_faces_job.update(done=d),
                                      threshold=threshold,
                                      should_stop=_cancel_check(detect_faces_job))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                detect_faces_job['error'] = compute.job_error_text(exc)
            finally:
                detect_faces_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': detect_faces_job['total']}

    @app.get('/api/detect-faces/status')
    def api_detect_faces_status():
        return {
            'running': detect_faces_job['running'],
            'done': detect_faces_job['done'],
            'total': detect_faces_job['total'],
            'matched': detect_faces_job['matched'],
            'error': detect_faces_job['error'],
            'pending': len(_faceless_images()),
            **{k: detect_faces_job.get(k) for k in face_timing.JOB_STAT_DEFAULTS},
        }

    @app.post('/api/near-dup/compute/start')
    def api_near_dup_compute_start(body: Optional[DupScanBody] = None):
        """Find near-duplicate groups with czkawka (FIND-ONLY — nothing is ever deleted).
        Runs czkawka's similar-images, similar-videos (if ffmpeg) and exact-duplicate scans,
        maps each reported path back to a file_id, pre-classifies every group, and stores the
        results for the /near-duplicates review page. Also caches czkawka's per-image
        width/height onto files. Excludes trashed content, user-dismissed ("not a duplicate")
        pairs, and clusters of sampled frames of the same video."""

        if _czkawka is None:
            return {'started': False, 'message': 'czkawka not found, deduplication will not be available'}
        if near_dup_job['running']:
            return {'started': False, 'message': 'Near-duplicate scan already running.'}
        opts = body or DupScanBody()
        if not (opts.images or opts.videos):
            return {'started': False, 'message': 'Pick images, videos or both.'}
        max_diff = SIMILAR_TOLERANCE.get(opts.tolerance)
        if max_diff is None:
            raise HTTPException(status_code=400, detail=f'unknown tolerance {opts.tolerance!r}')
        near_dup_job.update(running=True, done=0, total=0, groups=0, error=None,
                            options=opts.model_dump())

        def _run():
            try:
                trashed = manual.get_trashed_checksums()
                parents = manual.get_all_frame_capture_parents()   # {child_cs: parent_cs}
                blocked = manual.get_not_duplicate_pairs()          # {frozenset({cs,cs}), ...}
                path_to_id = {rel: fid for rel, fid in db.list_all_paths()}

                def resolve(abspath):
                    rel = os.path.relpath(abspath, data_root).replace(os.sep, '/')
                    return path_to_id.get(rel)

                # czkawka similarity scans (FIND-ONLY — never deletes; we only parse its
                # JSON). Each group is a list of member dicts carrying 'path' (+ width/
                # height/size/difference for images/videos). Exact (same-bytes) copies
                # come from our own checksums instead — see /api/duplicates/exact.
                scans = []
                if opts.images:
                    scans.append(('image', czkawka.similar_images([data_root], max_difference=max_diff)))
                if opts.videos:
                    scans.append(('video', czkawka.similar_videos([data_root],
                                                                  tolerance=VIDEO_TOLERANCE[opts.tolerance])))

                dims = []        # (w, h, file_id) to cache on files.width/height
                raw_groups = []  # (kind, [(file_id, entry), ...])
                for kind, groups in scans:
                    for grp in groups:
                        members = []
                        for e in grp:
                            fid = resolve(e.get('path', ''))
                            if fid is None:
                                continue  # a path this library doesn't track — skip
                            if e.get('width') and e.get('height'):
                                dims.append((e['width'], e['height'], fid))
                            members.append((fid, e))
                        if members:
                            raw_groups.append((kind, members))
                if dims:
                    db.set_file_dimensions_batch(dims)
                near_dup_job['total'] = len(raw_groups)

                db.clear_dup_groups()
                n = 0
                for kind, members in raw_groups:
                    near_dup_job['done'] += 1
                    # Distinct, non-trashed file_ids. Identical content already collapses
                    # to ONE file_id in our content-addressed DB, so 'exact' groups usually
                    # shrink to a single id here (and are skipped) — that's expected.
                    entry_by_id = {}
                    for fid, e in members:
                        entry_by_id.setdefault(fid, e)
                    rows = {}
                    for fid in entry_by_id:
                        r = db.get_file_by_id(fid)
                        if r is not None and r['checksum'] not in trashed:
                            rows[fid] = r
                    file_ids = list(rows)
                    if not (2 <= len(file_ids) <= near_dup.MAX_GROUP):
                        continue
                    css = [rows[fid]['checksum'] for fid in file_ids]
                    # A group the user already dismissed as "not duplicates" (every pair blocked).
                    if blocked and all(frozenset(p) in blocked for p in combinations(css, 2)):
                        continue
                    gitems = []
                    for fid in file_ids:
                        r, e = rows[fid], entry_by_id[fid]
                        cs = r['checksum']
                        gitems.append({'file_id': fid,
                                       'width': e.get('width') or r['width'],
                                       'height': e.get('height') or r['height'],
                                       'size': r['size'], 'taken_at': r['taken_at'],
                                       'broken': r['broken'] is not None, 'is_still': cs in parents,
                                       'parent': parents.get(cs), 'checksum': cs})
                    # Never present a cluster of sampled frames of the SAME video.
                    if all(it['is_still'] and it['parent'] and it['parent'] == gitems[0]['parent']
                           for it in gitems):
                        continue
                    worst_diff = (max((e.get('difference') or 0) for _f, e in members)
                                  if kind == 'image' else (0 if kind == 'exact' else None))
                    c = near_dup.classify(gitems, worst_diff=worst_diff)
                    db.insert_dup_group(c['label'], c['action'], c['keeper'], c['reason'], file_ids)
                    n += 1
                near_dup_job['groups'] = n
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                near_dup_job['error'] = compute.job_error_text(exc)
            finally:
                near_dup_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': near_dup_job['total']}

    @app.get('/api/near-dup/compute/status')
    def api_near_dup_compute_status():
        return {
            'running': near_dup_job['running'],
            'done': near_dup_job['done'],
            'total': near_dup_job['total'],
            'error': near_dup_job['error'],
            'pending': db.count_dup_groups(),   # groups awaiting review
            'groups': near_dup_job['groups'],
            'options': near_dup_job.get('options'),
        }

    @app.post('/api/broken/scan/start')
    def api_broken_scan_start():
        """Scan the whole library for corrupt/undecodable files with czkawka and mark
        each one broken (→ Damaged bucket). FIND-ONLY: czkawka never deletes; we only
        flag. Complements the on-decode-failure marking + `media find_broken`."""

        if _czkawka is None:
            return {'started': False, 'message': 'czkawka not found, deduplication will not be available'}
        if broken_scan_job['running']:
            return {'started': False, 'message': 'Damaged-file scan already running.'}
        broken_scan_job.update(running=True, done=0, total=0, marked=0, error=None)

        def _run():
            try:
                path_to_id = {rel: fid for rel, fid in db.list_all_paths()}
                entries = czkawka.broken_files([data_root])
                broken_scan_job['total'] = len(entries)
                marked = 0
                for e in entries:
                    broken_scan_job['done'] += 1
                    rel = os.path.relpath(e.get('path', ''), data_root).replace(os.sep, '/')
                    fid = path_to_id.get(rel)
                    if fid is None:
                        continue
                    reason = e.get('error_string') or 'czkawka: broken'
                    # czkawka's decoders are stricter than viewers (e.g. a bad CRC on a PNG
                    # metadata chunk): only mark what our own decoder can't read either.
                    if os.path.splitext(rel)[1].lower() in IMAGE_EXTENSIONS:
                        healthy, _msg = broken_finder.verify_image(e['path'])
                        if healthy is not False:
                            errors.log(rel, f'czkawka flagged it ({reason}) but it decodes — not marked damaged')
                            continue
                    errors.log(rel, f'czkawka → marked damaged: {reason}')
                    db.mark_broken(fid, reason=reason)
                    marked += 1
                    broken_scan_job['marked'] = marked
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                broken_scan_job['error'] = compute.job_error_text(exc)
            finally:
                broken_scan_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': broken_scan_job['total']}

    recheck_job = {'running': False, 'done': 0, 'total': 0, 'cleared': 0, 'error': None}

    @app.post('/api/broken/recheck/start')
    def api_broken_recheck_start():
        """Re-verify every file flagged damaged with the current decoders and clear the
        flag on the ones that decode now — e.g. PNGs flagged before the decoders learned
        to ignore oversized / bad-CRC metadata chunks the way image viewers do. Files
        that can't be checked (missing, unreadable) keep their flag."""
        if recheck_job['running']:
            return {'started': False, 'message': 'Re-check already running.'}
        rows = db.get_broken_files(limit=1_000_000)
        recheck_job.update(running=True, done=0, total=len(rows), cleared=0, error=None)

        def _run():
            try:
                for r in rows:
                    abs_path = _live_abs_path(r['id'], r['path'])
                    ext = os.path.splitext(r['path'])[1].lower()
                    healthy = None
                    if abs_path is not None and ext in IMAGE_EXTENSIONS:
                        healthy, _msg = broken_finder.verify_image(abs_path)
                    elif abs_path is not None and ext in VIDEO_EXTENSIONS:
                        healthy, _msg = broken_finder.verify_video(abs_path)
                    if healthy is True:
                        # broken_reason goes with the flag it explained: leaving the
                        # old text behind would describe a decode that no longer
                        # fails (and a later reasonless mark_broken would resurrect
                        # it as if it were fresh, see mark_broken's COALESCE).
                        db.conn.execute('UPDATE files SET broken = NULL, broken_reason = NULL '
                                        'WHERE id = ?', (r['id'],))
                        db.conn.commit()
                        errors.log(r['path'], 're-check: decodes fine → no longer marked damaged')
                        recheck_job['cleared'] += 1
                    elif healthy is False and _msg:
                        # Still damaged — refresh the why-text with this fresh verify
                        # message (it replaces a possibly-stale reason from an older
                        # decoder run; a reasonless mark_broken would have kept the
                        # old one forever).
                        db.set_broken_reason(r['id'], _msg)
                    recheck_job['done'] += 1
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                recheck_job['error'] = compute.job_error_text(exc)
            finally:
                recheck_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': recheck_job['total']}

    @app.get('/api/broken/recheck/status')
    def api_broken_recheck_status():
        return dict(recheck_job)

    @app.get('/api/broken/scan/status')
    def api_broken_scan_status():
        return {
            'running': broken_scan_job['running'],
            'done': broken_scan_job['done'],
            'total': broken_scan_job['total'],
            'marked': broken_scan_job['marked'],
            'error': broken_scan_job['error'],
        }

    @app.get('/api/near-dup/groups')
    def api_near_dup_groups():
        """Every computed near-dup group + member details for the review page. Includes
        per-photo tag/face counts + broken flag so the reviewer never trashes the copy
        that carries the annotations."""
        still_cs = _frame_still_checksums()  # once per request, not once per member
        groups = []
        for g in db.list_dup_groups():
            # A stored cluster bigger than MAX_GROUP is an over-linked runaway blob
            # (single-linkage chaining A≈B≈C… into one useless group) — the compute
            # never keeps these, so any that exist are stale/corrupt. Purge + skip so
            # the reviewer never renders a wall of thousands of unrelated photos.
            if len(g['file_ids']) > near_dup.MAX_GROUP:
                errors.log('near-dup', f"purged over-linked cluster {g['group_id']} "
                           f"({len(g['file_ids'])} members > {near_dup.MAX_GROUP})")
                db.delete_dup_group(g['group_id'])
                continue
            rows = [(fid, db.get_file_by_id(fid)) for fid in g['file_ids']]
            rows = [(fid, r) for fid, r in rows if r is not None]
            checksums = [r['checksum'] for _fid, r in rows]
            tags_map = manual.list_tags_for_checksums(checksums)
            ids_map = manual.get_identities_for_checksums(checksums)
            members = []
            for fid, r in rows:
                cs = r['checksum']
                w, h = r['width'], r['height']    # czkawka-populated on files
                if w is None or h is None:
                    ph = db.get_phash(fid)        # (phash, dhash, width, height) or None
                    if ph:
                        w, h = ph[2], ph[3]
                members.append({
                    'id': r['id'], 'filename': os.path.basename(r['path']), 'path': r['path'],
                    'is_video': os.path.splitext(r['path'])[1].lower() in VIDEO_EXTENSIONS,
                    'favorite': manual.get_file_favorite_count(cs),
                    'width': w, 'height': h,
                    'size': r['size'], 'is_still': cs in still_cs,
                    'broken': r['broken'] is not None,
                    'tag_count': len(tags_map.get(cs, [])),
                    'people_count': len(ids_map.get(cs, [])),
                })
            groups.append({'group_id': g['group_id'], 'label': g['label'], 'action': g['action'],
                           'keeper_file_id': g['keeper_file_id'], 'reason': g['reason'],
                           'members': members})
        return {'groups': groups}

    def _media_facts(row):
        """{width, height, duration} for a files row, probing (and caching on files)
        whatever is still unknown: image size from the header, video size + length via
        cv2. Unreadable files just stay None."""
        w, h, dur = row['width'], row['height'], row['duration']
        is_video = os.path.splitext(row['path'])[1].lower() in VIDEO_EXTENSIONS
        if (w and h) and (dur is not None or not is_video):
            return {'width': w, 'height': h, 'duration': dur}
        abs_path = os.path.join(data_root, row['path'])
        if is_video:
            cap = cv2.VideoCapture(abs_path)
            try:
                if cap.isOpened():
                    w = w or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None
                    h = h or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None
                    fps = cap.get(cv2.CAP_PROP_FPS) or 0
                    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                    if dur is None and fps > 0 and frames > 0:
                        dur = round(frames / fps, 2)
                        db.set_file_duration(row['id'], dur)
            finally:
                cap.release()
        elif not (w and h):
            try:
                with Image.open(abs_path) as im:
                    w, h = im.size
            except (OSError, ValueError, Image.DecompressionBombError):
                pass
        if w and h and not (row['width'] and row['height']):
            db.set_file_dimensions_batch([(w, h, row['id'])])
        return {'width': w, 'height': h, 'duration': dur}

    def _dup_quality_key(m):
        """Best copy first: never a damaged one over a healthy one, then biggest
        resolution, then longest, then largest file, then lowest id."""
        return (not m['broken'], (m['width'] or 0) * (m['height'] or 0), m['duration'] or 0,
                m['size'] or 0, -m['id'])

    def _dup_member(row, tags_map, ids_map):
        cs = row['checksum']
        ext = os.path.splitext(row['path'])[1].lower()
        return {'id': row['id'], 'checksum': cs, 'path': row['path'],
                'filename': os.path.basename(row['path']),
                'format': ext.lstrip('.').upper(), 'is_video': ext in VIDEO_EXTENSIONS,
                **_media_facts(row), 'size': row['size'],
                'taken_at': row['taken_at'], 'modified_time': row['modified_time'],
                'broken': row['broken'] is not None,
                'favorite': manual.get_file_favorite_count(cs),
                'tag_count': len(tags_map.get(cs, [])), 'people_count': len(ids_map.get(cs, []))}

    @app.get('/api/duplicates/exact')
    def api_duplicates_exact(offset: int = 0, limit: int = 50):
        """Exact duplicates from our own checksums: one file (same xxh64 bytes) tracked
        at several paths. Same bytes → same resolution/length/format/size, so the copies
        differ only by path and file date; `keep` pre-ticks the oldest copy outside
        uploads/. Groups a human chose to keep entirely are skipped until a new copy
        shows up."""
        kept_all = manual.get_exact_dup_kept()
        groups = []
        for fid, n in db.list_exact_duplicate_files(limit=limit, offset=offset):
            row = db.get_file_by_id(fid)
            if row is None or kept_all.get(row['checksum'], 0) >= n:
                continue
            cs = row['checksum']
            member = _dup_member(row, manual.list_tags_for_checksums([cs]),
                                 manual.get_identities_for_checksums([cs]))
            copies = [{'path': p, 'modified_time': mt,
                       'on_disk': os.path.isfile(os.path.join(data_root, p))}
                      for p, mt, _seen in db.get_path_rows_for_file(fid)]
            keep = min(copies, key=lambda c: (not c['on_disk'], c['path'].startswith('uploads/'),
                                              c['modified_time'] or float('inf'), len(c['path']),
                                              c['path']))
            groups.append({**member, 'copies': copies, 'keep': [keep['path']]})
        return {'groups': groups, 'total': db.count_exact_duplicate_files(),
                'offset': offset, 'limit': limit}

    @app.post('/api/duplicates/exact/resolve')
    def api_duplicates_exact_resolve(body: ExactDupTrashBody):
        """One human decision on an exact group: the listed paths stop being tracked and
        go to the path-level Trash (files stay on disk; Restore re-tracks them). An
        empty list = "keep all copies" (the group stops being shown). At least one
        tracked path always remains."""
        row = db.get_file_by_id(body.file_id)
        if row is None:
            raise HTTPException(status_code=404, detail='file not found')
        paths = [p for p, _mt, _seen in db.get_path_rows_for_file(body.file_id)]
        trash = list(dict.fromkeys(body.trash))
        unknown = [p for p in trash if p not in paths]
        if unknown:
            raise HTTPException(status_code=400, detail=f'not a copy of this file: {unknown[0]}')
        kept = [p for p in paths if p not in trash]
        if not kept:
            raise HTTPException(status_code=400, detail='keep at least one copy')
        if not trash:
            manual.mark_exact_dup_kept(row['checksum'], len(paths))
            return {'ok': True, 'trashed': [], 'kept': kept}
        for p in trash:
            db.untrack_path(p)
        manual.add_trashed_paths([(p, kept[0], row['checksum']) for p in trash])
        scan_status.invalidate()
        return {'ok': True, 'trashed': trash, 'kept': kept}

    @app.get('/api/duplicates/similar')
    def api_duplicates_similar():
        """The czkawka similar-images/videos groups from the last scan, members with
        resolution / length / format / date / size / path and `keep` = the best copy
        (_dup_quality_key) pre-ticked. Members trashed since the scan are dropped, and a
        group left with fewer than two is removed."""
        trashed = manual.get_trashed_checksums()
        groups = []
        for g in db.list_dup_groups():
            rows = [r for r in (db.get_file_by_id(fid) for fid in g['file_ids'])
                    if r is not None and r['checksum'] not in trashed]
            if len(rows) < 2 or len(rows) > near_dup.MAX_GROUP:
                db.delete_dup_group(g['group_id'])
                continue
            css = [r['checksum'] for r in rows]
            tags_map = manual.list_tags_for_checksums(css)
            ids_map = manual.get_identities_for_checksums(css)
            members = [_dup_member(r, tags_map, ids_map) for r in rows]
            for m in members:
                m['path_count'] = len(db.get_paths_for_file(m['id']))
            members.sort(key=_dup_quality_key, reverse=True)
            groups.append({'group_id': g['group_id'], 'label': g['label'], 'reason': g['reason'],
                           'members': members, 'keep': [members[0]['id']]})
        return {'groups': groups, 'total': len(groups)}

    @app.post('/api/duplicates/similar/resolve')
    def api_duplicates_similar_resolve(body: SimilarDupResolveBody):
        """One human decision on a similar group: trash the listed members (reversible,
        reason 'duplicate', kept_checksum = the best kept copy), optionally carrying
        their tags / people / sets onto that copy first. Kept members are marked "not
        duplicates" of each other so they don't come back. Empty trash = keep all."""
        g = db.get_dup_group(body.group_id)
        if g is None:
            raise HTTPException(status_code=404, detail='group not found')
        rows = {r['id']: r for r in (db.get_file_by_id(fid) for fid in g['file_ids']) if r is not None}
        bad = [fid for fid in body.trash if fid not in rows]
        if bad:
            raise HTTPException(status_code=400, detail=f'file {bad[0]} is not in this group')
        trash = set(body.trash)
        kept = [rows[fid] for fid in rows if fid not in trash]
        if not kept:
            raise HTTPException(status_code=400, detail='keep at least one copy')
        if trash:
            facts = {r['id']: {'id': r['id'], 'size': r['size'], 'broken': r['broken'] is not None,
                               **_media_facts(r)} for r in kept}
            keeper = rows[max(facts.values(), key=_dup_quality_key)['id']]
            for fid in trash:
                loser = rows[fid]
                note = f"{loser['path']} | similar to {keeper['path']}"
                if body.carry_labels:
                    summary = manual.merge_labels(keeper['checksum'], loser['checksum'], same_image=False)
                    note += ' | carried ' + ' '.join(f'{k}={v}' for k, v in summary.items())
                manual.add_to_trash(loser['checksum'], reason='duplicate',
                                    kept_checksum=keeper['checksum'], source_file_id=fid, note=note)
        if len(kept) > 1:
            manual.add_not_duplicate_group([r['checksum'] for r in kept])
        db.delete_dup_group(body.group_id)
        return {'ok': True, 'trashed': sorted(trash), 'kept': [r['id'] for r in kept]}

    def _frame_still_checksums():
        # Small memo per-request would be ideal; the map is one cheap query.
        return set(manual.get_all_frame_capture_parents().keys())

    @app.post('/api/near-dup/resolve')
    def api_near_dup_resolve(body: NearDupResolveBody):
        """Resolve one group: merge (union labels onto keeper + trash the rest), keep
        (mark not-a-duplicate), or link (add all to a set + mark not-a-duplicate)."""
        g = db.get_dup_group(body.group_id)
        if g is None:
            raise HTTPException(status_code=404, detail='group not found')
        members = [m for m in (db.get_file_by_id(fid) for fid in g['file_ids']) if m is not None]
        if not members:
            db.delete_dup_group(body.group_id)
            return {'ok': True}
        cs_by_id = {m['id']: m['checksum'] for m in members}

        if body.action == 'merge':
            # No arbitrary fallback: require an explicit keeper (or a classifier-picked one
            # for copy/damaged groups). burst/screenshot groups have no stored keeper, so a
            # forced merge there must name one rather than trash arbitrary members.
            keeper_id = body.keeper_file_id or g['keeper_file_id']
            keeper_cs = cs_by_id.get(keeper_id) if keeper_id else None
            if keeper_cs is None:
                raise HTTPException(status_code=400, detail='a keeper file id in this group is required to merge')
            # Pixel-tied labels (spatial tags, faces+ages, frame-captures) migrate ONLY for
            # groups asserted to be the same image. 'review' is ambiguous (grouped up to
            # Hamming 10) so it is treated as different-pixels — otherwise a loser's face
            # bboxes would land on a differently-framed keeper.
            same_image = g['label'] in ('lower_quality_copy', 'damaged_twin')
            for m in members:
                if m['id'] == keeper_id:
                    continue
                summary = manual.merge_labels(keeper_cs, m['checksum'], same_image=same_image)
                note = (f"{m['path']} | merged→{keeper_cs} "
                        f"mode={'same' if same_image else 'diff'} "
                        + ' '.join(f'{k}={v}' for k, v in summary.items()))
                manual.add_to_trash(m['checksum'], reason='duplicate', kept_checksum=keeper_cs,
                                    source_file_id=m['id'], note=note)
            db.delete_dup_group(body.group_id)
            return {'ok': True}

        if body.action == 'keep':
            manual.add_not_duplicate_group([m['checksum'] for m in members])
            db.delete_dup_group(body.group_id)
            return {'ok': True}

        if body.action == 'link':
            if body.set_id is None:
                raise HTTPException(status_code=400, detail='set_id is required to link')
            for m in members:
                manual.assign_file_to_set(m['checksum'], body.set_id)
            manual.add_not_duplicate_group([m['checksum'] for m in members])
            db.delete_dup_group(body.group_id)
            return {'ok': True}

        raise HTTPException(status_code=400, detail=f'unknown action {body.action!r}')

    def _process_metadata(candidates, on_progress, should_stop=_never):
        """Extract/stamp metadata for each (fid, rel_path) — the loop shared by the /bulk
        job and the folder ML job. on_progress(done, failed) after each file (failed is
        always 0: an unreadable EXIF is just "no metadata"), should_stop() before each.
        Returns (done, failed)."""
        done = 0
        for fid, rel_path in candidates:
            if should_stop():
                break
            ext = os.path.splitext(rel_path)[1].lower()
            if ext not in IMAGE_EXTENSIONS:
                # Not an image — nothing to extract, but stamp it checked.
                db.update_file_metadata(fid, None, None, None)
            else:
                taken_at, gps_lat, gps_lon = exif_reader.extract_exif_metadata(
                    os.path.join(data_root, rel_path))
                db.update_file_metadata(fid, taken_at, gps_lat, gps_lon)
            done += 1
            on_progress(done, 0)
        return done, 0

    @app.post('/api/metadata/start')
    def api_metadata_start():
        """Bulk-extract EXIF capture time + GPS for every file whose metadata has
        never been checked. Mirrors MediaManager.extract_metadata but with progress:
        non-image files are still stamped checked (update_file_metadata(fid, None,
        None, None)) so they don't resurface on every future run; image files get
        their real EXIF read via exif_reader.extract_exif_metadata."""

        if metadata_job['running']:
            return {'started': False, 'message': 'Metadata extraction already running.'}
        candidates = db.get_files_without_metadata()  # [(id, path), ...]
        metadata_job.update(running=True, done=0, total=len(candidates), error=None,
                            cancel_requested=False)
        if (busy := _folder_ml_holds('exif', metadata_job)):
            return {'started': False, 'message': busy}

        def _run():
            try:
                _process_metadata(candidates, lambda d, _f: metadata_job.update(done=d),
                                  should_stop=_cancel_check(metadata_job))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                metadata_job['error'] = compute.job_error_text(exc)
            finally:
                metadata_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': metadata_job['total']}

    @app.get('/api/metadata/status')
    def api_metadata_status():
        return {
            'running': metadata_job['running'],
            'done': metadata_job['done'],
            'total': metadata_job['total'],
            'error': metadata_job['error'],
            'pending': len(db.get_files_without_metadata()),
        }

    @app.post('/api/match-cities/start')
    def api_match_cities_start():
        """Reverse-geocode every geotagged photo not yet labeled to its nearest offline
        GeoNames city (files.city_id). Requires the cities table to be loaded first
        (`media geo fetch-cities`) — fails loud with a hint otherwise, rather than
        silently doing nothing."""

        if cities_job['running']:
            return {'started': False, 'message': 'City matching already running.'}
        if db.count_cities() == 0:
            return {'started': False,
                    'message': 'No cities loaded — run `media geo fetch-cities` first.'}
        candidates = db.get_geotagged_files_without_city()  # [(id, lat, lon), ...]
        cities_job.update(running=True, done=0, total=len(candidates), error=None,
                          cancel_requested=False)

        def _run():
            try:
                done = 0
                for fid, lat, lon in candidates:
                    if cities_job.get('cancel_requested'):
                        break
                    city = db.nearest_city(lat, lon)
                    if city is not None:
                        db.set_file_city(fid, city['id'])
                    done += 1
                    cities_job['done'] = done
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                cities_job['error'] = compute.job_error_text(exc)
            finally:
                cities_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': cities_job['total']}

    @app.get('/api/match-cities/status')
    def api_match_cities_status():
        return {
            'running': cities_job['running'],
            'done': cities_job['done'],
            'total': cities_job['total'],
            'error': cities_job['error'],
            'pending': len(db.get_geotagged_files_without_city()),
        }

    @app.post('/api/fetch-cities/start')
    def api_fetch_cities_start():
        """Download the offline GeoNames city database (cities15000, CC-BY 4.0) into
        media.db — the ⚡-menu equivalent of `media geo fetch-cities`. A single download
        has no per-row progress, so total starts at 1 (so the generic bulk runner polls
        instead of treating it as 'nothing to do') and becomes the loaded city count on
        completion. Rebuilding clears every files.city_id (see replace_cities), so run
        'Match cities' afterwards."""

        if fetch_cities_job['running']:
            return {'started': False, 'message': 'City download already running.'}
        fetch_cities_job.update(running=True, done=0, total=1, error=None)

        def _run():
            try:
                count = geonames.fetch_cities(db)
                fetch_cities_job['total'] = count
                fetch_cities_job['done'] = count
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                fetch_cities_job['error'] = compute.job_error_text(exc)
            finally:
                fetch_cities_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': 1}

    @app.get('/api/fetch-cities/status')
    def api_fetch_cities_status():
        # pending stays 0 (a download isn't a per-item backlog); the loaded count is
        # surfaced as done/total once it finishes.
        return {
            'running': fetch_cities_job['running'],
            'done': fetch_cities_job['done'],
            'total': fetch_cities_job['total'],
            'error': fetch_cities_job['error'],
            'pending': 0,
        }

    # (The worker-resident index only ships the SigLIP 2 + face matrices; web search/similarity
    # score the SigLIP 2 / DINOv2 matrices through gpu_search on the web host.)
    @app.post('/api/imdb/rebuild')
    def api_imdb_rebuild():
        """Manually (re)build the worker's in-memory search index: stream the SigLIP 2+face
        matrices to the worker over RNS. Runs in a background thread; the host side
        streams from media.db chunk-by-chunk so this process never materializes the full
        matrix. Requires a configured worker (imdb lives ON the worker)."""

        if imdb_build_job['running']:
            return {'started': False, 'message': 'imdb rebuild already running.'}
        if _worker_client is None or not _worker_client.is_configured():
            return {'started': False,
                    'message': 'No worker configured — the imdb index lives on the worker.'}
        emb = db.embedding_stats()
        total_rows = emb['siglip']['rows'] + emb['face']['rows']
        imdb_build_job.update(running=True, kind=None, rows_sent=0, total=total_rows,
                              seconds=0.0, results=None, error=None)
        sent_by_kind = {}

        def _progress(kind, sent, secs):
            # `sent` is cumulative within a kind (resets each begin); sum across kinds
            # for a monotonic overall done/total the ⚡ bulk runner can show.
            sent_by_kind[kind] = sent
            imdb_build_job['kind'] = kind
            imdb_build_job['rows_sent'] = sum(sent_by_kind.values())
            imdb_build_job['seconds'] = round(secs, 1)

        def _run():
            try:
                imdb_build_job['results'] = remote_index_builder.build_index(
                    data_root, progress=_progress)
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                imdb_build_job['error'] = compute.job_error_text(exc)
            finally:
                imdb_build_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': total_rows}

    @app.get('/api/imdb/status')
    def api_imdb_status():
        """Rebuild-job state + the worker's live imdb matrix status (rows/MB/built_at
        per kind). Also exposes the generic ⚡ bulk-action fields (running/done/total/
        error/pending) so the "Load index into memory" menu button can drive it. `worker`
        is None when no worker is configured."""
        worker = None
        if _worker_client is not None and _worker_client.is_configured():
            try:
                worker = _worker_client.imdb_status()
            except Exception as exc:  # hook-allow: broad — remote worker can fail any way; fall back/report
                worker = {'error': str(exc)}
        # Time-left estimate: remaining rows ÷ the average shipping rate so far. Only
        # while running with real progress; None otherwise so the UI hides it.
        done = imdb_build_job['rows_sent']
        total = imdb_build_job['total']
        secs = imdb_build_job['seconds']
        eta = None
        if imdb_build_job['running'] and done > 0 and secs > 0 and total > done:
            eta = round((total - done) / (done / secs))
        return {
            'configured': _worker_client is not None and _worker_client.is_configured(),
            'job': dict(imdb_build_job),
            'worker': worker,
            # ⚡ bulk-action-runner contract:
            'running': imdb_build_job['running'],
            'done': done,
            'total': total,
            'error': imdb_build_job['error'],
            'eta_seconds': eta,
            'pending': 0,
        }

    @app.post('/api/match-faces/start')
    def api_match_faces_start(threshold: float = None, include_trashed: bool = False,
                              try_rotations: bool = False):
        """Match every not-yet-named auto-detected face against known identities and
        promote the confident hits — the library-wide version of the auto-match that
        api_detect_faces already does per photo. `threshold` (cosine, 0..1) overrides the
        default AUTO_MATCH_THRESHOLD so the /bulk page can dial confidence up or down.

        The base pass needs no model: find_matching_identity is a dot-product against the
        cached named-face matrix, so it's fast and never touches the worker. `try_rotations`
        adds a slower second chance for faces that DON'T match as stored — a face detected
        sideways/upside-down has a scrambled embedding that matches nobody, so this
        re-embeds it at 90/180/270° (via the face detector — GPU) and promotes it at the
        orientation that clears the threshold, persisting that rotation so the crop renders
        upright. Off by default because it runs the detector on every unmatched face."""
        if match_faces_job['running']:
            return {'started': False, 'message': 'Face matching already running.'}
        pool = _drop_trashed(_unpromoted_auto_faces(limit=None), include_trashed, fid_pos=1)
        match_faces_job.update(running=True, done=0, total=len(pool), matched=0, rotated=0, error=None,
                               cancel_requested=False)

        def _run():
            try:
                # One file_id -> checksum lookup per hit is fine (hits are the rare
                # case); get_file_by_id is a single indexed row read.
                done = 0
                matched = 0
                for face_id, file_id, _path, bbox, emb_bytes in pool:
                    if match_faces_job.get('cancel_requested'):
                        break
                    done += 1
                    match_faces_job['done'] = done
                    if not emb_bytes:
                        continue
                    name, _score = manual.find_matching_identity(emb_bytes, threshold=threshold)
                    rot_used, rot_emb = 0, None
                    # Second chance: a sideways/upside-down face won't match as stored.
                    # Evaluate ALL quarter-turns and keep the BEST one, which must clear
                    # the threshold by ROTATION_MATCH_MARGIN (first-past-the-post tripled
                    # the false-positive rate and let weak reads become trash hubs).
                    if name is None and try_rotations:
                        base = threshold if threshold is not None else AUTO_MATCH_THRESHOLD
                        best_score = None
                        for rot in (1, 2, 3):
                            remb, _angle, rdet = _rotated_face_embedding_scored(f'auto:{face_id}', rot)
                            if remb is None or rdet < ROTATION_MATCH_MIN_DET:
                                continue
                            cand, sc = manual.find_matching_identity(
                                remb.astype('float32').tobytes(),
                                threshold=base + ROTATION_MATCH_MARGIN)
                            if cand is not None and (best_score is None or sc > best_score):
                                name, best_score, rot_used, rot_emb = cand, sc, rot, remb
                    if name is None:
                        continue
                    if manual.is_face_negated(face_id, name):
                        continue  # a human said this face is not this person (per-identity face negative, written by the person cleanup)
                    file_row = db.get_file_by_id(file_id)
                    if file_row is None:
                        continue
                    promote_emb = rot_emb.astype('float32').tobytes() if rot_emb is not None else emb_bytes
                    new_id = manual.promote_auto_face(
                        face_id, file_row['checksum'], json.loads(bbox), promote_emb,
                        name, None, None, auto_matched=True)
                    # Persist the winning orientation so the crop renders upright (the
                    # stored embedding is already the rotated/aligned one).
                    if rot_used and new_id is not None:
                        manual.set_face_rotation(new_id, rot_used)
                        match_faces_job['rotated'] += 1
                    # Keep media.db's handled mirror in step with the new decision
                    # (see _confirm_auto_face).
                    db.mark_faces_handled([face_id])
                    _link_face_match_to_video(file_row['checksum'], name)
                    matched += 1
                    match_faces_job['matched'] = matched
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                match_faces_job['error'] = compute.job_error_text(exc)
            finally:
                match_faces_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': match_faces_job['total']}

    @app.get('/api/match-faces/status')
    def api_match_faces_status():
        return {
            'running': match_faces_job['running'],
            'done': match_faces_job['done'],
            'total': match_faces_job['total'],
            'matched': match_faces_job['matched'],
            'rotated': match_faces_job['rotated'],
            'error': match_faces_job['error'],
        }

    # File manager "Run missing ML here": every stage a folder's files lack
    # ------------------------------------------------------------------
    # The per-file work is the /bulk jobs' own loops (the _process_* functions above,
    # body builder's files= and object_index's candidates=), run by folder_ml over
    # each stage's missing files only. Concurrency with /bulk: each stage maps to the
    # bulk job state dict(s) it collides with (FOLDER_ML_BULK). Both sides SET their own
    # flag first and THEN read the other's — the folder job sets current_stage then
    # claim() reads the bulk dict's 'running'; a /bulk start sets running=True then
    # _folder_ml_holds() reads current_stage (and un-sets on refusal) — so of two racing
    # starters at least one sees the other and backs off; a stage never runs twice at
    # once. 'tags' also collides with the bulk body index: both set the vocab of the
    # shared YOLO-World detector. There are no GPU/model locks between bulk jobs (they
    # already run side by side), so none to share here.
    folder_ml_job = folder_ml.FolderMLJob()
    FOLDER_ML_BULK = {
        'exif': ((metadata_job, 'metadata'),),
        'embed': ((pair_job, 'SigLIP 2 + DINOv2 index'),),
        'tags': ((body_index_job, 'body index (shares the object detector)'),),
        'faces': ((detect_faces_job, 'face detection'),),
        'bodies': ((body_index_job, 'body index'),),
        'objects': ((object_index_job, 'object index'),),
        'region': ((region_index_job, 'region matching index'),),
        'pattern': ((pattern_index_job, 'pattern index'),),
        'phash': ((phash_job, 'perceptual hashing'),),
        'stills': ((capture_frames_job, 'frame capture'),),
        'video_faces': ((video_face_scan_job, 'video face scan'),),
    }

    def _folder_ml_holds(keys, job):
        """For a /bulk start that has just set job['running']: if the folder ML job is
        processing one of stage `keys`, un-claim the bulk job and return the refusal
        message; else None (see the concurrency note above)."""
        keys = (keys,) if isinstance(keys, str) else keys
        st = folder_ml_job.state
        cur = st['current_stage'] if st['running'] else None
        if cur not in keys:
            return None
        job['running'] = False
        return (f"The file manager is running {folder_ml.STAGE_INFO[cur][0]} on "
                f"'{st['path'] or '/'}' — try again when it finishes.")

    def _folder_ml_claim(key):
        """folder_ml claim hook: a skip message while a colliding /bulk job runs."""
        for job, name in FOLDER_ML_BULK.get(key, ()):
            if job['running']:
                return f'Skipped: the /bulk {name} job is running.'
        return None

    def _process_detections(candidates, detector, vocab, on_progress, should_stop=_never):
        """YOLO-World auto-tag each (fid, rel_path), 32 per model call — what `media
        index` does (same merged vocab and model_id; a failed image is logged without a
        sentinel so it retries). No /bulk job runs this stage; the folder ML job does.
        The vocab is re-set before every batch because the detector singleton is shared
        with the body index's person-only pass. Hooks/return as _process_region_index."""
        model_id = YOLOWorldDetector.model_id()
        done = failed = 0
        for start in range(0, len(candidates), 32):
            if should_stop():
                break
            batch = candidates[start:start + 32]
            detector.set_vocab(vocab)
            results = detector.detect_images(_batch_abs_paths(batch))
            for (fid, rel_path), (_p, detections, error) in zip(batch, results):
                if should_stop():
                    return done, failed
                if error is not None:
                    errors.log(rel_path, f'auto-tag: {error}')
                    compute.raise_if_gpu_fatal(error)
                    failed += 1
                else:
                    db.insert_detections(fid, detections, model_id)
                done += 1
                on_progress(done, failed)
        return done, failed

    def _folder_ml_runners():
        """{stage key: folder_ml.Runner} — prepare() builds the model the bulk job would
        (raising = backend unavailable → stage skipped), process() runs the shared loop."""
        def _abs(files):
            return [(fid, os.path.join(data_root, rel)) for fid, rel in files]

        def _tags_prepare():
            vocab = merge_vocab(load_vocab_from_file(os.path.join(media_dir, 'search_terms.txt')),
                                manual.get_all_positive_labels())
            return _get_object_detector(), vocab

        def _bodies(files, ctx, progress, stop):
            log = folder_ml.CountingLog(errors)
            processed, _total = body_index.build_body_index(
                db, log, ctx[0], ctx[1], data_root,
                on_progress=lambda d, _t: progress(d, log.count), files=files, should_stop=stop, manual=manual)
            return processed, log.count

        def _objects_prepare():
            # The /bulk start's GPU guard, verbatim.
            if compute.torch_device() == 'cpu' and os.environ.get('MEDIA_DEVICE', '').strip().lower() != 'cpu':
                raise folder_ml.StageUnavailable(
                    'the GPU is not detected (torch reports 0 devices); set MEDIA_DEVICE=cpu '
                    'to index on CPU deliberately.')
            return _get_object_encoder(data_root)

        def _objects(files, enc, progress, stop):
            log = folder_ml.CountingLog(errors)
            done = [0]

            def _prog(d, _t):
                done[0] = d
                progress(d, log.count)
            object_index.build_object_index(
                db, enc, data_root, image_exts=IMAGE_EXTENSIONS, abs_path_fn=_live_abs_path,
                candidates=files, on_progress=_prog, log=log.log, should_stop=stop)
            return done[0], log.count

        def _video_faces(files, detector, progress, stop):
            triples = []
            for fid, rel in files:
                row = db.get_file_by_id(fid)
                if row is not None:
                    triples.append((fid, rel, row['checksum']))
            return _process_video_face_scan(triples, detector, {'matched': 0, 'captured': 0},
                                            progress, stop)

        def _embed_stage(files, ctx, progress, stop):
            """SigLIP 2 + DINOv2 for the folder's files missing either (images and videos) --
            the /bulk job's own pipeline (_run_pair_embedding), over this explicit list."""
            sig, dino = ctx
            sig_id, dino_id = sig.model_id(), dino.model_id()
            ids = [fid for fid, _rel in files]
            have_s = db.space_ids_with_model('siglip', sig_id, ids)
            have_d = db.space_ids_with_model('dino', dino_id, ids)
            cands = [(fid, rel, fid not in have_s, fid not in have_d) for fid, rel in files]
            cands = [c for c in cands if c[2] or c[3]]
            if not cands:
                return len(files), 0
            job = {'running': True, 'done': 0, 'total': len(cands), 'failed': 0, 'error': None}
            done, failed = _run_pair_embedding(cands, sig, dino, job, on_progress=progress, should_stop=stop)
            return done + (len(files) - len(cands)), failed

        R = folder_ml.Runner
        return {
            'exif': R(lambda f, _c, p, s: _process_metadata(f, p, s)),
            'embed': R(_embed_stage, lambda: (_get_siglip_embedder(), _get_dino_embedder())),
            'tags': R(lambda f, c, p, s: _process_detections(f, c[0], c[1], p, s), _tags_prepare),
            'faces': R(lambda f, c, p, s: _process_detect_faces(f, c, {'matched': 0}, p, s),
                       _get_face_detector),
            'bodies': R(_bodies, lambda: (_get_body_embedder(), _get_object_detector())),
            'objects': R(_objects, _objects_prepare),
            'region': R(lambda f, _c, p, s: _process_region_index(_abs(f), p, s)),
            'pattern': R(lambda f, _c, p, s: _process_pattern_index(_abs(f), p, s)),
            'phash': R(lambda f, _c, p, s: _process_phash(f, p, s)),
            'stills': R(lambda f, _c, p, s: _process_capture_frames(f, p, s)),
            'video_faces': R(_video_faces, _get_face_detector),
        }

    def _folder_ml_files(rel):
        """([(file_id, rel_path)], scan_status statuses) for every tracked file under
        folder `rel`, recursively — one path per file (the first under the folder),
        trashed files dropped like the /bulk jobs' default. Broken files stay in the
        list (their status says so; folder_ml never plans them)."""
        tracked = _fm_tracked_under(rel)
        by_id = {}
        for path in sorted(tracked):
            by_id.setdefault(tracked[path]['file_id'], path)
        trashed = _trashed_file_ids()
        files = [(fid, p) for fid, p in by_id.items() if fid not in trashed]
        return files, scan_status.status_for_files(db, manual, files)

    def _folder_ml_scope(path):
        """(rel, files, statuses) for a request's folder; 404 if it's neither on disk
        nor has anything tracked under it."""
        abs_dir, rel = _library_path((path or '').strip('/'))
        files, statuses = _folder_ml_files(rel)
        if not files and not os.path.isdir(abs_dir):
            raise HTTPException(status_code=404, detail='Folder not found')
        return rel, files, statuses

    @app.get('/api/fm/ml/preview')
    def api_fm_ml_preview(path: str = ''):
        """What "Run missing ML here" would do under `path` (recursive):
          {path, files: n tracked non-broken files,
           stages: [{key, label, required, missing: n files lacking it}]} in run order."""
        rel, files, statuses = _folder_ml_scope(path)
        missing = folder_ml.missing_by_stage(files, statuses)
        return {
            'path': rel,
            'files': sum(1 for fid, _p in files
                         if statuses.get(fid, {}).get('state') != 'broken'),
            'stages': [{'key': k, 'label': folder_ml.STAGE_INFO[k][0],
                        'required': folder_ml.STAGE_INFO[k][1], 'missing': len(missing[k])}
                       for k in folder_ml.STAGE_ORDER],
        }

    @app.post('/api/fm/ml/start')
    def api_fm_ml_start(body: FmMLBody):
        """Run every missing stage over the folder's files, each stage only over the
        files lacking it (folder_ml.plan; stages=None → required stages with work). 400 unknown stage, 404 no such folder, 409 while
        a folder ML job runs. Returns {started: true, ...status}."""
        if folder_ml_job.state['running']:
            raise HTTPException(status_code=409, detail=(
                f"Already running ML on '{folder_ml_job.state['path'] or '/'}'"))
        rel, files, statuses = _folder_ml_scope(body.path)
        try:
            stage_plan = folder_ml.plan(files, statuses, body.stages)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not folder_ml_job.try_begin(rel, stage_plan):
            raise HTTPException(status_code=409, detail=(
                f"Already running ML on '{folder_ml_job.state['path'] or '/'}'"))

        def _run():
            error = None
            try:
                error = folder_ml.run_plan(
                    folder_ml_job, stage_plan, _folder_ml_runners(), claim=_folder_ml_claim,
                    invalidate=scan_status.invalidate,
                    unavailable=(folder_ml.StageUnavailable, WorkerError))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                traceback.print_exc()
                error = str(exc) or type(exc).__name__
            finally:
                folder_ml_job.finish(error)
        _spawn_job(_run)
        return {'started': True, **folder_ml_job.status()}

    @app.get('/api/fm/ml/status')
    def api_fm_ml_status():
        """{running, path, started_at, finished_at, current_stage, error, cancelled,
        stages: [{key, label, total, done, failed,
                  status: pending|running|done|skipped|error|cancelled, message}]}."""
        return folder_ml_job.status()

    @app.post('/api/fm/ml/cancel')
    def api_fm_ml_cancel():
        """Cooperative cancel: the job stops after the file in hand. {cancel_requested:
        bool (False = nothing was running), ...status}."""
        return {'cancel_requested': folder_ml_job.cancel(), **folder_ml_job.status()}

    # ------------------------------------------------------------------
    # JSON API
    # ------------------------------------------------------------------

    @app.get('/api/files')
    def api_list_files(limit: int = 100, offset: int = 0, q: str = ''):
        """Tracked files as JSON. Without q: the gallery-style page (limit/
        offset over list_files_with_embedding_flag). With q: a regex over full
        relative paths (search_by_path_regex), same item shape (id, path,
        has_embedding, tags), deduped by file_id so one file is one item even
        when several of its tracked paths match — offset is ignored in search
        mode (the match order is not stable, so pages would overlap/skip).
        A malformed regex is a 400 with the engine's message, not a 500: the
        pattern is a client-supplied parameter like any other."""
        if q.strip():
            try:
                rows = db.search_by_path_regex(q.strip(), limit=limit)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            seen_ids = set()
            deduped = []
            for row in rows:
                if row[0] not in seen_ids:
                    seen_ids.add(row[0])
                    deduped.append(row)
            # has_embedding with the same meaning as the browse branch: a
            # primary (frame_index=0) siglip row exists — one chunked lookup,
            # not a query per file.
            have_emb = {r[0] for r in db.get_space_embeddings_for_files(
                'siglip', [row[0] for row in deduped])}
            tag_map = manual.list_tags_for_checksums([row[2] for row in deduped])
            return [{
                'id': file_id,
                'path': path,
                'has_embedding': file_id in have_emb,
                'tags': tag_map.get(checksum, []),
            } for file_id, path, checksum in deduped]
        rows = db.list_files_with_embedding_flag(limit=limit, offset=offset)
        tag_map = manual.list_tags_for_checksums([row[3] for row in rows])
        result = []
        for row in rows:
            file_id, path, has_emb, checksum = row[0], row[1], row[2], row[3]
            result.append({
                'id': file_id,
                'path': path,
                'has_embedding': bool(has_emb),
                'tags': tag_map.get(checksum, []),
            })
        return result

    @app.get('/api/files/{file_id}')
    def api_get_file(file_id: int):
        row = _file_or_404(file_id)
        tags = manual.get_whole_image_tag_labels(row['checksum'])
        info = _row_to_dict(row, tags)
        detected = db.get_detected_classes(file_id)
        info['detected_classes'] = detected
        return info

    def _whole_tags(checksum):
        return [
            {'id': t['id'], 'label': t['label'], 'polarity': t['polarity'], 'favorite': t['favorite']}
            for t in manual.get_tags(checksum) if t['x1'] is None
        ]

    def _photo_tags(checksum):
        """The one merged tag list the photo sidebar renders and every tag-mutation
        endpoint returns: whole-image AND region (bbox) tags as ONE list, each carrying
        its location so the client can badge + hover-locate it. Ordered by certainty:
        positive-located, then positive-whole, then negatives. `located` is False for
        frame-scoped rows — their bbox lives on a specific video frame, not the primary
        image, so it must never drive a primary-frame hover (returning it here would draw
        the box at the wrong place)."""
        out = []
        for t in manual.get_tags(checksum):
            located = t['x1'] is not None and t['frame_index'] is None
            out.append({'id': t['id'], 'label': t['label'], 'polarity': t['polarity'],
                        'favorite': t['favorite'], 'located': located,
                        'x1': t['x1'], 'y1': t['y1'], 'x2': t['x2'], 'y2': t['y2']})
        out.sort(key=lambda t: (0 if t['polarity'] == 'positive' else 1, 0 if t['located'] else 1))
        return out

    @app.post('/api/files/{file_id}/tags')
    def api_add_tag(file_id: int, body: TagBody):
        row = _file_or_404(file_id)
        checksum = row['checksum']
        tag = body.tag.strip()
        if not tag:
            raise HTTPException(status_code=400, detail='Tag must not be empty')
        polarity = 'negative' if body.polarity == 'negative' else 'positive'
        existing = [t for t in _whole_tags(checksum) if t['label'] == tag and t['polarity'] == polarity]
        if not existing:
            manual.add_tag(checksum, tag, polarity=polarity)
        # Remove the source detection when rejecting (a negative always did this) or when
        # the caller confirms a detection (accept) so the gray candidate chip clears.
        if polarity == 'negative' or body.remove_detection:
            db.remove_detection(file_id, tag)
        return {'tags': _photo_tags(checksum)}

    @app.delete('/api/files/{file_id}/tags/{tag_id}')
    def api_remove_tag(file_id: int, tag_id: int):
        row = _file_or_404(file_id)
        manual.remove_tag(tag_id)
        return {'tags': _photo_tags(row['checksum'])}

    @app.delete('/api/files/{file_id}/detections')
    def api_clear_detections(file_id: int):
        """Clear this photo's auto-detected tag candidates — the gray chips nobody has
        ruled on yet.

        Explicitly NOT a bulk reject: rejecting writes a negative (and, for a
        single-box class, a region hard-negative used to train the tag classifier),
        which asserts "this photo does not contain X". Dismissing a pile of noisy
        detections asserts nothing of the sort, so this just deletes them.

        Nothing a human touched can be affected: confirmed, hand-typed, rejected and
        region-located tags are all manual.db file_tags rows, and this only deletes
        from media.db's detections table."""
        row = _file_or_404(file_id)
        removed = db.clear_detections(file_id)
        negated = manual.get_negated_labels(row['checksum'])
        return {'removed': removed,
                'detected_classes': [c for c in db.get_detected_classes(file_id) if c not in negated],
                'tags': _photo_tags(row['checksum'])}

    @app.delete('/api/files/{file_id}/tags-by-label')
    def api_remove_tag_by_label(file_id: int, label: str, polarity: str = 'positive',
                                spatial: bool = False):
        """Undo a confirm or reject made via the tag-suggestion swipe stream —
        removes the specific tag row by (label, polarity) instead of by numeric
        id, since the swipe stream never learns the id the POST endpoint
        assigned (it doesn't read the response body). spatial=true undoes a
        region confirm/reject (removes the box row rather than the whole-image row)."""
        row = _file_or_404(file_id)
        manual.remove_tag_by_label(row['checksum'], label, polarity, spatial=spatial)
        return {'tags': _photo_tags(row['checksum'])}

    @app.delete('/api/files/{file_id}/tags-by-label/all')
    def api_remove_tag_all_rows(file_id: int, label: str, polarity: str = 'positive'):
        """Remove EVERY row of (label, polarity) on this file — whole-image AND
        region rows together. The Space grid's bulk-remove uses this: its meta
        feed (list_tags_for_checksums) reports one label per photo whether the
        tag is whole-image or region-located, so "remove monstera from these
        photos" must clear both shapes or a region-tagged photo would silently
        keep the tag. Frame-scoped rows stay untouched (they belong to one
        video frame, and the meta feed never lists them)."""
        row = _file_or_404(file_id)
        checksum = row['checksum']
        manual.remove_tag_by_label(checksum, label, polarity)
        manual.remove_tag_by_label(checksum, label, polarity, spatial=True)
        return {'tags': _photo_tags(checksum)}

    @app.patch('/api/files/{file_id}/tags/{tag_id}')
    def api_update_tag(file_id: int, tag_id: int, body: TagLabelBody):
        row = _file_or_404(file_id)
        label = body.label.strip()
        if not label:
            raise HTTPException(status_code=400, detail='Label must not be empty')
        manual.update_tag_label(tag_id, label)
        return {'tags': _photo_tags(row['checksum'])}

    @app.post('/api/tags/{tag_id}/favorite')
    def api_set_tag_favorite(tag_id: int, body: FavoriteBody):
        count = manual.bump_tag_favorite(tag_id, body.delta)
        return {'id': tag_id, 'count': count}

    @app.post('/api/files/{file_id}/tags/region')
    def api_add_spatial_tag(file_id: int, body: SpatialTagBody):
        row = _file_or_404(file_id)
        label = body.label.strip()
        if not label:
            raise HTTPException(status_code=400, detail='Label must not be empty')
        if len(body.bbox) != 4:
            raise HTTPException(status_code=400, detail='bbox must be [x1,y1,x2,y2]')
        x1, y1, x2, y2 = body.bbox
        if x2 <= x1 or y2 <= y1:
            raise HTTPException(status_code=400, detail='Invalid bbox')
        polarity = 'negative' if body.polarity == 'negative' else 'positive'

        # Prefer client-supplied original dimensions (it already has them) so we don't
        # re-open the file — and so a reject/label still works when the file is offline.
        if body.image_width and body.image_height and body.image_width > 0 and body.image_height > 0:
            width, height = int(body.image_width), int(body.image_height)
        else:
            abs_path = os.path.join(data_root, row['path'])
            if not os.path.isfile(abs_path):
                raise HTTPException(status_code=404, detail='Image file not found on disk')
            with PILImage.open(abs_path) as img:
                width, height = img.size

        # A swipe suggestion's box is normalized (0..1); scale to pixels now that the
        # real dimensions are known, so it's stored in the same original-pixel space as
        # a hand-labeled region (embedding-classifier training crops by these pixels; YOLO re-normalizes
        # by the stored dims — both need the box consistent with width/height).
        if body.normalized:
            x1 *= width; x2 *= width; y1 *= height; y2 *= height

        # Clamp to the image bounds (the offline path trusts client-supplied dims, and
        # a box slightly outside the frame shouldn't be stored raw), then re-validate.
        x1 = max(0.0, min(x1, width)); x2 = max(0.0, min(x2, width))
        y1 = max(0.0, min(y1, height)); y2 = max(0.0, min(y2, height))
        if x2 <= x1 or y2 <= y1:
            raise HTTPException(status_code=400, detail='bbox is outside the image')

        # Dedup: don't stack an identical region row (e.g. confirming a detection whose
        # box was already hand-labeled). Reuse the existing row's id.
        dup = next((t for t in manual.get_tags(row['checksum'])
                    if t['label'] == label and t['polarity'] == polarity and t['x1'] is not None
                    and all(abs((t[k] or 0) - v) < 0.5 for k, v in (('x1', x1), ('y1', y1), ('x2', x2), ('y2', y2)))),
                   None)
        if dup is not None:
            if body.remove_detection:
                db.remove_detection(file_id, label)
            return {'id': dup['id'], 'label': label, 'bbox': [x1, y1, x2, y2], 'polarity': polarity}

        tag_id = manual.add_spatial_tag(row['checksum'], label, x1, y1, x2, y2, width, height, polarity=polarity)
        # Confirming or rejecting an auto-detected object → drop the detection at the
        # source (the flag carries the intent for either polarity).
        if body.remove_detection:
            db.remove_detection(file_id, label)
        return {'id': tag_id, 'label': label, 'bbox': [x1, y1, x2, y2], 'polarity': polarity}

    @app.post('/api/files/{file_id}/reindex')
    def api_reindex_tags(file_id: int):
        row = _file_or_404(file_id)
        abs_path = os.path.join(data_root, row['path'])
        if not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='Image file not found on disk')

        vocab_path = os.path.join(media_dir, 'search_terms.txt')
        base_vocab = load_vocab_from_file(vocab_path)
        manual_labels = manual.get_all_positive_labels()
        negated = manual.get_negated_labels(row['checksum'])
        vocab = merge_vocab(base_vocab, manual_labels, exclude=negated)

        detector = _get_object_detector()
        detector.set_vocab(vocab)
        results = detector.detect_images([abs_path])
        _, detections, error = results[0]
        if error:
            raise HTTPException(status_code=500, detail=f'Detection failed: {error}')

        db.insert_detections(file_id, detections, YOLOWorldDetector.model_id())
        detected_classes = [c for c in db.get_detected_classes(file_id) if c not in negated]
        return {'detected_classes': detected_classes, 'detection_bboxes': db.get_detection_bboxes(file_id)}

    def _embed_one_file(file_id, abs_path):
        """Compute + store the frame_index=0 SigLIP 2 + DINOv2 embeddings of one image or video
        (same one-decode-pass path as the bulk job; a video is the mean of sampled frames).
        Raises RuntimeError / WorkerError when no GPU or the worker is down, and RuntimeError
        with the per-file message when this file cannot be embedded."""
        sig, dino = _get_siglip_embedder(), _get_dino_embedder()
        pairs, errs, _gpu, models = _embed_pair_files(sig, dino, [abs_path])
        if pairs[0] is None:
            raise RuntimeError(errs[0] or 'no embedding produced')
        w_sig, w_dino = models or (None, None)
        db.insert_pair_embeddings_batch(
            [(file_id, np.asarray(pairs[0][0], dtype=np.float32).tobytes(), w_sig or sig.model_id())],
            [(file_id, np.asarray(pairs[0][1], dtype=np.float32).tobytes(), w_dino or dino.model_id())])

    @app.post('/api/files/{file_id}/embed')
    def api_embed_file(file_id: int):
        """Build + store the SigLIP 2 + DINOv2 embeddings for a single file on demand — powers
        the "embed now" button on the /similar page when a file has no embedding
        yet (instead of telling the user to run the bulk job). Synchronous. GPU-only:
        a missing GPU / unreachable worker is a loud 500, never a silent CPU fallback."""
        row = _file_or_404(file_id)
        abs_path = os.path.join(data_root, row['path'])
        if not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='File not found on disk')
        ext = os.path.splitext(abs_path)[1].lower()
        if ext not in IMAGE_EXTENSIONS and ext not in VIDEO_EXTENSIONS:
            raise HTTPException(status_code=400, detail='Only images and videos can be embedded.')
        try:
            _embed_one_file(file_id, abs_path)
        except HTTPException:
            raise
        except Exception as exc:  # hook-allow: broad -- worker down / no GPU / bad file: surface the message
            raise HTTPException(status_code=500, detail=f'Embedding failed: {exc}')
        return {'embedded': True}

    @app.get('/api/tags')
    def api_list_tags():
        rows = manual.list_all_tags()
        return [{'tag': r[0], 'count': r[1]} for r in rows]

    @app.get('/tags', response_class=HTMLResponse)
    def tags_page(request: Request):
        all_tags = manual.list_all_tags()
        tags = [
            {'label': r[0], 'count': r[1], **_classifier_ui_state(r[0])}
            for r in all_tags
        ]
        return templates.TemplateResponse(request, 'tags.html', {
            'tags': tags,
            'all_tags': all_tags,
            'all_categories': _all_categories_for_nav(),
        })

    @app.put('/api/tags/{label}')
    def api_rename_tag_label(label: str, body: TagLabelBody):
        new_label = body.label.strip()
        if not new_label:
            raise HTTPException(status_code=400, detail='Label must not be empty')
        manual.rename_tag_label(label, new_label)
        return {'label': new_label}

    @app.delete('/api/tags/{label}')
    def api_delete_tag_label(label: str):
        manual.delete_tag_label(label)
        return {'ok': True}

    # Real per-image YOLO inference (unlike the cheap embedding dot-product)
    # — how many undecided candidates one "find more via YOLO" fetch scans per
    # call. Bounded so a real library doesn't turn one fetch into hundreds of
    # sequential/batched model calls (see _next_tag_suggestions_by_model).
    YOLO_CANDIDATE_SAMPLE_SIZE = 60
    # When the fine-tuned checkpoint lives on the worker, each detection is a
    # separate RNS round-trip shipping an image (not one batched local predict),
    # so scan far fewer per fetch — repeated refills still cover the library.
    WORKER_YOLO_SAMPLE_SIZE = 8

    TAG_SPACE_MODELS = ('siglip', 'dino')

    def _tag_space_member_embeddings(space, file_ids):
        """[(file_id, float32 embedding bytes)] of the given files in `space`; files with no
        embedding there are skipped (reported via coverage, never filled from another model)."""
        if not file_ids:
            return []
        ids, _checksums, matrix = getattr(db, f'get_{space}_embeddings_matrix')()
        if matrix.shape[0] == 0:
            return []
        idx = np.flatnonzero(np.isin(ids, np.asarray(list(file_ids), dtype=np.int64)))
        return [(int(ids[i]), np.ascontiguousarray(matrix[i], dtype=np.float32).tobytes()) for i in idx]

    def _tag_space_rank(space, query, skip_checksums, exclude_ids, count):
        """[(file_id, score)] best-first (<= count) for a siglip/dino query vector against the
        space's resident matrix. Drops decided/excluded files, hidden files and captured video
        stills (a still never surfaces on its own). Raises 409 on a dimension mismatch (the
        model changed -> re-index/retrain), never a silent wrong-dim dot product."""
        file_ids, checksums, matrix = getattr(db, f'get_{space}_embeddings_matrix')()
        if matrix.shape[0] == 0:
            return []
        q = np.asarray(query, dtype=np.float32)
        if q.shape[0] != matrix.shape[1]:
            raise HTTPException(status_code=409, detail=(
                f'Query dim {q.shape[0]} != indexed {space} dim {matrix.shape[1]}: the model changed; '
                f're-run "Index SigLIP 2 + DINOv2" (and retrain this tag\'s classifier).'))
        scores = matrix.dot(q)
        return _tag_space_pick(file_ids, checksums, scores, skip_checksums, exclude_ids, count)

    def _tag_space_pick(file_ids, checksums, scores, skip_checksums, exclude_ids, count):
        order = top_k_indices(scores, None)
        still_parents = manual.get_all_frame_capture_parents()
        out = []
        for i in order:
            cs, fid = checksums[i], int(file_ids[i])
            if cs in skip_checksums or fid in exclude_ids or cs in still_parents:
                continue
            row = db.get_file_by_id(fid)
            if row is None or row['hidden']:
                continue
            out.append((fid, float(scores[i])))
            if len(out) >= count:
                break
        return out

    def _attach_tag_bbox(cards, label):
        """Give embedding-ranked tag cards (centroid / SigLIP / DINOv2 classifier) a
        highlight bbox when the library already knows where the object is. The
        embedding models score whole images and cannot localize on their own, but
        YOLO-World's object index often has a stored detection for this exact class
        (media.db detections, original-pixel xyxy). Candidates never carry a manual
        region row for this label (any tag row excludes them via the decided set),
        so that detection is the one available box source. Converted to normalized
        0..1 xyxy — the swipe card contract, same as the YOLO stream's live
        detections — so confirm/reject persists a real spatial tag via /tags/region
        instead of a whole-image row. No detection for the class, or unknown image
        dims -> no bbox, and the client falls back to a whole-image tag. Cards that
        already carry a bbox are left untouched."""
        if not cards:
            return cards
        rows = {r['id']: r for r in db.get_files_by_ids([c['file_id'] for c in cards])}
        for card in cards:
            if card.get('bbox'):
                continue
            row = rows.get(card['file_id'])
            if row is None:
                continue
            cols = row.keys()
            w = row['width'] if 'width' in cols else None
            h = row['height'] if 'height' in cols else None
            if not w or not h:
                continue
            boxes = db.get_detection_bboxes(card['file_id'])
            det = boxes.get(label)
            if det is None:  # tag labels are free text; detections may differ in case
                det = next((b for cls, b in boxes.items() if cls.casefold() == label.casefold()), None)
            if det:
                card['bbox'] = [round(float(det[0] / w), 4), round(float(det[1] / h), 4),
                                round(float(det[2] / w), 4), round(float(det[3] / h), 4)]
        return cards

    # ------------------------------------------------------------------
    # Entity steering prompts: persistent positive/negative text anchors a
    # tag/category/set can carry, folded into that entity's Rocchio centroid
    # alongside its confirmed/rejected photos (see _prompt_embeddings below).
    # This is what lets a brand-new tag/category/set with zero examples yet
    # still rank sensibly from the first swipe -- type "a red car" as a
    # positive prompt instead of needing to have already tagged one by hand.
    # ------------------------------------------------------------------

    ENTITY_PROMPT_KINDS = ('tag', 'category', 'set', 'location', 'studio')

    def _check_entity_prompt_kind(kind):
        if kind not in ENTITY_PROMPT_KINDS:
            raise HTTPException(status_code=400,
                                detail=f'Unknown kind {kind!r}; expected one of {ENTITY_PROMPT_KINDS}')

    def _temp_prompt_texts(temp_pos, temp_neg):
        """Normalise the optional TEMPORARY (never persisted) steering phrases a swipe
        request may carry: `temp_pos` / `temp_neg` strings. A phrase in temp_pos that
        starts with 'not ' or '-' is negative (so one typed box works); empty -> None."""
        pos, neg = [], []
        for raw, default_neg in ((temp_pos, False), (temp_neg, True)):
            t = (raw or '').strip()
            if not t:
                continue
            is_neg = default_neg
            low = t.lower()
            if low.startswith('not '):
                is_neg, t = True, t[4:].strip()
            elif t.startswith('-'):
                is_neg, t = True, t[1:].strip()
            if t:
                (neg if is_neg else pos).append(t[:500])
        return pos, neg

    def _prompt_embeddings(kind, entity_key, model, temp_pos=None, temp_neg=None):
        """([positive embedding bytes...], [negative embedding bytes...]) for this
        entity's stored steering prompts, SigLIP 2 text-embedded. Always ([], [])
        for model != 'siglip' (DINOv2 has no text encoder) or when nothing is
        stored. Re-embeds on every call -- cheap, a handful of short strings,
        not a batch over the library -- rather than caching, same as
        _text_search's own fresh-embed-per-request approach."""
        if model != 'siglip':
            return [], []
        prompts = list(manual.list_entity_prompts(kind, entity_key))
        # Session-only phrases (see _temp_prompt_texts) steer exactly like stored ones.
        tpos, tneg = _temp_prompt_texts(temp_pos, temp_neg)
        prompts += [{'prompt': t, 'polarity': 'positive'} for t in tpos]
        prompts += [{'prompt': t, 'polarity': 'negative'} for t in tneg]
        if not prompts:
            return [], []
        embedder = _get_siglip_embedder()
        pos, neg = [], []
        for p in prompts:
            vec = np.ascontiguousarray(embedder.embed_text(p['prompt']), dtype=np.float32).tobytes()
            (pos if p['polarity'] == 'positive' else neg).append(vec)
        return pos, neg

    @app.get('/api/prompts/{kind}/{entity_key}')
    def api_list_entity_prompts(kind: str, entity_key: str):
        _check_entity_prompt_kind(kind)
        return manual.list_entity_prompts(kind, entity_key)

    @app.post('/api/prompts/{kind}/{entity_key}')
    def api_add_entity_prompt(kind: str, entity_key: str, body: EntityPromptBody):
        _check_entity_prompt_kind(kind)
        prompt = body.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail='prompt must not be empty')
        if body.polarity not in ('positive', 'negative'):
            raise HTTPException(status_code=400, detail="polarity must be 'positive' or 'negative'")
        prompt_id = manual.add_entity_prompt(kind, entity_key, prompt, body.polarity)
        return {'id': prompt_id, 'prompt': prompt, 'polarity': body.polarity}

    @app.put('/api/prompts/{kind}/{entity_key}/{prompt_id}')
    def api_update_entity_prompt(kind: str, entity_key: str, prompt_id: int, body: EntityPromptUpdateBody):
        _check_entity_prompt_kind(kind)
        prompt = body.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=400, detail='prompt must not be empty')
        if body.polarity is not None and body.polarity not in ('positive', 'negative'):
            raise HTTPException(status_code=400, detail="polarity must be 'positive' or 'negative'")
        if not manual.update_entity_prompt(prompt_id, prompt, body.polarity):
            raise HTTPException(status_code=404, detail='Prompt not found')
        return {'id': prompt_id, 'prompt': prompt, 'polarity': body.polarity}

    @app.delete('/api/prompts/{kind}/{entity_key}/{prompt_id}')
    def api_remove_entity_prompt(kind: str, entity_key: str, prompt_id: int):
        _check_entity_prompt_kind(kind)
        if not manual.remove_entity_prompt(prompt_id):
            raise HTTPException(status_code=404, detail='Prompt not found')
        return {'ok': True}

    GROUP_SETS_POOL = 200   # candidate pool size when grouping (a set needs its siblings in view)

    def _eligible_set_rows(set_id):
        """Current file rows of a set's members that a BULK action may touch: one row per
        checksum, minus hidden files, captured video stills (a still never gets an
        action on its own; it follows its video) and trashed files."""
        checksums = manual.get_files_by_set(set_id, limit=1000000)
        stills = manual.get_all_frame_capture_parents()
        trashed = manual.get_trashed_checksums(checksums)
        out, seen = [], set()
        for r in db.get_files_by_checksums(checksums):
            cs = r['checksum']
            if cs in seen or cs in stills or cs in trashed or r['hidden']:
                continue
            seen.add(cs)
            out.append(r)
        return out

    def _group_cards_by_set(raw_cards, count, exclude_refs=()):
        """The 'Group sets' step shared by the tag/category (and, next, studio/location)
        suggestion endpoints. `raw_cards` are the individual ranked candidate cards
        ({'ref','file_id','score',...}); returns <= `count` mixed cards, best score
        first, where candidates sharing a set became one 'set' card (contract in
        media_manager/set_grouping.py). 'set:<id>' entries in `exclude_refs` (sets the
        client already decided or skipped) drop every candidate that belongs to them,
        so a decided set's photos never come back as individuals."""
        if not raw_cards:
            return []
        rows = {r['id']: r['checksum'] for r in db.get_files_by_ids([c['file_id'] for c in raw_cards])}
        sets_map = manual.get_sets_for_checksums(list(rows.values()))
        sets_by_file = {fid: sets_map.get(cs, []) for fid, cs in rows.items()}
        gone = {int(x[4:]) for x in exclude_refs if x.startswith('set:') and x[4:].isdigit()}
        if gone:
            raw_cards = [c for c in raw_cards
                         if not any(s['id'] in gone for s in sets_by_file.get(c['file_id'], []))]
        return group_cards_by_set(
            raw_cards, sets_by_file,
            member_count=lambda sid: len(_eligible_set_rows(sid)))[:count]

    def _collapse_grid_cards(cards, multi_set=False, min_group=2):
        """Display-only 'Group sets' for a photo GRID (see the how-to block in
        media_manager/set_grouping.py). `cards` = the FULL ordered list of _enrich_rows
        cards (call this BEFORE paging). Returns the same order with grouped photos
        replaced by one set card at the position of the set's first photo:
        {'kind':'set','id','name','studio','image_count' (shown photos),'total_count' (whole
        set),'thumb_id','people'}; other cards pass through unchanged. Defaults (tag-style):
        one set per photo, min 2 photos per group. Person-style: multi_set=True, min_group=1."""
        if not cards:
            return []
        sets_map = manual.get_sets_for_checksums([c['checksum'] for c in cards])
        entries = collapse_photos_by_set(cards, {c['id']: sets_map.get(c['checksum'], []) for c in cards},
                                         key=lambda c: c['id'], multi_set=multi_set, min_group=min_group)
        out, set_cards = [], []
        for e in entries:
            if e['kind'] == 'photo':
                out.append(e['item'])
                continue
            sc = {'kind': 'set', 'id': e['set_id'], 'name': e['name'], 'studio': e['studio'],
                  'image_count': len(e['items']),
                  'total_count': len(manual.get_files_by_set(e['set_id'], limit=1000000)),
                  'thumb_id': e['items'][0]['id']}
            out.append(sc)
            set_cards.append(sc)
        _attach_set_people([set_cards])
        return out

    @app.post('/api/sets/{set_id}/bulk-decision')
    def api_set_bulk_decision(set_id: int, body: SetBulkDecisionBody):
        """Whole-set write behind a grouped swipe card (see _group_cards_by_set).
        confirm: the tag/category goes onto EVERY eligible member (_eligible_set_rows) that
        has no decision for it yet; reject: the negative / exclusion is recorded for the
        CANDIDATE `file_ids` only (never unrelated members); undo-*: reverses exactly
        the `file_ids` a previous call returned. One transaction each. Returns
        {'applied_file_ids': [...]} - the photos actually changed."""
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        if (body.kind not in ('tag', 'category', 'studio', 'location')
                or body.action not in ('confirm', 'reject', 'undo-confirm', 'undo-reject')):
            raise HTTPException(status_code=400, detail='Unknown kind/action')
        category_id = None
        if body.kind in ('category', 'studio', 'location'):
            getter = {'category': manual.get_category, 'studio': manual.get_studio,
                      'location': manual.get_location}[body.kind]
            if not body.key.isdigit() or getter(int(body.key)) is None:
                raise HTTPException(status_code=404, detail=f'{body.kind.capitalize()} not found')
            category_id = int(body.key)   # the entity id for category / studio / location
        elif not body.key.strip():
            raise HTTPException(status_code=400, detail='Label must not be empty')
        rows = _eligible_set_rows(set_id)
        if body.action == 'confirm' and body.kind != 'location':
            chosen = rows
        else:
            wanted = set(body.file_ids)
            chosen = [r for r in rows if r['id'] in wanted]
        by_cs = {r['checksum']: r for r in chosen}
        checksums = list(by_cs)
        undo = body.action.startswith('undo-')
        negative = body.action.endswith('reject')
        if body.kind == 'studio':
            if negative:
                return {'applied_file_ids': []}   # the studio page keeps no 'not this studio' memory
            if undo:
                manual.bulk_remove_file_studio(checksums, category_id)
                done = checksums
            else:   # per-photo file_studios rows (multi-valued; never overwrites a set's own studio)
                done = manual.bulk_add_file_studio(checksums, category_id)
        elif body.kind == 'location':
            if body.action == 'confirm':
                # the same two writes as the location page's `s` key: the set link settles
                # every member, the candidates are also assigned directly (visible in the list)
                manual.add_set_location(set_id, category_id)
                done = manual.bulk_add_file_location(checksums, category_id)
            elif body.action == 'undo-confirm':
                manual.remove_set_location(set_id, category_id)
                manual.bulk_remove_file_location(checksums, category_id)
                done = checksums
            elif body.action == 'reject':
                done = manual.bulk_exclude_from_location(checksums, category_id)
            else:
                manual.bulk_remove_location_exclusion(checksums, category_id)
                done = checksums
        elif body.kind == 'tag':
            polarity = 'negative' if negative else 'positive'
            if undo:
                manual.bulk_remove_whole_tag(checksums, body.key, polarity)
                done = checksums
            else:
                done = manual.bulk_add_whole_tag(checksums, body.key, polarity)
                if negative:
                    for cs in done:
                        db.remove_detection(by_cs[cs]['id'], body.key)
        else:
            if undo:
                manual.bulk_unset_category(checksums, category_id, exclude=negative)
                done = checksums
            else:
                done = manual.bulk_set_category(checksums, category_id, exclude=negative)
        return {'applied_file_ids': [by_cs[cs]['id'] for cs in done]}

    def _next_tag_suggestions(label, count, exclude_ids, bias_file_id=None, bias=None, model=TAG_DEFAULT_SPACE,
                              temp_pos=None, temp_neg=None, group_sets=False, exclude_refs=()):
        """Rank not-yet-decided files against the Rocchio-adjusted centroid of files
        already positively tagged `label`, pulled AWAY from the mean direction of files
        explicitly rejected for this label (whole-image negative rows), in embedding
        space `model` ('siglip' default | 'dino') — same relevance feedback the set and
        category streams use, so marking a basil photo 'not monstera' steers look-alike
        basil photos down instead of leaving them at the top.
        No absolute threshold is applied: the best remaining candidates are returned
        (with a highlight bbox when one is already stored — see _attach_tag_bbox).
        Members/candidates without an embedding in that space are simply absent
        (the response never mixes spaces). Returns up to `count` dicts, best score first:
        [{'ref': str, 'file_id': int, 'label': str, 'score': float}, ...].

        A file is excluded if it already has a tag row (either polarity) for this
        exact label — manual.get_decided_checksums_for_tag covers both a past
        confirm and a past reject, so neither is ever re-suggested.

        Bias is keyed on the specific just-confirmed/rejected file_id (the label
        itself is constant for the whole stream, so biasing on it would be a
        no-op). Unlike the categorical identity-match bias faces use, this blends
        a continuous file-to-file similarity signal into the file-to-centroid
        score, since there's no discrete identity dimension to bias tags by.

        This tag's stored steering prompts (see _prompt_embeddings) are folded
        in as extra always-present positives/negatives, exactly like a
        confirmed/rejected photo would be — this is what lets a brand-new label
        with zero confirmed examples yet still rank sensibly from the first
        swipe, as long as it has at least one positive prompt saved.

        group_sets=True collapses candidates sharing a set into one 'set' card
        (see _group_cards_by_set); `exclude_refs` carries the 'set:<id>' refs the
        client has already decided so those sets' photos are not re-dealt."""

        if model not in TAG_SPACE_MODELS:
            raise HTTPException(status_code=400, detail=f'Unknown model {model!r}')
        member_checksums = manual.get_files_by_tag(label, limit=1000)
        member_ids = [r['id'] for r in db.get_files_by_checksums(member_checksums)]
        member_embeddings = [e for _fid, e in _tag_space_member_embeddings(model, member_ids)]
        # Whole-image negatives only: a region hard-negative says 'not X in THIS box',
        # which doesn't make the photo a non-example of the tag as a whole.
        rejected_checksums = [cs for cs, pol in manual.get_whole_image_tag_polarities(label).items()
                              if pol == 'negative']
        rejected_ids = [r['id'] for r in db.get_files_by_checksums(rejected_checksums)]
        rejected_embeddings = [e for _fid, e in _tag_space_member_embeddings(model, rejected_ids)]
        pos_prompts, neg_prompts = _prompt_embeddings('tag', label, model, temp_pos, temp_neg)
        centroid = adjusted_centroid(member_embeddings + pos_prompts, rejected_embeddings + neg_prompts)
        if centroid is None:
            return []

        decided = manual.get_decided_checksums_for_tag(label)

        pool = _tag_space_rank(model, centroid, decided, exclude_ids,
                               max(count * 10, GROUP_SETS_POOL) if group_sets else max(count * 3, count))
        if bias_file_id is not None and bias in ('confirm', 'reject'):
            bias_rows = _tag_space_member_embeddings(model, [bias_file_id])
            if bias_rows:
                bias_vec = np.frombuffer(bias_rows[0][1], dtype=np.float32)
                sign = 1.0 if bias == 'confirm' else -1.0
                ids_, _cs, matrix = getattr(db, f'get_{model}_embeddings_matrix')()
                pos = {int(f): i for i, f in enumerate(ids_)}
                pool.sort(key=lambda it: it[1] + sign * float(matrix[pos[it[0]]].dot(bias_vec)), reverse=True)
        raw = [{'ref': str(fid), 'file_id': fid, 'label': label, 'score': round(score, 3)}
               for fid, score in pool]
        if group_sets:
            cards = _attach_tag_bbox(_attach_file_meta(_group_cards_by_set(raw, count, exclude_refs)), label)
            for c in cards:
                if c.get('kind') == 'set':  # a set card writes whole-image tags, never a region
                    c.pop('bbox', None)
            return cards
        return _attach_tag_bbox(_attach_file_meta(raw[:count]), label)

    @app.post('/api/tags/{label}/suggestions/next')
    def api_next_tag_suggestions(label: str, body: SwipeExcludeBody, count: int = 10,
                                  bias_file_id: str = '', bias: str = '', model: str = TAG_DEFAULT_SPACE,
                                  temp_pos: str = '', temp_neg: str = '', group_sets: bool = True):
        exclude_ids = {int(x) for x in body.exclude if x.isdigit()}
        bias_id = int(bias_file_id) if bias_file_id.strip().isdigit() else None
        cards = _next_tag_suggestions(label, count, exclude_ids, bias_id, bias or None, model=model,
                                      temp_pos=temp_pos, temp_neg=temp_neg,
                                      group_sets=group_sets, exclude_refs=body.exclude)
        return {'cards': cards}

    # ------------------------------------------------------------------
    # Per-tag classifier training (experimental) — a linear classifier on
    # whole-image embeddings (SigLIP 2 by default, DINOv2 selectable) and a fine-tuned YOLO-World checkpoint, each trained from this tag's
    # own confirmed/rejected examples (see embedding_tag_classifier.py /
    # yolo_tag_classifier.py). Both always run as a real subprocess, never
    # in-process — training can take anywhere from seconds (embedding classifiers) to minutes
    # (YOLO), and this app already hit real GIL-contention problems earlier
    # from heavy in-process computation (see the /sets/{id} "opening 2 tabs
    # makes everything else unresponsive" incident that led to --workers).
    # metadata.json (see embedding_tag_classifier.write_status) is the single
    # source of truth for status — no separate DB table to keep in sync.
    # ------------------------------------------------------------------

    # URL/UI kind -> classifier directory kind.
    _CLASSIFIER_DIR_KINDS = {'siglip': 'siglip_model', 'dino': 'dino_model', 'yolo': 'yolo_model'}
    _DIR_KIND_SPACES = {v['dir_kind']: k for k, v in TAG_SPACES.items()}

    _CLIP_REMOVED_MSG = ('Needs retrain: CLIP has been removed, so the old CLIP classifier is no longer '
                         'used. Train a SigLIP 2 (or DINOv2) classifier for this tag instead.')

    def _dir_kind(kind):
        if kind == 'clip':
            raise HTTPException(status_code=409, detail=_CLIP_REMOVED_MSG)
        if kind not in _CLASSIFIER_DIR_KINDS:
            raise HTTPException(status_code=400,
                                detail=f'Unknown classifier kind {kind!r}; expected one of {sorted(_CLASSIFIER_DIR_KINDS)}')
        return _CLASSIFIER_DIR_KINDS[kind]

    def _read_classifier_status(label, kind):
        """kind is a classifier directory kind ('siglip_model', 'dino_model', 'yolo_model'; or
        the retired 'clip_model', only ever probed to show the retrain note). Returns None if training was
        never started for this tag/kind. A finished embedding classifier whose stored
        weights were trained on a different embedding model than the one now in use is
        reported as status 'needs_retrain' (never silently applied). A 'running' status whose pid is no
        longer alive (crash, OOM-kill, `kill -9`) is reported back as 'failed'
        here — WITHOUT rewriting the file — so the UI doesn't show
        "training…" forever after something goes wrong outside the normal
        try/except in the training script itself."""

        path = os.path.join(classifier_dir(data_root, label, kind), 'metadata.json')
        if not os.path.isfile(path):
            return None
        try:
            with open(path) as f:
                status = json.load(f)
        except (OSError, ValueError):
            return None
        if status.get('status') == 'running':
            pid = status.get('pid')
            # pid is None only in the brief window between the launching
            # request writing this placeholder and the child process getting
            # far enough into Python startup to overwrite it with its real
            # pid (see _launch_training_subprocess) — not itself a sign of
            # failure. A pid that's SET but no longer alive is the real
            # "died unexpectedly" signal.
            if pid and not os.path.exists(f'/proc/{pid}'):
                return {**status, 'status': 'failed', 'error': 'Training process died unexpectedly.'}
        space = _DIR_KIND_SPACES.get(kind)
        if space and status.get('status') == 'done' and weights_state(data_root, label, space) == 'needs_retrain':
            return {**status, 'status': 'needs_retrain',
                    'error': f'Trained on a different embedding model than the current '
                             f'{TAG_SPACES[space]["label"]} ({current_embedding_model(space)}) — retrain.'}
        return status

    def _classifier_button_state(kind, label, status, enough, hint):
        """Everything a template needs to render one train button, fully
        precomputed server-side — no client-side logic decides what the
        button says or whether it's clickable, only a trivial click-to-fetch
        handler is left to JS (see tags.html/search.html), so a broken/blocked
        script can never leave the button silently missing or wrong the way
        the previous JS-rendered version did.
        `href` set means "render as a link to the Find-more page"; `href` None
        means "render as a button", disabled per `disabled`. `title` is the
        tooltip — either the failure error or the "why disabled" hint.
        `cancel_url` is only set while genuinely running (the one state a
        stuck/long job can actually be stopped from) — killing the subprocess
        is currently the only way to stop it, see api_cancel_training.
        `log_url` is set whenever a train.log could plausibly exist (anything
        past "never started"), so progress/failure detail beyond the coarse
        status is always one click away."""
        noun = TAG_SPACES[kind]['label'] if kind in TAG_SPACES else 'YOLO'
        log_url = f'/api/tags/{quote(label)}/train-log?kind={kind}' if status else None
        if status and status.get('status') == 'done':
            metric = status.get('cv_accuracy') if kind in TAG_SPACES else status.get('held_out_map')
            metric_text = f'{round(metric * 100)}%' if isinstance(metric, (int, float)) else 'done'
            return {
                'kind': kind, 'label': label, 'disabled': False,
                'text': f'{noun}: {metric_text} — Find more',
                'href': f'/search?tag={quote(label)}&start={kind}', 'title': '',
                'cancel_url': None, 'log_url': log_url,
            }
        if status and status.get('status') == 'running':
            elapsed_min = max(0, round((time.time() - status.get('started_at', time.time())) / 60))
            progress = ''
            if status.get('current_epoch') and status.get('total_epochs'):
                progress = f' — epoch {status["current_epoch"]}/{status["total_epochs"]}'
            wait_note = status.get('worker_wait')
            if wait_note:
                progress = ' — waiting for worker'
            return {
                'kind': kind, 'label': label, 'disabled': True, 'href': None,
                'text': f'{noun}: training…{progress} ({elapsed_min}m)',
                'title': wait_note or 'Cancel to stop, or check the log for detail.',
                'cancel_url': f'/api/tags/{quote(label)}/train-cancel?kind={kind}', 'log_url': log_url,
            }
        if status and status.get('status') == 'needs_retrain':
            return {
                'kind': kind, 'label': label, 'disabled': not enough, 'href': None,
                'text': f'{noun}: needs retrain', 'title': status.get('error', ''),
                'cancel_url': None, 'log_url': log_url,
            }
        if status and status.get('status') == 'failed':
            return {
                'kind': kind, 'label': label, 'disabled': False, 'href': None,
                'text': f'{noun}: failed — retry', 'title': status.get('error', ''),
                'cancel_url': None, 'log_url': log_url,
            }
        return {
            'kind': kind, 'label': label, 'disabled': not enough, 'href': None,
            'text': f'Train {noun}', 'title': '' if enough else hint,
            'cancel_url': None, 'log_url': None,
        }

    def _classifier_ui_state(label):
        """Everything tags.html/search.html need to render this tag's train
        buttons — one precomputed dict per model kind (see
        _classifier_button_state)."""

        polarities = manual.get_whole_image_tag_polarities(label)
        n_positive = sum(1 for p in polarities.values() if p == 'positive')
        n_negative = sum(1 for p in polarities.values() if p == 'negative')
        # Region crops (see get_all_spatial_tags_for_label/embedding_tag_classifier.py's
        # _add_region_examples) count toward the training threshold too — a hard-negative
        # region (e.g. a dog boxed "not monstera plant") is just as valid a
        # training example as a whole-image rejection.
        for region_row in manual.get_all_spatial_tags_for_label(label):
            if region_row[-1] == 'positive':
                n_positive += 1
            else:
                n_negative += 1
        n_boxes = len(manual.get_spatial_tags_for_label(label))
        siglip_status = _read_classifier_status(label, 'siglip_model')
        dino_status = _read_classifier_status(label, 'dino_model')
        # A leftover pre-SigLIP CLIP classifier is never read or scored; it only triggers a note
        # telling the user to retrain in SigLIP 2.
        clip_status = _read_classifier_status(label, LEGACY_CLIP_DIR_KIND)
        yolo_status = _read_classifier_status(label, 'yolo_model')
        enough_embed = n_positive >= MIN_EXAMPLES_PER_CLASS and n_negative >= MIN_EXAMPLES_PER_CLASS
        embed_hint = (f'Need {MIN_EXAMPLES_PER_CLASS}+ confirmed and {MIN_EXAMPLES_PER_CLASS}+ rejected examples, '
                      f'whole-image or region (have {n_positive} confirmed, {n_negative} rejected).')
        return {
            'siglip_btn': _classifier_button_state('siglip', label, siglip_status, enough_embed, embed_hint),
            'dino_btn': _classifier_button_state('dino', label, dino_status, enough_embed, embed_hint),
            'siglip_status': siglip_status,
            'dino_status': dino_status,
            'legacy_clip_note': (
                'An old CLIP classifier exists for this tag, but CLIP has been removed -- it is no '
                'longer used. Retrain it with SigLIP 2 (or DINOv2).'
                if clip_status and clip_status.get('status') == 'done'
                and not any(st and st.get('status') == 'done' for st in (siglip_status, dino_status)) else ''),
            'yolo_btn': _classifier_button_state(
                'yolo', label, yolo_status, n_boxes >= MIN_BOXES,
                f'Need {MIN_BOXES}+ labeled bounding boxes (have {n_boxes}).'
            ),
            'yolo_status': yolo_status,
        }

    def _launch_training_subprocess(module_name, label, kind):
        """Writes the initial 'running' status itself, synchronously, before
        returning — the child process's own train_for_tag also writes this
        (with its real pid, overwriting this placeholder within moments), but
        relying on that alone leaves a real race: two rapid clicks on "Train"
        could both pass the "already running?" check in api_train_*_classifier
        before either child has actually gotten far enough into Python
        startup/imports to write anything."""

        # When a worker is configured, offload the heavy training: launch the
        # remote_tag_trainer driver (ships the data to the worker, polls it)
        # instead of the local trainer, passing --kind so one driver handles
        # both. The driver honours the same metadata.json/train.log/pid contract,
        # so the status/log/cancel routes below are unchanged.
        if _worker_client is not None and _worker_client.is_configured():
            argv = [sys.executable, '-m', 'media_manager.remote_tag_trainer',
                    '--data-root', data_root, '--tag', label, '--kind', kind]
        elif os.environ.get('MEDIA_ALLOW_LOCAL_TRAINING') == '1':
            # Explicit opt-in for a standalone/beefy host with no worker.
            argv = [sys.executable, '-m', module_name,
                    '--data-root', data_root, '--tag', label]
            if kind in _DIR_KIND_SPACES:
                argv += ['--space', _DIR_KIND_SPACES[kind]]
        else:
            # No worker AND no opt-in: refuse. Local training (YOLO-World fine-tune
            # especially) is the heaviest job in the app and will exhaust memory on
            # a low-RAM host — this is the exact click that OOM'd a prod box. Fail
            # loud instead of silently launching it.
            raise HTTPException(
                status_code=400,
                detail='No ML worker is configured, so training would run locally and can '
                       'exhaust this host\'s memory (YOLO-World fine-tuning is the heaviest '
                       'job in the app). Connect a worker with `media worker-connect` to '
                       'offload it, or set MEDIA_ALLOW_LOCAL_TRAINING=1 to train locally anyway.')

        out_dir = classifier_dir(data_root, label, kind)
        os.makedirs(out_dir, exist_ok=True)
        write_status(out_dir, status='running', pid=None, started_at=int(time.time()))
        subprocess.Popen(argv, start_new_session=True)

    def _train_embedding_classifier(label, space):
        """Shared by train-siglip / train-dino: validates there are enough labeled examples
        that actually HAVE an embedding in `space` (a photo missing from the space is
        reported, never silently swapped for another model's vector), then launches."""
        dir_kind = space_kind(space)
        existing = _read_classifier_status(label, dir_kind)
        if existing and existing.get('status') == 'running':
            raise HTTPException(status_code=409,
                                detail=f'{TAG_SPACES[space]["label"]} training is already running for this tag.')

        polarities = manual.get_whole_image_tag_polarities(label)
        n_region_pos = n_region_neg = 0
        for region_row in manual.get_all_spatial_tags_for_label(label):
            if region_row[-1] == 'positive':
                n_region_pos += 1
            else:
                n_region_neg += 1
        embedded = set(getattr(db, f'get_{space}_embeddings_matrix')()[1])
        n_positive = sum(1 for c, p in polarities.items() if p == 'positive' and c in embedded) + n_region_pos
        n_negative = sum(1 for c, p in polarities.items() if p == 'negative' and c in embedded) + n_region_neg
        if n_positive < MIN_EXAMPLES_PER_CLASS or n_negative < MIN_EXAMPLES_PER_CLASS:
            n_missing = sum(1 for c in polarities if c not in embedded)
            hint = (f' {n_missing} labeled photo(s) have no {TAG_SPACES[space]["label"]} embedding yet — '
                    f'run "Index SigLIP 2 + DINOv2" first.') if n_missing else ''
            raise HTTPException(
                status_code=400,
                detail=f'Need at least {MIN_EXAMPLES_PER_CLASS} confirmed and {MIN_EXAMPLES_PER_CLASS} '
                       f'rejected examples with a {TAG_SPACES[space]["label"]} embedding; '
                       f'have {n_positive} confirmed, {n_negative} rejected.{hint}'
            )
        _launch_training_subprocess('media_manager.embedding_tag_classifier', label, dir_kind)
        return {'status': 'running', 'space': space}

    @app.post('/api/tags/{label}/train-siglip')
    def api_train_siglip_classifier(label: str):
        return _train_embedding_classifier(label, 'siglip')

    @app.post('/api/tags/{label}/train-dino')
    def api_train_dino_classifier(label: str):
        return _train_embedding_classifier(label, 'dino')

    @app.post('/api/tags/{label}/train-clip')
    def api_train_clip_classifier(label: str):
        # CLIP was removed; the route stays only so old clients get an explanation, not a 404.
        raise HTTPException(status_code=410, detail=(
            'CLIP classifier training has been removed — use train-siglip (SigLIP 2, default) '
            'or train-dino instead.'))

    @app.post('/api/tags/{label}/train-yolo')
    def api_train_yolo_classifier(label: str):

        existing = _read_classifier_status(label, 'yolo_model')
        if existing and existing.get('status') == 'running':
            raise HTTPException(status_code=409, detail='YOLO training is already running for this tag.')

        n_boxes = len(manual.get_spatial_tags_for_label(label))
        if n_boxes < MIN_BOXES:
            raise HTTPException(
                status_code=400,
                detail=f'Need at least {MIN_BOXES} labeled bounding boxes; have {n_boxes}.'
            )
        _launch_training_subprocess('media_manager.yolo_tag_classifier', label, 'yolo_model')
        return {'status': 'running'}

    @app.get('/api/tags/{label}/train-status')
    def api_train_status(label: str, kind: str = TAG_DEFAULT_SPACE):
        status = _read_classifier_status(label, _dir_kind(kind))
        return status or {'status': 'not_trained'}

    @app.post('/api/tags/{label}/train-cancel')
    def api_cancel_training(label: str, kind: str = TAG_DEFAULT_SPACE):
        """Stops a running training subprocess — the only way to do this today
        is to actually kill the OS process (there's no cooperative "please
        stop soon" flag either script checks). SIGTERM first (lets torch/
        ultralytics unwind and release any file handles cleanly); the status
        is marked 'failed' here directly rather than waiting for the next
        status read's dead-pid check, so the UI reflects the cancellation
        immediately instead of still saying "running" until someone happens
        to reload."""

        model_kind = _dir_kind(kind)
        status = _read_classifier_status(label, model_kind)
        if not status or status.get('status') != 'running':
            raise HTTPException(status_code=400, detail='No training is currently running for this tag.')
        pid = status.get('pid')
        if pid:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass  # already gone — fine, we're marking it failed either way
        out_dir = classifier_dir(data_root, label, model_kind)
        write_status(out_dir, status='failed', error='Cancelled by user.', failed_at=int(time.time()))
        return {'status': 'failed'}

    @app.get('/api/tags/{label}/train-log')
    def api_train_log(label: str, kind: str = TAG_DEFAULT_SPACE):
        """Raw train.log content (the training subprocess's own stdout/stderr,
        see embedding_tag_classifier.py's/yolo_tag_classifier.py's main()) — the
        only place per-run detail lives beyond the coarse running/done/failed
        status, e.g. ultralytics' own per-epoch loss table for a YOLO run."""

        model_kind = _dir_kind(kind)
        log_path = os.path.join(classifier_dir(data_root, label, model_kind), 'train.log')
        if not os.path.isfile(log_path):
            return PlainTextResponse('No log yet.')
        with open(log_path, errors='replace') as f:
            return PlainTextResponse(f.read())

    def _next_tag_suggestions_by_model(label, model_kind, count, exclude_ids, group_sets=False, exclude_refs=()):
        """_tag_model_candidates plus the same 'Group sets' step as _next_tag_suggestions:
        group_sets=True ranks a bigger pool (so a set's siblings are in view), then
        _group_cards_by_set collapses candidates sharing a set into one 'set' card
        (whole-image tag only, so its bbox is dropped; individual cards keep theirs).
        `exclude_refs` carries the 'set:<id>' refs the client already decided."""
        if not group_sets:
            return _tag_model_candidates(label, model_kind, count, exclude_ids)
        pool = _tag_model_candidates(label, model_kind, max(count * 10, GROUP_SETS_POOL), exclude_ids)
        grouped = _group_cards_by_set(pool, count, exclude_refs)
        set_cards = [c for c in grouped if c.get('kind') == 'set']
        if set_cards:
            _attach_file_meta(set_cards)   # individual cards already carry their meta
            for c in set_cards:
                c.pop('bbox', None)
        return grouped

    def _tag_model_candidates(label, model_kind, count, exclude_ids):
        """Candidate ranking for the "find more" swipe view — same shape as
        _next_tag_suggestions (same decided/exclude filtering, same
        _attach_file_meta response), but scored by a trained classifier
        instead of centroid-cosine similarity. model_kind: 'yolo' | 'siglip'
        (default) | 'dino'. A legacy 'clip' request gets 409 "needs retrain". A classifier trained on a different
        embedding model than the current one raises 409 "needs retrain" instead
        of being applied."""
        if model_kind == 'clip':
            raise HTTPException(status_code=409, detail=_CLIP_REMOVED_MSG)
        if model_kind not in ('yolo',) + TAG_SPACE_MODELS:
            raise HTTPException(status_code=400, detail=f'Unknown model {model_kind!r}')
        decided = manual.get_decided_checksums_for_tag(label)

        if model_kind == 'yolo':

            # With a worker configured the checkpoint lives on the worker (kept
            # there so the heavy YOLO predict never runs on this host); gate on
            # the tag being trained (metadata status=done) instead of a local
            # best.pt. Otherwise the checkpoint is local as before.
            use_worker = _worker_client is not None and _worker_client.is_configured()
            if use_worker:
                st = _read_classifier_status(label, 'yolo_model')
                if not st or st.get('status') != 'done':
                    return []
            else:
                checkpoint = os.path.join(classifier_dir(data_root, label, 'yolo_model'), 'best.pt')
                if not os.path.isfile(checkpoint):
                    return []

            candidates = [
                row for row in db.get_all_siglip_embeddings()   # (file_id, path, emb, checksum): the indexed-photo pool
                if row[3] not in decided and row[0] not in exclude_ids
            ]
            if not candidates:
                return []

            # Real model inference per image (not a cheap embedding dot-product
            # like the SigLIP/DINO classifier path) — scanning the WHOLE undecided-photo pool
            # synchronously on every single fetch was the actual cause of the
            # swipe stream getting stuck on "searching" forever on a real
            # library. Bounded random sample keeps each fetch fast; repeated
            # fetches (the swipe stack's own refill, each excluding what it's
            # already seen) progressively cover more of the library over a
            # session. The worker path samples fewer, since each detection is a
            # separate RNS round-trip shipping an image rather than one batched
            # local predict() call.
            sample_size = WORKER_YOLO_SAMPLE_SIZE if use_worker else YOLO_CANDIDATE_SAMPLE_SIZE
            sample = random.sample(candidates, min(len(candidates), sample_size))

            path_by_file_id = {}
            for file_id, path, _emb, _checksum in sample:
                abs_path = os.path.join(data_root, path)
                if os.path.isfile(abs_path):
                    path_by_file_id[file_id] = abs_path
            if not path_by_file_id:
                return []

            scored = []
            if use_worker:
                # Offload each detection to the worker's fine-tuned checkpoint.
                # Ship a downscaled JPEG (same 640px cap training used). tag_detect
                # returns [(class, conf, x1,y1,x2,y2)] with NORMALIZED coords.
                slug = slugify(label)
                for file_id, abs_path in path_by_file_id.items():
                    try:
                        with PILImage.open(abs_path) as im:
                            image_bytes = _downscale_jpeg(im.convert('RGB'))
                        dets = _worker_client.tag_detect(slug, image_bytes,
                                                         name=os.path.basename(abs_path))
                    except WorkerError as exc:
                        # e.g. checkpoint missing on the worker (wiped/replaced) —
                        # loud, not silent, then stop scanning this fetch.
                        print(f'[tag classifier] worker tag_detect failed for tag "{label}": {exc}')
                        break
                    except Exception:  # hook-allow: broad — remote worker can fail any way; fall back/report
                        print(f'[tag classifier] worker tag_detect error for tag "{label}":')
                        traceback.print_exc()
                        break
                    if dets:
                        _cls, conf, x1, y1, x2, y2 = max(dets, key=lambda d: d[1])
                        scored.append((file_id, float(conf),
                                       [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]))
            else:
                try:
                    from ultralytics import YOLOWorld  # hook-allow: lazy — heavy optional ML dep
                    model = YOLOWorld(checkpoint)
                    # Batched in one call (not one predict() per image) — batching
                    # amortizes real per-call model overhead. device= routes this
                    # local-fallback path onto the same accelerator (Intel Arc etc.)
                    # the worker would use.
                    results_list = model.predict(list(path_by_file_id.values()), verbose=False,
                                                 device=compute.ultralytics_device())
                except Exception:  # hook-allow: broad — model load/inference; reported loudly below
                    # Loud, not silent — a bad/incompatible checkpoint or a
                    # transient inference failure should show up in the server
                    # console immediately, not hang the request or look empty.
                    print(f'[tag classifier] YOLO inference failed for tag "{label}" using {checkpoint}:')
                    traceback.print_exc()
                    return []
                for file_id, results in zip(path_by_file_id.keys(), results_list):
                    confs = results.boxes.conf if results.boxes is not None else []
                    if len(confs):
                        best_idx = int(confs.argmax())
                        # Normalized (0..1) xyxy — resolution-independent.
                        bbox = [round(float(v), 4) for v in results.boxes.xyxyn[best_idx]]
                        scored.append((file_id, float(confs[best_idx]), bbox))

            scored.sort(key=lambda x: -x[1])
            return _attach_file_meta([
                {'ref': str(fid), 'file_id': fid, 'label': label, 'score': round(score, 3), 'bbox': bbox}
                for fid, score, bbox in scored[:count]
            ])


        file_ids, checksums, matrix = getattr(db, f'get_{model_kind}_embeddings_matrix')()
        try:
            clf_scores = score_matrix(data_root, label, matrix, model_kind)
        except NeedsRetrain as exc:
            raise HTTPException(status_code=409, detail=f'Needs retrain: {exc}')
        if clf_scores is None or matrix.shape[0] == 0:
            return []
        return _attach_tag_bbox(_attach_file_meta([
            {'ref': str(fid), 'file_id': fid, 'label': label, 'score': round(score, 3)}
            for fid, score in _tag_space_pick(file_ids, checksums, clf_scores, decided, exclude_ids, count)
        ]), label)

    @app.post('/api/tags/{label}/suggestions/next-by-model')
    def api_next_tag_suggestions_by_model(label: str, body: SwipeExcludeBody, model: str = TAG_DEFAULT_SPACE,
                                          count: int = 10, group_sets: bool = True):
        exclude_ids = {int(x) for x in body.exclude if x.isdigit()}
        cards = _next_tag_suggestions_by_model(label, model, count, exclude_ids,
                                               group_sets=group_sets, exclude_refs=body.exclude)
        return {'cards': cards}

    @app.get('/api/vocab')
    def api_vocab():
        """Every label worth suggesting while typing a tag or a labeled region — the same
        merged vocabulary (search_terms.txt + manual.db's confirmed tags) that feeds
        YOLO-World's detector, so autocomplete only ever offers real, usable class names."""
        vocab_path = os.path.join(media_dir, 'search_terms.txt')
        base_vocab = load_vocab_from_file(vocab_path)
        vocab = merge_vocab(base_vocab, manual.get_all_positive_labels())
        return {'vocab': vocab}

    @app.post('/api/files/meta')
    def api_files_meta(body: FileMetaBody):
        """Lightweight per-file display metadata (name + set names + tag labels)
        for a list of file ids — the Space photo-grid overlay only carries ids
        and fetches captions in one batch. Reuses the same batched accessors as
        _enrich_rows (titles + sets + positive tags keyed by checksum); no
        people/categories/thumbnails. `tags` is the same card-chip label list
        (whole-image + region positives, never frame-scoped) the grid's bulk
        remove computes shared entities from. `name` is the file's title if it
        has one, else its basename. Returns only the ids that still resolve to
        a file (order not guaranteed — the client keys by id)."""
        if not body.ids:
            return []
        rows = db.get_files_by_ids(body.ids)
        checksums = [r['checksum'] for r in rows]
        title_map = manual.get_titles_for_checksums(checksums)
        sets_map = manual.get_sets_for_checksums(checksums)
        tags_map = manual.list_tags_for_checksums(checksums)
        result = []
        for r in rows:
            checksum = r['checksum']
            result.append({
                'id': r['id'],
                'name': title_map.get(checksum) or os.path.basename(r['path']),
                'sets': [{'id': s['id'], 'name': s['name']}
                         for s in sets_map.get(checksum, [])],
                'tags': tags_map.get(checksum, []),
            })
        return result

    @app.get('/duplicates', response_class=HTMLResponse)
    def duplicates_page(request: Request):
        """Exact duplicates — the same bytes (our own xxh64 checksum) tracked at several
        paths. One decision per group by a human: tick the copies to keep, the rest go
        to the path-level Trash (untracked, never deleted). Similar-looking files are
        /near-duplicates (czkawka)."""
        return templates.TemplateResponse(request, 'duplicates.html', {
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/sets', response_class=HTMLResponse)
    def sets_page(request: Request, favorite: bool = False, studio: str = '',
                  f: List[str] = Query([])):
        all_tags = manual.list_all_tags()
        studio_filter = studio or None

        # Chips from the search palette (currently just 'face', e.g. "joe" ->
        # a confirmed person chip) narrow the set list down to sets that
        # actually contain a photo matching every chip — same chip format and
        # resolver as /search's f= handling, so this and the palette never
        # drift apart. None means "no restriction" (all sets), not "match
        # nothing", to match _intersect_chips' own convention.
        chips = []
        for part in f:
            chip_type, _, chip_value = part.partition(':')
            if chip_type and chip_value:
                chips.append({'type': chip_type, 'value': chip_value})

        # Computed once regardless of chips — reused below both to resolve a
        # 'face'/'set' chip filter (avoiding _checksums_for_chip's unindexed
        # LOWER(identity) LIKE '%...%' scan for 'face') and to pick each set's
        # thumbnail without a get_files_by_set + get_files_by_checksums round
        # trip per set (this page is unpaginated — that used to be 2 queries
        # times every set in the library, on every view).
        set_checksums_map = _set_checksums_by_id()
        identity_map = None
        if any(c['type'] == 'face' for c in chips):
            identity_map = _identity_checksums_by_name(set_checksums_map)
        matching_checksums = _intersect_chips(chips, set_map=set_checksums_map, identity_map=identity_map)
        matching_set_ids = None
        if matching_checksums is not None:
            matching_set_ids = set()
            if matching_checksums:
                for sets_here in manual.get_sets_for_checksums(list(matching_checksums)).values():
                    matching_set_ids.update(s['id'] for s in sets_here)

        filtered_rows = [
            r for r in manual.list_sets(favorite_only=favorite, studio=studio_filter)
            if matching_set_ids is None or r['id'] in matching_set_ids
        ]
        # All members of every filtered set, resolved to file rows in one batch
        # (this page is unpaginated -- a per-set get_files_by_checksums round
        # trip would be 2 queries times every set in the library). The DINOv2
        # resident matrix cover_photo.pick_cover reads is itself cached on
        # `db`, so calling it once per set below doesn't re-load anything.
        all_member_checksums = set()
        for checksums_here in set_checksums_map.values():
            all_member_checksums.update(checksums_here)
        member_rows_by_checksum = {}
        if all_member_checksums:
            member_rows_by_checksum = {row['checksum']: row
                                       for row in db.get_files_by_checksums(list(all_member_checksums))}

        collage_checksums = cover_photo.cover_override_checksums(manual)
        sets = []
        for r in filtered_rows:
            checksums_here = set_checksums_map.get(r['id']) or set()
            member_rows = [member_rows_by_checksum[cs] for cs in checksums_here if cs in member_rows_by_checksum]
            thumb_id = (cover_photo.pick_cover(db, [row['id'] for row in member_rows],
                                               member_checksums=[row['checksum'] for row in member_rows],
                                               override_checksums=collage_checksums,
                                               fallback_id=member_rows[0]['id'])
                       if member_rows else None)
            sets.append({
                'id': r['id'], 'name': r['name'], 'studio': r['studio'],
                'image_count': r['image_count'], 'favorite': r['favorite'],
                'thumb_id': thumb_id,
            })
        _attach_set_people([sets])
        return templates.TemplateResponse(request, 'sets.html', {
            'sets': sets,
            'all_tags': all_tags,
            'all_categories': _all_categories_for_nav(),
            'favorite_only': favorite,
            'studio_filter': studio_filter,
            'chips': chips,
        })

    @app.get('/studios', response_class=HTMLResponse)
    def studios_page(request: Request):
        all_tags = manual.list_all_tags()
        studios = [
            {'id': r['id'], 'name': r['studio'], 'set_count': r['set_count'],
             'image_count': r['image_count'], 'locations': manual.get_locations_for_studio(r['id'])}
            for r in manual.list_studios()
        ]
        return templates.TemplateResponse(request, 'studios.html', {
            'studios': studios,
            'all_tags': all_tags,
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/api/studios')
    def api_list_studios():
        """Every studio (id + name + counts) — feeds both the studio-name datalist
        on the set modals and the per-item studio picker, which assigns by id."""
        return [
            {'id': r['id'], 'name': r['name'], 'set_count': r['set_count'], 'file_count': r['file_count']}
            for r in manual.list_all_studios()
        ]

    @app.post('/api/studios')
    def api_create_studio(body: StudioRenameBody):
        """Find-or-create a studio by name, returning {id, name} — lets the item
        studio picker create a brand-new studio (mirrors POST /api/locations)."""
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail='Studio name must not be empty')
        studio_id = manual.create_studio(name)
        return {'id': studio_id, 'name': name}

    @app.put('/api/studios/{studio}')
    def api_rename_studio(studio: str, body: StudioRenameBody):
        """Renames a studio everywhere it's used. Since studios are just a free-text
        column on `sets` (no separate table/id), renaming one studio to another
        that already exists IS the merge — every set lands on the same string,
        exactly like fixing a typo would."""
        new_name = body.name.strip()
        if not new_name:
            raise HTTPException(status_code=400, detail='Studio name must not be empty')
        manual.rename_studio(studio, new_name)
        return {'name': new_name}

    # Legacy absolute-cosine bar, kept only as the default of the (now ignored) `threshold`
    # query parameter so old clients keep working: siglip/dino cosine scales differ per model,
    # so the suggestions take the best SET_SUGGEST_TOPK candidates instead of a fixed cutoff.
    SET_SUGGEST_THRESHOLD = 0.75

    # SigLIP 2 is the default.
    SET_SUGGEST_MODELS = ('siglip', 'dino')

    def _check_suggest_model(model, allowed=None):
        """400 for a model outside `allowed` (default SET_SUGGEST_MODELS); a request for the
        removed 'clip' model gets an explicit message rather than a generic 'unknown'."""
        if model == 'clip':
            raise HTTPException(status_code=400, detail=(
                'The CLIP model has been removed -- use model=siglip (SigLIP 2) or model=dino (DINOv2).'))
        if model not in (SET_SUGGEST_MODELS if allowed is None else allowed):
            raise HTTPException(status_code=400, detail=f'Unknown model {model!r}')
    SET_SUGGEST_TOPK = 400   # siglip/dino: size of the "passing" pool (no absolute threshold)

    def _set_member_embeddings(model, file_ids):
        """[float32 embedding bytes] of the given files in `model`'s space; files with no
        embedding in that space are skipped."""
        if not file_ids:
            return []
        ids, _checksums, matrix = getattr(db, f'get_{model}_embeddings_matrix')()
        if matrix.shape[0] == 0:
            return []
        idx = np.flatnonzero(np.isin(ids, np.asarray(list(file_ids), dtype=np.int64)))
        return [np.ascontiguousarray(matrix[i], dtype=np.float32).tobytes() for i in idx]

    def _topk_pool_in_space(space, centroid, skip_checksums, apply_filters, k=SET_SUGGEST_TOPK):
        """[((file_id, path, checksum), score)] best-first, at most `k`, for siglip/dino:
        score the whole resident matrix (gpu_search fp16 when a GPU is present), then walk
        the ranking in blocks applying the hard exclusions (`skip_checksums` = members +
        rejected), the frame rule and `apply_filters` until `k` survive. Hidden files are
        dropped EXCEPT captured stills, which are remapped to their source video (a still
        never surfaces on its own); trashed files are kept (the card marks them)."""
        file_ids, checksums, scores = _score_space(space, centroid)
        return _topk_pool_from_scores(file_ids, checksums, scores, skip_checksums, apply_filters, k=k)

    def _topk_pool_from_scores(file_ids, checksums, scores, skip_checksums, apply_filters,
                               k=SET_SUGGEST_TOPK, display_scores=None):
        """The ranking walk of _topk_pool_in_space over already-computed `scores` (so a
        caller can rank by a fused score). `display_scores`, when given, is the same-length
        array reported as each item's score instead of the ranking score."""
        if scores.shape[0] == 0:
            return []
        shown = scores if display_scores is None else display_scores
        order = top_k_indices(scores, None)
        still_parents = manual.get_all_frame_capture_parents()
        seen_ids, pool = set(), []
        for start in range(0, len(order), 1000):
            block = []
            for i in order[start:start + 1000]:
                cs, fid = checksums[i], int(file_ids[i])
                if cs in still_parents:
                    vrow = db.get_file_by_checksum(still_parents[cs])
                    if vrow is None:
                        continue
                    fid, cs = int(vrow['id']), vrow['checksum']
                    path = vrow['path']
                else:
                    if cs in skip_checksums:
                        continue
                    row = db.get_file_by_id(fid)
                    if row is None or row['hidden']:
                        continue
                    path = row['path']
                if fid in seen_ids or cs in skip_checksums:
                    continue
                seen_ids.add(fid)
                block.append(((fid, path, cs), float(shown[i])))
            pool.extend(apply_filters(block))
            if len(pool) >= k:
                break
        return pool[:k]

    def _recognized_people_by_checksum(checksums):
        """{checksum: set(identity)} — who is recognized in each photo/video: named,
        non-rejected faces (any trust tier; frame faces of a video carry the video's
        checksum) UNION faceless whole-photo assignments, UNION the same for the
        captured stills of a video (a still is the video: see the frame rule). The one
        definition of "recognized" shared by every exclude-non-matching-faces path."""
        checksums = list(dict.fromkeys(checksums))
        children = {}
        for child, parent in manual.get_all_frame_capture_parents().items():
            children.setdefault(parent, []).append(child)
        lookup = list(checksums)
        for cs in checksums:
            lookup.extend(children.get(cs, ()))
        ident = manual.get_identities_for_checksums(lookup)
        assigned = manual.get_photo_assignments_for_checksums(lookup)
        out = {}
        for cs in checksums:
            people = set()
            for c in [cs, *children.get(cs, ())]:
                people.update(ident.get(c, ()))
                people.update(assigned.get(c, ()))
            out[cs] = people
        return out

    def _people_confirmed_in_set(set_id, member_checksums):
        """Identities confirmed in the set (get_people_present_in_set: set links, whole-
        photo assignments and named faces on its photos, minus per-set exclusions),
        counting the captured stills of member videos as part of the video."""
        member_checksums = list(member_checksums)
        member_set = set(member_checksums)
        extra = [child for child, parent in manual.get_all_frame_capture_parents().items()
                 if parent in member_set]
        return set(manual.get_people_present_in_set(set_id, member_checksums + extra).keys())

    def _drop_unconfirmed_people(items, set_people):
        """Filter [((file_id, path, checksum), score)]: drop an item showing any
        recognized identity not in `set_people` (empty set_people therefore drops every
        recognized photo); unrecognized-only items stay."""
        if not items:
            return items
        people = _recognized_people_by_checksum([item[0][2] for item in items])
        return [item for item in items if not (people.get(item[0][2], set()) - set_people)]

    def _find_similar_files_for_set(set_id, threshold, limit=12, offset=0, exclude_ids=None, avoid_existing=True,
                                     honor_negatives=True, exclude_non_matching_faces=True,
                                     model='siglip', info=None, include_ai=None,
                                     temp_pos=None, temp_neg=None):
        """Images not yet in the set whose embedding is close to the set's
        centroid (mean of its members' embeddings) — "images that might belong
        here". `offset` skips that many already-threshold-passing candidates
        before taking `limit`, for infinite-scroll pagination; the full ranking
        is recomputed each call (as before offset existed), which is fine at
        personal-library scale.

        `exclude_ids`, when given (a set of file ids), filters the
        threshold-passing candidates by id instead and `offset` is ignored — the
        swipe-buffer caller (set-detail's swipe stack) has no stable page
        position since confirming a file removes it from the candidate pool on
        the very next call, so it just wants "up to `limit` more I haven't
        already been shown", not a page number.

        `avoid_existing` (default True — a UI toggle, on by default): files
        already belonging to ANY set are hard-excluded from the candidate pool,
        so swiping only ever surfaces still-unsorted photos (one already
        organized somewhere is not offered at all) — applied across the whole
        ranked pool before slicing to `limit`, so it pulls in fresh unsorted
        candidates rather than padding the buffer with already-in-a-set photos.

        `honor_negatives` (default True — a UI toggle, on by default):
        rejected photos (file_set_exclusions) are always hard-excluded from the
        candidate pool regardless of this flag — what it controls is whether
        they *also* pull the ranking centroid away from their own embeddings
        (Rocchio-style relevance feedback, see similarity.adjusted_centroid),
        so photos that merely resemble something already rejected rank lower
        too, not just literal re-suggestions of the same rejected photo.

        `exclude_non_matching_faces` (default True — a UI toggle, on by
        default): drops any threshold-passing candidate that has a recognized
        face belonging to someone who isn't already confirmed in this set (see
        get_people_present_in_set — manually assigned people plus anyone with a
        named face on one of the set's own photos). A candidate with no
        recognized face at all is never dropped by this — there's nothing to
        judge a mismatch against. If the set has no confirmed people yet
        either, this is a no-op (same reason).

        `include_ai` (default None -> MEDIA_INCLUDE_AI, off): photos in the `ai` category are
        hard-excluded from the candidate pool unless this is True.

        `model` ('siglip' default | 'dino'): which embedding space drives
        the ranking — members, rejected photos (for honor_negatives) and candidates
        are all read from THAT space. The absolute `threshold` is NOT applied (cosine
        scales differ per model; the argument is accepted and ignored): the best
        SET_SUGGEST_TOPK candidates after every exclusion are the "passing" pool, and
        captured video stills are remapped to their source video (frame and video are
        one item). `info`, when a dict, receives {'model', 'coverage': {members_embedded,
        members_total}, 'model_missing', 'threshold_applied'}."""

        _check_suggest_model(model)
        member_checksums = manual.get_files_by_set(set_id, limit=1000)
        member_ids = [r['id'] for r in db.get_files_by_checksums(member_checksums)]
        member_embeddings = _set_member_embeddings(model, member_ids)
        if info is not None:
            info.update(model=model, threshold_applied=False,
                        coverage={'members_embedded': len(member_embeddings),
                                  'members_total': len(member_checksums)},
                        model_missing=(not member_embeddings and bool(member_checksums)))

        member_checksum_set = set(member_checksums)
        excluded_checksum_set = manual.get_excluded_checksums_for_set(set_id)

        # This set's stored steering prompts (see _prompt_embeddings) are folded in
        # as extra always-present positives/negatives, same as a confirmed/rejected
        # member photo -- lets a brand-new, still-empty set rank sensibly from a
        # saved prompt alone. Applied regardless of honor_negatives: that toggle is
        # specifically about per-PHOTO rejection feedback, not this persisted config.
        pos_prompts, neg_prompts = _prompt_embeddings('set', set_id, model, temp_pos, temp_neg)
        if honor_negatives and excluded_checksum_set:
            excluded_ids = [r['id'] for r in db.get_files_by_checksums(list(excluded_checksum_set))]
            excluded_embeddings = _set_member_embeddings(model, excluded_ids)
            centroid = adjusted_centroid(member_embeddings + pos_prompts, excluded_embeddings + neg_prompts)
        elif pos_prompts or neg_prompts:
            centroid = adjusted_centroid(member_embeddings + pos_prompts, neg_prompts)
        else:
            centroid = mean_normalized_centroid(member_embeddings)
        if centroid is None:
            return []

        # passing = [((file_id, path, checksum), score)] best first. The two
        # per-candidate filters below are shared by every model.
        face_ok = None
        if exclude_non_matching_faces:
            set_people = _people_confirmed_in_set(set_id, member_checksums)

            def face_ok(items):
                return _drop_unconfirmed_people(items, set_people)
        member_checksums_anywhere = manual.get_all_set_member_checksums() if avoid_existing else None
        ai_checksums = None if (include_ai if include_ai is not None else include_ai_enabled()) \
            else manual.get_ai_checksums()

        def apply_filters(items):
            if ai_checksums and items:
                items = [item for item in items if item[0][2] not in ai_checksums]
            if face_ok is not None and items:
                items = face_ok(items)
            if avoid_existing and items:
                items = [item for item in items if item[0][2] not in member_checksums_anywhere]
            return items

        passing = _topk_pool_in_space(model, centroid, member_checksum_set | excluded_checksum_set,
                                      apply_filters)
        if exclude_ids:
            passing = [item for item in passing if item[0][0] not in exclude_ids]
            page = passing[:limit]
        else:
            page = passing[offset:offset + limit]

        rows = [(fid, path, True, cs) for (fid, path, cs), _score in page]
        scores_map = {fid: round(score, 3) for (fid, _path, _cs), score in page}
        cards = _enrich_rows(rows, scores=scores_map)
        for card in cards:
            card['ref'] = str(card['id'])
        return cards

    # Legacy bar (see SET_SUGGEST_THRESHOLD; accepted and ignored): the ranking is
    # image-image similarity to photos already placed here, i.e. "this looks
    # like the same place/shoot", NOT physical distance — locations carry optional
    # coordinates but most candidates have no EXIF fix at all, so geometry would
    # rank almost nothing.
    LOCATION_SUGGEST_THRESHOLD = 0.75

    # Location "same place" ranking: 'combined' fuses DINOv2 + SigLIP 2 (see
    # _find_similar_files_for_location). DINOv2 is weighted higher: it matches layout /
    # instance (same place from another angle), SigLIP 2 adds scene semantics.
    # 'place' (the default) = 'combined' + a people-aware correction from stored data only
    # (location_place.py: person-area weight, same-identity damping, GPS/time/set co-signals).
    LOCATION_SUGGEST_MODELS = SET_SUGGEST_MODELS + ('combined', 'place')
    LOCATION_FUSION_WEIGHTS = {'dino': 0.6, 'siglip': 0.4}

    def _fused_space_scores(positive_ids, negative_ids=None, prompts=None):
        """(file_ids, checksums, rank, display, coverage) of every file against the
        DINOv2 + SigLIP 2 centroids of `positive_ids` (Rocchio-pulled from `negative_ids`
        when given), fused by fuse_zscores. coverage = {space: members embedded}; a space
        where no positive is embedded is dropped. rank is empty when neither can score.
        `prompts` = (positive, negative) SigLIP text-embedding bytes (see _prompt_embeddings):
        folded into the siglip space's centroid only -- DINOv2 has no text encoder -- so a
        space with no embedded members but a positive prompt is still scored."""
        parts, coverage = [], {}
        for space, weight in LOCATION_FUSION_WEIGHTS.items():
            pos = _set_member_embeddings(space, positive_ids)
            coverage[space] = len(pos)
            neg = _set_member_embeddings(space, negative_ids) if negative_ids else []
            if space == 'siglip' and prompts:
                pos = pos + list(prompts[0])
                neg = neg + list(prompts[1])
            centroid = adjusted_centroid(pos, neg) if neg else mean_normalized_centroid(pos)
            if centroid is None:
                continue
            fids, cs, sc = _score_space(space, centroid)
            parts.append((fids, cs, sc, weight))
        fids, cs, rank, display = fuse_zscores(parts)
        return fids, cs, rank, display, coverage

    # Stage 2 of the 'place' model (location_mask.py): person-masked re-embedding of the top
    # candidates, lazily and cached. MEDIA_LOC_MASK=0 switches it off; MEDIA_LOC_MASK_TOPK /
    # MEDIA_LOC_MASK_BUDGET_S size the window and the per-request time budget.
    LOCATION_MASK_ENABLED = os.environ.get('MEDIA_LOC_MASK', '1').strip().lower() not in ('0', 'false', 'no', 'off')
    mask_service = location_mask.MaskService(db, lambda items: _masked_embed_chunk(items))

    def _place_stage2(passing, fids, rank, member_ids, excluded_ids, why_by_cs, info, mask_wait=None):
        """Re-order the first MASK_TOPK of the stage-1 `passing` pool by blending in the
        person-masked similarity (location_mask.run_stage2). Falls back to `passing` unchanged,
        with info['stage2'] saying why, when the worker is old / unreachable."""
        window = passing[:location_mask.MASK_TOPK]
        pos = np.searchsorted(fids, [it[0][0] for it in window])
        s1, last = {}, float(rank.max()) if rank.shape[0] else 0.0
        for (item, _s), p in zip(window, pos):      # remapped videos have no rank of their own
            fid = item[0]
            if p < len(fids) and int(fids[p]) == fid:
                last = float(rank[p])
            s1[fid] = last
        final, detail, st2 = location_mask.run_stage2(
            db, mask_service, [(it[0][0], it[0][1]) for it in window], member_ids, excluded_ids, s1,
            data_root, budget_s=mask_wait,
            is_image=lambda path: os.path.splitext(path)[1].lower() in IMAGE_EXTENSIONS)
        if info is not None:
            info['stage2'] = st2
        for (fid, _p, cs), _s in window:
            if cs in why_by_cs and fid in detail:
                why_by_cs[cs] = dict(why_by_cs[cs], **detail[fid], final=round(final.get(fid, s1[fid]), 2))
        order = sorted(range(len(window)), key=lambda i: -final.get(window[i][0][0], s1[window[i][0][0]]))
        return [window[i] for i in order] + passing[len(window):]

    def _find_similar_files_for_location(location_id, threshold, limit=12, offset=0, exclude_ids=None,
                                          avoid_existing=True, honor_negatives=True, background=True,
                                          model='place', info=None, mask=True, mask_wait=None,
                                          temp_pos=None, temp_neg=None, group_sets=False, exclude_refs=()):
        """Images not yet at this location whose embedding is close to the
        centroid of the ones that are — "photos probably taken at this place".
        Deliberately the same centroid math as _find_similar_files_for_set (see
        it for the offset/exclude_ids/avoid_existing semantics, which are
        identical here) rather than a second, GPS-flavoured ranking: what makes
        a photo belong to a named place is that it looks like the place.

        `avoid_existing` (default True — a UI toggle) hard-excludes photos that
        already carry ANY location, so the stack surfaces still-unplaced photos
        first instead of re-litigating ones already filed somewhere.

        `honor_negatives` (a UI toggle): rejected photos are always hidden; this
        additionally pulls the ranking centroid away from them (same Rocchio-style
        adjusted_centroid as _find_similar_files_for_set), so photos that merely
        LOOK like a rejected one rank lower too.

        `background`: accepted for old clients and ignored (the 'place' model handles
        people itself).

        `model` ('place' default | 'combined' | 'siglip' | 'dino'): 'place' = 'combined'
        corrected for people and co-signals (location_place.py; `why` per card), members, rejected
        photos and candidates are all read from that model's space. 'combined' = DINOv2
        (same place from another angle: layout/instance) fused with SigLIP 2 (scene
        semantics) by a weighted mean of z-scored cosines (LOCATION_FUSION_WEIGHTS), each
        space with its own Rocchio-adjusted centroid; a space with no member embeddings is
        dropped and the other carries the ranking. combined/siglip/dino skip the absolute
        threshold (top SET_SUGGEST_TOPK pool, stills remapped to their video) and IGNORE
        `background`. `group_sets` collapses candidates sharing a set into one 'set' card
        (_group_cards_by_set; `exclude_refs` = refs the client already decided).
        `info`, when a dict, receives {'mode':
        'whole', 'model', 'threshold_applied', 'background_applied',
        'coverage', 'model_missing'}."""

        _check_suggest_model(model, LOCATION_SUGGEST_MODELS)
        member_checksums = manual.get_checksums_for_location(location_id)
        member_ids = [r['id'] for r in db.get_files_by_checksums(list(member_checksums))]
        excluded_checksum_set = manual.get_excluded_checksums_for_location(location_id)
        set_settled_checksums = manual.get_checksums_for_sets_at_location(location_id)
        if info is not None:
            info.update(model=model, threshold_applied=False, background_applied=False)

        if info is not None:
            info['mode'] = 'whole'

        # This location's stored steering prompts (see _prompt_embeddings), folded into
        # the SigLIP centroid like a confirmed/rejected photo ([], [] for dino).
        # combined/place fuse SigLIP in, so their siglip leg gets the prompts too.
        pos_prompts, neg_prompts = _prompt_embeddings(
            'location', str(location_id), 'siglip' if model in ('siglip', 'combined', 'place') else model,
            temp_pos, temp_neg)

        if model in ('combined', 'place'):
            placed_anywhere = manual.get_checksums_with_any_location() if avoid_existing else set()
            excluded_ids = ([r['id'] for r in db.get_files_by_checksums(list(excluded_checksum_set))]
                            if honor_negatives and excluded_checksum_set else None)
            fids, cks, rank, display, cov = _fused_space_scores(
                member_ids, excluded_ids,
                prompts=(pos_prompts, neg_prompts) if (pos_prompts or neg_prompts) else None)
            place_why = {}
            if model == 'place' and rank.shape[0]:
                rank, place_why, place_info = location_place.apply_place_correction(
                    db, manual, rank, display, fids, cks, member_ids, member_checksums,
                    location=manual.get_location(location_id))
                if info is not None:
                    info.update(place_info)
            if info is not None:
                info.update(coverage={'members_embedded': max(cov.values()) if cov else 0,
                                      'members_total': len(member_checksums), 'per_space': cov},
                            model_missing=(not rank.shape[0] and bool(member_checksums)))
            passing = _topk_pool_from_scores(
                fids, cks, rank,
                set(member_checksums) | excluded_checksum_set | set(set_settled_checksums),
                lambda items: [i for i in items if i[0][2] not in placed_anywhere] if avoid_existing else items,
                display_scores=display)
            why_by_cs = {cks[i]: w for i, w in place_why.items()}
            for still_cs, video_cs in manual.get_all_frame_capture_parents().items():
                if still_cs in why_by_cs:      # a still surfaces as its video: it carries the still's why
                    why_by_cs.setdefault(video_cs, why_by_cs[still_cs])
            if model == 'place' and mask and passing and LOCATION_MASK_ENABLED:
                passing = _place_stage2(passing, fids, rank, member_ids, excluded_ids, why_by_cs, info, mask_wait)
            pool_n = max(limit * 10, GROUP_SETS_POOL) if group_sets else limit
            if exclude_ids:
                passing = [item for item in passing if item[0][0] not in exclude_ids]
                page = passing[:pool_n]
            else:
                page = passing[offset:offset + pool_n]
            cards = _enrich_rows([(fid, path, True, cs) for (fid, path, cs), _score in page],
                                 scores={fid: round(score, 3) for (fid, _p, _cs), score in page})
            for card in cards:
                card['ref'] = str(card['id'])
                if place_why and card.get('checksum') in why_by_cs:
                    card['why'] = why_by_cs[card['checksum']]
            return _group_location_cards(cards, limit, exclude_refs) if group_sets else cards

        member_embeddings = _set_member_embeddings(model, member_ids)
        if info is not None:
            info.update(coverage={'members_embedded': len(member_embeddings),
                                  'members_total': len(member_checksums)},
                        model_missing=(not member_embeddings and bool(member_checksums)))

        if honor_negatives and excluded_checksum_set:
            excluded_ids = [r['id'] for r in db.get_files_by_checksums(list(excluded_checksum_set))]
            excluded_embeddings = _set_member_embeddings(model, excluded_ids)
            centroid = adjusted_centroid(member_embeddings + pos_prompts, excluded_embeddings + neg_prompts)
        elif pos_prompts or neg_prompts:
            centroid = adjusted_centroid(member_embeddings + pos_prompts, neg_prompts)
        else:
            centroid = mean_normalized_centroid(member_embeddings)
        # A location with nothing placed at it yet has nothing to compare against
        # — no centroid, no suggestions (the page says exactly that).
        if centroid is None:
            return []
        # Photos whose SET is already linked to this location (set_settled_checksums):
        # pressing `s` on one card writes a single set_locations row rather than a
        # file_locations row per member, so this is what stops the rest of that shoot
        # from coming back around the stack one photo at a time.
        placed_anywhere = manual.get_checksums_with_any_location() if avoid_existing else set()
        passing = _topk_pool_in_space(
            model, centroid, set(member_checksums) | excluded_checksum_set | set(set_settled_checksums),
            lambda items: [i for i in items if i[0][2] not in placed_anywhere] if avoid_existing else items)
        pool_n = max(limit * 10, GROUP_SETS_POOL) if group_sets else limit
        if exclude_ids:
            passing = [item for item in passing if item[0][0] not in exclude_ids]
            page = passing[:pool_n]
        else:
            page = passing[offset:offset + pool_n]

        rows = [(fid, path, True, cs) for (fid, path, cs), _score in page]
        scores_map = {fid: round(score, 3) for (fid, _path, _cs), score in page}
        cards = _enrich_rows(rows, scores=scores_map)
        for card in cards:
            card['ref'] = str(card['id'])
        return _group_location_cards(cards, limit, exclude_refs) if group_sets else cards

    def _group_location_cards(cards, count, exclude_refs):
        """'Group sets' for the location stream. Location cards are _enrich_rows dicts
        keyed `id` (not `file_id`); individual ones are returned untouched, set cards
        get `id` = their representative photo so page code keyed on card.id keeps working."""
        for c in cards:
            c['file_id'] = c['id']
        out = _group_cards_by_set(cards, count + len(cards), exclude_refs)
        # The place model ranks by an adjusted value, not by the displayed `score`, so
        # keep the pool's own order: a set card sits where its best-ranked candidate was.
        pos = {c['file_id']: i for i, c in enumerate(cards)}
        def rank(c):
            return min(pos[f] for f in c['candidate_file_ids']) if c.get('kind') == 'set' else pos[c['file_id']]
        out.sort(key=rank)
        out = out[:count]
        for c in out:
            if c.get('kind') == 'set':
                c['id'] = c['file_id']
            else:
                c.pop('file_id', None)
        return out

    def _find_best_sets_for_file(file_id, checksum, threshold=SET_SUGGEST_THRESHOLD, limit=3, set_ids=None,
                                 model='siglip'):
        """The reverse of _find_similar_files_for_set: given one photo, rank every
        set it's not already in by how close the photo's embedding is to that set's
        centroid — "which set does this probably belong to". Sets are cheap and
        unpaginated everywhere else in the app (personal-library scale), so unlike
        the set-detail version this runs synchronously over all of them per call.

        set_ids, when given, restricts the candidate pool to just those ids (still
        excluding sets the file already belongs to) and returns a score for every
        one of them, regardless of `threshold`/`limit` — used by the set-detail
        page's quick-access modal, which wants a rank ordering of a small,
        caller-chosen set of sets, not "does this clear the bar to suggest it at
        all". Cheaper than the default path too: only the requested sets' centroids
        get computed, not every set in the library.

        `model` ('siglip' default | 'dino'): the embedding space the photo and the sets'
        members are read from. `threshold` is accepted and ignored: the best `limit` sets after
        the person filter are returned."""
        _check_suggest_model(model)
        emb_bytes = db.get_space_embedding(model, file_id)
        if emb_bytes is None:
            return []
        query_emb = np.frombuffer(emb_bytes, dtype=np.float32)

        member_of = {s['id'] for s in manual.get_sets_for_checksums([checksum]).get(checksum, [])}
        if set_ids is not None:
            candidates = [s for s in manual.list_sets() if s['id'] in set_ids and s['id'] not in member_of]
        else:
            candidates = [s for s in manual.list_sets() if s['id'] not in member_of]
            # When this photo has a recognized person, only suggest sets that person is
            # already in — a matching face is a far stronger "belongs here" signal than
            # scene similarity (mirrors _find_similar_files_for_set's
            # exclude_non_matching_faces, the reverse direction). Applied only to the
            # auto-suggestion path (not the explicit set_ids quick-access ranking) and
            # only when the photo has a recognized person; an empty result is correct
            # here (no existing set contains this person). Runs before the centroid loop
            # below, so it also shrinks the work.
            photo_people = (set(manual.get_identities_for_checksums([checksum]).get(checksum, []))
                            | set(manual.get_identities_assigned_to_photo(checksum)))
            if photo_people:
                rosters = manual.get_all_people_for_sets([c['id'] for c in candidates])
                candidates = [c for c in candidates if photo_people & set(rosters.get(c['id'], []))]
        if not candidates:
            return []

        collage_checksums = cover_photo.cover_override_checksums(manual)
        scored = []
        for set_row in candidates:
            member_checksums = manual.get_files_by_set(set_row['id'], limit=1000)
            member_rows = db.get_files_by_checksums(member_checksums)
            member_ids = [r['id'] for r in member_rows]
            member_embeddings = db.get_space_embeddings_for_files(model, member_ids)
            if not member_embeddings:
                continue
            vecs = np.stack([np.frombuffer(e, dtype=np.float32) for _, e in member_embeddings])
            centroid = vecs.mean(axis=0)
            norm = np.linalg.norm(centroid)
            if norm == 0:
                continue
            centroid = centroid / norm
            score = float(centroid.dot(query_emb))
            # Representative thumbnail: most DINOv2-central member, independent
            # of which space `model` scored this candidate in.
            thumb_id = (cover_photo.pick_cover(db, member_ids,
                                               member_checksums=[r['checksum'] for r in member_rows],
                                               override_checksums=collage_checksums,
                                               fallback_id=member_ids[0])
                       if member_ids else None)
            scored.append((set_row, score, thumb_id))

        scored.sort(key=lambda item: item[1], reverse=True)
        page = scored if set_ids is not None else scored[:limit]
        results = [
            {'id': s['id'], 'name': s['name'], 'studio': s['studio'],
             'score': round(score, 3), 'thumb_id': thumb_id}
            for s, score, thumb_id in page
        ]
        _attach_set_people([results])
        return results

    @app.get('/api/files/{file_id}/suggested-sets')
    def api_suggested_sets_for_file(file_id: int, ids: str = '', limit: int = 3):
        row = _file_or_404(file_id)
        set_ids = None
        if ids:
            set_ids = {int(s) for s in ids.split(',') if s.strip().isdigit()}
        # Self-heal frames captured before embed-at-capture existed: without an
        # embedding _find_best_sets_for_file can only return [] ("No likely sets").
        # Embed on demand here (once) so opening the set picker on an old frame works.
        if db.get_space_embedding('siglip', file_id) is None:
            _ensure_file_embedding(file_id, _live_abs_path(file_id, row['path']))
        return {'results': _find_best_sets_for_file(file_id, row['checksum'],
                                                    limit=max(1, min(limit, 24)), set_ids=set_ids)}

    def _people_present_in_set(set_id, member_checksums):
        """Everyone confirmed to appear in this set, for the "People present"
        strip at the top of the set page: name, a representative face crop (if
        any face for them exists anywhere), and their age/gender estimate for
        that specific face (if one's been run) — else the file_id of a photo of
        theirs, so the template can offer "Estimate age" against the existing
        whole-photo endpoint instead. Order comes straight from
        manual.get_people_present_in_set (manually assigned people first, then
        detected-face-only people, each name once) — not re-sorted here. Each
        entry also carries 'set_linked': True only for an explicit
        identity_set_assignments link, the one case the set page's "remove"
        action (DELETE /api/identities/{name}/assign-set/{set_id}) applies to."""
        people = manual.get_people_present_in_set(set_id, member_checksums)
        result = []
        for identity, (face_id, set_linked) in people.items():
            entry = {'identity': identity, 'face_ref': None, 'age': None, 'gender': None, 'file_id': None,
                     'set_linked': set_linked}
            if face_id is not None:
                face_ref = f'manual:{face_id}'
                entry['face_ref'] = face_ref
                face_row = manual.get_face(face_id)
                if face_row is not None:
                    file_row = db.get_file_by_checksum(face_row['checksum'])
                    if file_row is not None:
                        entry['file_id'] = file_row['id']
                estimate = manual.get_age_estimate_for_face_ref(face_ref)
                if estimate is not None and estimate['age'] is not None:
                    entry['age'] = estimate['age']
                    entry['gender'] = estimate['gender']
            result.append(entry)
        return result

    def _folder_suggestions_for_set(file_rows, limit=8):
        """Candidate folder paths to prime the "+ Add folder" modal with: the parent
        directory of every photo already in this set, deduplicated and ranked by how
        many of the set's current photos live there (most first) — if 3 of 5 photos
        already in a set live under 'vacation/john/2023/', that's almost certainly
        the folder the user wants to bulk-add the rest of. Paths are stored relative
        to data_root with '/' separators (see upsert_file_path); a file directly at
        the root (no '/') has no parent folder and is skipped."""
        counts = {}
        order = []
        for r in file_rows:
            path = r['path'] if 'path' in r.keys() else None
            if not path or '/' not in path:
                continue
            folder = path.rsplit('/', 1)[0]
            if folder not in counts:
                counts[folder] = 0
                order.append(folder)
            counts[folder] += 1
        ranked = sorted(order, key=lambda f: (-counts[f], f))
        return [{'path': f, 'count': counts[f]} for f in ranked[:limit]]

    @app.get('/sets/{set_id}', response_class=HTMLResponse)
    def set_detail_page(request: Request, set_id: int, sort: str = 'added', order: str = 'desc'):
        set_row = manual.get_set(set_id)
        if set_row is None:
            raise HTTPException(status_code=404, detail='Set not found')
        all_tags = manual.list_all_tags()
        manual_mode = (sort == 'manual')
        checksums = manual.get_files_by_set(set_id, limit=500, manual_order=manual_mode)
        file_rows = db.get_files_by_checksums(checksums)
        if manual_mode:
            # get_files_by_checksums returns rows unordered; keep the manual order.
            by_ck = {r['checksum']: r for r in file_rows}
            file_rows = [by_ck[c] for c in checksums if c in by_ck]
        else:
            file_rows = _sort_file_rows(file_rows, sort, order)
        rows = [(r['id'], r['path'], False, r['checksum']) for r in file_rows]
        files = _enrich_rows(rows)
        # Every card here already belongs to this set — showing this set's own
        # roster again on each card (chip-set + set_meta_line) is pure redundant
        # context and, since a set's people and a photo's own recognized people
        # commonly overlap, reads as the same person listed twice on one card.
        # Cards still show any OTHER set they also belong to.
        for f in files:
            f['sets'] = [s for s in f['sets'] if s['id'] != set_id]
        if sort == 'age':
            files = _sort_cards_by_age(files, order)
        people_present = _people_present_in_set(set_id, checksums)
        folder_suggestions = _folder_suggestions_for_set(file_rows)
        set_dict = dict(set_row)
        _attach_set_people([[set_dict]])
        set_dict['aliases'] = manual.get_aliases_for_set(set_id)
        return templates.TemplateResponse(request, 'set_detail.html', {
            'set': set_dict,
            'files': files,
            'all_tags': all_tags,
            'all_categories': _all_categories_for_nav(),
            'set_suggest_threshold': SET_SUGGEST_THRESHOLD,
            'people_present': people_present,
            'folder_suggestions': folder_suggestions,
            'sort': sort,
            'order': order,
        })

    @app.post('/api/sets/{set_id}/generate-video')
    def api_set_generate_video(set_id: int, prompt: str = '', fps: int = 16,
                               frames: int = 49, limit: int = 20):
        """Generate a morph video from the set (Wan FLF2V between consecutive
        members) on the GPU box. Async; poll .../generate-video/status. Output is
        written under generated/ and recorded in generated_artifacts (origin=ai)."""
        set_row = manual.get_set(set_id)
        if set_row is None:
            raise HTTPException(status_code=404, detail='Set not found')
        if generate_video_job['running']:
            return {'started': False, 'message': 'A video is already being generated.'}
        checksums = manual.get_files_by_set(set_id, limit=limit, manual_order=True)
        ai = db.get_all_ai_generated_checksums()  # never morph AI output back in
        checksums = [c for c in checksums if c not in ai]
        rows = db.get_files_by_checksums(checksums)
        emb_map = dict(db.get_space_embeddings_for_files('siglip', [r['id'] for r in rows]))
        members = []
        for r in rows:
            ap = _live_abs_path(r['id'], r['path'])
            if ap:
                members.append({'name': os.path.basename(r['path']), 'path': ap,
                                'embedding': emb_map.get(r['id'])})
        if len(members) < 2:
            return {'started': False, 'message': 'Need at least 2 member images on disk.'}
        # Order for a smooth morph: alphabetically-first member, then a greedy SigLIP 2
        # nearest-neighbour chain — consecutive FLF2V pairs are then as visually close
        # as possible, instead of the set's arbitrary manual order.
        members = set_video.order_by_similarity(members)
        paths = [m['path'] for m in members]
        gen = ComfyUIClient()
        if not gen.is_available():
            return {'started': False,
                    'message': f'Generation service not reachable at {gen.base_url}. '
                               'Start the ComfyUI (llm-scaler) service on the GPU box.'}
        out = set_render.output_path(data_root, set_row['name'], 'morph', 'mp4')
        generate_video_job.update(running=True, set_id=set_id, done=0,
                                  total=len(paths) - 1, error=None, artifact_id=None)

        def _run():
            try:
                set_video.morph_from_set(
                    paths, out, gen=gen, data_root=data_root, fps=fps,
                    params={'prompt': prompt, 'frames': frames},
                    progress=lambda d, t: generate_video_job.update(done=d, total=t))
                # Register the morph as a first-class (hidden + ai_generated) file,
                # add it to its source set, and record provenance — all in one call.
                _fid, _ck, aid = set_render.register_generated_file(
                    db, manual, data_root, out, set_id=set_id,
                    kind='morph', origin='ai', media_type='video/mp4',
                    model='wan2.2-flf2v',
                    params={'members': len(paths), 'fps': fps, 'prompt': prompt})
                generate_video_job['artifact_id'] = aid
                print(f"[web] set {set_id} morph video done: {out} (artifact {aid})", flush=True)
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                traceback.print_exc()
                generate_video_job['error'] = compute.job_error_text(exc)
                print(f"[web] set {set_id} video generation FAILED: {exc}", flush=True)
            finally:
                generate_video_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': generate_video_job['total']}

    @app.get('/api/sets/{set_id}/generate-video/status')
    def api_set_generate_video_status(set_id: int):
        j = generate_video_job
        # artifact_id/error only apply to THIS set's most recent run.
        mine = (j['set_id'] == set_id)
        return {
            'running': j['running'] and mine,
            'busy_other': j['running'] and not mine,
            'done': j['done'] if mine else 0,
            'total': j['total'] if mine else 0,
            'error': j['error'] if mine else None,
            'artifact_id': j['artifact_id'] if mine else None,
        }

    @app.post('/api/sets/{set_id}/generate-image')
    def api_set_generate_image(set_id: int, prompt: str = '', limit: int = 8):
        """Generate a new image from the set (ComfyUI image workflow) on the GPU box.
        Async; poll .../generate-image/status. Result → generated/ + the AI tab."""
        set_row = manual.get_set(set_id)
        if set_row is None:
            raise HTTPException(status_code=404, detail='Set not found')
        if generate_image_job['running']:
            return {'started': False, 'message': 'An image is already being generated.'}
        checksums = manual.get_files_by_set(set_id, limit=limit, manual_order=True)
        ai = db.get_all_ai_generated_checksums()  # don't feed AI output back in
        checksums = [c for c in checksums if c not in ai]
        paths = []
        for r in db.get_files_by_checksums(checksums):
            ap = _live_abs_path(r['id'], r['path'])
            if ap:
                paths.append(ap)
        if not paths:
            return {'started': False, 'message': 'Need at least one member image on disk.'}
        gen = ComfyUIClient()
        if not gen.is_available():
            return {'started': False,
                    'message': f'Generation service not reachable at {gen.base_url}. '
                               'Start the ComfyUI service on the GPU box.'}
        out = set_render.output_path(data_root, set_row['name'], 'image', 'jpg')
        generate_image_job.update(running=True, set_id=set_id, error=None, artifact_id=None)

        def _run():
            try:
                set_image.image_from_set(paths, out, gen=gen, data_root=data_root,
                                         params={'prompt': prompt})
                _fid, _ck, aid = set_render.register_generated_file(
                    db, manual, data_root, out, set_id=set_id, kind='image',
                    origin='ai', media_type='image/jpeg', model='comfyui-image',
                    params={'members': len(paths), 'prompt': prompt})
                generate_image_job['artifact_id'] = aid
                print(f"[web] set {set_id} image done: {out} (artifact {aid})", flush=True)
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                traceback.print_exc()
                generate_image_job['error'] = compute.job_error_text(exc)
                print(f"[web] set {set_id} image generation FAILED: {exc}", flush=True)
            finally:
                generate_image_job['running'] = False

        _spawn_job(_run)
        return {'started': True}

    @app.get('/api/sets/{set_id}/generate-image/status')
    def api_set_generate_image_status(set_id: int):
        j = generate_image_job
        mine = (j['set_id'] == set_id)
        return {
            'running': j['running'] and mine,
            'busy_other': j['running'] and not mine,
            'error': j['error'] if mine else None,
            'artifact_id': j['artifact_id'] if mine else None,
        }

    @app.get('/api/sets/{set_id}/generated')
    def api_set_generated(set_id: int):
        """Prior generated artifacts for this set (newest first)."""
        arts = manual.list_generated_artifacts(set_id=set_id)
        return {'artifacts': [{'id': a['id'], 'kind': a['kind'], 'origin': a['origin'],
                               'media_type': a['media_type'], 'created_at': a['created_at'],
                               'url': f'/generated/{a["id"]}'} for a in arts]}

    @app.get('/generated/{artifact_id}')
    def serve_generated(artifact_id: int):
        """Serve a generated file (kept under generated/, out of the library)."""
        art = manual.get_generated_artifact(artifact_id)
        if art is None:
            raise HTTPException(status_code=404, detail='Generated artifact not found')
        abs_path = os.path.join(data_root, art['path'])
        if not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='Generated file missing on disk')
        media_type = VIDEO_MIME_TYPES.get(os.path.splitext(abs_path)[1].lower())
        return FileResponse(abs_path, media_type=media_type, headers=IMMUTABLE_CACHE_HEADERS)

    def _files_under_folder(folder_path):
        """Resolve a folder path (as sent by the add-folder endpoints / the /files
        "Use this folder" button) to its tracked files. An empty path is the library
        root — the /files root button uses this to add the entire library — so it
        maps to every tracked file rather than being rejected. Any non-empty path
        goes through the recursive, indexed find_files_under_folder."""
        folder_path = (folder_path or '').strip().strip('/')
        if not folder_path:
            return db.list_files(limit=100_000_000)
        return db.find_files_under_folder(folder_path)

    @app.post('/api/folder-to-video')
    def api_folder_to_video(path: str = '', prompt: str = '', fps: int = 16,
                            frames: int = 49, limit: int = 200):
        """Generate a morph video from every image in a folder (Wan FLF2V between
        consecutive images) on the GPU box. Mirrors api_set_generate_video but the
        source is a /files folder and the order is strictly BY FILENAME (not the
        set's similarity chain). Async; poll .../folder-to-video/status."""
        if folder_video_job['running']:
            return {'started': False, 'message': 'A folder video is already being generated.'}
        rows = _files_under_folder(path)
        rows = [r for r in rows
                if os.path.splitext(r['path'])[1].lower() in IMAGE_EXTENSIONS]
        ai = db.get_all_ai_generated_checksums()  # never morph AI output back in
        rows = [r for r in rows if r['checksum'] not in ai]
        # The whole point: order consecutive FLF2V pairs by filename, not similarity.
        rows = sorted(rows, key=lambda r: os.path.basename(r['path']).lower())
        rows = rows[:limit]
        paths = []
        for r in rows:
            ap = _live_abs_path(r['id'], r['path'])
            if ap:
                paths.append(ap)
        if len(paths) < 2:
            return {'started': False, 'message': 'Need at least 2 images on disk in this folder.'}
        gen = ComfyUIClient()
        if not gen.is_available():
            return {'started': False,
                    'message': f'Generation service not reachable at {gen.base_url}. '
                               'Start ComfyUI (llm-scaler) on the GPU box.'}
        out = set_render.output_path(
            data_root, (os.path.basename(path.strip('/')) or 'root'), 'folder-morph', 'mp4')
        folder_video_job.update(running=True, path=path, done=0,
                                total=len(paths) - 1, error=None, artifact_id=None)

        def _run():
            try:
                set_video.morph_from_set(
                    paths, out, gen=gen, data_root=data_root, fps=fps,
                    params={'prompt': prompt, 'frames': frames},
                    progress=lambda d, t: folder_video_job.update(done=d, total=t))
                # Register the morph as a first-class (hidden + ai_generated) file and
                # record provenance — no set assignment (set_id=None).
                _fid, _ck, aid = set_render.register_generated_file(
                    db, manual, data_root, out, set_id=None,
                    kind='folder-morph', origin='ai', media_type='video/mp4',
                    model='wan2.2-flf2v',
                    params={'images': len(paths), 'fps': fps, 'prompt': prompt, 'folder': path})
                folder_video_job['artifact_id'] = aid
                print(f"[web] folder '{path}' morph video done: {out} (artifact {aid})", flush=True)
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                traceback.print_exc()
                folder_video_job['error'] = compute.job_error_text(exc)
                print(f"[web] folder '{path}' video generation FAILED: {exc}", flush=True)
            finally:
                folder_video_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': folder_video_job['total']}

    @app.get('/api/folder-to-video/status')
    def api_folder_to_video_status():
        j = folder_video_job
        return {
            'running': j['running'],
            'path': j['path'],
            'done': j['done'],
            'total': j['total'],
            'error': j['error'],
            'artifact_id': j['artifact_id'],
        }

    @app.get('/api/sets/{set_id}/add-folder/preview')
    def api_preview_add_folder_to_set(set_id: int, path: str):
        """Read-only counterpart to add-folder — lets the "add folder" modal show
        what it's about to do (a review carousel, when there's more than a
        handful of new photos) before actually committing any membership."""
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        matches = _files_under_folder(path)
        existing = set(manual.get_files_by_set(set_id, limit=100000))
        new_files = [
            {'id': r['id'], 'filename': os.path.basename(r['path']), 'path': r['path']}
            for r in matches if r['checksum'] not in existing
        ]
        return {
            'matched': len(matches),
            'already_present': len(matches) - len(new_files),
            'new_count': len(new_files),
            'files': new_files,
        }

    @app.post('/api/sets/{set_id}/add-folder')
    def api_add_folder_to_set(set_id: int, body: AddFolderBody):
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        matches = _files_under_folder(body.path)
        if not matches:
            return {'matched': 0, 'added': 0, 'already_present': 0}
        existing = {c for c in manual.get_files_by_set(set_id, limit=100000)}
        added = 0
        already_present = 0
        for row in matches:
            checksum = row['checksum']
            if checksum in existing:
                already_present += 1
                continue
            manual.assign_file_to_set(checksum, set_id)
            existing.add(checksum)
            added += 1
        return {'matched': len(matches), 'added': added, 'already_present': already_present}

    @app.get('/api/sets/{set_id}/file-ids')
    def api_set_file_ids(set_id: int):
        """Current member file ids of a set. Used by the photo viewer's
        "Add queue to set" grid to grey out (but still show) queue items that
        are already in the target set. Membership is checksum-keyed in manual.db,
        so resolve those to live file ids via media.db."""
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        checksums = manual.get_files_by_set(set_id, limit=100_000_000)
        rows = db.get_files_by_checksums(checksums)
        return {'file_ids': [r['id'] for r in rows]}

    @app.get('/api/categories/{category_id}/file-ids')
    def api_category_file_ids(category_id: int):
        """Current manually-assigned member file ids of a category. Used by the
        photo viewer's "Add queue to category" grid to grey out (but still show)
        queue items already in the target category — the category mirror of
        api_set_file_ids. Membership is checksum-keyed in manual.db, resolved to
        live file ids via media.db. Only MANUAL assignments count here (like set
        membership); ML auto-matches are a read-side concern and aren't treated as
        "in" the category for this grey-out. Same {'file_ids': [...]} shape as the
        set endpoint so the overlay reuses the same parsing."""
        if manual.get_category(category_id) is None:
            raise HTTPException(status_code=404, detail='Category not found')
        checksums = manual.get_all_category_checksums().get(category_id, set())
        rows = db.get_files_by_checksums(list(checksums))
        return {'file_ids': [r['id'] for r in rows]}

    @app.post('/api/sets/{set_id}/similar-files')
    def api_similar_files_for_set(set_id: int, body: SwipeExcludeBody, threshold: float = SET_SUGGEST_THRESHOLD,
                                   limit: int = 12, offset: int = 0, avoid_existing: bool = True,
                                   honor_negatives: bool = True, exclude_non_matching_faces: bool = True,
                                   model: str = 'siglip', include_ai: Optional[bool] = None,
                                   temp_pos: str = '', temp_neg: str = ''):
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        _check_suggest_model(model)
        threshold = max(0.0, min(1.0, threshold))
        offset = max(0, offset)
        exclude_ids = {int(r) for r in body.exclude if r.isdigit()} or None
        info = {}
        results = _find_similar_files_for_set(set_id, threshold, limit=limit, offset=offset, exclude_ids=exclude_ids,
                                                avoid_existing=avoid_existing, honor_negatives=honor_negatives,
                                                exclude_non_matching_faces=exclude_non_matching_faces,
                                                model=model, info=info, include_ai=include_ai,
                                                temp_pos=temp_pos, temp_neg=temp_neg)
        # 'cards' is the same list under the key swipe-core.js's fetchMoreUrl
        # response contract expects; 'results' stays for the pre-existing grid
        # (offset-based load-more + threshold-expand) callers, unchanged.
        return {'results': results, 'cards': results, **info}

    @app.get('/api/sets')
    def api_list_sets(favorite: bool = False, light: bool = False):
        """`light=True` uses _attach_set_people_names_only instead of
        _attach_set_people — the set-search picker (openEntitySearchModal's
        'set' type) needs to know WHO's linked to each set (its personAware
        "type a name to narrow the list" filter depends on it) but never
        displays their age, so skip the per-set face/estimate join
        (get_average_ages_for_identities_in_sets) that computes it — real
        query cost with nothing to show for it in a text-only picker. The
        full (non-light) list — /sets/'s own page, favorites, etc. — still
        gets ages attached as before."""
        sets = [
            {'id': r['id'], 'name': r['name'], 'studio': r['studio'],
             'image_count': r['image_count'], 'favorite': r['favorite']}
            for r in manual.list_sets(favorite_only=favorite)
        ]
        # Representative (DINOv2-central) thumbnail per set — one whole-library
        # checksum map + a single batched row lookup, not per-set; the DINOv2
        # resident matrix cover_photo.pick_cover reads is itself cached on `db`.
        set_checksums_map = _set_checksums_by_id()
        all_checksums = set()
        for cks in set_checksums_map.values():
            all_checksums.update(cks)
        rows_by_checksum = ({row['checksum']: row for row in db.get_files_by_checksums(list(all_checksums))}
                            if all_checksums else {})
        collage_checksums = cover_photo.cover_override_checksums(manual)
        for s in sets:
            member_rows = [rows_by_checksum[cs] for cs in set_checksums_map.get(s['id'], ()) if cs in rows_by_checksum]
            s['thumb_id'] = (cover_photo.pick_cover(db, [row['id'] for row in member_rows],
                                                    member_checksums=[row['checksum'] for row in member_rows],
                                                    override_checksums=collage_checksums,
                                                    fallback_id=member_rows[0]['id'])
                            if member_rows else None)
        if light:
            _attach_set_people_names_only([sets])
        else:
            _attach_set_people([sets])
        _attach_set_aliases([sets])
        return sets

    @app.post('/api/sets')
    def api_create_set(body: SetBody):
        name = (body.name or '').strip()
        if not name:
            raise HTTPException(status_code=400, detail='Set name must not be empty')
        studio = body.studio.strip() if body.studio else None

        if studio and not body.confirm_studio_merge:
            variant = manual.find_studio_variant(studio)
            if variant is not None:
                return JSONResponse(status_code=409, content={
                    'conflict': 'studio',
                    'existing_studio': {
                        'studio': variant['studio'], 'set_count': variant['set_count'],
                        'image_count': variant['image_count'],
                    },
                })

        set_id = manual.create_set(name, studio)
        return {'id': set_id, 'name': name, 'studio': studio}

    @app.put('/api/sets/{set_id}')
    def api_rename_set(set_id: int, body: SetBody):
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        name = (body.name or '').strip()
        if not name:
            raise HTTPException(status_code=400, detail='Set name must not be empty')
        studio = body.studio.strip() if body.studio else None

        # Renaming onto an already-existing name is very likely the same set
        # under a slightly different name (or a straight-up duplicate) rather
        # than a deliberate second set sharing a name — ask before silently
        # creating a name collision, unless the client already confirmed the
        # merge (confirm_merge, set after the user accepts the prompt below).
        # An existing *alias* of another set counts the same way — aliases are
        # meant to be an equally valid way to find that set, so renaming onto
        # one is just as much a collision as renaming onto its literal name.
        collisions = manual.find_sets_by_name(name, exclude_id=set_id)
        if not collisions:
            alias_set_id = manual.find_set_id_by_alias(name)
            if alias_set_id is not None and alias_set_id != set_id:
                alias_set = manual.get_set(alias_set_id)
                if alias_set is not None:
                    collisions = [alias_set]
        if collisions and not body.confirm_merge:
            existing = collisions[0]
            return JSONResponse(status_code=409, content={
                'conflict': 'name',
                'existing_set': {
                    'id': existing['id'], 'name': existing['name'], 'studio': existing['studio'],
                    'image_count': len(manual.get_files_by_set(existing['id'], limit=100000)),
                },
            })
        if collisions and body.confirm_merge:
            dest_id = manual.merge_sets(source_id=set_id, dest_id=collisions[0]['id'])
            # dest_id already has the name we're renaming to — no separate
            # rename call needed, and set_id itself no longer exists.
            merged = manual.get_set(dest_id)
            return {'id': dest_id, 'name': merged['name'], 'studio': merged['studio'], 'merged': True, 'merged_from': set_id}

        # Only reached with no name collision (a merge above already returned) —
        # here it's worth also checking whether the studio being saved matches
        # an existing one under a different exact spelling, same reasoning as
        # the name check but nothing to merge in the DB (studio's just a
        # free-text column), so this only offers to reuse the existing spelling.
        if studio and not body.confirm_studio_merge:
            variant = manual.find_studio_variant(studio, exclude_set_id=set_id)
            if variant is not None:
                return JSONResponse(status_code=409, content={
                    'conflict': 'studio',
                    'existing_studio': {
                        'studio': variant['studio'], 'set_count': variant['set_count'],
                        'image_count': variant['image_count'],
                    },
                })

        manual.rename_set(set_id, name, studio)
        return {'id': set_id, 'name': name, 'studio': studio}

    @app.delete('/api/sets/{set_id}')
    def api_delete_set(set_id: int):
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        manual.delete_set(set_id)
        return {'ok': True}

    @app.post('/api/sets/{set_id}/favorite')
    def api_set_favorite_set(set_id: int, body: FavoriteBody):
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        count = manual.bump_set_favorite(set_id, body.delta)
        return {'id': set_id, 'count': count}

    @app.get('/api/sets/{set_id}/aliases')
    def api_list_set_aliases(set_id: int):
        return {'aliases': manual.get_aliases_for_set(set_id)}

    @app.post('/api/sets/{set_id}/aliases')
    def api_add_set_alias(set_id: int, body: SetAliasBody):
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        alias = (body.alias or '').strip()
        if not alias:
            raise HTTPException(status_code=400, detail='Alias must not be empty')
        manual.add_set_alias(set_id, alias)
        return {'aliases': manual.get_aliases_for_set(set_id)}

    @app.delete('/api/sets/{set_id}/aliases/{alias}')
    def api_remove_set_alias(set_id: int, alias: str):
        manual.remove_set_alias(alias)
        return {'aliases': manual.get_aliases_for_set(set_id)}

    # ------------------------------------------------------------------
    # Categories (single-value, ML-assisted classification)
    # ------------------------------------------------------------------

    def _all_categories_for_nav():
        counts = get_category_counts(manual, db)
        return sorted(
            ({'name': name, 'count': count} for name, count in counts.items()),
            key=lambda c: c['name']
        )

    def _homepage_stats():
        """The 8 homepage stat tiles. 'known_people'/'unknown_faces' distinguish
        distinct-identity count from raw unidentified-face-instance count (see
        faces_page's own 'known people' == distinct-identity precedent).
        'total_videos' is a reserved placeholder — video tracking isn't
        implemented yet, so it's always None (rendered as '—').

        'photos_without_set' is total files minus the *count* of set-member
        checksums, not a resolved file-row count — get_all_set_member_checksums()
        exists specifically so callers never need to feed its (potentially huge)
        result into an IN (...) query (see its own docstring: that's the exact
        pattern that already caused a 'too many SQL variables' crash once
        before). Treating checksum count as a stand-in for file-row count is
        the same approximation already accepted for 'total_photos' above."""
        total_files = db.count_files()
        total_videos = db.count_files_by_ext(VIDEO_EXTENSIONS)
        return {
            # Cheap counts only — no whole-library row scans/joins (this runs on the
            # home page): distinct-identity/set-member/unidentified-face COUNTs instead
            # of materializing + len()-ing full result sets.
            'known_people': manual.count_identities(),
            'unknown_faces': db.count_unidentified_faces(),
            'num_sets': manual.count_sets(),
            'photos_without_set': max(0, total_files - manual.count_set_member_checksums()),
            'total_photos': max(0, total_files - total_videos),   # non-video files
            'total_videos': total_videos,
            'total_manual_tags': len(manual.list_all_tags()),
            'total_auto_tags': db.count_detected_classes(),
        }

    def _service_stats():
        """Everything the /stats page shows: embedding-matrix sizes (the imdb-sizing
        numbers), library + manual counts, DB file sizes, and current process RSS. All
        cheap COUNT/size queries — never materializes a matrix."""
        emb = db.embedding_stats()
        manual_stats = manual.storage_stats()
        return {
            'library': {
                'total_photos': db.count_files(),
                'broken': db.count_broken_files(),
                'unidentified_faces': db.count_unidentified_faces(),
                'identified_faces': manual.count_named_faces(),
                'cities': db.count_cities(),
            },
            'embeddings': emb,
            'legacy_clip': db.legacy_table_rows(),   # unused CLIP tables, kept not read
            'embeddings_loaded': db.loaded_matrix_bytes(),
            'embeddings_total_bytes': sum(e['bytes'] for e in emb.values()),
            'manual': manual_stats,
            'db_files': {
                'media_db_bytes': db.db_file_bytes(),
                'manual_db_bytes': manual_stats['db_bytes'],
            },
            'rss_bytes': _read_rss_bytes(),
            'open_fds': _read_open_fds(),
        }

    @app.get('/stats', response_class=HTMLResponse)
    def stats_page(request: Request):
        return templates.TemplateResponse(request, 'stats.html', {
            'stats': _service_stats(),
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/api/stats')
    def api_stats():
        return _service_stats()

    @app.post('/api/stats/ram')
    def api_stats_ram():
        """The 'Analyze RAM' button. Runs a gc pass, then reports current process RSS
        alongside the embedding-matrix sizes — the estimated RAM if every matrix were
        stacked resident (rows×dim×4) vs what's actually loaded in the caches right now.
        This is the number that decides imdb vs an mmap'd index; it never materializes a
        matrix, so it can't itself OOM the box."""
        gc.collect()
        emb = db.embedding_stats()
        loaded = db.loaded_matrix_bytes()
        return {
            'rss_bytes': _read_rss_bytes(),
            'open_fds': _read_open_fds(),
            'embeddings': emb,
            'embeddings_loaded': loaded,
            'embeddings_total_bytes': sum(e['bytes'] for e in emb.values()),
            'embeddings_loaded_bytes': sum(loaded.values()),
        }

    @app.get('/categories', response_class=HTMLResponse)
    def categories_page(request: Request):
        all_tags = manual.list_all_tags()
        all_categories = _all_categories_for_nav()
        # One query for the whole library instead of a get_example_checksums_for_
        # category + get_files_by_checksums round trip per category (this page is
        # unpaginated — that used to be 2 queries times every category, per view).
        category_checksums_map = manual.get_all_category_checksums()
        all_checksums = set()
        for checksums in category_checksums_map.values():
            all_checksums.update(checksums)
        rows_by_checksum = ({row['checksum']: row for row in db.get_files_by_checksums(list(all_checksums))}
                            if all_checksums else {})

        collage_checksums = cover_photo.cover_override_checksums(manual)
        categories = []
        for r in manual.list_categories():
            member_rows = [rows_by_checksum[cs] for cs in category_checksums_map.get(r['id'], ())
                           if cs in rows_by_checksum]
            thumb_id = (cover_photo.pick_cover(db, [row['id'] for row in member_rows],
                                               member_checksums=[row['checksum'] for row in member_rows],
                                               override_checksums=collage_checksums,
                                               fallback_id=member_rows[0]['id'])
                       if member_rows else None)
            categories.append({
                'id': r['id'], 'name': r['name'], 'temperature': r['temperature'],
                'image_count': r['image_count'], 'thumb_id': thumb_id,
            })
        return templates.TemplateResponse(request, 'categories.html', {
            'categories': categories,
            'all_tags': all_tags,
            'all_categories': all_categories,
        })

    @app.get('/api/categories')
    def api_list_categories():
        return [
            {'id': r['id'], 'name': r['name'], 'temperature': r['temperature'], 'image_count': r['image_count']}
            for r in manual.list_categories()
        ]

    @app.post('/api/categories')
    def api_create_category(body: CategoryBody):
        name = (body.name or '').strip()
        if not name:
            raise HTTPException(status_code=400, detail='Category name must not be empty')
        temperature = body.temperature if body.temperature is not None else 0.75
        category_id = manual.create_category(name, temperature)
        cat = manual.get_category(category_id)
        return {'id': cat['id'], 'name': cat['name'], 'temperature': cat['temperature']}

    @app.put('/api/categories/{category_id}')
    def api_update_category(category_id: int, body: CategoryBody):
        if manual.get_category(category_id) is None:
            raise HTTPException(status_code=404, detail='Category not found')
        if body.name is not None:
            name = body.name.strip()
            if not name:
                raise HTTPException(status_code=400, detail='Category name must not be empty')
            manual.rename_category(category_id, name)
        if body.temperature is not None:
            manual.set_category_temperature(category_id, body.temperature)
        row = manual.get_category(category_id)
        return {'id': row['id'], 'name': row['name'], 'temperature': row['temperature']}

    @app.delete('/api/categories/{category_id}')
    def api_delete_category(category_id: int):
        if manual.get_category(category_id) is None:
            raise HTTPException(status_code=404, detail='Category not found')
        manual.delete_category(category_id)
        return {'ok': True}

    @app.post('/api/files/{file_id}/categories')
    def api_add_file_category(file_id: int, body: CategoryBody):
        """Adds a category — a file can belong to any number of categories, so
        this never replaces an existing one (mirrors api_assign_set)."""
        row = _file_or_404(file_id)
        if body.category_id is None:
            raise HTTPException(status_code=400, detail='category_id is required')
        cat = manual.get_category(body.category_id)
        if cat is None:
            raise HTTPException(status_code=404, detail='Category not found')
        manual.add_file_category(row['checksum'], body.category_id)
        return {'category': {'id': cat['id'], 'name': cat['name'], 'source': 'manual', 'score': None}}

    @app.delete('/api/files/{file_id}/categories/{category_id}')
    def api_remove_file_category(file_id: int, category_id: int):
        """Removes just this one category from the file — any other categories
        it has are untouched."""
        row = _file_or_404(file_id)
        manual.remove_file_category(row['checksum'], category_id)
        return {'ok': True}

    @app.post('/api/files/{file_id}/categories/{category_id}/exclude')
    def api_exclude_file_category(file_id: int, category_id: int):
        """Category-suggestion swipe stream's reject action — 'confirmed NOT in
        this category', permanent, scoped to just this one category (mirrors
        exclude_file_from_set)."""
        row = _file_or_404(file_id)
        manual.exclude_file_from_category(row['checksum'], category_id)
        return {'ok': True}

    @app.delete('/api/files/{file_id}/categories/{category_id}/exclude')
    def api_undo_exclude_file_category(file_id: int, category_id: int):
        """Undo a reject made via the category-suggestion swipe stream (Ctrl+Z)."""
        row = _file_or_404(file_id)
        manual.remove_category_exclusion(row['checksum'], category_id)
        return {'ok': True}

    def _next_category_suggestions(category_id, count, exclude_refs, model='siglip',
                                   temp_pos=None, temp_neg=None, group_sets=False):
        """Rank currently-unresolved-or-differently-resolved files against this ONE
        category's centroid, interactive/one-at-a-time instead of batch-write. Returns up
        to `count` dicts, best score first: [{'ref': str, 'file_id': int, 'score': float}, ...].

        `model` ('siglip' default | 'dino'): the embedding space the examples, the rejected
        photos (Rocchio) and the candidates are read from. No absolute threshold is applied:
        the best candidates after every exclusion are returned, captured stills folded into
        their source video.

        A file is excluded from candidacy if it already manually has THIS category,
        or has been explicitly rejected for THIS category before — categories are
        multi-valued now, so having some OTHER manual category doesn't exclude a
        file from also being suggested this one.

        A file that already has an ML auto-match to a DIFFERENT category IS still
        offered here: auto-matches are provisional machine guesses, not human
        decisions, and confirming here always writes a manual assignment that
        outranks any auto-match per category_resolver.py's precedence rules."""

        cat = manual.get_category(category_id)
        if cat is None:
            return []

        # AI-generated media is never used to train/rank a category (no synthetic
        # feedback loops) — dropped from both the examples and the candidate pool.
        ai_all = db.get_all_ai_generated_checksums()
        example_checksums = [c for c in manual.get_example_checksums_for_category(category_id)
                             if c not in ai_all]
        example_ids = [r['id'] for r in db.get_files_by_checksums(example_checksums)]
        _check_suggest_model(model)
        example_embeddings = _set_member_embeddings(model, example_ids)
        # Down-swiped (excluded) items don't just get hidden from the queue — they
        # steer the centroid AWAY from their look (Rocchio-style adjusted_centroid,
        # the same one the set-similarity feature uses), so visually-similar photos
        # rank lower and the review surfaces fewer like the ones you rejected.
        rejected_for_this = manual.get_excluded_checksums_for_category(category_id)
        # This category's stored steering prompts (see _prompt_embeddings), folded
        # in the same way as a confirmed/rejected example photo.
        pos_prompts, neg_prompts = _prompt_embeddings('category', category_id, model, temp_pos, temp_neg)
        if rejected_for_this:
            rej_ids = [r['id'] for r in db.get_files_by_checksums(list(rejected_for_this))]
            rej_embeddings = _set_member_embeddings(model, rej_ids)
            centroid = adjusted_centroid(example_embeddings + pos_prompts, rej_embeddings + neg_prompts)
        elif pos_prompts or neg_prompts:
            centroid = adjusted_centroid(example_embeddings + pos_prompts, neg_prompts)
        else:
            centroid = mean_normalized_centroid(example_embeddings)
        if centroid is None:
            return []

        already_has_this = set(example_checksums)
        pool = _topk_pool_in_space(
            model, centroid, already_has_this | set(rejected_for_this) | set(ai_all),
            lambda items: [i for i in items if f"file:{i[0][0]}" not in exclude_refs])
        raw = [{'ref': f"file:{fid}", 'file_id': fid, 'score': round(score, 3)}
               for (fid, _path, _cs), score in pool]
        if group_sets:
            return _attach_file_meta(_group_cards_by_set(raw, count, exclude_refs))
        return _attach_file_meta(raw[:count])

    @app.get('/categories/{category_id}', response_class=HTMLResponse)
    def category_detail_page(request: Request, category_id: int, sort: str = 'added', order: str = 'desc'):
        cat = manual.get_category(category_id)
        if cat is None:
            raise HTTPException(status_code=404, detail='Category not found')
        all_tags = manual.list_all_tags()
        all_categories = _all_categories_for_nav()
        example_checksums = manual.get_example_checksums_for_category(category_id, limit=500)
        file_rows = _sort_file_rows(db.get_files_by_checksums(example_checksums), sort, order)
        rows = [(r['id'], r['path'], False, r['checksum']) for r in file_rows]
        files = _enrich_rows(rows)
        if sort == 'age':
            files = _sort_cards_by_age(files, order)
        # Category grid 'Group sets' (display only): not paginated, so the whole ordered list
        # is grouped. Both renderings are sent; the checkbox flips between them client-side.
        grouped_files = None
        if files:
            collapsed = _collapse_grid_cards(files)
            if any(c.get('kind') == 'set' for c in collapsed):
                grouped_files = collapsed
        return templates.TemplateResponse(request, 'category_detail.html', {
            'category': dict(cat),
            'files': files,
            'grouped_files': grouped_files,
            'all_tags': all_tags,
            'all_categories': all_categories,
            'sort': sort,
            'order': order,
        })

    @app.post('/api/categories/{category_id}/suggestions/next')
    def api_next_category_suggestions(category_id: int, body: SwipeExcludeBody, count: int = 10,
                                      model: str = 'siglip', temp_pos: str = '', temp_neg: str = '',
                                      group_sets: bool = True):
        if manual.get_category(category_id) is None:
            raise HTTPException(status_code=404, detail='Category not found')
        exclude_refs = set(body.exclude)
        cards = _next_category_suggestions(category_id, count, exclude_refs, model=model,
                                             temp_pos=temp_pos, temp_neg=temp_neg, group_sets=group_sets)
        return {'cards': cards}

    # ------------------------------------------------------------------
    # Studios: detail page + "suggest photos" stream. A studio is identified by its
    # integer studios.id (stable across renames; a merge-rename deletes the old id).
    # Its steering prompts are keyed by str(studio_id) like locations/categories.
    # ------------------------------------------------------------------

    def _studio_checksums(studio_id):
        """Every file carrying this studio: directly assigned (file_studios) plus the
        members of every SET under it -- the same union the studio search uses."""
        checksums = set(manual.get_checksums_for_studio(studio_id))
        studio = manual.get_studio(studio_id)
        if studio is not None:
            for s in manual.list_sets(studio=studio['name']):
                checksums |= set(manual.get_files_by_set(s['id'], limit=1000))
        return checksums

    def _next_studio_suggestions(studio_id, count, exclude_refs, model='siglip',
                                 temp_pos=None, temp_neg=None, group_sets=False):
        """Rank files that don't carry this studio yet against the centroid of the ones
        that do, plus the studio's stored/temporary steering prompts -- the category
        stream minus the rejection store (studios keep no per-file 'not this studio'
        memory, so a skipped card just leaves the stack). Returns up to `count` dicts,
        best score first: [{'ref': str, 'file_id': int, 'score': float}, ...]."""
        if manual.get_studio(studio_id) is None:
            return []
        ai_all = db.get_all_ai_generated_checksums()
        members_all = _studio_checksums(studio_id)
        members = [c for c in members_all if c not in ai_all]
        _check_suggest_model(model)
        member_embeddings = _set_member_embeddings(model, [r['id'] for r in db.get_files_by_checksums(members)])
        pos_prompts, neg_prompts = _prompt_embeddings('studio', studio_id, model, temp_pos, temp_neg)
        if pos_prompts or neg_prompts:
            centroid = adjusted_centroid(member_embeddings + pos_prompts, neg_prompts)
        else:
            centroid = mean_normalized_centroid(member_embeddings)
        if centroid is None:
            return []
        pool = _topk_pool_in_space(
            model, centroid, members_all | set(ai_all),
            lambda items: [i for i in items if f"file:{i[0][0]}" not in exclude_refs])
        raw = [{'ref': f"file:{fid}", 'file_id': fid, 'score': round(score, 3)}
               for (fid, _path, _cs), score in pool]
        if group_sets:
            return _attach_file_meta(_group_cards_by_set(raw, count, exclude_refs))
        return _attach_file_meta(raw[:count])

    @app.get('/studios/{studio_id}', response_class=HTMLResponse)
    def studio_detail_page(request: Request, studio_id: int):
        studio = manual.get_studio(studio_id)
        if studio is None:
            raise HTTPException(status_code=404, detail='Studio not found')
        return templates.TemplateResponse(request, 'studio_detail.html', {
            'studio': studio,
            'member_count': len(_studio_checksums(studio_id)),
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.post('/api/studios/{studio_id}/suggestions/next')
    def api_next_studio_suggestions(studio_id: int, body: SwipeExcludeBody, count: int = 10,
                                    model: str = 'siglip', temp_pos: str = '', temp_neg: str = '',
                                    group_sets: bool = True):
        if manual.get_studio(studio_id) is None:
            raise HTTPException(status_code=404, detail='Studio not found')
        cards = _next_studio_suggestions(studio_id, count, set(body.exclude), model=model,
                                         temp_pos=temp_pos, temp_neg=temp_neg, group_sets=group_sets)
        return {'cards': cards}

    # ------------------------------------------------------------------
    # Locations
    # ------------------------------------------------------------------
    # Endpoint contract (for the templates/app.js agent):
    #   GET/POST  /api/locations
    #   PUT/DELETE /api/locations/{id}
    #   POST /api/files/{id}/locations         body {location_id}
    #   DELETE /api/files/{id}/locations/{loc}
    #   POST /api/sets/{id}/locations          body {location_id}
    #   DELETE /api/sets/{id}/locations/{loc}
    #   POST /api/studios/{id}/locations       body {location_id}   (id = studios.id integer)
    #   DELETE /api/studios/{id}/locations/{loc}
    #   POST /api/metadata/start ; GET /api/metadata/status
    #   search chip type "location" (value = location id, or "any" for "has any location metadata")
    #   sort=distance&lat=<f>&lon=<f>  (nearest-first; rows without GPS sort last)

    @app.get('/locations', response_class=HTMLResponse)
    def locations_page(request: Request):
        locations = [
            {'id': r['id'], 'name': r['name'], 'gps_lat': r['gps_lat'], 'gps_lon': r['gps_lon'],
             'file_count': r['file_count']}
            for r in manual.list_locations()
        ]
        return templates.TemplateResponse(request, 'locations.html', {
            'locations': locations,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    # NOTE: this static route must precede /locations/{location_id} so "map"
    # isn't parsed as an int location id.
    @app.get('/locations/map', response_class=HTMLResponse)
    def locations_map_page(request: Request):
        return templates.TemplateResponse(request, 'locations_map.html', {
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/api/locations/map-points')
    def api_locations_map_points():
        """Every non-hidden EXIF-geotagged photo as [file_id, lat, lon] — plotted
        on the offline locations map (see locations_map.html)."""
        return {'points': [[r[0], r[1], r[2]] for r in db.get_geotagged_points()]}

    @app.get('/locations/{location_id}', response_class=HTMLResponse)
    def location_detail_page(request: Request, location_id: int, sort: str = 'added', order: str = 'desc',
                             lat: float = None, lon: float = None):
        loc = manual.get_location(location_id)
        if loc is None:
            raise HTTPException(status_code=404, detail='Location not found')
        if sort == 'distance' and (lat is None or lon is None):
            sort = 'added'
        checksums = manual.get_checksums_for_location(location_id)
        file_rows = _sort_file_rows(db.get_files_by_checksums(list(checksums)), sort, order,
                                    target_lat=lat, target_lon=lon)
        rows = [(r['id'], r['path'], False, r['checksum']) for r in file_rows]
        files = _enrich_rows(rows)
        if sort == 'age':
            files = _sort_cards_by_age(files, order)
        # Location grid 'Group sets' (display only): not paginated, so the whole ordered list
        # is grouped. Both renderings are sent; the checkbox flips between them client-side.
        grouped_files = None
        if files:
            collapsed = _collapse_grid_cards(files)
            if any(c.get('kind') == 'set' for c in collapsed):
                grouped_files = collapsed
        return templates.TemplateResponse(request, 'location_detail.html', {
            'location': {'id': loc['id'], 'name': loc['name'],
                         'gps_lat': loc['gps_lat'], 'gps_lon': loc['gps_lon']},
            'files': files,
            'grouped_files': grouped_files,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
            'location_suggest_threshold': LOCATION_SUGGEST_THRESHOLD,
            'sort': sort,
            'order': order,
        })

    @app.get('/api/locations')
    def api_list_locations():
        return [
            {'id': r['id'], 'name': r['name'], 'gps_lat': r['gps_lat'], 'gps_lon': r['gps_lon'],
             'file_count': r['file_count']}
            for r in manual.list_locations()
        ]

    @app.post('/api/locations')
    def api_create_location(body: LocationBody):
        name = (body.name or '').strip()
        if not name:
            raise HTTPException(status_code=400, detail='Location name must not be empty')
        location_id = manual.create_location(name, body.gps_lat, body.gps_lon)
        loc = manual.get_location(location_id)
        return {'id': loc['id'], 'name': loc['name'], 'gps_lat': loc['gps_lat'], 'gps_lon': loc['gps_lon']}

    @app.put('/api/locations/{location_id}')
    def api_update_location(location_id: int, body: LocationBody):
        if manual.get_location(location_id) is None:
            raise HTTPException(status_code=404, detail='Location not found')
        if body.name is not None:
            name = body.name.strip()
            if not name:
                raise HTTPException(status_code=400, detail='Location name must not be empty')
            manual.rename_location(location_id, name)
        # Coordinates: a PUT that carries either coord key sets them (either may be
        # null to clear). A name-only PUT (both keys omitted -> both None) leaves
        # coords untouched, so renaming never silently wipes a location's pin.
        fields = body.model_fields_set if hasattr(body, 'model_fields_set') else set()
        if 'gps_lat' in fields or 'gps_lon' in fields:
            manual.set_location_coords(location_id, body.gps_lat, body.gps_lon)
        return {'ok': True}

    @app.delete('/api/locations/{location_id}')
    def api_delete_location(location_id: int):
        if manual.get_location(location_id) is None:
            raise HTTPException(status_code=404, detail='Location not found')
        manual.delete_location(location_id)
        return {'ok': True}

    @app.post('/api/files/{file_id}/locations')
    def api_add_file_location(file_id: int, body: LocationAssignBody):
        """Adds a location to a file — a file can carry any number of locations, so
        this never replaces an existing one (mirrors api_add_file_category)."""
        row = _file_or_404(file_id)
        manual.add_file_location(row['checksum'], body.location_id)
        return {'ok': True}

    @app.delete('/api/files/{file_id}/locations/{location_id}')
    def api_remove_file_location(file_id: int, location_id: int):
        row = _file_or_404(file_id)
        manual.remove_file_location(row['checksum'], location_id)
        return {'ok': True}

    @app.post('/api/locations/{location_id}/similar-files')
    def api_similar_files_for_location(location_id: int, body: SwipeExcludeBody,
                                        threshold: float = LOCATION_SUGGEST_THRESHOLD,
                                        limit: int = 12, offset: int = 0, avoid_existing: bool = True,
                                        honor_negatives: bool = True, background: bool = True,
                                        model: str = 'place', mask: bool = True,
                                        mask_wait: Optional[float] = None,
                                        temp_pos: str = '', temp_neg: str = '', group_sets: bool = True):
        if manual.get_location(location_id) is None:
            raise HTTPException(status_code=404, detail='Location not found')
        _check_suggest_model(model, LOCATION_SUGGEST_MODELS)
        threshold = max(0.0, min(1.0, threshold))
        offset = max(0, offset)
        exclude_ids = {int(r) for r in body.exclude if r.isdigit()} or None
        info = {}
        results = _find_similar_files_for_location(location_id, threshold, limit=limit, offset=offset,
                                                    exclude_ids=exclude_ids, avoid_existing=avoid_existing,
                                                    honor_negatives=honor_negatives, background=background,
                                                    model=model, info=info, mask=mask,
                                                    mask_wait=None if mask_wait is None else max(0.0, min(60.0, mask_wait)),
                                                    temp_pos=temp_pos, temp_neg=temp_neg,
                                                    group_sets=group_sets, exclude_refs=body.exclude)
        # Dual key for the same reason api_similar_files_for_set has one: 'cards'
        # is what swipe-core.js's fetchMoreUrl contract reads. `mode` says whether the
        # background-tile ranking ran or it fell back to whole images.
        return {'results': results, 'cards': results, 'mode': info.get('mode'),
                **{k: v for k, v in info.items() if k != 'mode'}}

    @app.get('/api/locations/{location_id}/text-search')
    def api_location_text_search(location_id: int, q: str, limit: int = 24, offset: int = 0,
                                 avoid_existing: bool = True):
        """"Photos that look like <description>" for a location page: SigLIP 2 text -> image
        over the whole library, minus photos already here, rejected for here, in a set
        already linked here (and, with avoid_existing, photos placed at any location).
        Same card shape/frame rules as the suggestion stack; paged by offset."""
        if manual.get_location(location_id) is None:
            raise HTTPException(status_code=404, detail='Location not found')
        q = (q or '').strip()
        if not q:
            raise HTTPException(status_code=400, detail='Empty query.')
        limit, offset = max(1, min(int(limit), 100)), max(0, int(offset))
        try:
            query = np.asarray(_get_siglip_embedder().embed_text(q), dtype=np.float32)
        except HTTPException:
            raise
        except Exception as exc:  # hook-allow: broad -- worker down / no GPU / model load: surface the message
            raise HTTPException(status_code=502, detail=f'Could not embed the query: {exc}')
        fids, cks, scores = _score_space('siglip', query)
        if scores.shape[0] == 0:
            return {'cards': [], 'results': [], 'offset': offset, 'has_more': False,
                    'no_embedding': True, 'message': f'No siglip embeddings exist yet. {NO_EMB_HINT}'}
        skip = (set(manual.get_checksums_for_location(location_id))
                | manual.get_excluded_checksums_for_location(location_id)
                | set(manual.get_checksums_for_sets_at_location(location_id)))
        placed = manual.get_checksums_with_any_location() if avoid_existing else set()
        pool = _topk_pool_from_scores(
            fids, cks, scores, skip,
            lambda items: [i for i in items if i[0][2] not in placed],
            k=offset + limit + 1)
        page = pool[offset:offset + limit]
        cards = _enrich_rows([(fid, path, True, cs) for (fid, path, cs), _s in page],
                             scores={fid: round(s, 3) for (fid, _p, _cs), s in page})
        for card in cards:
            card['ref'] = str(card['id'])
        return {'cards': cards, 'results': cards, 'offset': offset, 'has_more': len(pool) > offset + limit}

    @app.post('/api/files/{file_id}/locations/{location_id}/exclude')
    def api_exclude_file_location(file_id: int, location_id: int):
        """The location suggestion stack's reject action: a permanent 'this photo
        was not taken here' so it's never suggested for this location again
        (mirrors api_exclude_from_set)."""
        row = _file_or_404(file_id)
        if manual.get_location(location_id) is None:
            raise HTTPException(status_code=404, detail='Location not found')
        manual.exclude_file_from_location(row['checksum'], location_id)
        return {'ok': True}

    @app.delete('/api/files/{file_id}/locations/{location_id}/exclude')
    def api_undo_exclude_file_location(file_id: int, location_id: int):
        """Undoes a reject made via the location suggestion stack (Ctrl+Z)."""
        row = _file_or_404(file_id)
        manual.remove_location_exclusion(row['checksum'], location_id)
        return {'ok': True}


    @app.post('/api/locations/{location_id}/adopt-set')
    def api_location_adopt_set(location_id: int, body: AdoptSetBody):
        """The swipe stack's `s` key — "this photo's whole shoot happened here".
        Links every set the photo belongs to, to this location (set_locations is
        first-class and already shown on the set page), which settles the rest of
        that set in one keystroke instead of a file_locations row per member (see
        get_checksums_for_sets_at_location). The photo on the card is ALSO
        assigned directly, so the accept is visible in the location's own photo
        list rather than silently disappearing from the stack."""
        if manual.get_location(location_id) is None:
            raise HTTPException(status_code=404, detail='Location not found')
        row = _file_or_404(body.file_id)
        sets = manual.get_sets_for_checksums([row['checksum']]).get(row['checksum'], [])
        if not sets:
            raise HTTPException(status_code=400, detail='This photo is not in any set')
        for s in sets:
            manual.add_set_location(s['id'], location_id)
        manual.add_file_location(row['checksum'], location_id)
        return {'ok': True, 'sets': [{'id': s['id'], 'name': s['name']} for s in sets],
                'location_id': location_id}

    @app.delete('/api/locations/{location_id}/adopt-set')
    def api_location_undo_adopt_set(location_id: int, file_id: int):
        """Undo of the above (Ctrl+Z): unlinks the photo's sets from this location
        and drops its own assignment, so both writes the `s` key made go away."""
        if manual.get_location(location_id) is None:
            raise HTTPException(status_code=404, detail='Location not found')
        row = _file_or_404(file_id)
        for s in manual.get_sets_for_checksums([row['checksum']]).get(row['checksum'], []):
            manual.remove_set_location(s['id'], location_id)
        manual.remove_file_location(row['checksum'], location_id)
        return {'ok': True}

    @app.post('/api/files/{file_id}/studios')
    def api_add_file_studio(file_id: int, body: StudioAssignBody):
        """Assign a studio to an individual file — multi-valued, never replaces an
        existing one (mirrors api_add_file_location). Accepts an existing studio_id
        or a new studio name to create-and-assign. A captured frame's studio lands
        on its source video (frame and video are one item)."""
        row = _file_or_404(file_id)
        checksum = _canonical_checksum(row['checksum'])
        if body.studio_id is not None:
            studio_id = body.studio_id
        else:
            name = (body.name or '').strip()
            if not name:
                raise HTTPException(status_code=400, detail='Studio name must not be empty')
            studio_id = manual.create_studio(name)
        manual.add_file_studio(checksum, studio_id)
        studio = manual.get_studio(studio_id)
        if studio is None:
            raise HTTPException(status_code=404, detail='Studio not found')
        return {'id': studio['id'], 'name': studio['name']}

    @app.delete('/api/files/{file_id}/studios/{studio_id}')
    def api_remove_file_studio(file_id: int, studio_id: int):
        row = _file_or_404(file_id)
        manual.remove_file_studio(_canonical_checksum(row['checksum']), studio_id)
        return {'ok': True}

    @app.post('/api/sets/{set_id}/locations')
    def api_add_set_location(set_id: int, body: LocationAssignBody):
        manual.add_set_location(set_id, body.location_id)
        return {'ok': True}

    @app.delete('/api/sets/{set_id}/locations/{location_id}')
    def api_remove_set_location(set_id: int, location_id: int):
        manual.remove_set_location(set_id, location_id)
        return {'ok': True}

    @app.post('/api/studios/{studio_id}/locations')
    def api_add_studio_location(studio_id: int, body: LocationAssignBody):
        """studio_id is the integer studios.id (studio_locations FKs studios(id)) —
        not the free-text studio name the /api/studios/{studio} rename route keys on."""
        manual.add_studio_location(studio_id, body.location_id)
        return {'ok': True}

    @app.delete('/api/studios/{studio_id}/locations/{location_id}')
    def api_remove_studio_location(studio_id: int, location_id: int):
        manual.remove_studio_location(studio_id, location_id)
        return {'ok': True}

    @app.post('/api/files/{file_id}/sets')
    def api_assign_set(file_id: int, body: SetBody):
        """Adds a set membership — a file can belong to any number of sets, so this
        never replaces an existing one."""
        row = _file_or_404(file_id)
        # Adding a captured frame to a set adds its SOURCE VIDEO, never the hidden
        # still — the frame and the video are one item to the user.
        checksum = _canonical_checksum(row['checksum'])
        if body.set_id is not None:
            set_row = manual.get_set(body.set_id)
            if set_row is None:
                raise HTTPException(status_code=404, detail='Set not found')
            manual.assign_file_to_set(checksum, set_row['id'])
            return {'id': set_row['id'], 'name': set_row['name'], 'studio': set_row['studio'],
                    'people': manual.get_identities_for_sets([set_row['id']]).get(set_row['id'], [])}

        name = (body.name or '').strip()
        if not name:
            raise HTTPException(status_code=400, detail='Set name must not be empty')
        studio = body.studio.strip() if body.studio else None
        set_id = manual.create_set(name, studio)
        manual.assign_file_to_set(checksum, set_id)
        return {'id': set_id, 'name': name, 'studio': studio, 'people': []}

    @app.delete('/api/files/{file_id}/sets/{set_id}')
    def api_remove_set(file_id: int, set_id: int):
        row = _file_or_404(file_id)
        manual.remove_file_from_set(_canonical_checksum(row['checksum']), set_id)
        return {'ok': True}

    @app.post('/api/sets/{set_id}/reorder')
    def api_reorder_set(set_id: int, body: ReorderBody):
        """Persist the manual order of a set from the full ordered list of file ids
        the set-detail page sends (its cards' data-file-id, in DOM order). Resolves
        each id to its checksum and writes dense positions via set_file_positions."""
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        checksums = []
        for fid in body.file_ids:
            row = db.get_file_by_id(fid)
            if row is not None:
                checksums.append(row['checksum'])
        manual.set_file_positions(set_id, checksums)
        return {'ok': True}

    @app.post('/api/files/{file_id}/sets/{set_id}/exclude')
    def api_exclude_from_set(file_id: int, set_id: int):
        """The suggestion stream's reject action: records a permanent 'this file
        is NOT in this set' decision so it's never suggested for this set again."""
        row = _file_or_404(file_id)
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        manual.exclude_file_from_set(row['checksum'], set_id)
        return {'ok': True}

    @app.delete('/api/files/{file_id}/sets/{set_id}/exclude')
    def api_remove_set_exclusion(file_id: int, set_id: int):
        """Undoes a prior exclude (the reject-swipe's Ctrl+Z)."""
        row = _file_or_404(file_id)
        manual.remove_set_exclusion(row['checksum'], set_id)
        return {'ok': True}

    @app.post('/api/files/{file_id}/favorite')
    def api_set_file_favorite(file_id: int, body: FavoriteBody):
        row = _file_or_404(file_id)
        count = manual.bump_file_favorite(row['checksum'], body.delta)
        return {'id': file_id, 'count': count}

    @app.post('/api/files/{file_id}/trash')
    def api_trash_file(file_id: int, body: TrashBody):
        """Move this file's content into the trash (reversible soft-delete). Records the
        file's current path as provenance. NOTHING is deleted from disk and no labels are
        touched — actual removal is a separate step that isn't implemented yet."""
        row = _file_or_404(file_id)
        manual.add_to_trash(row['checksum'], reason=body.reason,
                            kept_checksum=body.kept_checksum, source_file_id=file_id,
                            note=body.note or row['path'])
        return {'id': file_id, 'trashed': True}

    @app.post('/api/files/{file_id}/untrash')
    def api_untrash_file(file_id: int):
        """Restore a file from the trash."""
        row = _file_or_404(file_id)
        restored = manual.restore_from_trash(row['checksum'])
        return {'id': file_id, 'trashed': False, 'restored': restored}

    @app.get('/api/trash')
    def api_trash_list(limit: int = 200, offset: int = 0):
        """The trash contents, newest first, resolved back to current file ids/paths
        where the content still exists in the library."""
        items = []
        for cs, reason, kept, src_id, note, created_at in manual.list_trash(limit, offset):
            row = db.get_file_by_checksum(cs)
            fid = row['id'] if row else src_id
            items.append({
                'checksum': cs, 'reason': reason, 'kept_checksum': kept,
                'file_id': fid, 'note': note, 'created_at': created_at,
                'is_video': os.path.splitext(note or '')[1].lower() in VIDEO_EXTENSIONS,
            })
        return {'items': items, 'total': manual.count_trash()}

    @app.get('/api/trash/duplicates')
    def api_trash_duplicates(limit: int = 500, offset: int = 0):
        """The path-level trash: on-disk copies of content the library already tracks
        at `kept_path` (put here by "Track this folder"). Entries whose file is gone
        from disk are dropped. file_id is the kept original (same bytes → its thumb)."""
        rows = manual.list_trashed_paths(limit, offset)
        gone = [r['path'] for r in rows if not os.path.isfile(os.path.join(data_root, r['path']))]
        if gone:
            manual.remove_trashed_paths(gone)
        gone = set(gone)
        kept = {k['checksum']: k for k in db.get_files_by_checksums(list({r['checksum'] for r in rows}))}
        items = []
        for r in rows:
            if r['path'] in gone:
                continue
            krow = kept.get(r['checksum'])
            items.append({**r, 'file_id': krow['id'] if krow else None,
                          'is_video': os.path.splitext(r['path'])[1].lower() in VIDEO_EXTENSIONS})
        return {'items': items, 'total': manual.count_trashed_paths()}

    @app.post('/api/trash/duplicates/restore')
    def api_trash_duplicate_restore(body: FmTrackBody):
        """Take one duplicate copy {"path"} out of the trash by tracking it as a second
        location of the same content (the scan's duplicate rule is bypassed on purpose)."""
        abs_path, rel = _library_path(body.path or '')
        entry = manual.get_trashed_path(rel)
        if entry is None:
            raise HTTPException(status_code=404, detail='Not in the trash')
        if not os.path.isfile(abs_path):
            manual.remove_trashed_paths([rel])
            raise HTTPException(status_code=404, detail='File is gone from disk')
        st = os.stat(abs_path)
        checksum = FileHasher(db).get_xxhash(abs_path)
        if not checksum:
            raise HTTPException(status_code=500, detail='Could not read the file')
        db.upsert_file_path(rel, checksum, size=st.st_size, modified_time=st.st_mtime)
        db.conn.commit()
        file_inventory.record_files(db.conn, [(rel, st.st_size, st.st_mtime)])
        db.conn.commit()
        manual.remove_trashed_paths([rel])
        scan_status.invalidate()
        return {'restored': True, 'path': rel, 'file_id': db.find_file_id_by_checksum(checksum),
                'changed': checksum != entry['checksum']}

    @app.get('/api/broken')
    def api_broken_list(limit: int = 500):
        """Damaged/broken files (files.broken set — e.g. a video whose frames wouldn't
        decode in the capture-frames job). JSON so it's scriptable, e.g.:
            curl http://HOST/api/broken
        `reason` is the decoder text captured at mark time (files.broken_reason);
        NULL for flags set before that column existed — callers must treat it as
        "unknown reason", not "no reason"."""
        items = [{'file_id': r['id'], 'filename': os.path.basename(r['path']), 'path': r['path'],
                  'is_video': os.path.splitext(r['path'])[1].lower() in VIDEO_EXTENSIONS,
                  'reason': r['broken_reason']}
                 for r in db.get_broken_files(limit)]
        return {'items': items, 'total': db.count_broken_files()}

    @app.get('/nsfw', response_class=HTMLResponse)
    def nsfw_page(request: Request):
        """Review queue of photos by NSFW score (sort + threshold range, mark OK / trash)."""
        return templates.TemplateResponse(request, 'nsfw.html', {
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
            'flag_threshold': NSFW_FLAG_THRESHOLD,
        })

    @app.get('/api/nsfw/flagged')
    def api_nsfw_flagged(min_score: float = NSFW_FLAG_THRESHOLD, max_score: float = 1.0,
                         order: str = 'desc', offset: int = 0, limit: int = 120,
                         include_reviewed: bool = False):
        """Scored photos with min_score <= score <= max_score, by score (order=desc|asc). Trashed
        and hidden files are left out; `label` is the detection that drove the score."""
        import json
        rows = manual.get_nsfw_flagged(min_score, max_score, include_reviewed)
        trashed = manual.get_trashed_checksums()
        if order == 'asc':
            rows = rows[::-1]
        items, total = [], 0
        for cs, score, dets, reviewed in rows:
            if cs in trashed:
                continue
            frow = db.get_file_by_checksum(cs)
            if frow is None or frow['hidden']:
                continue
            total += 1
            if total <= offset or len(items) >= limit:
                continue
            items.append({'file_id': frow['id'], 'checksum': cs, 'path': frow['path'],
                          'score': score, 'reviewed_ok': bool(reviewed),
                          'label': nsfw_detector.top_label(json.loads(dets))})
        return {'items': items, 'total': total}

    @app.post('/api/nsfw/{checksum}/ok')
    def api_nsfw_mark_ok(checksum: str, ok: bool = True):
        """A human cleared this photo: hide it from the review queue (score untouched)."""
        if not manual.set_nsfw_reviewed(checksum, ok):
            raise HTTPException(status_code=404, detail='No NSFW score for that file')
        return {'checksum': checksum, 'reviewed_ok': ok}

    @app.get('/trash', response_class=HTMLResponse)
    def trash_page(request: Request):
        """Review the trash (soft-deleted content) and restore items. Deletion of the
        underlying bytes is intentionally not offered here yet."""
        return templates.TemplateResponse(request, 'trash.html', {
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/api/files/{file_id}/frames')
    def api_file_frames(file_id: int):
        """Captured-still file ids for a video, in time order — lets grid thumbnails
        rotate through a video's frames on hover. Empty until the frames are captured
        (in-viewer capture button or the /bulk Capture-frames job)."""
        row = _file_or_404(file_id)
        frames = []
        for cap in manual.get_frame_captures_for(row['checksum']):
            child = db.get_file_by_checksum(cap['child_checksum'])
            if child is not None:
                frames.append(child['id'])
        return {'frames': frames}

    @app.get('/near-duplicates', response_class=HTMLResponse)
    def near_duplicates_page(request: Request):
        """Similar-looking images/videos, found by a background czkawka scan (options:
        images / videos / tolerance). Same review shape as /duplicates: resolution /
        length / format / date / size / path per member, best copy pre-ticked to keep,
        one human decision per group, trash only."""
        return templates.TemplateResponse(request, 'near_duplicates.html', {
            'czkawka_available': _czkawka is not None,
            'ffmpeg_available': _ffmpeg,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
        })

    @app.get('/bulk', response_class=HTMLResponse)
    def bulk_page(request: Request):
        """One place for every long-running maintenance job, grouped by area. Each job
        runs server-side in a daemon thread, so you can start it and close the tab — the
        page re-attaches to a running job (or shows a pending count) when you come back.
        AUTO_MATCH_THRESHOLD seeds the face auto-match confidence slider."""
        return templates.TemplateResponse(request, 'bulk.html', {
            'auto_match_threshold': AUTO_MATCH_THRESHOLD,
            'all_tags': manual.list_all_tags(),
            'all_categories': _all_categories_for_nav(),
            'czkawka_available': _czkawka is not None,
            'ffmpeg_available': _ffmpeg,
        })

    @app.patch('/api/files/{file_id}/title')
    def api_set_file_title(file_id: int, body: TitleBody):
        row = _file_or_404(file_id)
        manual.set_file_title(row['checksum'], body.title)
        return {'id': file_id, 'title': manual.get_file_title(row['checksum'])}

    @app.post('/api/files/{file_id}/estimate-age')
    def api_estimate_age(file_id: int):
        """Experimental — see age_estimator.py. Runs MiVOLO (in its own isolated venv,
        via subprocess) on every face already known for this photo, plus every named
        face-less body ("Label person") from the body crop alone (_bodies_for_age).
        Body results carry face_ref 'body:{id}' and their 'identity' for the UI chip."""

        row = _file_or_404(file_id)
        checksum = row['checksum']
        faces = _combined_faces_for_file(file_id, checksum)
        bodies = _bodies_for_age(checksum, faces)
        if not faces and not bodies:
            return {'results': [], 'message': 'No faces or labelled bodies on this photo yet.'}

        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='Image file not found on disk')

        try:
            results = _get_age_estimator().estimate(abs_path, faces, bodies)
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc))

        results, failed = _split_age_results(results)
        for r in failed:
            errors.log(row['path'], f"estimate-age {r.get('face_ref')}: {r['error']}")
        if failed and not results:
            raise HTTPException(status_code=500,
                                detail=f"Age estimation failed: {failed[0]['error']}")
        manual.save_age_estimates(checksum, results, MODEL_ID)
        identity_by_body = {b['ref']: b['identity'] for b in bodies}
        for r in results:
            if r.get('face_ref') in identity_by_body:
                r['identity'] = identity_by_body[r['face_ref']]
        return {'results': results}

    @app.post('/api/files/{file_id}/age-gender')
    def api_set_age_gender(file_id: int, body: AgeGenderBody):
        """Manual age/gender override for ONE face on this photo, keyed by face_ref
        ('manual:{id}' / 'auto:{id}'). Takes precedence over the ML estimator
        everywhere (manual.set_manual_age_gender keeps it the only row for the face,
        and estimate re-runs skip it). age=None with empty gender clears the override."""
        row = _file_or_404(file_id)
        gender = (body.gender or '').strip().lower() or None
        if gender not in (None, 'male', 'female'):
            raise HTTPException(status_code=400, detail="gender must be 'male', 'female', or empty")
        age = body.age
        if age is not None and not (0 <= age <= 120):
            raise HTTPException(status_code=400, detail='age must be between 0 and 120')
        # Only allow writing to a face (or face-less named body) that's actually on
        # this photo.
        faces = _combined_faces_for_file(file_id, row['checksum'])
        valid_refs = {f['ref'] for f in faces}
        valid_refs |= {b['ref'] for b in _bodies_for_age(row['checksum'], faces)}
        if body.face_ref not in valid_refs:
            raise HTTPException(status_code=404, detail='That face is not on this photo')
        manual.set_manual_age_gender(row['checksum'], body.face_ref, age, gender)
        return {'face_ref': body.face_ref, 'age': age, 'gender': gender}

    # Cosine similarity above this, an unidentified face is suggested as a match
    # for an already-known person (embeddings are pre-normalized by InsightFace).
    SUGGEST_THRESHOLD = 0.45

    # Below this a name isn't worth showing at all — the per-face candidate lists and
    # the rival warning stop here instead of padding themselves with everyone in the
    # library. Deliberately looser than SUGGEST_THRESHOLD: this is what gets LISTED
    # beside a card, not what gets offered as the card's own answer.
    CANDIDATE_FLOOR = 0.30
    # The review UI walks its candidate list one name at a time, so a longer list than
    # this is never read; it also caps what a `limit` query param can ask for.
    CANDIDATE_LIST_MAX = 25

    def _suggest_names(unidentified_rows):
        """Given (face_id, file_id, path, bbox, embedding) rows, return
        {face_id: {'name': str, 'score': float}} for rows whose embedding is
        close to an already-named face — lets a repeat appearance of a known
        person be confirmed with one click instead of retyping their name."""
        named = manual.get_named_face_embeddings()
        if not named:
            return {}
        names = [n for n, _ in named]
        matrix = np.stack([np.frombuffer(e, dtype=np.float32) for _, e in named])
        suggestions = {}
        for row in unidentified_rows:
            face_id, emb_bytes = row[0], row[4]
            if not emb_bytes:
                continue
            vec = np.frombuffer(emb_bytes, dtype=np.float32)
            scores = matrix.dot(vec)
            best_idx = int(scores.argmax())
            if scores[best_idx] >= SUGGEST_THRESHOLD:
                suggestions[face_id] = {'name': names[best_idx], 'score': round(float(scores[best_idx]), 3)}
        return suggestions

    def _unpromoted_auto_faces(limit=200):
        promoted = manual.get_promoted_source_ids()
        return [r for r in db.get_unidentified_faces(limit=None) if r[0] not in promoted][:limit]

    def _get_face_embedding(face_id):
        kind, raw_id = _parse_face_ref(face_id)
        if kind == 'manual':
            row = manual.get_face(raw_id)
            return row['embedding'] if row is not None else None
        cursor = db.conn.cursor()
        cursor.execute('SELECT embedding FROM faces WHERE id = ?', (raw_id,))
        row = cursor.fetchone()
        return row[0] if row is not None else None

    def _find_similar_faces_to_ref(face_id, threshold, limit=20):
        """Every other face — named, unnamed-but-manual, or still-unnamed-auto — whose
        embedding is within `threshold` cosine similarity of this one face. Unlike
        _find_similar_unknown_faces (which needs an existing person name to search
        from), this works from a single face with no name at all, so you can spot a
        repeat appearance of the same person before deciding what to call them."""
        query_emb = _get_face_embedding(face_id)
        if query_emb is None:
            return []
        query_vec = np.frombuffer(query_emb, dtype=np.float32)

        candidates = []  # (ref, file_id, path, identity, emb_bytes)
        for row in _unpromoted_auto_faces(limit=None):
            face_id_, file_id_, path_, _bbox, emb_bytes = row
            ref = f"auto:{face_id_}"
            if ref == face_id or not emb_bytes:
                continue
            candidates.append((ref, file_id_, path_, None, emb_bytes))
        for row in manual.get_all_faces_with_embedding():
            manual_id, checksum, identity, emb_bytes = row
            ref = f"manual:{manual_id}"
            if ref == face_id or not emb_bytes:
                continue
            file_row = db.get_file_by_checksum(checksum)
            if file_row is None:
                continue
            candidates.append((ref, file_row['id'], file_row['path'], identity, emb_bytes))

        if not candidates:
            return []
        # One BLAS matmul instead of a Python loop over N faces: pack all embeddings
        # into a contiguous (N, D) matrix and score with `mat @ query_vec`. numpy's
        # matmul runs in C and RELEASES the GIL, so a large library's scan no longer
        # pins the interpreter and stalls every other request (the old per-face
        # Python `.dot()` loop held the GIL for the whole scan).
        dim = query_vec.shape[0]
        mat = np.frombuffer(b''.join(c[4] for c in candidates), dtype=np.float32).reshape(len(candidates), dim)
        scores = mat @ query_vec
        scored = [
            (float(scores[i]), candidates[i][0], candidates[i][1], candidates[i][2], candidates[i][3])
            for i in range(len(candidates)) if scores[i] >= threshold
        ]
        scored.sort(reverse=True)
        # Collapse any face that lives on a captured video still to its source
        # video — the crop (keyed by ref) still shows, but the card links to the
        # video, never the hidden frame still.
        return _collapse_face_cards_to_video([
            {
                'ref': ref, 'file_id': file_id_, 'path': path_,
                'filename': os.path.basename(path_), 'identity': identity,
                'score': round(score, 3),
            }
            for score, ref, file_id_, path_, identity in scored[:limit]
        ])

    def _find_similar_unknown_faces(name, threshold, limit=20, ceiling=None, ascending=False):
        """Unidentified auto-detected faces whose embedding is within `threshold` cosine
        similarity of any of `name`'s confirmed faces — powers /api/identities/{name}/similar-faces
        and the auto-calibrate-threshold feature's per-round batches/bulk-confirm.

        `ceiling`, if given, excludes score >= ceiling — scopes a calibration round to
        the still-unverified band below whatever threshold was already proven clean.
        `ascending`, when True, sorts lowest-score-first instead of the default
        best-first, so a calibration round samples the riskiest (closest to the
        threshold) candidates rather than the easy, already-confident ones.
        `limit=None` returns every qualifying row (used by the bulk-confirm endpoint).

        Returns {'results': [...limit], 'total': N} — `total` is the full count of
        qualifying rows before the limit slice, needed both for a round's "is this
        band empty" check and the final bulk-add candidate count."""
        ref_embeddings = manual.get_embeddings_for_identity(name)
        unidentified = _unpromoted_auto_faces(limit=None)
        if not ref_embeddings or not unidentified:
            return {'results': [], 'total': 0}
        ref_matrix = np.stack([np.frombuffer(e, dtype=np.float32) for e in ref_embeddings])
        scored = []
        for row in unidentified:
            face_id_, file_id_, path_, bbox_, emb_bytes = row
            if not emb_bytes:
                continue
            vec = np.frombuffer(emb_bytes, dtype=np.float32)
            score = float(ref_matrix.dot(vec).max())
            if score >= threshold and (ceiling is None or score < ceiling):
                scored.append((score, face_id_, file_id_, path_))
        scored.sort(reverse=not ascending)
        sliced = scored if limit is None else scored[:limit]
        results = [
            {
                'ref': f"auto:{face_id_}",
                'file_id': file_id_,
                'path': path_,
                'filename': os.path.basename(path_),
                'score': round(score, 3),
            }
            for score, face_id_, file_id_, path_ in sliced
        ]
        return {'results': _collapse_face_cards_to_video(results), 'total': len(scored)}

    @app.get('/faces', response_class=HTMLResponse)
    def faces_page(request: Request, favorite: bool = False):
        all_tags = manual.list_all_tags()
        favorite_faces = []
        people = []
        if favorite:
            still_parents = manual.get_all_frame_capture_parents()
            for row in manual.get_favorite_faces():
                file_row = db.get_file_by_checksum(row['checksum'])
                if file_row is None:
                    continue
                # If this favorite face lives on a captured still, link its card
                # to the source video, not the hidden frame still.
                vid_cs = still_parents.get(row['checksum'])
                if vid_cs:
                    vrow = db.get_file_by_checksum(vid_cs)
                    if vrow is not None:
                        file_row = vrow
                favorite_faces.append({
                    'ref': f"manual:{row['id']}",
                    'file_id': file_row['id'],
                    'identity': row['identity'],
                })
        else:
            for entry in manual.get_identity_summary():
                file_row = db.get_file_by_checksum(entry['checksum']) if entry['checksum'] else None
                if file_row is None:
                    continue
                people.append({
                    'ref': entry['ref'],
                    'file_id': file_row['id'],
                    'identity': entry['identity'],
                    'count': entry['count'],
                    'last_modified': entry['last_modified'],
                })
        return templates.TemplateResponse(request, 'faces.html', {
            'people': people,
            'people_count': len(people),
            'all_tags': all_tags,
            'all_categories': _all_categories_for_nav(),
            'favorite_only': favorite,
            'favorite_faces': favorite_faces,
        })

    @app.get('/face-crop/{face_id}')
    def serve_face_crop(face_id: str):
        kind, raw_id = _parse_face_ref(face_id)
        info = _face_row_info(face_id)
        if info is None:
            return Response(content=_gray_placeholder(), media_type='image/jpeg', status_code=404)
        file_row, bbox_json, _emb, rotation, angle = info
        src_path = os.path.join(data_root, file_row['path'])
        # BOTH corrections are in the cache filename: a manual face the user re-rotated
        # and an auto face the re-normalization backfill re-angled each render fresh
        # bytes instead of serving the stale crop, and an auto crop stays immutable per
        # (id, angle). Tenths of a degree is finer than anything visible in a 200px crop.
        fidx = _face_ref_frame_index(face_id)
        crop_path = os.path.join(
            thumbs_dir, 'face_%s_%d_r%d_a%d%s.jpg' % (kind, raw_id, rotation, round(angle * 10),
                                                      '_f%d' % fidx if fidx else ''))
        if not os.path.isfile(crop_path):
            if not _make_face_crop(src_path, bbox_json, crop_path, rotation=rotation, angle=angle,
                                   frame_index=fidx):
                return Response(content=_gray_placeholder(), media_type='image/jpeg')
        # A manual face keeps no-cache anyway: its bbox itself can be redrawn under the
        # same (id, rotation) key, which the filename can't express. An auto face's box
        # never moves, so its key covers everything and it stays immutable.
        headers = {'Cache-Control': 'no-cache'} if kind == 'manual' else IMMUTABLE_CACHE_HEADERS
        return FileResponse(crop_path, media_type='image/jpeg', headers=headers)

    @app.get('/api/faces')
    def api_list_faces():
        """Unnamed auto-detected faces + every known identity, each face carrying the
        closest already-named person when one is close enough (see _suggest_names)."""
        unidentified = _unpromoted_auto_faces(limit=200)
        identities = manual.get_all_identities()
        suggestions = _suggest_names(unidentified)
        return {
            'faces': [
                {
                    'id': f"auto:{r[0]}", 'file_id': r[1], 'path': r[2], 'bbox': r[3],
                    'suggested_name': suggestions.get(r[0], {}).get('name'),
                    'suggested_score': suggestions.get(r[0], {}).get('score'),
                }
                for r in unidentified
            ],
            'identities': [{'name': r[0], 'count': r[1]} for r in identities],
        }

    @app.get('/api/identities')
    def api_list_identities():
        face_ids = manual.get_representative_face_ids()
        return [
            {'name': r[0], 'count': r[1], 'face_id': face_ids.get(r[0])}
            for r in manual.get_all_identities()
        ]

    @app.put('/api/identities/{name}')
    def api_rename_identity(name: str, body: RenameIdentityBody):
        """Renames a person everywhere — every face tagged with this identity, not
        just one — since a name typo/correction should apply to the whole person.
        Renaming onto an exact-spelling existing identity already merges
        automatically (it's just a shared string key); renaming onto one that
        only matches case-insensitively (a likely typo, e.g. "joe" vs "Joe")
        warns first, since that silently combines two people who today read as
        distinct everywhere identity names are compared exactly."""
        new_name = body.name.strip()
        if not new_name:
            raise HTTPException(status_code=400, detail='Name must not be empty')
        if new_name != name:
            variant = manual.find_identity_variant(new_name)
            if variant is not None:
                if not body.confirm_merge:
                    return JSONResponse(status_code=409, content={
                        'conflict': 'identity',
                        'existing_identity': {'name': variant['identity'], 'count': variant['cnt']},
                    })
                # Merge onto the existing identity's actual spelling, not
                # whatever case the user typed — renaming onto the typed
                # spelling instead would leave two distinct identities
                # differing only by case rather than actually combining them.
                new_name = variant['identity']
            elif manual.count_identity(new_name) > 0:
                # Exact-match collision — renaming onto an already-existing
                # identity (e.g. "Alice" → "Bob" where "Bob" exists). Same
                # 409 popup as the case-variant path so the client shows a
                # merge-conflict prompt.
                if not body.confirm_merge:
                    return JSONResponse(status_code=409, content={
                        'conflict': 'identity',
                        'existing_identity': {'name': new_name, 'count': manual.count_identity(new_name)},
                    })
        manual.rename_identity(name, new_name)
        # Stored suggestions carry the identity by name, so a rename has to reach into
        # them too — rewriting those rows beats a full recompute that would produce the
        # exact same scores back under a new name.
        db.rename_face_suggestions(name, new_name)
        return {'name': new_name}

    @app.get('/api/identities/{name}/aliases')
    def api_list_identity_aliases(name: str):
        return {'aliases': manual.get_aliases_for_identity(name)}

    @app.post('/api/identities/{name}/aliases')
    def api_add_identity_alias(name: str, body: IdentityAliasBody):
        alias = (body.alias or '').strip()
        if not alias:
            raise HTTPException(status_code=400, detail='Alias must not be empty')
        manual.add_identity_alias(name, alias)
        return {'aliases': manual.get_aliases_for_identity(name)}

    @app.delete('/api/identities/{name}/aliases/{alias}')
    def api_remove_identity_alias(name: str, alias: str):
        manual.remove_identity_alias(alias)
        return {'aliases': manual.get_aliases_for_identity(name)}

    @app.post('/api/identities/{name}/unassign')
    def api_unassign_identity(name: str, body: UnassignIdentityBody):
        """Bulk 'make unknown again' — clears this identity from every named
        face on each given photo (not rejected, just back to unidentified),
        for the person-search page's select-many + shift-click-range bulk
        action. A photo not actually carrying this identity is silently
        skipped rather than erroring, so a mixed selection doesn't need to be
        filtered client-side first."""
        unassigned = 0
        handled_ids = []
        for file_id in body.file_ids:
            row = db.get_file_by_id(file_id)
            if row is None:
                continue
            # Collect the media.db faces behind this photo's rows for `name` BEFORE the
            # update clears the very identity that identifies them.
            handled_ids.extend(r['source_face_id'] for r in manual.get_faces_for_file(row['checksum'])
                               if r['identity'] == name and r['source_face_id'])
            unassigned += manual.unassign_identity_for_checksum(row['checksum'], name)
        if handled_ids:
            # The manual.db row survives with identity=NULL — a face a human has touched
            # must never come back as "unidentified" — so these stay handled; this just
            # keeps the mirror truthful without waiting for the next sync_handled.
            db.mark_faces_handled(handled_ids)
        return {'unassigned': unassigned}

    @app.post('/api/identities/{name}/assign-set')
    def api_link_identity_to_set(name: str, body: AssignIdentitySetBody):
        """'This person appears in this set' — one link row, not one per member
        photo. Which photos that implies is resolved dynamically wherever "files
        for this person" gets built (see manual.get_sets_linked_to_identity's
        callers), so a photo added to this set later counts too, with nothing
        further to write here."""
        set_row = manual.get_set(body.set_id)
        if set_row is None:
            raise HTTPException(status_code=404, detail='Set not found')
        manual.link_identity_to_set(body.set_id, name)
        return {'linked': True}

    @app.delete('/api/identities/{name}/assign-set/{set_id}')
    def api_unlink_identity_from_set(name: str, set_id: int):
        manual.unlink_identity_from_set(set_id, name)
        return {'linked': False}

    @app.delete('/api/identities/{name}/exclude-set/{set_id}')
    def api_exclude_identity_from_set(name: str, set_id: int):
        """Remove a person from a set's People-present list regardless of which
        of the three sources (explicit link, whole-photo assignment, or a
        detected face on one of the set's own photos) put them there — see
        exclude_identity_from_set/get_people_present_in_set. Unlike the
        assign-set DELETE above (which only undoes an explicit link and leaves a
        detected-face-only person still showing), this is what the set page's
        single "×" on each People-present entry calls."""
        manual.exclude_identity_from_set(set_id, name)
        return {'excluded': True}

    def _identity_in_set_checksums(name, set_id):
        """Member checksums of `set_id` where `name` actually appears — via a named
        face or a whole-photo assignment. Shared by the count + scrub endpoints."""
        members = list(manual.get_files_by_set(set_id, limit=100_000_000))
        ident_map = manual.get_identities_for_checksums(members)   # {checksum: [names]}
        assigned = set(manual.get_photos_assigned_to_identity(name))
        return [cs for cs in members if name in ident_map.get(cs, []) or cs in assigned]

    @app.get('/api/identities/{name}/set-image-count/{set_id}')
    def api_identity_set_image_count(name: str, set_id: int):
        """How many of the set's images still contain this person — drives the
        'also remove from N images?' confirm on the set page."""
        return {'count': len(_identity_in_set_checksums(name, set_id))}

    @app.post('/api/identities/{name}/scrub-from-set/{set_id}')
    def api_scrub_identity_from_set(name: str, set_id: int):
        """Remove a wrongly-tagged person from a set AND from its member images:
        clear the face->identity link (reversible) and drop any whole-photo
        assignment on each affected member, then exclude them from the roster.
        NOTE: identity is library-global, so this affects those photos everywhere."""
        if manual.get_set(set_id) is None:
            raise HTTPException(status_code=404, detail='Set not found')
        assigned = set(manual.get_photos_assigned_to_identity(name))
        cleared_faces = 0
        cleared_assignments = 0
        images = 0
        for cs in _identity_in_set_checksums(name, set_id):
            touched = False
            n = manual.unassign_identity_for_checksum(cs, name) or 0
            if n:
                cleared_faces += n
                touched = True
            if cs in assigned:
                manual.remove_identity_photo_assignment(cs, name)
                cleared_assignments += 1
                touched = True
            if touched:
                images += 1
        manual.exclude_identity_from_set(set_id, name)
        return {'excluded': True, 'images': images,
                'cleared_faces': cleared_faces, 'cleared_assignments': cleared_assignments}

    @app.post('/api/files/{file_id}/identity-assignments')
    def api_assign_identity_to_file(file_id: int, body: IdentityBody):
        """Manual, whole-photo 'this person is in this picture' — for a photo
        where no individual face crop exists to name (missed detection, face
        turned away, etc.). See manual_db.assign_identity_to_photo. Unlike the
        face-confirm endpoint below, a name is still required here — there's no
        face match driving this, so nothing to anchor an auto-generated
        placeholder to."""
        row = _file_or_404(file_id)
        name = (body.name or '').strip()
        if not name:
            raise HTTPException(status_code=400, detail='Name must not be empty')
        manual.assign_identity_to_photo(row['checksum'], name)
        return {'ok': True}

    @app.delete('/api/files/{file_id}/identity-assignments/{name}')
    def api_remove_identity_assignment(file_id: int, name: str):
        row = _file_or_404(file_id)
        checksum = row['checksum']
        manual.remove_identity_photo_assignment(checksum, name)
        # Frame and video are indistinguishable: removing a person from a video
        # also clears that name from the faces on its captured frame stills, so
        # the person doesn't linger on — and keep re-crediting — the video via a
        # frame the user can't see.
        for cap in manual.get_frame_captures_for(checksum):
            manual.unassign_identity_for_checksum(cap['child_checksum'], name)
        return {'ok': True}

    @app.get('/api/identities/{name}/similar-faces')
    def api_similar_unknown_faces(name: str, threshold: float = SUGGEST_THRESHOLD, limit: int = 20):
        """The "expand the similar search" control on a person page: a live scan of
        the still-unnamed pool against this one person's confirmed faces, so the
        caller can drop `threshold` below what the review stream offers and dig for a
        missed appearance."""
        threshold = max(0.0, min(1.0, threshold))
        return {'results': _find_similar_unknown_faces(name, threshold, limit=limit)['results']}

    @app.get('/api/identities/{name}/calibration-batch')
    def api_calibration_batch(name: str, floor: float = 0.10, ceiling: float = 1.0, count: int = 8):
        """Feeds the auto-calibrate-threshold feature's per-round review batch: the
        `count` riskiest (lowest-scoring) still-unreviewed candidates in [floor,
        ceiling), plus the true total count in that band (before `count` truncates
        it) so the client can tell an empty band apart from a merely-small one."""
        floor = max(0.0, min(1.0, floor))
        ceiling = max(floor, min(1.0, ceiling))
        return _find_similar_unknown_faces(name, floor, limit=count, ceiling=ceiling, ascending=True)

    def _face_row_info(face_ref):
        """(file_row, bbox_json, embedding_bytes, rotation, angle) for either ref kind,
        or None when the face (or its file) is gone. One place that knows where each
        kind's row lives and which column carries its in-plane correction: a manual row
        stores the user's quarter-turn `rotation`, a media.db row stores the detector's
        measured `angle` (degrees clockwise, see the convention in face_detector.py)."""
        kind, raw_id = _parse_face_ref(face_ref)
        if kind == 'manual':
            row = manual.get_face(raw_id)
            if row is None:
                return None
            file_row = db.get_file_by_checksum(row['checksum'])
            if file_row is None:
                return None
            rotation = (row['rotation'] if 'rotation' in row.keys() else 0) or 0
            bbox_json = json.dumps([row['x1'], row['y1'], row['x2'], row['y2']])
            return file_row, bbox_json, row['embedding'], rotation, 0.0
        cursor = db.conn.cursor()
        cursor.execute('SELECT file_id, bbox, embedding, angle FROM faces WHERE id = ?', (raw_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        file_row = db.get_file_by_id(row['file_id'])
        if file_row is None:
            return None
        return file_row, row['bbox'], row['embedding'], 0, float(row['angle'] or 0.0)

    def _face_ref_frame_index(face_ref):
        """The animated-file frame a face was found on (None / 0 = the primary frame)."""
        kind, raw_id = _parse_face_ref(face_ref)
        if kind == 'manual':
            row = manual.get_face(raw_id)
            return row['frame_index'] if row is not None else None
        r = db.conn.execute('SELECT frame_index FROM faces WHERE id = ?', (raw_id,)).fetchone()
        return r['frame_index'] if r is not None else None

    def _rotated_face_embedding(face_ref, rotate):
        emb, angle, _det = _rotated_face_embedding_scored(face_ref, rotate)
        return emb, angle

    def _rotated_face_embedding_scored(face_ref, rotate):
        """_rotated_face_embedding plus the re-embed's det_score (0.0 means the
        detector fell back to the unaligned resize): (emb, angle, det_score)."""
        return _rotated_face_embedding_impl(face_ref, rotate)

    def _rotated_face_embedding_impl(face_ref, rotate):
        """Re-embed a face from its source image with the region rotated by `rotate`
        quarter-turns clockwise (1/2/3 == 90/180/270°). Lets the naming popup retry a
        face the detector aligned wrong because it was in-plane rotated (someone
        upside-down), and backs the manual rotate control.

        Returns (unit np.float32 embedding, angle), where `angle` is the face's
        resulting in-plane roll in SOURCE-image coordinates per the shared convention
        (degrees clockwise from upright): the quarter-turns the user asked for, plus
        whatever residual tilt the detector still measures inside the rotated region.
        (None, 0.0) when it can't be done — no source file, empty crop, no face found.

        What gets handed to embed_bbox is the crux: the PADDED SOURCE REGION plus the
        face's box in that region's coordinates, so embed_bbox's own re-detect has
        context to find landmarks in. Passing the bare face crop (the old behaviour)
        meant its padded re-detect saw no face at all, so every call fell through to
        the last-resort UNALIGNED 112x112 resize — the worst embedding in the system —
        and the "rotate 90°" score this feature is judged on was itself meaningless."""
        info = _face_row_info(face_ref)
        if info is None:
            return None, 0.0, 0.0
        file_row, bbox_json, _emb, _rotation, _angle = info
        abs_path = _live_abs_path(file_row['id'], file_row['path'])
        if abs_path is None:
            return None, 0.0, 0.0
        img = cv2.imread(abs_path)
        if img is None:
            return None, 0.0, 0.0
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in json.loads(bbox_json)]
        bw, bh = x2 - x1, y2 - y1
        px, py = bw * 0.3, bh * 0.3
        cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        cx2, cy2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        region = img[cy1:cy2, cx1:cx2]
        if region.size == 0:
            return None, 0.0, 0.0
        rotate = (rotate or 0) % 4
        fx1, fy1, fx2, fy2 = x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1
        rh, rw = region.shape[:2]
        code = {1: cv2.ROTATE_90_CLOCKWISE, 2: cv2.ROTATE_180,
                3: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotate)
        if code is not None:
            region = cv2.rotate(region, code)
        for _turn in range(rotate):
            # A 90° clockwise turn maps (x, y) -> (height - y, x). Walk the face box
            # through the same turns cv2.rotate just applied to the pixels, or the box
            # would point at empty background in the rotated region.
            fx1, fy1, fx2, fy2 = rh - fy2, fx1, rh - fy1, fx2
            rw, rh = rh, rw
        # auto_orient=False: this is the explicit "embed it at THIS orientation"
        # path (manual rotate control, rotation retries); the orientation gate would
        # silently turn a deliberately rotated region back upright.
        try:
            res = _get_face_detector().embed_bbox(region, [fx1, fy1, fx2, fy2], auto_orient=False)
        except Exception:  # hook-allow: broad — a detector/worker hiccup must read as "no re-embed", not a 500 that blanks the list
            return None, 0.0, 0.0
        emb = res.get('embedding') if res else None
        if emb is None:
            return None, 0.0, 0.0
        emb = np.asarray(emb, dtype=np.float32)
        norm = float(np.linalg.norm(emb))
        # Rotating the region clockwise by t degrees removes t from the roll that is
        # left to correct, so the roll in source coordinates is what the detector still
        # sees inside the rotated region MINUS the quarter-turns already applied.
        angle = _norm_angle(float(res.get('angle') or 0.0) - 90.0 * rotate)
        return (emb / norm if norm else emb), angle, float(res.get('det_score') or 0.0)

    def _identity_candidates(face_ref, rotate=0, limit=8):
        """The ranked "who is this?" list for ONE face:
        {ref, file_id, rotation, angle, candidates: [{name, score, ref}, ...]}.

        Always live: one vector against manual's cached named-face matrix is a single
        dot product, so there is nothing a stored ranking could save here — and a
        non-zero `rotate` has no stored answer by definition, since it re-embeds the
        face at a different orientation. Each name carries a representative face ref
        so the UI can show that person's own crop."""
        info = _face_row_info(face_ref)
        if info is None:
            raise HTTPException(status_code=404, detail='Face not found')
        file_row, _bbox_json, emb_bytes, stored_rotation, angle = info
        limit = max(1, min(limit, CANDIDATE_LIST_MAX))
        rotate = (rotate or 0) % 4
        # `rotation` names the orientation this RANKING belongs to, not just the face's
        # saved one — a client that fires a re-rank per rotate keypress needs it to
        # recognise and drop a slow response for an orientation it has already left.
        out = {'ref': face_ref, 'file_id': file_row['id'], 'rotation': rotate or stored_rotation,
               'angle': round(float(angle), 2), 'candidates': []}

        query = _rotated_face_embedding(face_ref, rotate)[0] if rotate else None
        if query is None:
            if not emb_bytes:
                return out
            query = np.frombuffer(emb_bytes, dtype=np.float32)
        identities, matrix = manual.get_named_face_matrix()
        if not identities or matrix.size == 0 or matrix.shape[1] != query.shape[0]:
            return out
        reps = manual.get_identity_reference_faces()
        # A face the user turned by hand is, almost by definition, one the detector
        # embeds badly at the in-between orientations (sideways, upside-down, the
        # unaligned last-resort resize), so its honest scores sit BELOW the usual
        # list floor — and applying that floor emptied the list after one or two
        # rotate presses. The re-rank is something the user is actively judging, so
        # show the best matches whatever their score.
        floor = -1.0 if rotate else CANDIDATE_FLOOR
        out['candidates'] = [
            {'name': name, 'score': score,
             'ref': None if reps.get(name) is None else 'manual:%d' % reps[name]}
            for name, score in _rank_identities(manual.score_named_faces(query), identities, limit, floor)
        ]
        return out

    @app.get('/api/faces/{face_id}/suggestions')
    def api_face_suggestions(face_id: str, rotate: int = 0):
        """The face-naming popup's "closest matches". A thin view over the one ranked
        candidate list (see _identity_candidates) — the popup only wants the names."""
        return {'suggestions': _identity_candidates(face_id, rotate, limit=5)['candidates']}

    @app.get('/api/faces/{face_ref}/candidates')
    def api_identity_candidates(face_ref: str, rotate: int = 0, limit: int = 8):
        """The identity-review UI's arrow-key candidate list for one face, plus the
        rotation/angle it should render the crop at. `rotate` (0..3 quarter-turns
        clockwise) re-embeds and re-ranks live, so the reviewer can fix an
        in-plane-rotated face and immediately see who it actually is."""
        return _identity_candidates(face_ref, rotate, limit=limit)

    # Cosine similarity above this, another face is considered a likely match for
    # "find similar faces" — same threshold as the named-person suggestion search,
    # since it's the same embedding space and comparable false-positive tolerance.
    FACE_SIMILAR_THRESHOLD = 0.45

    @app.get('/api/faces/{face_id}/similar')
    def api_similar_faces(face_id: str, threshold: float = FACE_SIMILAR_THRESHOLD, limit: int = 20):
        """Find other faces that look like this one — named or not. Unlike
        suggestions (which only ever proposes an existing person's name), this works
        even when the face itself has no name yet, so you can spot every other photo
        of the same person before deciding what to call them."""
        threshold = max(0.0, min(1.0, threshold))
        return {'results': _find_similar_faces_to_ref(face_id, threshold, limit=limit)}

    @app.get('/face/{face_ref}', response_class=HTMLResponse)
    def face_page(request: Request, face_ref: str):
        """Landing page for a single face. A named face IS just that person, so we
        redirect to their existing /person page (the person view is the named-face
        view). An unknown face gets its own view: the crop, age/gender if known, a
        "name this face" action, a link back to its photo, and a grid of
        visually-similar faces to help decide who they are."""
        kind, raw_id = _parse_face_ref(face_ref)  # 400s on a malformed ref
        if kind == 'manual':
            row = manual.get_face(raw_id)
            if row is None:
                raise HTTPException(status_code=404, detail='Face not found')
            identity = row['identity']
            file_row = db.get_file_by_checksum(row['checksum'])
            file_id = file_row['id'] if file_row is not None else None
        else:
            cursor = db.conn.cursor()
            cursor.execute('SELECT identity, file_id FROM faces WHERE id = ?', (raw_id,))
            row = cursor.fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail='Face not found')
            identity = row['identity']
            file_id = row['file_id']
        if identity:
            return RedirectResponse(url=f'/person/{quote(identity)}', status_code=307)
        # A face on a captured video still: link back to the source video, not
        # the hidden frame still (frame and video are indistinguishable here).
        if file_id is not None:
            frow = db.get_file_by_id(file_id)
            if frow is not None:
                cap = manual.get_parent_capture(frow['checksum'])
                if cap:
                    vrow = db.get_file_by_checksum(cap['parent_checksum'])
                    if vrow is not None:
                        file_id = vrow['id']
        est = manual.get_age_estimate_for_face_ref(face_ref)
        age = est['age'] if est is not None and est['age'] is not None else None
        gender = est['gender'] if age is not None else None
        similar = _find_similar_faces_to_ref(face_ref, FACE_SIMILAR_THRESHOLD, limit=40)
        return templates.TemplateResponse(request, 'face.html', {
            'ref': face_ref,
            'file_id': file_id,
            'age': age,
            'gender': gender,
            'similar': similar,
        })

    # ------------------------------------------------------------------
    # Tinder-style face-suggestion card stack (swipe to confirm/reject)
    # ------------------------------------------------------------------

    def compute_face_suggestions(progress=None):
        """Precompute each still-unidentified face's closest known person + score into
        faces.suggested_identity/suggested_score — chunked + vectorized (one matmul per
        chunk against the named-face matrix), so /find_all_faces reads the top matches
        instantly instead of re-scanning ~227k faces on every buffer refill. Only touches
        faces with a NULL score (new ones); db.clear_face_suggestions() first for a full
        refresh after the named set changes. Returns how many were scored; 0 if there are
        no named faces to match against.

        This is the one direction that earns a precompute: "for each unknown face, who
        is it?" is the whole pool against every named face. "Which unknown faces are
        Alice?" is one person wide and is scanned live instead — see
        _next_face_suggestions' identity_filter branch."""
        # The pool must never offer a face manual.db already has a decision for, and
        # this is the one job that walks the whole library: reconcile the handled
        # mirror in bulk here, so a crashed request or an out-of-band manual.db edit
        # can't clog review forever. Every inline writer keeps it truthful meanwhile.
        db.sync_handled(manual.get_promoted_source_ids())
        named = manual.get_named_face_embeddings()
        if not named:
            return 0
        names = [n for n, _ in named]
        named_matrix = np.stack([np.frombuffer(e, dtype=np.float32) for _, e in named])  # K×D
        done = 0
        for face_ids, vecs in db.iter_unsuggested_faces(chunk=5000):
            cand = np.frombuffer(vecs, dtype=np.float32).reshape(len(face_ids), -1)  # N×D
            # Offline batch scan: run the N×K matmul on the GPU when available (both
            # operands uploaded per chunk, amortized over the whole run), else CPU BLAS.
            scores = gpu_search.gemm(cand, named_matrix.T)
            if scores is None:
                scores = cand @ named_matrix.T  # one BLAS matmul, not a Python loop
            best = scores.argmax(axis=1)
            best_scores = scores[np.arange(len(face_ids)), best]
            db.set_face_suggestions([(names[int(best[i])], float(best_scores[i]), face_ids[i])
                                     for i in range(len(face_ids))])
            done += len(face_ids)
            if progress:
                progress(done)
        return done

    # A candidate whose face matches somebody ELSE this much better is a question with
    # a wrong answer ("is this Alice? 0.50" on a face that matches Bob at 0.74), so it
    # is hidden rather than asked. Small on purpose: a near-tie is a real judgement
    # call and still worth showing.
    RIVAL_MARGIN = 0.02

    def _score_cards_against_named(cards):
        """(pairs, identities): every card with a usable embedding paired with its row
        of cosine scores against EVERY named reference face, plus the identity behind
        each column (manual.get_named_face_matrix is cached and write-invalidated, so
        this costs no SQL on the hot path).

        One matmul for the whole buffer — tens of faces by R references — which is the
        reason the rival warning and the candidate lists can be live AND exact: they
        are only ever asked about the handful of cards actually being shown, never
        about the library. A card whose blob is missing or came from another model is
        simply absent from `pairs`; ([], []) when nobody is named yet."""
        identities, matrix = manual.get_named_face_matrix()
        if not cards or not identities or matrix.size == 0:
            return [], []
        blobs = db.get_embeddings_for_faces([c['face_id'] for c in cards])
        usable = [c for c in cards
                  if len(blobs.get(c['face_id'], b'')) == matrix.shape[1] * 4]
        if not usable:
            return [], []
        cand = np.frombuffer(b''.join(blobs[c['face_id']] for c in usable),
                             dtype=np.float32).reshape(len(usable), matrix.shape[1])
        return list(zip(usable, cand @ matrix.T)), identities

    def _rank_identities(scores, identities, limit, floor=CANDIDATE_FLOOR):
        """The best `limit` DISTINCT people for one face's row of per-reference-face
        scores, as [(name, score), ...] best first. A person owns many reference
        faces, so the same name recurs down the sorted row and only its first (best)
        hit counts. The walk stops at `floor`, which also bounds it: everything past
        the first sub-floor entry is sub-floor too."""
        ranked, seen = [], set()
        for j in np.argsort(-scores):
            score = float(scores[j])
            if score < floor:
                break
            name = identities[j]
            if name in seen:
                continue
            seen.add(name)
            ranked.append((name, round(score, 3)))
            if len(ranked) >= limit:
                break
        return ranked

    def _attach_rivals(cards):
        """Fill each card's `rival`/`rival_score`: the best-scoring identity OTHER than
        the one being offered, or None when nobody else comes near (CANDIDATE_FLOOR).
        Computed exactly, right here, for just these cards — so the warning works on a
        library whose suggestions have never been computed at all."""
        for card in cards:
            card['rival'], card['rival_score'] = None, None
        pairs, identities = _score_cards_against_named(cards)
        if not pairs:
            return cards
        names = np.asarray(identities)
        for card, row in pairs:
            others = names != card['identity']
            if not others.any():
                continue
            j = int(np.argmax(np.where(others, row, -np.inf)))
            best = float(row[j])
            if best >= CANDIDATE_FLOOR:
                card['rival'], card['rival_score'] = str(names[j]), round(best, 3)
        return cards

    def _next_face_suggestions(count, exclude_refs, bias_identity=None, bias=None,
                                identity_filter=None, avoid_existing=True, hide_rivals=True):
        """Up to `count` review cards that clear SUGGEST_THRESHOLD, best score first.

        The two modes ask genuinely different questions and are answered differently.
        `identity_filter` asks "which unknown faces are Alice?" — one person's own
        confirmed embeddings against the unpromoted pool — and is scanned LIVE on
        every refill, because one person is a few tens of vectors wide and needs
        nothing precomputed. Without it the stream is the global "closest known person
        per still-unnamed face" pool, which IS the pool against everybody, and reads
        the precomputed suggested_identity/suggested_score (see
        compute_face_suggestions).

        `exclude_refs` filters out faces already sitting in the client's buffer (not
        yet swiped) so a refill never hands back a duplicate card. `bias_identity`/
        `bias` optionally reorder the result: after a same-face confirm we want more of
        that same person surfaced next; after a reject we want that identity pushed to
        the back rather than immediately re-suggested — a simple sort tweak, not a new
        ranking model. In `identity_filter` mode every card already carries that one
        identity, which makes the reorder naturally inert (the partition has nothing to
        partition against); that's expected, so callers in that mode don't bother
        passing bias params.

        `avoid_existing` (default True — a UI toggle, on by default): faces whose photo
        already has at least one identified person are deprioritized (see
        _deprioritize_files_with_named_face) rather than excluded, so already-covered
        photos don't crowd out fresh ones but can still surface if nothing else clears
        the threshold. `hide_rivals` (default True) drops cards whose face matches
        somebody else better by RIVAL_MARGIN."""
        cards = []
        # `rotation` is always 0 on these: a manual quarter-turn only exists once a
        # face has been named, which is exactly when it leaves this pool.
        if identity_filter is not None:
            ref_embeddings = manual.get_embeddings_for_identity(identity_filter)
            if not ref_embeddings:
                return []
            matrix = np.stack([np.frombuffer(e, dtype=np.float32) for e in ref_embeddings])
            # Faces a human said are NOT this person (per-identity face negative, written by the person cleanup) must never be
            # re-offered as them, no matter how well they score.
            negated = manual.get_negated_face_ids_for_identity(identity_filter)
            for face_id_, file_id_, _path, _bbox, emb_bytes in _unpromoted_auto_faces(limit=None):
                ref = f"auto:{face_id_}"
                if ref in exclude_refs or not emb_bytes or face_id_ in negated:
                    continue
                vec = np.frombuffer(emb_bytes, dtype=np.float32)
                score = float(matrix.dot(vec).max())
                if score >= SUGGEST_THRESHOLD:
                    cards.append({'ref': ref, 'face_id': face_id_, 'file_id': file_id_,
                                  'identity': identity_filter, 'score': round(score, 3),
                                  'rotation': 0})
            cards.sort(key=lambda c: -c['score'])
        else:
            # A generous slice: the exclude set is everything the client already holds
            # and is filtered here rather than in SQL, so the query has to over-fetch
            # past it. Rows arrive score-descending and already exclude faces manual.db
            # has a decision for (faces.handled) — dropping those in Python AFTER the
            # LIMIT is what used to filter this pool to permanently empty.
            fetch = min(5000, max(count * 20, len(exclude_refs) + count + 100))
            for face_id_, file_id_, _path, _bbox, sug_identity, sug_score in \
                    db.get_suggested_unidentified_faces(SUGGEST_THRESHOLD, fetch):
                ref = f"auto:{face_id_}"
                if ref in exclude_refs or not sug_identity:
                    continue
                cards.append({'ref': ref, 'face_id': face_id_, 'file_id': file_id_,
                              'identity': sug_identity, 'score': round(float(sug_score), 3),
                              'rotation': 0})

        # Order first (both of these are pure reordering and need no rival scores),
        # THEN buy rivals only for the cards near the front. Attaching them to the
        # whole over-fetched slice would put a 5000-face matmul on every refill —
        # the same "compare everything with everyone" mistake, one layer up.
        if avoid_existing:
            cards = _deprioritize_files_with_named_face(cards, 'file_id')
        cards = bias_reorder(cards, key_fn=lambda c: c['identity'],
                             bias_key=bias_identity, bias_action=bias)
        kept, cursor, block = [], 0, max(count * 3, 30)
        while len(kept) < count and cursor < len(cards):
            window = cards[cursor:cursor + block]
            cursor += len(window)
            _attach_rivals(window)
            if hide_rivals:
                window = [c for c in window
                          if c['rival_score'] is None
                          or c['rival_score'] < c['score'] + RIVAL_MARGIN]
            kept.extend(window)
        return _attach_file_meta(_collapse_face_cards_to_video(kept[:count]))

    @app.get('/swipe')
    def swipe_page_redirect():
        """/faces absorbed the face-swipe stack — redirect old bookmarks/links
        rather than 404ing them."""
        return RedirectResponse(url='/faces')

    @app.post('/api/face-suggestions/next')
    def api_next_face_suggestions(body: SwipeExcludeBody, count: int = 10, bias_identity: str = '', bias: str = '',
                                   identity: str = '', avoid_existing: bool = True, hide_rivals: bool = True):
        """Feeds the swipe-card stack's background buffer. `body.exclude` is the
        full list of face refs the client already holds (queued or just-decided)
        so a refill never repeats a card still in flight client-side. `identity`
        (distinct from `bias_identity`) scopes the stream to one person's own
        confirmed faces, for the person-search page's swipe stack. `hide_rivals`
        is the "don't ask me about faces that match someone else better" toggle."""
        exclude_refs = set(body.exclude)
        cards = _next_face_suggestions(
            count, exclude_refs, bias_identity or None, bias or None,
            identity_filter=identity or None, avoid_existing=avoid_existing,
            hide_rivals=hide_rivals)
        # Only the GLOBAL pool may kick a precompute: the person-scoped stream scans
        # the library against that one person itself, so an empty answer there means
        # empty, and a library-wide pass would not add a single card to it.
        return {'cards': cards, 'scoring': _suggest_state(not cards, start=not identity)}

    def _start_face_suggestions(full=False):
        """Kick the background precompute. Returns False when one is already going, so
        callers never stack two library-wide passes on top of each other."""
        if face_suggest_job['running']:
            return False
        face_suggest_job.update(running=True, done=0, total=0, error=None, scored=0)

        def _run():
            try:
                if full:
                    db.clear_face_suggestions()
                face_suggest_job['total'] = db.count_unsuggested_faces()
                face_suggest_job['scored'] = compute_face_suggestions(
                    progress=lambda d: face_suggest_job.__setitem__('done', d))
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                face_suggest_job['error'] = compute.job_error_text(exc)
            finally:
                face_suggest_job['running'] = False

        _spawn_job(_run)
        return True

    def _suggest_state(empty_result, start=True):
        """The `scoring` block a stream response carries — and, for the global pool,
        the thing that fixes an emptiness that is only staleness.

        The global pool IS the precompute, so a face that has never been scored is
        invisible to it and an uncomputed pool looks exactly like an exhausted one in
        SQL. Reporting `pending` (live, and independent of any job — done/total are
        zero again after a restart) is what tells those two apart; starting a run is
        what resolves it. Gated on an EMPTY result: naming somebody leaves faces
        pending on every single refill, and kicking a library-wide pass each time
        would thrash while the buffer is still serving good cards."""
        pending = db.count_unsuggested_faces()
        if start and empty_result and pending and not face_suggest_job['running']:
            _start_face_suggestions()
        return {
            'running': face_suggest_job['running'],
            'pending': pending,
            'done': face_suggest_job['done'],
            'total': face_suggest_job['total'],
            'error': face_suggest_job['error'],
        }

    # ------------------------------------------------------------------
    # Face group review (/find_all_faces): biggest groups of mutually similar,
    # still-unnamed faces -> approve (name them all), reject (dismiss, remembered)
    # or drop single faces client-side first. Grouping itself: face_clusters.py.
    # ------------------------------------------------------------------

    FACE_GROUP_DEFAULT_THRESHOLD = 0.55
    FACE_GROUP_DEFAULT_MIN_SIZE = 3
    # Backstop only (payload/DOM size), not a product limit: a group is served whole unless it
    # exceeds this. The page lazy-loads crops, so thousands are fine.
    FACE_GROUP_MAX_FACES = 5000         # faces per /next response (and per approve round)
    FACE_GROUP_REJECT_OVERLAP = 0.5     # a recomputed group is hidden when this share was rejected
    FACE_GROUP_CACHE_KEEP = 3           # thresholds kept in memory

    # GPU ONLY (face_clusters.find_face_groups raises GpuUnavailableError on cpu/no torch;
    # the text lands in `error`). Runs in THIS (web) process through compute.torch_device():
    # the torch-free bigboy worker cannot host it. `device` reports where it ran/will run.
    # Cost (N faces, D=512): host RAM ~N*D*4 once while loading (1M -> 2 GiB) then the matrix
    # lives in VRAM only for the job (same size, freed at the end; tiles <= 1.3 GiB); GPU time
    # ~N^2*D flops (1M -> 5e14, tens of seconds on a B70). The per-group `next` work below is
    # one K x D matvec (K = named faces), never O(N^2).
    face_group_job = {'running': False, 'done': 0, 'total': 0, 'error': None,
                      'cancel_requested': False, 'threshold': None, 'min_size': None,
                      'cancelled': False, 'device': None}
    # round(threshold, 3) -> {'threshold','min_size','computed_at','ver','groups': {id: g},
    # 'order': [ids biggest first]}. A group g: {id, face_ids, scores, centroid,
    # dead, dismissed}; face_ids/scores shrink in place as faces get decided elsewhere.
    face_group_cache = {}
    face_group_state = {'next_id': 1, 'last_key': None}
    face_group_lock = threading.RLock()

    def _fg_clamp(threshold):
        return round(max(0.3, min(0.95, float(threshold))), 3)

    def _fg_versions():
        return (db._face_ver, manual._face_ver)

    def _fg_load_matrix(candidates, should_stop, progress):
        """(ids, N×D float32 unit rows) for the candidate faces, streamed from SQL in
        blocks straight into one preallocated matrix (no list-of-blobs doubling)."""
        n = len(candidates)
        mat, dim, k, ids = None, None, 0, []
        for start in range(0, n, 4000):
            if should_stop():
                raise face_clusters.GroupSearchCancelled()
            block = [c[0] for c in candidates[start:start + 4000]]
            blobs = db.get_embeddings_for_faces(block)
            for fid in block:
                blob = blobs.get(fid)
                if not blob or len(blob) % 4:
                    continue
                if dim is None:
                    dim = len(blob) // 4
                    mat = np.empty((n, dim), dtype=np.float32)
                elif len(blob) != dim * 4:
                    continue          # another model's vector: cannot be compared
                mat[k] = np.frombuffer(blob, dtype=np.float32)
                ids.append(fid)
                k += 1
            progress(start + len(block))
        if mat is None:
            return [], np.empty((0, 0), dtype=np.float32)
        mat = mat[:k]
        norms = np.linalg.norm(mat, axis=1)
        keep = norms > 0
        if not keep.all():
            mat, ids = mat[keep], [i for i, ok in zip(ids, keep) if ok]
            norms = norms[keep]
        mat /= norms[:, None]
        return ids, mat

    def _fg_run(threshold, min_size):
        job = face_group_job
        try:
            # Same reconcile the old full-library scoring did: the pool must never
            # contain a face manual.db already decided.
            # Fail fast (before streaming N embeddings out of SQL) when there is no GPU.
            job['device'] = face_clusters.resolve_device()
            db.sync_handled(manual.get_promoted_source_ids())
            ver = _fg_versions()
            trashed = _trashed_file_ids()
            candidates = [c for c in db.list_face_group_candidates(
                min_det=FACE_GROUP_MIN_DET, min_face_px=FACE_GROUP_MIN_FACE_PX)
                if c[1] not in trashed]
            job['total'] = len(candidates)
            stop = _cancel_check(job)
            ids, mat = _fg_load_matrix(candidates, stop,
                                       lambda d: job.__setitem__('done', d))
            job['done'] = 0
            job['total'] = 1

            def _progress(done, total):
                job['done'], job['total'] = done, total

            found = face_clusters.find_face_groups(
                ids, mat, threshold=threshold, min_size=min_size,
                progress=_progress, should_stop=stop)
            del mat
            with face_group_lock:
                groups, order = {}, []
                for g in found:
                    gid = face_group_state['next_id']
                    face_group_state['next_id'] += 1
                    groups[gid] = {'id': gid, 'face_ids': g['face_ids'], 'scores': g['scores'],
                                   'centroid': g['centroid'], 'dead': False, 'dismissed': False}
                    order.append(gid)
                face_group_cache[threshold] = {
                    'threshold': threshold, 'min_size': min_size, 'computed_at': time.time(),
                    'ver': ver, 'groups': groups, 'order': order}
                face_group_state['last_key'] = threshold
                while len(face_group_cache) > FACE_GROUP_CACHE_KEEP:
                    oldest = min((k for k in face_group_cache if k != threshold),
                                 key=lambda k: face_group_cache[k]['computed_at'])
                    del face_group_cache[oldest]
        except face_clusters.GroupSearchCancelled:
            job['cancelled'] = True
        except face_clusters.GpuUnavailableError as exc:
            job['error'] = str(exc)          # clear "needs a GPU" text, no CPU fallback
        except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
            job['error'] = compute.job_error_text(exc)
        finally:
            job['running'] = False

    @app.post('/api/face-groups/compute')
    @app.post('/api/face-groups/compute/start')
    def api_face_groups_compute(threshold: float = FACE_GROUP_DEFAULT_THRESHOLD,
                                min_size: int = FACE_GROUP_DEFAULT_MIN_SIZE, force: bool = False):
        """Start (in the background) the search for groups of similar unnamed faces.
        No-op ({started: false}) while one is running, or when this threshold + min_size
        is already cached and `force` is off. Also the bulk queue's start endpoint."""
        threshold = _fg_clamp(threshold)
        min_size = max(2, min(50, int(min_size)))
        with face_group_lock:
            if face_group_job['running']:
                return {'started': False, 'message': 'Face group search already running.'}
            cached = face_group_cache.get(threshold)
            if cached is not None and cached['min_size'] == min_size and not force:
                return {'started': False, 'message': 'Already computed for this threshold.'}
            face_group_job.update(running=True, done=0, total=0, error=None, cancelled=False,
                                  cancel_requested=False, device=None, threshold=threshold, min_size=min_size)
        _spawn_job(lambda: _fg_run(threshold, min_size))
        return {'started': True}

    def _fg_entry(threshold=None):
        key = _fg_clamp(threshold) if threshold is not None else face_group_state['last_key']
        return face_group_cache.get(key) if key is not None else None

    @app.get('/api/face-groups/status')
    @app.get('/api/face-groups/compute/status')
    def api_face_groups_status(threshold: Optional[float] = None):
        """Job progress + a summary of the cached result for `threshold` (default: the
        last one computed/started). `stale`: nothing cached for it, or faces were
        named/detected elsewhere since (the groups are then still served, filtered live)."""
        job = face_group_job
        with face_group_lock:
            key = _fg_clamp(threshold) if threshold is not None else (
                job['threshold'] if job['threshold'] is not None else face_group_state['last_key'])
            entry = face_group_cache.get(key) if key is not None else None
            alive = [g for g in entry['groups'].values()
                     if not g['dead'] and not g['dismissed']] if entry else []
            return {
                'running': job['running'], 'done': job['done'], 'total': job['total'],
                'error': job['error'], 'cancelled': job['cancelled'], 'threshold': key,
                'device': job['device'], 'groups': len(alive),
                'faces_in_groups': sum(len(g['face_ids']) for g in alive),
                'computed_at': entry['computed_at'] if entry else None,
                'stale': entry is None or entry['ver'] != _fg_versions(),
            }

    def _fg_live_members(g, entry, rejected, trashed):
        """Re-validate a cached group against the DB (faces named/decided/trashed since
        the compute). Shrinks g in place; returns False when it is no longer a group
        (dead, dismissed, or mostly in a previously rejected group)."""
        if g['dead'] or g['dismissed']:
            return False
        if rejected:
            hit = sum(1 for f in g['face_ids'] if f in rejected)
            if hit >= FACE_GROUP_REJECT_OVERLAP * len(g['face_ids']):
                g['dismissed'] = True
                return False
        open_faces = db.filter_open_faces(g['face_ids'])
        keep = [i for i, f in enumerate(g['face_ids'])
                if f in open_faces and open_faces[f] not in trashed]
        if len(keep) != len(g['face_ids']):
            g['face_ids'] = [g['face_ids'][i] for i in keep]
            g['scores'] = [g['scores'][i] for i in keep]
        if len(g['face_ids']) < entry['min_size']:
            g['dead'] = True
            return False
        return True

    def _fg_suggestion(centroid):
        """Best known person for the group's centroid (max over their reference faces),
        or None when nobody is named / nothing clears SUGGEST_THRESHOLD."""
        identities, matrix = manual.get_named_face_matrix()
        if not identities or matrix.size == 0 or matrix.shape[1] != centroid.shape[0]:
            return None
        scores = manual.score_named_faces(centroid)
        j = int(np.argmax(scores))
        if float(scores[j]) < SUGGEST_THRESHOLD:
            return None
        return {'name': identities[j], 'score': round(float(scores[j]), 3)}

    FACE_NEAR_NAMED_RANGE = (0.2, 0.9)

    def _fg_near_named_scores(entry):
        """{group id: best cosine of the group's centroid to ANY named face}, cached on
        the entry and keyed by manual._face_ver (the named-face matrix version), so it
        is rebuilt only after a name was added/removed/changed. One chunked G x D @ D x K
        matmul over all groups (never per face, never O(N^2)); the comparison against the
        user's near_named threshold happens at request time, so changing it is free.
        Groups whose centroid dimension differs from the named matrix score 0."""
        ver = manual._face_ver
        cached = entry.get('nn')
        if cached is not None and cached[0] == ver:
            return cached[1]
        identities, matrix = manual.get_named_face_matrix()
        out = {}
        gids = [gid for gid, g in entry['groups'].items() if not g['dead'] and not g['dismissed']]
        if not identities or matrix.size == 0:
            out = {gid: 0.0 for gid in gids}
        else:
            dim = matrix.shape[1]
            ok = [gid for gid in gids if entry['groups'][gid]['centroid'].shape[0] == dim]
            out = {gid: 0.0 for gid in gids}
            step = max(1, min(256, 20_000_000 // max(1, matrix.shape[0])))
            for i in range(0, len(ok), step):
                part = ok[i:i + step]
                cents = np.stack([np.asarray(entry['groups'][gid]['centroid'], dtype=np.float32)
                                  for gid in part])
                best = (cents @ matrix.T).max(axis=1)
                for gid, b in zip(part, best):
                    out[gid] = float(b)
        entry['nn'] = (ver, out)
        return out

    @app.get('/api/face-groups/next')
    def api_face_groups_next(threshold: float = FACE_GROUP_DEFAULT_THRESHOLD, skip: int = 0,
                             include_approved: bool = False,
                             near_named: float = SUGGEST_THRESHOLD):
        """The biggest remaining group (after `skip` valid ones), or {group: null}.
        Faces named/decided since the compute are dropped live; a group that falls under
        min_size disappears. Counts for groups AFTER the returned one come from the cache
        (minus approvals/rejections made through this API); they are re-validated when
        reached.

        include_approved=false (default) hides every group whose centroid is >= `near_named`
        (default SUGGEST_THRESHOLD, clamped 0.2-0.9) similar to ANY named face: those look
        like people already in the library. The filter is group-level only (a per-face
        drop would silently reshuffle the faces of a group the user is judging as a unit).
        `skip` indexes the FILTERED sequence, and remaining_groups/remaining_faces count
        only the groups that pass; `near_named_hidden` is how many alive groups were hidden.
        include_approved=true behaves as before (near_named_hidden is 0)."""
        skip = max(0, int(skip))
        lo, hi = FACE_NEAR_NAMED_RANGE
        near_named = max(lo, min(hi, float(near_named)))
        with face_group_lock:
            entry = face_group_cache.get(_fg_clamp(threshold))
            computing = bool(face_group_job['running'])
            if entry is None:
                return {'group': None, 'remaining_groups': 0, 'remaining_faces': 0,
                        'near_named_hidden': 0, 'computing': computing}
            rejected = manual.get_face_group_rejected_ids()
            trashed = _trashed_file_ids()
            nn = None if include_approved else _fg_near_named_scores(entry)

            def hidden(g):
                return nn is not None and nn.get(g['id'], 0.0) >= near_named

            chosen, skipped = None, 0
            for gid in entry['order']:
                g = entry['groups'][gid]
                if not _fg_live_members(g, entry, rejected, trashed):
                    continue
                if hidden(g):
                    continue
                if skipped < skip:
                    skipped += 1
                    continue
                chosen = g
                break
            # remaining_* = every alive visible group (chosen and skipped included); the
            # ones after the chosen group are cache-sized until reached and re-validated.
            alive = [g for g in entry['groups'].values() if not g['dead'] and not g['dismissed']]
            shown_groups = [g for g in alive if not hidden(g)]
            remaining = {'remaining_groups': len(shown_groups),
                         'remaining_faces': sum(len(g['face_ids']) for g in shown_groups),
                         'near_named_hidden': len(alive) - len(shown_groups),
                         'computing': computing}
            if chosen is None:
                return {'group': None, **remaining}
            shown = list(zip(chosen['face_ids'], chosen['scores']))[:FACE_GROUP_MAX_FACES]
            size = len(chosen['face_ids'])
            open_faces = db.filter_open_faces([f for f, _ in shown])
            cards = [{'ref': 'auto:%d' % f, 'face_id': f, 'file_id': open_faces[f],
                      'score': round(float(sc), 3)} for f, sc in shown if f in open_faces]
            _collapse_face_cards_to_video(cards)   # a frame's face belongs to its video
            return {
                'group': {'id': chosen['id'], 'size': size, 'faces': cards,
                          'truncated': size > len(cards),
                          'suggested': _fg_suggestion(chosen['centroid']),
                          'default_name': _fg_default_name()},
                **remaining,
            }

    def _fg_default_name():
        """Prefill for the name box: the shared placeholder generator's next free
        'Unnamed N', so an unnamed new group is saved under a placeholder that can be
        renamed later. This is only a prefill; approve re-checks it (see approve)."""
        return manual.generate_placeholder_identity_name()

    def _fg_find(group_id):
        for entry in face_group_cache.values():
            g = entry['groups'].get(group_id)
            if g is not None:
                return g, entry
        raise HTTPException(status_code=404, detail='Unknown face group (recomputed or expired)')

    def _fg_valid_ids(values):
        if not isinstance(values, list) or len(values) > 100000:
            raise HTTPException(status_code=400, detail='face_ids must be a list of face ids')
        out = []
        for v in values:
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise HTTPException(status_code=400, detail='face_ids must be positive integers')
            out.append(v)
        return list(dict.fromkeys(out))

    @app.post('/api/face-groups/{group_id}/approve')
    def api_face_group_approve(group_id: int, body: FaceGroupApproveBody):
        """Name every listed face of a group `name` at trust 1 (identity set, NOT a match
        reference: only anchored/hand-set faces are references once a person has any; a
        person with no anchors is still matched from all its faces) through _confirm_auto_face — the same path the bulk confirm uses, so
        the handled mirror, named-face caches and the video credit for captured stills
        all stay consistent. A new name creates the person. The first
        FACE_GROUP_MAX_FACES faces the user was shown leave the group whether approved
        or removed (removed ones simply stay unnamed); only faces beyond that cap remain
        as the rest of the group."""
        name = (body.name or '').strip()
        if not name or len(name) > 200 or any(ord(ch) < 32 for ch in name) or name.startswith('__'):
            raise HTTPException(status_code=400, detail='A valid person name is required')
        wanted = _fg_valid_ids(body.face_ids)
        with face_group_lock:
            g, entry = _fg_find(group_id)
            if g['dead'] or g['dismissed']:
                raise HTTPException(status_code=404, detail='Unknown face group (already handled)')
            was_fresh = entry['ver'] == _fg_versions()
            _fg_live_members(g, entry, set(), _trashed_file_ids())
            members = set(g['face_ids'])
            served = set(g['face_ids'][:FACE_GROUP_MAX_FACES])
            name = manual.resolve_identity_name(name)
            # The prefill was computed when this group was served. If another group was
            # approved since (back-to-back or concurrent auto-approve), the same placeholder
            # may now belong to a different person: never merge into it, mint a fresh one.
            # face_group_lock (held for the whole approve) serialises this check, the
            # allocation and the writes below against every other approve/reject.
            if (body.auto and is_placeholder_identity_name(name)
                    and name in {row[0] for row in manual.get_all_identities()}):
                name = manual.generate_placeholder_identity_name()
            approved = skipped = 0
            open_faces = db.filter_open_faces([f for f in wanted if f in members])
            for fid in wanted:
                if fid not in members or fid not in open_faces:
                    skipped += 1
                    continue
                new_id = _confirm_auto_face(fid, name, trust=1)   # names the face; never a reference by itself
                if new_id is not None and body.anchor_face_id == fid:
                    try:
                        manual.set_face_anchor(new_id, True)   # same path as the /photo padlock
                    except ValueError:
                        pass
                if new_id is None:
                    skipped += 1
                    continue
                approved += 1
                row = manual.get_face(new_id)
                if row is not None:
                    _link_body_for_named_face(row['checksum'], name,
                                              [row['x1'], row['y1'], row['x2'], row['y2']])
            drop = served | set(wanted)
            keep = [i for i, f in enumerate(g['face_ids']) if f not in drop]
            g['face_ids'] = [g['face_ids'][i] for i in keep]
            g['scores'] = [g['scores'][i] for i in keep]
            if len(g['face_ids']) < entry['min_size']:
                g['dead'] = True
            if was_fresh:
                entry['ver'] = _fg_versions()   # our own writes are not "the library changed"
            return {'approved': approved, 'skipped': skipped, 'name': name}

    @app.post('/api/face-groups/{group_id}/reject')
    def api_face_group_reject(group_id: int, body: FaceGroupRejectBody):
        """Dismiss a group as 'not one person'. Remembered in manual.db: every face of the
        group (plus any extra ids listed) counts as rejected-as-a-unit, so a recompute
        that yields mostly the same faces stays hidden. The faces themselves stay unnamed."""
        extra = _fg_valid_ids(body.face_ids)
        with face_group_lock:
            g, _entry = _fg_find(group_id)
            ids = list(dict.fromkeys(list(g['face_ids']) + extra))
            manual.add_face_group_rejection(ids, uuid.uuid4().hex[:12])
            g['dismissed'] = True
            return {'rejected': len(ids)}

    def _renormalize_faces():
        """Body of the re-normalization backfill: re-run in-plane rotation
        normalization over faces that were detected before the current pipeline
        existed. Rows arrive grouped so every face of a file is in one chunk; this
        loads each source image exactly once and writes back only what moved."""
        detector = _get_face_detector()
        # Without PCN, normalization is a no-op: every face would come back unchanged
        # and get stamped as normalized while nothing was repaired. Remote detectors
        # don't expose this — the worker's normalize_faces raises instead, which the
        # WorkerError carve-out below turns into the same abort.
        pcn_available = getattr(detector, 'pcn_available', None)
        if callable(pcn_available) and not pcn_available():
            raise RuntimeError(
                'PCN rotation detector is unavailable (it failed to load — see the server '
                'log), so faces cannot be re-normalized. No rows were modified.')
        refreshed_refs = 0
        consecutive_unexpected = 0
        for chunk in db.iter_unnormalized_faces(chunk=200):
            if renormalize_job.get('cancel_requested'):
                break
            # Hard rule: a face set by hand (manual.db trust 3) is never altered by a
            # background job. Those rows are stamped done WITHOUT being examined or
            # rewritten (neither the media.db vector nor the promoted manual.db
            # reference row), and counted so the operator can see it.
            hand_set = manual.get_trusted_source_ids([r[0] for r in chunk])
            if hand_set:
                mine = [r[0] for r in chunk if r[0] in hand_set]
                db.bump_face_norm_version(mine, FACE_NORM_VERSION)
                renormalize_job['skipped_manual'] += len(mine)
                renormalize_job['done'] += len(mine)
                chunk = [r for r in chunk if r[0] not in hand_set]
            by_file = {}
            for row in chunk:
                by_file.setdefault(row[1], []).append(row)
            for file_id, group in by_file.items():
                if renormalize_job.get('cancel_requested'):
                    break
                face_ids = [r[0] for r in group]
                rel_path = group[0][2]
                abs_path = _live_abs_path(file_id, rel_path)
                img = cv2.imread(abs_path) if abs_path else None
                if img is None:
                    # Unreadable source: advance the version anyway, or the job re-picks
                    # these rows on every run and never reaches the faces it CAN fix.
                    db.bump_face_norm_version(face_ids, FACE_NORM_VERSION)
                    renormalize_job['done'] += len(group)
                    continue
                try:
                    faces = [{'bbox': json.loads(r[3]),
                              'embedding': np.frombuffer(r[4], dtype=np.float32),
                              'det_score': float(r[5] or 0.0),
                              'angle': float(r[6] or 0.0)} for r in group]
                    normalized = detector.normalize_faces(img, faces)
                except (worker_client.WorkerError, worker_client.WorkerUnavailable) as exc:
                    # Infrastructure, not data: a worker that is unreachable — or too old
                    # to know the normalize_faces op at all — fails EVERY group. Skipping
                    # each one would stamp the whole library as normalized while repairing
                    # nothing, and the job would report success with 0 changes. Abort
                    # instead, stamping nothing, so the run can be retried after the
                    # worker is redeployed.
                    if refreshed_refs:
                        db.clear_face_suggestions()  # see the end of this function
                    raise RuntimeError(
                        'face worker cannot normalize faces (%s). Redeploy the worker with '
                        'this version — no rows were modified.' % exc) from exc
                except Exception as exc:  # hook-allow: broad — classified below; unknown errors don't stamp
                    if _is_renorm_data_error(exc):
                        # Per-image data failure (undecodable region, bad stored bbox):
                        # skip this one file and advance it, or the job re-picks it
                        # forever and never reaches the faces it can fix.
                        errors.log(rel_path, f'renormalize-faces: {exc}')
                        db.bump_face_norm_version(face_ids, FACE_NORM_VERSION)
                        renormalize_job['done'] += len(group)
                        consecutive_unexpected = 0
                        continue
                    # Anything else (GPU/runtime error, OOM, a bug) says nothing about
                    # this file: log it and leave the faces un-stamped for a retry. A
                    # run of these means the pipeline itself is broken — abort.
                    traceback.print_exc()
                    errors.log(rel_path, f'renormalize-faces: unexpected {type(exc).__name__}: '
                                         f'{exc} (not stamped; will retry)')
                    renormalize_job['done'] += len(group)
                    consecutive_unexpected += 1
                    if consecutive_unexpected >= MAX_CONSECUTIVE_FAILURES:
                        if refreshed_refs:
                            db.clear_face_suggestions()  # see the end of this function
                        raise RuntimeError(
                            f'Aborted: {consecutive_unexpected} images in a row failed with '
                            f'unexpected errors (last: {type(exc).__name__}: {exc}). Those '
                            'faces were not stamped and will be retried — see errors.log.'
                        ) from exc
                    continue
                consecutive_unexpected = 0

                updates, changed_ids, unchanged_ids, new_blobs = [], [], [], {}
                for row, face in zip(group, normalized):
                    blob = np.asarray(face['embedding'], dtype=np.float32).tobytes()
                    angle = float(face.get('angle', 0.0) or 0.0)
                    if blob == row[4] and abs(angle - float(row[6] or 0.0)) < 1e-6:
                        unchanged_ids.append(row[0])
                        continue
                    updates.append((blob, angle, FACE_NORM_VERSION, row[0]))
                    changed_ids.append(row[0])
                    new_blobs[row[0]] = blob
                if updates:
                    db.update_face_normalization(updates)
                    db.clear_face_suggestions_for(changed_ids)
                    # An already-promoted face IS a named reference vector: leaving
                    # manual.db holding the old mis-aligned blob would keep poisoning
                    # every future match, which is the whole reason this job exists.
                    for source_id, manual_id in manual.get_manual_ids_by_source(changed_ids).items():
                        manual.update_face_embedding(manual_id, new_blobs[source_id])
                        refreshed_refs += 1
                    renormalize_job['changed'] += len(updates)
                if unchanged_ids:
                    # Monotonic progress: an unchanged face still advances its version,
                    # so a resumed run never redoes work it already proved was clean.
                    db.bump_face_norm_version(unchanged_ids, FACE_NORM_VERSION)
                renormalize_job['done'] += len(group)
        if refreshed_refs:
            # Reference vectors changed, so every stored suggestion was computed
            # against a named matrix that no longer exists. Dropping them all is the
            # only honest answer; the next precompute run fills them back in.
            db.clear_face_suggestions()

    @app.post('/api/faces/renormalize/start')
    def api_renormalize_faces_start(full: bool = False):
        """Re-embed already-detected faces through the current in-plane rotation
        normalization (see FaceDetector.normalize_faces). Nothing else in the app ever
        re-embeds a stored face, so a face detected before the pipeline existed keeps
        its mis-aligned vector forever — and once someone names it, that vector becomes
        a reference vector and poisons everyone's matching. `full=1` re-normalizes even
        faces already stamped at the current version."""
        if renormalize_job['running']:
            return {'started': True}
        if full:
            # Reset the column rather than tracking a cursor: progress IS the column,
            # which is what makes both the normal and the full pass resumable.
            db.bump_face_norm_version(None, 0)
        renormalize_job.update(running=True, done=0, total=db.count_unnormalized_faces(),
                               error=None, changed=0, skipped_manual=0,
                               cancel_requested=False)

        def _run():
            try:
                _renormalize_faces()
            except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
                renormalize_job['error'] = compute.job_error_text(exc)
            finally:
                renormalize_job['running'] = False

        _spawn_job(_run)
        return {'started': True, 'total': renormalize_job['total']}

    @app.get('/api/faces/renormalize/status')
    def api_renormalize_faces_status():
        return {
            'running': renormalize_job['running'],
            'done': renormalize_job['done'],
            'total': renormalize_job['total'],
            'error': renormalize_job['error'],
            'changed': renormalize_job['changed'],
            'skipped_manual': renormalize_job['skipped_manual'],
        }

    def _confirm_auto_face(raw_id, name, trust=3):
        """Core of confirming an auto-detected (media.db) face as `name`: looks up
        its file/bbox/embedding and promotes it into manual.db. Returns the new
        manual-face id, or None if the source auto face no longer exists. Shared
        by the single-face confirm endpoint below and the auto-calibrate-
        threshold feature's bulk-confirm-above-threshold endpoint."""
        cursor = db.conn.cursor()
        cursor.execute('SELECT file_id, bbox, embedding FROM faces WHERE id = ?', (raw_id,))
        src = cursor.fetchone()
        if src is None:
            return None
        src_file = db.get_file_by_id(src['file_id'])
        if src_file is None:
            return None
        bbox = json.loads(src['bbox'])
        new_id = manual.promote_auto_face(raw_id, src_file['checksum'], bbox, src['embedding'], name, None, None,
                                          trust=trust)
        _link_face_match_to_video(src_file['checksum'], name)  # a frame confirm credits the video
        # media.db's faces.handled mirrors "manual.db already has a decision for this
        # face". The review pool filters on it IN SQL (that is the whole point — the old
        # code fetched a page of rows and dropped handled ones in Python AFTER the LIMIT,
        # which is why /find_all_faces filtered itself to empty), so every write that
        # creates or removes a decision has to move the mirror with it instead of waiting
        # for the next rescore's sync_handled.
        db.mark_faces_handled([raw_id])
        return new_id

    def _persist_face_rotation(face_ref, manual_id, rotate):
        """Store the user's chosen 90° orientation on a face and re-embed it at that
        orientation — in BOTH databases. The media.db row is the one every ranking query
        reads, so writing only manual.db (the old behaviour) left a face the user had
        personally straightened being ranked by the detector's scrambled vector, and it
        kept coming back as the same bad suggestion. No-op when the rotation is
        unchanged."""
        rotate = (rotate or 0) % 4
        row = manual.get_face(manual_id)
        if row is None:
            return
        current = (row['rotation'] if 'rotation' in row.keys() else 0) or 0
        if rotate == current:
            return
        emb, angle = _rotated_face_embedding(face_ref, rotate)
        manual.set_face_rotation(manual_id, rotate, emb.tobytes() if emb is not None else None)
        source_id = row['source_face_id'] if 'source_face_id' in row.keys() else None
        if emb is None or not source_id:
            return
        # Same face, auto row: give it the corrected vector plus the resulting in-plane
        # angle so ranking and /face-crop both agree with what the user straightened,
        # then drop its stale suggestion so the next precompute re-suggests it from the
        # good vector. Stamping the current norm_version also keeps the re-normalization
        # backfill from later overwriting a human correction with a machine guess.
        db.update_face_normalization([(emb.tobytes(), angle, FACE_NORM_VERSION, int(source_id))])
        db.clear_face_suggestions_for([int(source_id)])

    @app.post('/api/faces/{face_id}/identity')
    def api_assign_identity(face_id: str, body: IdentityBody):
        # A blank/omitted name confirms "this is a distinct person" without
        # requiring one to be typed — see manual.generate_placeholder_identity_name.
        # A placeholder behaves exactly like a real name everywhere else (rename,
        # suggestion matching, /person/{name}, ...), it's just waiting to be
        # renamed, or not.
        name = (body.name or '').strip() or manual.generate_placeholder_identity_name()
        rotate = (body.rotate or 0) % 4
        trust = 2 if body.via == 'swipe' else 3   # swipe approval = semi-automatic, anything else = by hand
        kind, raw_id = _parse_face_ref(face_id)
        if kind == 'manual':
            row = manual.get_face(raw_id)
            if row is None:
                raise HTTPException(status_code=404, detail='Face not found')
            manual.assign_identity(raw_id, name, trust=trust)
            _persist_face_rotation(face_id, raw_id, rotate)
            _link_face_match_to_video(row['checksum'], name)  # a frame confirm credits the video
            _link_body_for_named_face(row['checksum'], name,
                                      [row['x1'], row['y1'], row['x2'], row['y2']])
            return {'face_id': face_id, 'identity': name}

        new_id = _confirm_auto_face(raw_id, name, trust=trust)
        if new_id is None:
            raise HTTPException(status_code=404, detail='Face not found')
        # The face is now a manual row; persist the chosen orientation on it.
        _persist_face_rotation(f"manual:{new_id}", new_id, rotate)
        new_row = manual.get_face(new_id)
        if new_row is not None:
            _link_body_for_named_face(new_row['checksum'], name,
                                      [new_row['x1'], new_row['y1'], new_row['x2'], new_row['y2']])
        return {'face_id': f"manual:{new_id}", 'identity': name}

    @app.post('/api/faces/{face_id}/reject')
    def api_reject_face(face_id: str):
        """'This is not a face' / 'remove this face'. Kept as a row in manual.db
        (rejected=1) rather than deleted, whether it started out auto-detected or
        hand-drawn — a confirmed rejection is itself useful training signal, and it
        keeps a rejected auto-detection from ever reappearing as 'unidentified'."""
        kind, raw_id = _parse_face_ref(face_id)
        if kind == 'manual':
            row = manual.get_face(raw_id)
            if row is None:
                raise HTTPException(status_code=404, detail='Face not found')
            manual.reject_face(raw_id)
            return {'ok': True}

        cursor = db.conn.cursor()
        cursor.execute('SELECT file_id, bbox, embedding FROM faces WHERE id = ?', (raw_id,))
        src = cursor.fetchone()
        if src is None:
            raise HTTPException(status_code=404, detail='Face not found')
        src_file = db.get_file_by_id(src['file_id'])
        if src_file is None:
            raise HTTPException(status_code=404, detail='File not found')
        bbox = json.loads(src['bbox'])
        manual.reject_auto_face(raw_id, src_file['checksum'], bbox, src['embedding'], None, None)
        # A rejection IS a decision: mirror it so the review pool stops offering this
        # face immediately, not only after the next rescore's sync_handled.
        db.mark_faces_handled([raw_id])
        return {'ok': True}

    @app.post('/api/identities/{name}/confirm-above-threshold')
    def api_confirm_above_threshold(name: str, body: ConfirmAboveThresholdBody):
        """Bulk finish of the auto-calibrate-threshold feature: once the client's
        binary search has settled on a threshold with no observed false
        positives, confirm every remaining unreviewed candidate at or above it
        as `name` in one request, reusing the same _confirm_auto_face path the
        single-face confirm endpoint uses (no separate promotion logic)."""
        threshold = max(0.0, min(1.0, body.threshold))
        data = _find_similar_unknown_faces(name, threshold, limit=None, ascending=False)
        confirmed = 0
        for r in data['results']:
            kind, raw_id = _parse_face_ref(r['ref'])
            if kind == 'auto' and _confirm_auto_face(raw_id, name, trust=2) is not None:  # bulk approval = semi-automatic
                confirmed += 1
        return {'confirmed': confirmed, 'threshold': threshold}

    @app.delete('/api/faces/{face_id}/decision')
    def api_undo_face_decision(face_id: str):
        """Undo a confirm or reject made via the face-suggestion swipe stream —
        hard-deletes the manual.db row so the face returns to fully unhandled,
        rather than reject_face's usual kept-as-hard-negative row. Only
        meaningful for auto-sourced refs (the swipe stream never offers
        already-manual faces)."""
        kind, raw_id = _parse_face_ref(face_id)
        if kind != 'auto':
            raise HTTPException(status_code=400, detail='Only auto-detected faces have a decision to undo')
        manual.delete_face_decision_by_source(raw_id)
        # The decision is gone, so the face belongs back in the review pool. Its
        # stored candidates are still valid (the embedding never changed), so clearing
        # `handled` is all it takes to resurface it.
        db.mark_faces_handled([raw_id], 0)
        return {'ok': True}

    @app.post('/api/faces/{face_id}/favorite')
    def api_set_face_favorite(face_id: str, body: FavoriteBody):
        """Only named/manual faces can be favorited — an auto-detected face has no
        manual.db row to attach the flag to until it's named."""
        kind, raw_id = _parse_face_ref(face_id)
        if kind != 'manual':
            raise HTTPException(status_code=400, detail='Only named faces can be favorited')
        row = manual.get_face(raw_id)
        if row is None:
            raise HTTPException(status_code=404, detail='Face not found')
        count = manual.bump_face_favorite(raw_id, body.delta)
        return {'face_id': face_id, 'count': count}

    @app.post('/api/faces/{face_id}/anchor')
    def api_set_face_anchor(face_id: str, body: AnchorBody):
        """The /photo padlock: pick or un-pick ONE face as an anchor without touching its
        identity or any other face of the same person — exactly the trust state the
        /person/{name}/cleanup anchor picker flips (see ManualDB.set_face_anchor). Only a
        named (manual) face can be anchored; a hand-set anchor that was never "picked"
        through the cleanup page (named directly, favorited, or a profile picture) is
        locked and can be set but not un-set here, same as on the cleanup page."""
        kind, raw_id = _parse_face_ref(face_id)
        if kind != 'manual':
            raise HTTPException(status_code=400, detail='Only named faces can be anchored')
        try:
            res = manual.set_face_anchor(raw_id, body.anchor)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {'face_id': face_id, 'trust': res['trust'], 'is_anchor': res['trust'] >= 3,
                'locked': res['locked'], 'changed': res['changed']}

    @app.post('/api/files/{file_id}/faces')
    def api_add_manual_face(file_id: int, body: ManualFaceBody):
        row = _file_or_404(file_id)
        if len(body.bbox) != 4:
            raise HTTPException(status_code=400, detail='bbox must be [x1,y1,x2,y2]')
        x1, y1, x2, y2 = body.bbox
        if x2 <= x1 or y2 <= y1 or (x2 - x1) < 20 or (y2 - y1) < 20:
            raise HTTPException(status_code=400, detail='Invalid or too-small bbox')

        abs_path = os.path.join(data_root, row['path'])
        if not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='Image file not found on disk')

        img = cv2.imread(abs_path)
        if img is None:
            raise HTTPException(status_code=400, detail='Could not read image')
        img_height, img_width = img.shape[:2]

        result = _get_face_detector().embed_bbox(img, [x1, y1, x2, y2])
        final_bbox = result['bbox'] if result['bbox'] is not None else [x1, y1, x2, y2]
        face_id = manual.add_manual_face(row['checksum'], final_bbox, result['embedding'].tobytes(), img_width, img_height)
        # embed_bbox ran the orientation gate: the vector comes from the face as
        # found upright, and 'angle' (clockwise from upright) says how it sits in the
        # photo. Manual rows keep the nearest quarter-turn as their display
        # `rotation` (k clockwise turns undo an angle of -90*k), so the crop renders
        # the way it was embedded.
        angle = float(result.get('angle') or 0.0)
        quarter_turns = int(round(-angle / 90.0)) % 4
        if quarter_turns:
            manual.set_face_rotation(face_id, quarter_turns)
        return {'id': f"manual:{face_id}", 'bbox': final_bbox, 'det_score': result['det_score'],
                'angle': round(angle, 2)}

    @app.post('/api/files/{file_id}/detect-faces')
    def api_detect_faces(file_id: int, threshold: float = None):
        """Run InsightFace on just this one image (the GUI equivalent of the batch
        `media faces` CLI command), then auto-promote any high-confidence match against
        an existing identity — see manual_db.AUTO_MATCH_THRESHOLD (`threshold` overrides it,
        e.g. upload.sh passes 0.55)."""
        row = _file_or_404(file_id)
        abs_path = os.path.join(data_root, row['path'])
        if not os.path.isfile(abs_path):
            raise HTTPException(status_code=404, detail='Image file not found on disk')

        detector = _get_face_detector()
        # detect_faces is rotation-invariant (PCN recovers faces at any in-plane
        # angle that InsightFace misses) in a single pass, so no orientation sweep here.
        _, faces, error = detector.detect_faces([abs_path])[0]
        if error:
            raise HTTPException(status_code=500, detail=f'Face detection failed: {error}')

        db.insert_faces(file_id, faces, detector.model_id(detector._model_name))

        # Re-detection is idempotent. insert_faces regenerates media.db's face rows
        # with fresh ids, so a face already saved in manual.db (named, hand-drawn, or
        # rejected) now has a stale source_face_id. Match each re-detected box against
        # the existing rows: if the human already handled this face, re-point that row
        # at the new media.db id and leave their decision alone — DON'T auto-promote a
        # second copy (the old duplication bug). Only genuinely new boxes get matched.
        existing = manual.get_all_faces_for_checksum(row['checksum'])
        auto_matched = []
        # insert_faces just replaced every face row with fresh ids, so media.db's
        # handled mirror is all-zero again for this photo; every decision we re-attach
        # or freshly promote below has to re-assert it (see _confirm_auto_face).
        handled_ids = []
        for face_row in db.get_faces_for_file(file_id):
            if face_row['frame_index'] is not None:
                continue  # primary-frame detection only; frame stills are their own flow
            face_db_id = face_row['id']
            bbox = json.loads(face_row['bbox'])
            prior = _match_existing_face(existing, bbox)
            if prior is not None:
                manual.set_face_source_id(prior['id'], face_db_id)  # re-attach, keep decision
                handled_ids.append(face_db_id)
                continue
            emb_bytes = db.get_face_embedding(face_db_id)
            if not emb_bytes:
                continue
            name, score = manual.find_matching_identity(emb_bytes, threshold=threshold)
            if name is None:
                continue
            manual.promote_auto_face(face_db_id, row['checksum'], bbox, emb_bytes, name, None, None,
                                     auto_matched=True)
            _link_face_match_to_video(row['checksum'], name)
            auto_matched.append({'name': name, 'score': round(score, 3)})
            handled_ids.append(face_db_id)

        if handled_ids:
            db.mark_faces_handled(handled_ids)
        # Heal any duplicates an earlier (pre-fix) re-detect already wrote for this photo.
        removed = manual.dedupe_auto_faces_for_checksum(row['checksum'])
        return {'faces_found': len(faces), 'auto_matched': auto_matched, 'deduped': removed}

    # Safety cap on a single "scan all frames" job — a pathologically long GIF
    # shouldn't be able to run forever. This is a deliberate, manual, single-image
    # action (see frames.py / the plan doc), not a batch job, so there's no need to
    # support arbitrarily large animations here. Raised from an initial 300 after
    # hitting a real 692-frame file — still a backstop against a truly pathological
    # (e.g. tens-of-thousands-of-frames) file, not a limit meant to bite on normal
    # library content.
    MAX_SCAN_FRAMES = 3000

    # In-memory progress for running/finished scan-all-frames jobs, keyed by file_id.
    # Ephemeral by design (lost on server restart) — this is UI progress feedback,
    # not data; the actual results are already durably written to the DB per frame
    # as the job runs, same as any other write in this app.
    _frame_scan_jobs = {}

    def _run_frame_scan_job(file_id, checksum, abs_path, frame_count):
        job = _frame_scan_jobs[file_id]
        face_detector = _get_face_detector()
        object_detector = _get_object_detector()
        sig_embedder, dino_embedder = _get_siglip_embedder(), _get_dino_embedder()
        model_objects = object_detector.model_id()

        try:
            for idx in range(1, frame_count):  # frame 0 handled by the normal pipeline
                img = frames.extract_frame(abs_path, idx)
                if img is None:
                    job['frames_processed'] += 1
                    continue
                with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                    img.save(tmp, format='JPEG', quality=90)
                    tmp_path = tmp.name
                try:
                    _, frame_faces, face_error = face_detector.detect_faces([tmp_path])[0]
                    if not face_error:
                        for f in frame_faces:
                            emb_bytes = f['embedding'].tobytes()
                            face_db_id = db.add_manual_face(file_id, f['bbox'], emb_bytes, f['det_score'], frame_index=idx)
                            job['faces_found'] += 1
                            name, score = manual.find_matching_identity(emb_bytes)
                            if name is not None:
                                manual.promote_auto_face(
                                    face_db_id, checksum, f['bbox'], emb_bytes, name, None, None, frame_index=idx,
                                    auto_matched=True
                                )
                                # Keep media.db's handled mirror in step with the new
                                # decision (see _confirm_auto_face).
                                db.mark_faces_handled([face_db_id])
                                job['auto_matched'].append({'name': name, 'score': round(score, 3), 'frame_index': idx})

                    _, frame_detections, det_error = object_detector.detect_images([tmp_path])[0]
                    if not det_error:
                        db.insert_detections(file_id, frame_detections, model_objects, frame_index=idx)
                        job['objects_found'] += len(frame_detections)

                    pairs, _embed_errs, _gpu, w_models = _embed_pair_chunk(sig_embedder, dino_embedder, [tmp_path])
                    if pairs[0] is not None:
                        w_sig, w_dino = w_models or (None, None)
                        db.insert_pair_embeddings_batch(
                            [(file_id, np.asarray(pairs[0][0], dtype=np.float32).tobytes(),
                              w_sig or sig_embedder.model_id())],
                            [(file_id, np.asarray(pairs[0][1], dtype=np.float32).tobytes(),
                              w_dino or dino_embedder.model_id())],
                            frame_index=idx)
                finally:
                    os.unlink(tmp_path)
                    job['frames_processed'] += 1
        except Exception as exc:  # hook-allow: broad — background job; error surfaced in job status
            job['error'] = compute.job_error_text(exc)
        finally:
            job['done'] = True

    @app.post('/api/files/{file_id}/scan-all-frames')
    def api_scan_all_frames(file_id: int):
        """Kick off face + object detection + SigLIP 2/DINOv2 embedding across every frame of
        an animated file (frame 0 is already covered by the normal single-frame
        pipeline), running in a background thread so the request returns
        immediately — poll GET .../scan-all-frames/progress for status. Deliberately
        manual/opt-in and scoped to one image — see the plan doc for why automatic
        multi-frame indexing isn't done for the whole library."""
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='Image file not found on disk')

        existing = _frame_scan_jobs.get(file_id)
        if existing is not None and not existing['done']:
            raise HTTPException(status_code=409, detail='A scan is already running for this file')

        try:
            frame_count = frames.get_frame_count(abs_path)
        except Exception as exc:  # hook-allow: broad — turn any failure into an HTTP error
            raise HTTPException(status_code=400, detail=f'Could not read file: {exc}')

        if frame_count <= 1:
            raise HTTPException(status_code=400, detail='This file has only one frame — nothing to scan')
        if frame_count > MAX_SCAN_FRAMES:
            raise HTTPException(
                status_code=400,
                detail=f'{frame_count} frames exceeds the {MAX_SCAN_FRAMES}-frame safety cap',
            )

        # Evict old finished jobs so this dict can't grow unbounded over the process
        # lifetime (one entry per distinct file ever scanned).
        if len(_frame_scan_jobs) > 40:
            for fid in [k for k, v in _frame_scan_jobs.items()
                        if v.get('done') and k != file_id][:20]:
                _frame_scan_jobs.pop(fid, None)
        _frame_scan_jobs[file_id] = {
            'frame_count': frame_count,
            'frames_processed': 0,
            'faces_found': 0,
            'objects_found': 0,
            'auto_matched': [],
            'done': False,
            'error': None,
        }
        cksum = row['checksum']
        _spawn_job(lambda: _run_frame_scan_job(file_id, cksum, abs_path, frame_count))
        return {'started': True, 'frame_count': frame_count}

    @app.get('/api/files/{file_id}/scan-all-frames/progress')
    def api_scan_all_frames_progress(file_id: int):
        job = _frame_scan_jobs.get(file_id)
        if job is None:
            raise HTTPException(status_code=404, detail='No scan job found for this file')
        return job

    def _ensure_file_embedding(file_id, abs_path):
        """Compute + store the frame_index=0 SigLIP 2 + DINOv2 embeddings for a file that is
        missing either (ingest hook for uploads and captured stills; also heals stills saved
        before embed-at-capture existed, whose similar-search and "Likely sets" came up empty).
        Best-effort — a failure must never break the caller — so it logs loudly and
        returns False. Returns True if both embeddings exist afterward. Idempotent."""
        if (db.get_space_embedding('siglip', file_id) is not None
                and db.get_space_embedding('dino', file_id) is not None):
            return True
        if abs_path is None or not os.path.isfile(abs_path):
            return False
        try:
            _embed_one_file(file_id, abs_path)
            return True
        except Exception as exc:  # hook-allow: broad — model inference; logged, best-effort
            errors.log(abs_path, f'ensure-embedding error: {exc}')
        return False

    def _save_captured_still(parent_row, jpeg_bytes: bytes, time_ms: int):
        """Persist `jpeg_bytes` (a captured frame) as a hidden, real image file under
        captured_frames/ and link it back to `parent_row`'s content at `time_ms`.
        Returns the new file id. Idempotent per identical frame (keyed by checksum) —
        recapturing the same frame reuses the row. Shared by both capture endpoints
        (client canvas upload for videos, server-side extract for animated images)."""
        checksum = xxhash.xxh64(jpeg_bytes).hexdigest()
        rel_path = 'captured_frames/' + checksum + '.jpg'
        abs_path = os.path.join(data_root, rel_path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        if not os.path.exists(abs_path):
            with open(abs_path, 'wb') as f:
                f.write(jpeg_bytes)
        new_id = db.upsert_file_path(rel_path, checksum, size=len(jpeg_bytes),
                                     modified_time=int(os.path.getmtime(abs_path)))
        db.set_file_hidden(new_id, True)   # commits (also persists the upsert above)
        manual.add_frame_capture(checksum, parent_row['checksum'], time_ms)
        # Embed the still (frame_index 0) so it's first-class for SigLIP 2 + DINOv2: search and
        # similarity fold the still into its source video, and everything embedding-backed
        # (similar-search, "Likely sets" suggestions) would otherwise come up empty on it.
        _ensure_file_embedding(new_id, abs_path)
        return new_id

    @app.post('/api/files/{file_id}/capture-frame')
    async def api_capture_frame(file_id: int, frame: UploadFile = File(...), time_ms: int = Form(0)):
        """Save a manually-captured video frame (the canvas JPEG blob) as a hidden,
        real image file linked back to the source video at `time_ms`. Returns the new
        file id so the client can open it. Idempotent per identical frame (checksum)."""
        row = _file_or_404(file_id)
        # Videos and animated images (GIF/WEBP) both capture a frame the same way —
        # the client draws the currently-shown frame of <video>/<img> to a canvas.
        if os.path.splitext(row['path'])[1].lower() not in (VIDEO_EXTENSIONS | IMAGE_EXTENSIONS):
            raise HTTPException(status_code=400, detail='Frame capture needs a video or animated image')
        data = await frame.read()
        if not data:
            raise HTTPException(status_code=400, detail='Empty frame')
        new_id = _save_captured_still(row, data, time_ms)
        return {'file_id': new_id}

    @app.get('/api/files/{file_id}/frame/{frame_index}')
    def api_render_frame(file_id: int, frame_index: int):
        """Render one frame of an animated image (GIF/WEBP) as a JPEG. The <img>
        stepper on the photo page points its src here to show an exact, non-playing
        frame — the browser can't read the currently-displayed frame of an animation,
        so it asks the server to decode a specific one. frame_index is clamped."""
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='Image file not found on disk')
        count = frames.get_frame_count(abs_path)
        idx = max(0, min(frame_index, count - 1))
        img = frames.extract_frame(abs_path, idx)
        if img is None:
            raise HTTPException(status_code=404, detail='Could not read that frame')
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=92)
        return Response(content=buf.getvalue(), media_type='image/jpeg',
                        headers=IMMUTABLE_CACHE_HEADERS)

    @app.post('/api/files/{file_id}/capture-frame-index')
    def api_capture_frame_index(file_id: int, body: CaptureFrameIndexBody):
        """Capture a specific frame of an animated image by index — no client upload.
        The server decodes frame `body.frame_index` and saves it via the same helper
        the canvas-upload path uses. time_ms is derived from the frames' GIF/WEBP
        durations so the still gets a meaningful '@ Xs' label (0 if unavailable)."""
        row = _file_or_404(file_id)
        abs_path = _live_abs_path(file_id, row['path'])
        if abs_path is None:
            raise HTTPException(status_code=404, detail='Image file not found on disk')
        if os.path.splitext(row['path'])[1].lower() not in IMAGE_EXTENSIONS:
            raise HTTPException(status_code=400, detail='Frame-index capture needs an animated image')
        count = frames.get_frame_count(abs_path)
        idx = max(0, min(body.frame_index, count - 1))
        img = frames.extract_frame(abs_path, idx)
        if img is None:
            raise HTTPException(status_code=400, detail='Could not read that frame')
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=92)
        time_ms = frames.frame_time_ms(abs_path, idx)
        new_id = _save_captured_still(row, buf.getvalue(), time_ms)
        return {'file_id': new_id}

    @app.post('/api/search/face')
    async def api_search_by_face(file: UploadFile = File(...)):
        contents = await file.read()
        suffix = os.path.splitext(file.filename or '.jpg')[1] or '.jpg'
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        try:
            detector = _get_face_detector()
            results = detector.detect_faces([tmp_path])
            _, faces, error = results[0]
            if error or not faces:
                return {'results': [], 'message': 'No face detected in uploaded image.'}

            query_face = max(faces, key=lambda f: f['det_score'])
            query_emb = query_face['embedding']

            promoted_ids = manual.get_promoted_source_ids()
            combined = []  # (ref, file_id, path, embedding_bytes, identity)

            for fid, file_id, path, emb in db.get_all_face_embeddings():
                if fid in promoted_ids:
                    continue
                combined.append((f"auto:{fid}", file_id, path, emb, None))

            manual_checksums = [r[1] for r in manual.get_all_faces_with_embedding()]
            file_rows = {r['checksum']: (r['id'], r['path']) for r in db.get_files_by_checksums(manual_checksums)}
            for mid, checksum, identity, emb in manual.get_all_faces_with_embedding():
                resolved = file_rows.get(checksum)
                if resolved is None:
                    continue
                file_id, path = resolved
                combined.append((f"manual:{mid}", file_id, path, emb, identity))

            if not combined:
                return {'results': [], 'message': 'No faces indexed yet — run <code>media faces</code> first.'}

            # Single-allocation matrix (one join + frombuffer, no per-row
            # np.stack) and a GIL-releasing numpy sort instead of a full Python
            # sorted() over every indexed face.
            matrix = np.frombuffer(
                b''.join(c[3] for c in combined), dtype=np.float32
            ).reshape(len(combined), -1)
            scores = matrix.dot(np.asarray(query_emb, dtype=np.float32))
            order = np.argsort(scores)[::-1]  # descending

            seen = {}
            results_out = []
            for i in order:
                ref, file_id, fpath, _emb, identity = combined[i]
                score = float(scores[i])
                if score < 0.3:
                    break
                if file_id not in seen:
                    seen[file_id] = True
                    results_out.append({
                        'file_id': file_id,
                        'path': fpath,
                        'filename': os.path.basename(fpath),
                        'score': round(score, 4),
                        'face_id': ref,
                        'identity': identity,
                    })
                if len(results_out) >= 50:
                    break
            # A matched face on a captured still points at its source video, not
            # the hidden frame still.
            return {'results': _collapse_face_cards_to_video(results_out)}
        finally:
            os.unlink(tmp_path)

    @app.get('/api/errors')
    def api_list_errors(unread_only: bool = True, limit: int = 50):
        rows = errors.list_errors(unread_only=unread_only, limit=limit)
        return {
            'unread_count': errors.count_unread(),
            'items': [{'id': r['id'], 'path': r['path'], 'message': r['message'],
                       'read': bool(r['read']), 'created_at': r['created_at']} for r in rows],
        }

    @app.post('/api/errors/{error_id}/read')
    def api_mark_error_read(error_id: int):
        errors.mark_read(error_id)
        return {'ok': True}

    @app.post('/api/errors/read-all')
    def api_mark_all_errors_read():
        errors.mark_all_read()
        return {'ok': True}

    @app.get('/api/worker/status')
    def worker_status():
        # Polled by every open tab (app.js initWorkerStatus). is_available() is
        # TTL-cached in worker_client (_AVAIL_TTL), so this is not a network probe per call.
        client = _worker_client
        if client is None:
            return {'enabled': False, 'connected': False, 'address': None}
        cfg = worker_config.load(data_root)
        return {
            'enabled': bool(cfg.get('enabled') and cfg.get('address')),
            'connected': client.is_available(),
            'address': cfg.get('address'),
        }

    # ------------------------------------------------------------------
    # /bulk smart job queue (job_queue.py): queue many bulk jobs; a scheduler starts
    # them as CPU/RAM/GPU averages allow. Jobs are started / polled IN-PROCESS by
    # calling the registered route function directly (no loopback HTTP, so no port
    # discovery, no self-SSRF surface, no auth/proxy hops). Only catalogued start paths
    # (job_queue.JOB_WEIGHTS) are accepted; the status path is derived, never trusted.
    # Cancel is cooperative: a per-job 'cancel_requested' flag in the job's state dict,
    # checked by each job's should_stop hook / loop head, reset on every (re)start.
    # ------------------------------------------------------------------
    import inspect as _inspect
    import typing as _typing
    from urllib.parse import parse_qsl as _parse_qsl, urlsplit as _urlsplit

    def _bulk_cancel_jobs():
        """start path -> job state dict, for the jobs that honour 'cancel_requested'.
        NOT cancellable (no cooperative hook): /api/near-dup/compute/start and
        /api/broken/scan/start (blocking czkawka subprocess.run), /api/fetch-cities/start
        (single blocking download), /api/imdb/rebuild (one streaming RNS transfer)."""
        return {
            '/api/siglip-dino/start': pair_job,
            '/api/pattern-dino-index/start': pattern_dino_job,
            '/api/pattern-index/start': pattern_index_job,
            '/api/region-index/start': region_index_job,
            '/api/detect-faces/start': detect_faces_job,
            '/api/scan-video-faces/start': video_face_scan_job,
            '/api/estimate-age/start': estimate_age_job,
            '/api/nsfw-scan/start': nsfw_scan_job,
            '/api/faces/renormalize/start': renormalize_job,
            '/api/body-index/start': body_index_job,
            '/api/link-faces-to-bodies/start': face_body_link_job,
            '/api/match-faces/start': match_faces_job,
            '/api/capture-frames/start': capture_frames_job,
            '/api/metadata/start': metadata_job,
            '/api/match-cities/start': cities_job,
            '/api/face-groups/compute/start': face_group_job,
        }

    def _cancel_bulk_job(start_path: str) -> bool:
        """Ask the bulk job started by `start_path` to stop after the file/batch in hand.
        True when a running job was flagged; False if unknown, not cancellable or idle."""
        job = _bulk_cancel_jobs().get(start_path)
        if job is None or not job.get('running'):
            return False
        job['cancel_requested'] = True
        return True

    def _bulk_status_path(start_path: str) -> str:
        if start_path == '/api/imdb/rebuild':
            return '/api/imdb/status'
        return start_path[:-len('/start')] + '/status'

    def _bulk_route(path: str, method: str):
        for r in app.router.routes:
            if getattr(r, 'path', None) == path and method in (getattr(r, 'methods', None) or ()):
                return r.endpoint
        return None

    def _bulk_parse_start(start_url: str):
        """Validate a queued start_url -> (path, endpoint_fn, kwargs). HTTPException 400
        for anything off-catalog or absolute, or an invalid value for a DECLARED query
        param. Query params the start function does not declare are dropped."""
        if not isinstance(start_url, str) or not start_url.startswith('/') or start_url.startswith('//'):
            raise HTTPException(status_code=400, detail='start_url must be a site-relative path')
        parts = _urlsplit(start_url)
        if parts.scheme or parts.netloc or parts.fragment:
            raise HTTPException(status_code=400, detail='start_url must be a site-relative path')
        path = parts.path
        if path not in job_queue.JOB_WEIGHTS:
            raise HTTPException(status_code=400, detail=f'unknown bulk job {path!r}')
        fn = _bulk_route(path, 'POST')
        if fn is None:
            raise HTTPException(status_code=400, detail=f'unknown bulk job {path!r}')
        try:
            hints = _typing.get_type_hints(fn)
        except Exception:  # hook-allow: broad -- unresolvable hint: fall back to raw annotations
            hints = {}
        scalar = {}
        for name in _inspect.signature(fn).parameters:
            t = hints.get(name)
            if _typing.get_origin(t) is _typing.Union:
                args = [a for a in _typing.get_args(t) if a is not type(None)]
                t = args[0] if len(args) == 1 else None
            if t in (bool, int, float, str):
                scalar[name] = t
        kwargs = {}
        for k, v in _parse_qsl(parts.query, keep_blank_values=True):
            t = scalar.get(k)
            if t is None:
                # Not declared by the start function (e.g. the page's blanket
                # include_trashed=1): silently dropped, like the direct Start button does.
                continue
            try:
                if t is bool:
                    low = v.strip().lower()
                    if low in ('1', 'true', 'yes', 'on'):
                        kwargs[k] = True
                    elif low in ('0', 'false', 'no', 'off', ''):
                        kwargs[k] = False
                    else:
                        raise ValueError(v)
                else:
                    kwargs[k] = t(v)
            except ValueError:
                raise HTTPException(status_code=400, detail=f'invalid value for {k!r}: {v!r}')
        return path, fn, kwargs

    def _bulk_close_thread_dbs():
        # The queue thread is long-lived; don't let its per-thread sqlite connections pile up.
        # ThreadLocalDB.close explicitly: Database.close() closes the connection but leaves
        # it cached in the thread-local, which would break the next use on this thread.
        for _d in (db, manual, errors):
            ThreadLocalDB.close(_d)

    def _bulk_serialize_starts():
        """Make each catalogued start endpoint's check-and-claim atomic: a per-path RLock
        around the whole call, so a direct Start click and a queued start can't both pass
        the `if job['running']` check (candidate scans run before `running=True` is set).
        The lock is released as soon as the endpoint returns (it has claimed by then)."""
        import functools
        for r in app.router.routes:
            path = getattr(r, 'path', None)
            if path not in job_queue.JOB_WEIGHTS or 'POST' not in (getattr(r, 'methods', None) or ()):
                continue
            orig = r.endpoint
            if _inspect.iscoroutinefunction(orig) or getattr(orig, '_bulk_serialized', False):
                continue
            lock = threading.RLock()

            @functools.wraps(orig)
            def wrapper(*a, _o=orig, _l=lock, **kw):
                with _l:
                    return _o(*a, **kw)
            wrapper._bulk_serialized = True
            r.endpoint = wrapper
            dep = getattr(r, 'dependant', None)
            if dep is not None and getattr(dep, 'call', None) is orig:
                dep.call = wrapper

    _bulk_serialize_starts()

    def _bulk_starter(item) -> dict:
        path, fn, kwargs = _bulk_parse_start(item.start_url)
        try:
            resp = fn(**kwargs)
        except HTTPException as exc:
            return {'started': False, 'message': str(exc.detail)}
        finally:
            _bulk_close_thread_dbs()
        resp = dict(resp) if isinstance(resp, dict) else {}
        if resp.get('started') is False and 'already running' in str(resp.get('message') or '').lower():
            # The job is busy (typically a manual Start click): keep the item queued.
            return {'started': False, 'deferred': True,
                    'message': 'already running (started manually)'}
        if resp.get('started') is False and resp.get('total') == 0:
            # "Nothing to index": not a failure. Let the first poll report done / nothing to do.
            item.nothing_to_do = True
            return {'started': True, 'total': 0, 'message': resp.get('message')}
        return resp

    def _bulk_status(item) -> dict:
        if getattr(item, 'nothing_to_do', False):
            return {'running': False, 'done': 0, 'total': 0}
        path = _urlsplit(item.start_url).path
        fn = _bulk_route(_bulk_status_path(path), 'GET')
        if fn is None:
            raise RuntimeError('status endpoint not found')
        try:
            st = dict(fn())
        finally:
            _bulk_close_thread_dbs()
        job = _bulk_cancel_jobs().get(path)
        if job is not None and not st.get('running') and job.get('cancel_requested'):
            st['cancelled'] = True
        return st

    def _bulk_canceller(item) -> bool:
        return _cancel_bulk_job(_urlsplit(item.start_url).path)

    def _bulk_worker_gpu():
        """Remote worker GPU stats for the sampler; None when no worker / old worker."""
        if not _bulk_wc.is_configured():
            return None
        stats = worker_client.fetch_stats(_bulk_wc)
        return (stats or {}).get('gpu')

    _bulk_wc = worker_client.get_client(data_root)
    bulk_sampler = job_queue.ResourceSampler(worker_probe=_bulk_worker_gpu)
    bulk_queue = job_queue.JobQueue(_bulk_starter, _bulk_status, canceller=_bulk_canceller,
                                    sampler=bulk_sampler)
    app.state.bulk_queue = bulk_queue
    app.state.bulk_queue_autostart = True   # tests set False and drive bulk_queue.tick() by hand

    def _bulk_ensure_started():
        if app.state.bulk_queue_autostart:
            bulk_queue.start()   # idempotent; threads are daemons, stopped on shutdown

    def _bulk_item_json(item: dict) -> dict:
        # JobQueue marks every running item cancellable; only some jobs have a stop hook.
        # (Finished items stay cancellable=True: DELETE removes them.)
        if item.get('state') == 'running' and _urlsplit(item['start_url']).path not in _bulk_cancel_jobs():
            item['cancellable'] = False
        return item

    @app.get('/api/bulk-queue')
    def api_bulk_queue():
        _bulk_ensure_started()
        snap = bulk_queue.snapshot()
        snap['items'] = [_bulk_item_json(i) for i in snap['items']]
        return snap

    @app.post('/api/bulk-queue')
    def api_bulk_queue_add(body: BulkQueueBody):
        if not body.key.strip() or not body.label.strip():
            raise HTTPException(status_code=400, detail='key and label are required')
        path, _fn, _kw = _bulk_parse_start(body.start_url)
        status_path = _bulk_status_path(path)
        if body.status_url:
            if _urlsplit(body.status_url).path != status_path:
                raise HTTPException(status_code=400, detail=f'status_url must be {status_path}')
        _bulk_ensure_started()
        item = bulk_queue.enqueue(body.key.strip(), body.label.strip(), start_url=body.start_url,
                                  status_url=status_path)
        return _bulk_item_json(bulk_queue._item_json(item))

    @app.post('/api/bulk-queue/clear-finished')
    def api_bulk_queue_clear_finished():
        return {'ok': True, 'removed': bulk_queue.clear_finished()}

    @app.post('/api/bulk-cancel')
    def api_bulk_cancel(start: str):
        """Cancel a RUNNING bulk job by its start path (e.g. /api/nsfw-scan/start) — the Cancel
        button next to each Bulk-page button. It stops after the batch in hand; same cooperative
        flag the queue's Cancel uses, so it works for exactly the jobs the queue can cancel."""
        path = _urlsplit(start).path
        if path not in _bulk_cancel_jobs():
            raise HTTPException(status_code=409, detail='this job cannot be cancelled')
        return {'cancelled': _cancel_bulk_job(path)}

    @app.delete('/api/bulk-queue/{item_id}')
    def api_bulk_queue_cancel(item_id: str):
        before = next((i for i in bulk_queue.snapshot()['items'] if i['id'] == item_id), None)
        if before is None:
            raise HTTPException(status_code=404, detail='unknown queue item')
        if before['state'] in job_queue.FINISHED_STATES:
            bulk_queue.remove(item_id)          # finished: DELETE just removes it
            return {'ok': True, 'item': _bulk_item_json(before), 'removed': True}
        if not bulk_queue.cancel(item_id):
            raise HTTPException(status_code=409, detail=before.get('message') if before['state'] == 'running'
                                and before.get('message') else 'this item cannot be cancelled')
        after = next((i for i in bulk_queue.snapshot()['items'] if i['id'] == item_id), before)
        return {'ok': True, 'item': _bulk_item_json(after)}

    # Installed at app startup, not in create_app: uvicorn configures its logging when it
    # starts serving, so installing here keeps the filter on the final uvicorn.access logger.
    @app.on_event('startup')
    def _install_access_log_filter():
        _install_worker_status_access_filter()

    @app.on_event('shutdown')
    def _close_databases():
        bulk_queue.stop()
        db.close()
        errors.close()
        manual.close()

    return app


def create_app_from_env() -> FastAPI:
    """Factory for uvicorn's multi-worker mode (`media web --workers N`,
    N > 1) — uvicorn calls this with no arguments in each freshly-spawned
    worker process, so data_root has to travel via an env var rather than a
    normal function argument. Set by media.py's 'web' command before calling
    uvicorn.run(..., factory=True) with this function's import string."""
    return create_app(os.environ['MEDIA_WEB_DATA_ROOT'])
