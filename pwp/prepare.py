# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""``pwp_prepare_data.py``: synchronized multi-camera videos + calibration -> PwP Stage II training data.

Per clip (one row of ``--manifest``):

1. Pick one window of ``--num_frames`` (93) output frames (``select_window``). Default
   ``--sampling consecutive``: use the same consecutive frame indices for every camera and label the
   output ``--fps`` (10). Timestamp offsets can trigger a warning. With
   ``--sampling resample``, match output frame k at ``t0 + k / fps`` on the centre camera's clock.
   Clips with one frame per side camera use those cameras only for frame 0. Timing is recorded in manifest.jsonl.
2. Per output frame, project the cameras to a 2048x1024 partial ERP + coverage mask
   (``rigs.project_rig_to_erp``), apply the rig rules and supplied per-camera validity masks,
   and downsample both to 1024x512 (``erp.downsample_erp``: a pixel is valid only if all
   its source pixels are). Target RGB = ERP RGB with every invalid pixel black; nothing is filled in.
3. Pi3 A = the eight frame-0 anchors in increasing ego yaw rendered directly from the rig images using rotations;
   the cloud excludes calibrated ego-vehicle pixels and keeps points from unobserved anchor pixels.
   Pi3 B shares A's view 0 at frame 0 and renders
   later forward (yaw 0) views from the rig's centre camera alone. B is aligned to A on the shared image and A's cloud
   is rendered along the aligned poses at 1024x512 (``geometry.video.split_pcd_video``).
   The PCD video is not masked (Stage II trains with ``mask_depth_control=False``).
4. Caption: ``--prompts FILE`` (``{"<id>": "caption", ...}`` or JSONL ``{"id", "caption"}`` rows) or
   ``--auto_prompt`` (Qwen2.5-VL on 8 uniform frames of the prepared RGB clip). Qwen is loaded only after Pi3 has been released.
5. Files are written in the Stage II loader layout (``pwp/data.py``) and ``<split>/manifest.jsonl``.

Manifest row (JSONL, one object per line; relative paths resolve against the manifest's folder)::

    {"id": "log_0001", "split": "train",
     "cameras": {"<camera id>": "videos/log_0001/<camera id>.mp4", ...},      # exactly the rig's ids
     "timestamps": {"<camera id>": "videos/log_0001/<camera id>.txt", ...},   # ns, one line per frame
       OR "timebase": {"synchronized": true, "fps": 20},                     # declared CFR, frame i at i/fps
     "start_frame": 0  OR  "start_time_ns": 1234,                            # optional, default frame 0
     "masks": {"<camera id>": "masks/<camera id>.png"},                     # optional, white = valid
     "calibration": "calib/log_0001.json"}                                  # optional rig_json override

``--resume`` skips a clip only if its manifest row records the same source hash (row + every source
file) and config hash (rig, frames, fps, sampling, sizes, projection, caption source/text, Pi3 revision, render device) and
all four output files still have the recorded sha256.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import data as layout
from .prompts import QUALITY_PREFIX, ensure_quality_prefix

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
_ROW_REQUIRED = {"id", "split"}
_ROW_OPTIONAL = {"cameras", "erp_video", "timestamps", "timebase", "start_frame", "start_time_ns", "masks", "calibration"}
SAMPLING_MODES = ("consecutive", "resample")
DEFAULT_SAMPLING = "consecutive"   # Use consecutive source frames
PI3_PROJECTION = {"pi3_views": "direct_rotation_only", "centre_source": "center_camera",
                 "anchor_cloud_mask": "none"}
CAPTION_SAMPLE_FRAMES = 8      # frames per clip of the training-caption mode of the captioning tool
CAPTION_MAX_NEW_TOKENS = 160   # its generation length
CAPTION_PROMPT = (  # its default instruction, verbatim
    "Analyze this 360-degree video clip for training a video generation model. "
    "Classify the environment as exactly one of: indoor, outdoor, unknown. "
    "Classify the activity as exactly one of: driving_car, driving_motorcycle, "
    "driving_bike, walking, boating, skiing, flying, unknown. Use "
    "driving_car for cars, buses, and trucks on roads. Use driving_motorcycle "
    "for motorcycles, scooters, mopeds, and other powered two-wheel road "
    "vehicles. Use driving_bike for bicycles and cyclists. Use unknown when "
    "the activity is unclear or not one of the listed classes. Then write one "
    "concise English content caption describing only the visible scene, camera "
    "motion, lighting, important objects, and environment details. Do not "
    "include the fixed quality prefix. Do not mention frame numbers. Do not "
    "guess identities. Output only valid "
    'JSON in this exact format: {"environment": "...", "activity": "...", '
    '"confidence": 0.0, "content_caption": "..."}'
)


class ManifestError(ValueError):
    """Invalid ``--manifest`` / ``--prompts`` input (raised before any clip is processed)."""


class ClipError(ValueError):
    """A clip that cannot be prepared (recorded in ``failures.json``; other clips continue)."""


# ------------------------------------------------------------------------------------------ manifest
@dataclass(frozen=True)
class ClipSpec:
    id: str
    split: str
    cameras: dict                    # camera id -> Path
    timestamps: dict | None          # camera id -> int64 ns array (None in CFR mode)
    cfr_fps: float | None            # declared synchronized CFR rate (None in timestamp mode)
    start_frame: int | None
    start_time_ns: int | None
    masks: dict                      # camera id -> Path
    calibration: Path | None
    row: dict = field(repr=False, default_factory=dict)
    source_files: tuple = ()         # (label, Path) of every input file, for the source hash
    kind: str = "cameras"


def _resolve(base: Path, value, where: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{where} must be a non-empty path string")
    path = Path(value).expanduser()
    path = path if path.is_absolute() else base / path
    if not path.is_file():
        raise ManifestError(f"{where}: file not found: {value}")
    return path


def _int(value, where: str, minimum=None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or (minimum is not None and value < minimum):
        raise ManifestError(f"{where} must be an integer{'' if minimum is None else f' >= {minimum}'}, got {value!r}")
    return value


def _load_timestamps(base: Path, value, where: str) -> np.ndarray:
    if isinstance(value, list):
        stamps = [_int(v, f"{where}[{i}]") for i, v in enumerate(value)]
    else:
        path = _resolve(base, value, where)
        stamps = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    stamps.append(int(line.strip()))
                except ValueError as error:
                    raise ManifestError(f"{where}:{number}: not an integer nanosecond timestamp") from error
    stamps = np.asarray(stamps, dtype=np.int64)
    if stamps.size == 0:
        raise ManifestError(f"{where}: no timestamps")
    if np.any(np.diff(stamps) <= 0):
        raise ManifestError(f"{where}: timestamps must be strictly increasing (duplicate or out-of-order frame)")
    return stamps


def parse_row(row, base: Path, number: int, rig_ids: tuple | None) -> ClipSpec:
    where = f"manifest line {number}"
    if not isinstance(row, dict):
        raise ManifestError(f"{where}: each line must be a JSON object")
    unknown = sorted(set(row) - _ROW_REQUIRED - _ROW_OPTIONAL)
    missing = sorted(_ROW_REQUIRED - set(row))
    if unknown or missing:
        raise ManifestError(f"{where}: missing keys {missing}, unknown keys {unknown}")
    try:
        clip_id = layout.check_clip_id(row["id"])
    except layout.DataError as error:
        raise ManifestError(f"{where}: {error}") from error
    where = f"manifest line {number} (id {clip_id})"
    if row["split"] not in layout.SPLITS:
        raise ManifestError(f"{where}: split must be one of {list(layout.SPLITS)}, got {row['split']!r}")
    if "cameras" not in row and "erp_video" not in row:
        raise ManifestError(f"{where}: missing keys ['cameras'] (or give erp_video)")
    if "cameras" in row and "erp_video" in row:
        raise ManifestError(f"{where}: give exactly one of cameras or erp_video")
    erp = "erp_video" in row
    if erp and ("masks" in row or "calibration" in row):
        raise ManifestError(f"{where}: masks and calibration are not allowed with erp_video")
    cameras_in = {"erp_video": row["erp_video"]} if erp else row["cameras"]
    if not isinstance(cameras_in, dict) or not cameras_in:
        raise ManifestError(f"{where}: cameras must map camera id -> video or still image path")
    cameras = {cam: _resolve(base, path, f"{where} cameras.{cam}") for cam, path in cameras_in.items()}
    if not erp and rig_ids is not None and "calibration" not in row and set(cameras) != set(rig_ids):
        raise ManifestError(f"{where}: cameras {sorted(cameras)} must be exactly the rig cameras {sorted(rig_ids)}")
    if ("timestamps" in row and "timebase" in row) or (not erp and "timestamps" not in row and "timebase" not in row):
        raise ManifestError(f"{where}: give exactly one of 'timestamps' (per-camera ns per frame) or "
                            "'timebase' ({\"synchronized\": true, \"fps\": F})")
    timestamps = cfr_fps = None
    source_files = [(f"cameras.{cam}", path) for cam, path in sorted(cameras.items())]
    if "timestamps" in row:
        stamps_in = {"erp_video": row["timestamps"]} if erp else row["timestamps"]
        if not isinstance(stamps_in, dict) or set(stamps_in) != set(cameras):
            raise ManifestError(f"{where}: timestamps must have one entry per camera {sorted(cameras)}")
        timestamps = {cam: _load_timestamps(base, stamps_in[cam], f"{where} timestamps.{cam}") for cam in cameras}
        source_files += [(f"timestamps.{cam}", base / stamps_in[cam]) for cam in sorted(cameras)
                         if isinstance(stamps_in[cam], str)]
    elif "timebase" in row:
        timebase = row["timebase"]
        if not isinstance(timebase, dict) or set(timebase) != {"synchronized", "fps"} or timebase["synchronized"] is not True:
            raise ManifestError(f"{where}: timebase must be {{\"synchronized\": true, \"fps\": F}} "
                                "(a declaration that frame i of every camera was captured at i / F)")
        cfr_fps = timebase["fps"]
        if isinstance(cfr_fps, bool) or not isinstance(cfr_fps, (int, float)) or not math.isfinite(cfr_fps) or cfr_fps <= 0:
            raise ManifestError(f"{where}: timebase.fps must be a positive number")
        cfr_fps = float(cfr_fps)
    if "start_frame" in row and "start_time_ns" in row:
        raise ManifestError(f"{where}: give at most one of start_frame / start_time_ns")
    start_frame = _int(row["start_frame"], f"{where} start_frame", 0) if "start_frame" in row else None
    start_time_ns = _int(row["start_time_ns"], f"{where} start_time_ns") if "start_time_ns" in row else None
    if start_frame is None and start_time_ns is None:
        start_frame = 0  # Start at frame zero when no offset is supplied
    masks_in = row.get("masks", {})
    if not isinstance(masks_in, dict) or not set(masks_in) <= set(cameras):
        raise ManifestError(f"{where}: masks must map a subset of the camera ids to mask images/videos")
    masks = {cam: _resolve(base, path, f"{where} masks.{cam}") for cam, path in masks_in.items()}
    source_files += [(f"masks.{cam}", path) for cam, path in sorted(masks.items())]
    calibration = _resolve(base, row["calibration"], f"{where} calibration") if "calibration" in row else None
    if calibration is not None:
        source_files.append(("calibration", calibration))
    return ClipSpec(clip_id, row["split"], cameras, timestamps, cfr_fps, start_frame, start_time_ns, masks,
                    calibration, dict(row), tuple(source_files), "erp_video" if erp else "cameras")


def parse_manifest(path, rig_ids: tuple | None = None) -> list:
    path = Path(path)
    if not path.is_file():
        raise ManifestError(f"Manifest not found: {path}")
    specs, seen = [], {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ManifestError(f"manifest line {number}: invalid JSON ({error})") from error
        if isinstance(row, dict) and specs and (("erp_video" in row) != (specs[0].kind == "erp_video")):
            raise ManifestError(f"manifest line {number}: cannot mix cameras and erp_video rows")
        spec = parse_row(row, path.parent, number, rig_ids)
        if spec.id in seen:
            raise ManifestError(f"manifest line {number}: duplicate clip id {spec.id!r} (first on line {seen[spec.id]})")
        seen[spec.id] = number
        specs.append(spec)
    if not specs:
        raise ManifestError(f"Manifest {path.name} has no clips")
    return specs


def load_prompts(path, clip_ids) -> dict:
    """``{id: caption}`` from a JSON object or JSONL rows; every clip needs one, unknown ids are errors."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        loaded = json.loads(text)
        rows = loaded.items() if isinstance(loaded, dict) else None
    except json.JSONDecodeError:
        loaded, rows = None, None
    if rows is None:
        rows = []
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ManifestError(f"--prompts line {number}: invalid JSON ({error})") from error
            if not isinstance(item, dict) or set(item) != {"id", "caption"}:
                raise ManifestError(f"--prompts line {number}: expected {{\"id\": ..., \"caption\": ...}}")
            rows.append((item["id"], item["caption"]))
    prompts = {}
    for clip_id, caption in rows:
        if clip_id in prompts:
            raise ManifestError(f"--prompts: duplicate id {clip_id!r}")
        try:
            prompts[clip_id] = layout.check_caption(caption, f"--prompts {clip_id!r}")
        except layout.DataError as error:
            raise ManifestError(str(error)) from error
    unknown = sorted(set(prompts) - set(clip_ids))
    missing = sorted(set(clip_ids) - set(prompts))
    if unknown or missing:
        raise ManifestError(f"--prompts must have exactly the manifest ids: missing {missing[:5]}, unknown {unknown[:5]}")
    return prompts


# ------------------------------------------------------------------------------------- sync window
@dataclass(frozen=True)
class Window:
    indices: dict          # camera id -> list of source frame indices (strictly increasing)
    target_ns: list        # target capture time of every output frame (ns, centre-camera clock)
    max_offset_ns: int     # largest |source time - target time| over all cameras and frames
    mode: str              # "timestamps" or "cfr"
    sampling: str = "resample"           # "consecutive" or "resample" (SAMPLING_MODES)
    source_fps: float | None = None      # centre-camera source rate (consecutive sampling)


def select_window(spec: ClipSpec, center: str, num_frames: int, fps: float,
                  sampling: str = DEFAULT_SAMPLING, *, log=None, input_form: str = "all_frames") -> Window:
    """One synchronized window of ``num_frames`` output frames.

    ``consecutive`` (default): ``consecutive_window``. ``resample``: output frame k at ``t0 + k / fps``
    matched to every camera's nearest frame; a frame matches only within half an output frame period
    (``0.5 / fps``); a declared CFR timebase matches by index. Raises ``ClipError`` for an unmatched
    target time, a window past the end (short) or a source frame used twice (the source is slower than
    ``--fps``).
    """
    if num_frames < 2 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("num_frames must be >= 2 and fps > 0")
    if sampling not in SAMPLING_MODES:
        raise ValueError(f"sampling must be one of {SAMPLING_MODES}, got {sampling!r}")
    if sampling == "consecutive":
        return consecutive_window(spec, center, num_frames, log=log, input_form=input_form)
    step_ns = 1e9 / fps
    tolerance = 0.5 * step_ns
    if spec.timestamps is not None:
        stamps = spec.timestamps
        center_stamps = stamps[center]
        if spec.start_time_ns is not None:
            t0 = int(spec.start_time_ns)
        else:
            if spec.start_frame >= center_stamps.size:
                raise ClipError(f"{spec.id}: start_frame {spec.start_frame} is past the {center_stamps.size} "
                                f"timestamps of the centre camera {center!r}")
            t0 = int(center_stamps[spec.start_frame])
        mode = "timestamps"
    else:
        rate = spec.cfr_fps
        stamps = None
        t0 = int(round(spec.start_frame * 1e9 / rate)) if spec.start_time_ns is None else int(spec.start_time_ns)
        mode = "cfr"
    targets = [t0 + int(round(k * step_ns)) for k in range(num_frames)]
    indices, worst = {}, 0
    for cam in sorted(spec.cameras):
        if input_form == "v4" and cam != center:
            indices[cam] = [0]
            continue
        chosen = []
        for k, target in enumerate(targets):
            if stamps is not None:
                series = stamps[cam]
                pos = int(np.searchsorted(series, target))
                candidates = [p for p in (pos - 1, pos) if 0 <= p < series.size]
                best = min(candidates, key=lambda p: abs(int(series[p]) - target))
                offset = abs(int(series[best]) - target)
                if target > int(series[-1]) + tolerance:
                    raise ClipError(f"{spec.id}: camera {cam!r} is too short: output frame {k} needs time "
                                    f"{target} ns, its last frame is at {int(series[-1])} ns")
            else:
                best = int(round(target * spec.cfr_fps / 1e9))
                offset = abs(int(round(best * 1e9 / spec.cfr_fps)) - target)
                if best < 0:
                    raise ClipError(f"{spec.id}: start time before the first frame")
            if offset > tolerance:
                raise ClipError(f"{spec.id}: camera {cam!r} has no frame within {tolerance / 1e6:.1f} ms of output "
                                f"frame {k} (nearest is {offset / 1e6:.1f} ms away; unmatched / unsynchronized)")
            if chosen and best <= chosen[-1]:
                raise ClipError(f"{spec.id}: camera {cam!r} frame {best} would be used twice (its frame rate is "
                                f"below --fps {fps:g}); lower --fps or use a faster source")
            chosen.append(best)
            worst = max(worst, offset)
        indices[cam] = chosen
    return Window(indices, targets, int(worst), mode, "resample")


def consecutive_window(spec: ClipSpec, center: str, num_frames: int, *, log=None,
                       input_form: str = "all_frames") -> Window:
    """Use the same consecutive frame indices for each camera and warn on timestamp offsets."""
    if spec.timestamps is None:
        rate = spec.cfr_fps
        start = spec.start_frame if spec.start_time_ns is None else int(round(spec.start_time_ns * rate / 1e9))
        if start < 0:
            raise ClipError(f"{spec.id}: start time before the first frame")
        frames = list(range(start, start + num_frames))
        targets = [int(round(index * 1e9 / rate)) for index in frames]
        indices = {cam: [0] if input_form == "v4" and cam != center else list(frames)
                   for cam in sorted(spec.cameras)}
        return Window(indices, targets, 0, "cfr", "consecutive", float(rate))
    stamps = spec.timestamps
    centre = stamps[center]
    if spec.start_time_ns is not None:
        start = int(np.argmin(np.abs(centre.astype(np.float64) - float(spec.start_time_ns))))
    else:
        start = spec.start_frame
        if start >= centre.size:
            raise ClipError(f"{spec.id}: start_frame {start} is past the {centre.size} timestamps of the centre "
                            f"camera {center!r}")
    if start + num_frames > centre.size:
        raise ClipError(f"{spec.id}: centre camera {center!r} is too short: {num_frames} consecutive frames from "
                        f"frame {start} need {start + num_frames}, it has {centre.size}")
    stop = start + num_frames
    frames = list(range(start, stop))
    targets = centre[start:stop].tolist()
    period = float(np.median(np.diff(centre[start:stop])))
    if not period > 0:
        raise ClipError(f"{spec.id}: centre camera {center!r} timestamps do not increase")
    indices = {cam: [0] if input_form == "v4" and cam != center else list(frames)
               for cam in sorted(spec.cameras)}
    worst = 0
    for cam in indices:
        if cam == center or input_form == "v4":
            continue
        series = stamps[cam]
        if series.size < stop:
            raise ClipError(f"{spec.id}: camera {cam!r} is too short: {num_frames} consecutive frames from "
                            f"frame {start} need {stop}, it has {series.size}")
        offsets = [abs(int(series[index]) - target) for index, target in zip(frames, targets)]
        offset = max(offsets)
        worst = max(worst, offset)
        threshold = 0.5 * float(np.median(np.diff(series)))
        if offset > threshold:
            message = (f"{spec.id}: camera {cam!r} sync offset {offset / 1e6:.1f} ms at output frame "
                       f"{offsets.index(offset)} exceeds the {threshold / 1e6:.1f} ms threshold")
            if log is None:
                warnings.warn(message, stacklevel=2)
            else:
                log(f"[warning] {message}")
    return Window(indices, targets, worst, "timestamps", "consecutive", 1e9 / period)


# ---------------------------------------------------------------------------------- frame geometry
def load_mask_frames(path: Path, indices, size_hw) -> np.ndarray:
    """Per-camera validity mask (white >= 128 = valid) -> bool ``[T,H,W]`` (a still image is reused)."""
    if path.suffix.lower() in VIDEO_EXTENSIONS:
        frames, _ = layout.read_video(path, indices)
        valid = layout.frames_to_valid(frames)
    else:
        from PIL import Image

        with Image.open(path) as image:
            gray = np.asarray(image.convert("L"))
        valid = np.repeat((gray >= layout.MASK_THRESHOLD)[None], len(indices), axis=0)
    if valid.shape[1:] != tuple(size_hw):
        raise ClipError(f"mask {path.name} is {valid.shape[2]}x{valid.shape[1]}, camera is {size_hw[1]}x{size_hw[0]}")
    return valid


def observed_erp(images: dict, masks: dict, rig, intermediate_size):
    """Rig ERP + observed mask = geometric coverage minus invalid (e.g. ego-vehicle) camera pixels.

    The validity masks go through the same projection as the images (the winner camera of a pixel
    depends on geometry only), so a pixel stays observed only if every source pixel that contributed
    to it is valid (projected value 255). Returns (erp uint8 [H,W,3], coverage bool, observed bool).
    """
    from .geometry.rigs import project_rig_to_erp

    erp, coverage = project_rig_to_erp(images, rig, intermediate_size)
    if not masks:
        return erp, coverage, coverage.copy()
    mask_images = {}
    for camera in rig.cameras:
        valid = masks.get(camera.id)
        plane = np.full((camera.height, camera.width), 255, np.uint8) if valid is None else (valid * np.uint8(255)).astype(np.uint8)
        mask_images[camera.id] = np.repeat(plane[..., None], 3, axis=-1)
    projected, _ = project_rig_to_erp(mask_images, rig, intermediate_size)
    return erp, coverage, coverage & (projected[..., 0] == 255)


def build_rig_anchor_views(images: dict, rig, masks: dict):
    """Render the eight frame-0 Pi3 views and observed masks directly from a rig."""
    from .geometry.erp import view_rotation
    from .geometry.rigs import project_rig_to_view
    from .geometry.views import V4_YAWS_DEG, ViewSet, view_intrinsics

    anchor_images, anchor_masks = zip(*(project_rig_to_view(images, rig, yaw, masks=masks)
                                         for yaw in V4_YAWS_DEG))
    return ViewSet(np.stack(anchor_images), np.stack(anchor_masks), view_intrinsics(),
                   np.stack([view_rotation(yaw) for yaw in V4_YAWS_DEG]), V4_YAWS_DEG, "v4")


def rig_anchor_cloud_masks(images: dict, rig) -> np.ndarray | None:
    """Keep anchor pixels with no ego-vehicle contribution, including uncovered pixels."""
    from .geometry.rig_masks import camera_ego_vehicle_mask
    from .geometry.rigs import project_rig_to_view
    from .geometry.views import V4_YAWS_DEG

    masks = {cam.id: ~camera_ego_vehicle_mask(cam) for cam in rig.cameras if cam.ego_vehicle_boundary is not None}
    if not masks:
        return None
    return np.stack([project_rig_to_view(images, rig, yaw, masks=masks, keep_uncovered=True)[1]
                     for yaw in V4_YAWS_DEG])


@dataclass
class ClipFrames:
    rgb: np.ndarray            # [T, h, w, 3] uint8 target RGB (black where invalid)
    valid: np.ndarray          # [T, h, w] bool target validity
    anchors: object            # ViewSet of frame 0 (eight anchors in increasing ego yaw, masks = observed)
    centre: np.ndarray         # [T, 406, 616, 3] uint8 yaw-0 views, centre[0] == anchors.images[0]
    coverage_ratio: float      # frame-0 geometric coverage of the ERP (before masks)
    cloud_masks: np.ndarray | None
    rig_masks: dict


def center_only_rig(rig):
    """Keep just the centre camera and preserve the full rig's projection centre."""
    return replace(rig, cameras=(rig.camera(rig.center_camera),),
                   projection={**rig.projection, "center": rig.projection_center().tolist()})


def build_clip_frames(frames: dict, masks: dict, rig, intermediate_size, out_size, *, rig_masks="on") -> ClipFrames:
    """``frames``: camera id -> uint8 ``[T,H,W,3]``; ``masks``: camera id -> bool ``[T,H,W]``."""
    from .geometry.erp import downsample_erp
    from .geometry.rig_masks import rig_remove_mask
    from .geometry.rigs import project_rig_to_view

    if rig_masks not in ("on", "off"):
        raise ManifestError("--rig_masks must be 'on' or 'off'")
    masks_enabled = rig_masks == "on"
    remove, shares = rig_remove_mask(rig, intermediate_size, enabled=masks_enabled)
    center_id = rig.center_camera
    count = {cam: len(value) for cam, value in frames.items()}
    num_frames = count[center_id]
    side_counts = {n for cam, n in count.items() if cam != center_id}
    if side_counts not in (set(), {1}, {num_frames}):
        raise ClipError(f"cameras decoded different frame counts: {count}")
    v4 = side_counts == {1}
    center_rig = center_only_rig(rig)
    rgb, valid, centre = [], [], []
    anchors, cloud_masks, coverage_ratio = None, None, 0.0
    for k in range(num_frames):
        frame_rig = center_rig if v4 and k > 0 else rig
        images = {cam: frames[cam][k] for cam in frame_rig.ids}
        frame_masks = {cam: masks[cam][k] for cam in frame_rig.ids if cam in masks}
        erp, coverage, observed = observed_erp(images, frame_masks, frame_rig, intermediate_size)
        small, small_observed = downsample_erp(erp, observed & ~remove, out_size)
        rgb.append(np.where(small_observed[..., None], small, np.uint8(0)).astype(np.uint8))
        valid.append(small_observed)
        if k == 0:
            anchors = build_rig_anchor_views(images, rig, frame_masks)
            if masks_enabled:
                cloud_masks = rig_anchor_cloud_masks(images, rig)
            centre.append(anchors.images[0])
            coverage_ratio = float(coverage.mean())
        else:
            view, _ = project_rig_to_view({center_id: images[center_id]}, center_rig, 0.0)
            centre.append(view)
    return ClipFrames(np.stack(rgb), np.stack(valid), anchors, np.stack(centre), coverage_ratio, cloud_masks,
                      {"applied": masks_enabled, "removed_shares": shares})


# ------------------------------------------------------------------------------------------ captions
def _normalize_caption(content: str) -> str:
    """Normalize the content as the captioning tool does, with the quality prefix."""
    content = str(content).strip()
    if content.startswith(QUALITY_PREFIX):
        content = content[len(QUALITY_PREFIX):].strip()
    content = re.sub(r"\s+", " ", content)
    if content and content[0].islower():
        content = content[0].upper() + content[1:]
    if content and content[-1] not in ".!?":
        content += "."
    return f"{QUALITY_PREFIX} {content}" if content else QUALITY_PREFIX


def parse_caption_output(text: str) -> str:
    """Model output -> caption (JSON ``content_caption`` / ``caption``, else the cleaned text)."""
    text = text.strip()
    data = None
    for candidate in (text, (re.search(r"\{.*\}", text, flags=re.DOTALL) or [None])[0]):
        if candidate:
            try:
                data = json.loads(candidate)
                break
            except (json.JSONDecodeError, TypeError):
                data = None
    if isinstance(data, dict):
        if "content_caption" in data:
            return _normalize_caption(data["content_caption"])
        if "caption" in data:
            return _normalize_caption(data["caption"])
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"^caption\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    return _normalize_caption(text.strip('"'))


def caption_frame_indices(num_frames: int, count: int = CAPTION_SAMPLE_FRAMES) -> list:
    return [int(i) for i in np.linspace(0, num_frames - 1, num=min(count, num_frames), dtype=int)]


class QwenVideoCaptioner:
    """Qwen2.5-VL (repo/revision pinned in ``pwp/model_zoo.json``) on 8 uniform frames, greedy, 160 tokens."""

    def __init__(self, device: str = "cuda"):
        from .zoo import load_zoo

        qwen = load_zoo()["qwen"]
        self.repo_id, self.revision, self.device = qwen["repo_id"], qwen["revision"], device
        self._backend = None

    @property
    def source(self) -> str:
        return f"qwen:{self.repo_id}@{self.revision}"

    def _load(self):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        processor = AutoProcessor.from_pretrained(self.repo_id, revision=self.revision)
        kwargs = {"torch_dtype": dtype, "revision": self.revision}
        if self.device.startswith("cuda"):
            kwargs["device_map"] = {"": self.device}
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.repo_id, **kwargs)
        if not self.device.startswith("cuda"):
            model = model.to(self.device)
        self._backend = (torch, processor, model.eval())

    def __call__(self, frames: np.ndarray) -> str:
        from PIL import Image

        if self._backend is None:
            self._load()
        torch, processor, model = self._backend
        images = [Image.fromarray(frames[i]) for i in caption_frame_indices(len(frames))]
        content = [{"type": "image", "image": image} for image in images] + [{"type": "text", "text": CAPTION_PROMPT}]
        text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True)
        inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to(self.device)
        with torch.no_grad():
            generated = model.generate(**inputs, max_new_tokens=CAPTION_MAX_NEW_TOKENS, do_sample=False)
        output = processor.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False)[0]
        return parse_caption_output(output)

    def close(self):
        if self._backend is not None:
            torch = self._backend[0]
            self._backend = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def default_captioner(device: str):
    """``pwp.prompts.caption_video_frames(frames, device=...)`` if Stage 4's module provides it, else Qwen here."""
    try:
        import importlib

        prompts = importlib.import_module("pwp.prompts")
        caption = getattr(prompts, "caption_video_frames", None)
    except ImportError:
        caption = None
    if callable(caption):
        class _External:
            source = getattr(prompts, "CAPTION_SOURCE", "pwp.prompts")

            def __call__(self, frames):
                return caption(frames, device=device)

            def close(self):
                pass

        return _External()
    return QwenVideoCaptioner(device)


# ------------------------------------------------------------------------------------- orchestration
@dataclass
class PrepareOptions:
    out: Path
    rig_name: str | None = None
    rig_json: Path | None = None
    prompts: dict | None = None
    auto_prompt: bool = False
    resume: bool = False
    num_frames: int = layout.NUM_FRAMES
    fps: float = layout.FPS
    sampling: str = DEFAULT_SAMPLING
    device: str = "cuda"
    render_device: str = "cpu"
    out_size: tuple = layout.ERP_SIZE
    intermediate_size: tuple = (2048, 1024)
    rig_masks: str = "on"


def _load_rig(options: PrepareOptions, spec: ClipSpec | None = None):
    from .geometry.rigs import RigError, load_preset, load_rig_json

    try:
        if spec is not None and spec.calibration is not None:
            return load_rig_json(spec.calibration), "row"
        if options.rig_json is not None:
            return load_rig_json(options.rig_json), "rig_json"
        return load_preset(options.rig_name), f"preset:{options.rig_name}"
    except RigError as error:
        raise ManifestError(str(error)) from error


def _warn_center_camera(rig, what: str) -> None:
    from .run import center_camera_warning

    warning = center_camera_warning(rig)
    if warning is not None:
        print(f"warning: {what}: {warning}", file=sys.stderr)


def source_hash(spec: ClipSpec) -> str:
    files = {label: layout.sha256_file(path) for label, path in spec.source_files}
    return layout.sha256_json({"row": spec.row, "files": files})


def config_hash(rig, options: PrepareOptions, caption_source: str, caption_text: str | None,
                input_form: str = "all_frames") -> str:
    from .geometry.pi3_reconstruction import PI3_REPO_ID, PI3_REVISION

    return layout.sha256_json({
        "schema": layout.MANIFEST_SCHEMA, "rig": rig.to_json() if rig is not None else None, "num_frames": options.num_frames, "fps": options.fps,
        "sampling": options.sampling, "input_form": input_form,
        "projection": PI3_PROJECTION,
        "erp_size": list(options.out_size), "intermediate_erp_size": list(options.intermediate_size),
        "caption_source": caption_source, "caption": caption_text, "pi3": [PI3_REPO_ID, PI3_REVISION],
        "render_device": options.render_device,
        **({"rig_masks": options.rig_masks} if rig is not None else {}),
    })


def _row_is_current(split_dir: Path, row: dict | None, src: str, cfg: str) -> bool:
    if not row or row.get("source_sha256") != src or row.get("config_sha256") != cfg:
        return False
    for entry in row.get("files", {}).values():
        path = split_dir / entry.get("path", "")
        if not path.is_file() or layout.sha256_file(path) != entry.get("sha256"):
            return False
    return True


def _is_still(path: Path) -> bool:
    from PIL import Image

    image_format = Image.registered_extensions().get(path.suffix.lower())
    return image_format is not None and image_format != "MPEG"


def _input_form(spec: ClipSpec, center: str) -> str:
    """Decode at most two frames per side camera to distinguish single frames from videos."""
    import imageio

    single, temporal = [], []
    for cam, path in spec.cameras.items():
        if cam == center:
            continue
        if _is_still(path):
            single.append(cam)
            continue
        with imageio.get_reader(str(path), format="FFMPEG") as reader:
            frames = iter(reader)
            if next(frames, None) is None:
                raise ClipError(f"{spec.id}: camera {cam!r} has no decodable frames")
            (single if next(frames, None) is None else temporal).append(cam)
    if single and temporal:
        raise ClipError(f"{spec.id}: cameras {single} have only one frame, but cameras {temporal} have multiple; "
                        "every non-centre camera must use the same input form")
    return "v4" if single else "all_frames"


def decode_clip(spec: ClipSpec, window: Window, rig):
    from PIL import Image

    frames, masks, decoded_fps = {}, {}, {}
    for camera in rig.cameras:
        path, indices = spec.cameras[camera.id], window.indices[camera.id]
        try:
            if _is_still(path):
                if indices != [0]:
                    raise ClipError(f"{spec.id}: camera {camera.id!r} is too short: {path.name} has only one frame")
                with Image.open(path) as image:
                    if getattr(image, "n_frames", 1) != 1:
                        raise ClipError(f"{spec.id}: camera {camera.id!r} image {path.name} must contain one frame")
                    video, fps = np.asarray(image.convert("RGB"))[None], None
            else:
                video, fps = layout.read_video(path, indices)
        except layout.DataError as error:
            raise ClipError(str(error)) from error
        if video.shape[1:3] != (camera.height, camera.width):
            raise ClipError(f"{spec.id}: camera {camera.id!r} input is {video.shape[2]}x{video.shape[1]}, "
                            f"calibration declares {camera.width}x{camera.height}")
        frames[camera.id], decoded_fps[camera.id] = video, fps
        if camera.id in spec.masks:
            masks[camera.id] = load_mask_frames(spec.masks[camera.id], window.indices[camera.id],
                                                (camera.height, camera.width))
    return frames, masks, decoded_fps


def prepare_dataset(manifest, options: PrepareOptions, pi3_loader=None, forward=None, captioner=None, log=print) -> int:
    """Prepare every clip of ``manifest`` into ``options.out``; returns the number of failed clips."""
    from .geometry import video as split_video
    from .geometry.pi3_reconstruction import PI3_REPO_ID, PI3_REVISION

    if options.sampling not in SAMPLING_MODES:
        raise ManifestError(f"--sampling must be one of {list(SAMPLING_MODES)}, got {options.sampling!r}")
    if options.rig_masks not in ("on", "off"):
        raise ManifestError("--rig_masks must be 'on' or 'off'")
    specs = parse_manifest(manifest)
    erp = specs[0].kind == "erp_video"
    if erp and (options.rig_name is not None or options.rig_json is not None):
        raise ManifestError("--rig / --rig_json are not allowed with erp_video rows")
    if not erp and options.rig_name is None and options.rig_json is None:
        raise ManifestError("camera rows need --rig PRESET or --rig_json FILE")
    base_rig, base_source = (None, None) if erp else _load_rig(options)
    if not erp:
        _warn_center_camera(base_rig, "the rig")
    rigs = {}
    for spec in specs:
        if erp:
            rigs[spec.id] = (None, None)
            continue
        rig, rig_source = (base_rig, base_source) if spec.calibration is None else _load_rig(options, spec)
        if spec.calibration is not None:
            _warn_center_camera(rig, f"{spec.id}: the row calibration")
        if set(spec.cameras) != set(rig.ids):
            raise ManifestError(f"{spec.id}: cameras {sorted(spec.cameras)} must be exactly the rig cameras {sorted(rig.ids)}")
        rigs[spec.id] = (rig, rig_source)
    if options.prompts is not None and options.auto_prompt:
        raise ManifestError("Give exactly one of --prompts / --auto_prompt")
    if options.prompts is None and not options.auto_prompt:
        raise ManifestError("Give --prompts FILE or --auto_prompt")
    out = Path(options.out)
    existing = {split: layout.read_manifest(out / split) for split in layout.SPLITS}
    if not options.resume and any(existing.values()):
        raise ManifestError(f"{out} already holds prepared clips; pass --resume to continue or use a new --out")
    captioner_obj = None
    caption_source = "prompts_file"
    if options.auto_prompt:
        captioner_obj = captioner if captioner is not None else default_captioner(options.device)
        caption_source = getattr(captioner_obj, "source", "qwen")

    failures, staged, done = {}, [], 0
    model = None
    for spec in specs:
        rig, rig_source = rigs[spec.id]
        split_dir = out / spec.split
        caption_text = options.prompts[spec.id] if options.prompts is not None else None
        try:
            src = source_hash(spec)
            input_form = "erp_video" if erp else _input_form(spec, rig.center_camera)
            cfg = config_hash(rig, options, caption_source, caption_text, input_form)
            if options.resume and _row_is_current(split_dir, existing[spec.split].get(spec.id), src, cfg):
                log(f"[resume] {spec.split}/{spec.id}")
                done += 1
                continue
            stage = split_dir / ".staging" / spec.id
            stage_info = stage / "stage.json"
            if options.resume and stage_info.is_file():
                info = json.loads(stage_info.read_text(encoding="utf-8"))
                if info.get("source_sha256") == src and info.get("config_sha256") == cfg:
                    log(f"[resume-staged] {spec.split}/{spec.id}")
                    staged.append((spec, info))
                    continue
            if erp:
                info = prepare_erp_clip(spec, options, stage, src, cfg, pi3_loader, forward)
                staged.append((spec, info))
                log(f"[geometry] {spec.split}/{spec.id}: scale={info['trajectory']['scale']:.6g}")
                continue
            window = select_window(spec, rig.center_camera, options.num_frames, options.fps, options.sampling,
                                   log=log, input_form=input_form)
            frames, masks, decoded_fps = decode_clip(spec, window, rig)
            clip = build_clip_frames(frames, masks, rig, options.intermediate_size, options.out_size,
                                     rig_masks=options.rig_masks)
            del frames, masks
            if not clip.valid[0].any():
                raise ClipError(f"{spec.id}: frame 0 has no observed pixel")
            if model is None:
                model = (pi3_loader or (lambda: split_video_load(options.device)))()
            from .geometry.views import images_to_pi3_tensor

            anchors = clip.anchors.pi3_input()
            centre = images_to_pi3_tensor(clip.centre)
            result = split_video.split_pcd_video(model, anchors, centre, clip.cloud_masks, size=options.out_size,
                                                 render_device=options.render_device,
                                                 forward=forward or split_video.pi3_forward)
            del anchors, centre
            if stage.exists():
                shutil.rmtree(stage)
            paths = layout.clip_relpaths(spec.id)
            layout.write_video(stage / paths["rgb"], clip.rgb, options.fps)
            layout.write_video(stage / paths["pcd"], result.frames, options.fps)          # PCD is not masked
            layout.write_video(stage / paths["mask"], layout.mask_to_frames(clip.valid), options.fps, lossless=True)
            info = {
                "source_sha256": src, "config_sha256": cfg,
                "projection": PI3_PROJECTION,
                "rig_masks": clip.rig_masks,
                "timing": {"mode": window.mode, "sampling": window.sampling, "source_fps": window.source_fps,
                           "input_form": input_form,
                           "center_camera": rig.center_camera, "fps": options.fps,
                           "target_times_ns": window.target_ns, "frame_indices": window.indices,
                           "max_sync_offset_ms": window.max_offset_ns / 1e6, "decoded_fps": decoded_fps},
                "calibration": {"source": rig_source, "rig_sha256": layout.sha256_json(rig.to_json()),
                                "center_camera": rig.center_camera, "camera_ids": list(rig.ids),
                                "nominal": bool(rig.meta.get("nominal", False))},
                "alignment": {"scale": result.scale, "valid_pixels": result.valid_pixels,
                              "num_points": result.num_points, "conf_threshold": 0.3, "min_shared_pixels": 500,
                              "scale_pixels": "frame-0 run confidence >= 0.3"},
                "coverage": {"frame0_erp_coverage": clip.coverage_ratio,
                             "frame0_valid_ratio": float(clip.valid[0].mean()),
                             "mean_valid_ratio": float(clip.valid.mean())},
            }
            stage_info.write_text(json.dumps(info, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
            staged.append((spec, info))
            log(f"[geometry] {spec.split}/{spec.id}: scale={result.scale:.6g} shared_pixels={result.valid_pixels}")
            del clip, result
        except (ClipError, layout.DataError, ValueError, RuntimeError, OSError) as error:
            failures[f"{spec.split}/{spec.id}"] = str(error)
            log(f"[failed] {spec.split}/{spec.id}: {error}")
    if model is not None:
        del model
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    rows_by_split = {split: dict(rows) for split, rows in existing.items()}
    for spec, info in staged:
        split_dir = out / spec.split
        stage = split_dir / ".staging" / spec.id
        paths = erp_relpaths(spec.id) if erp else layout.clip_relpaths(spec.id)
        try:
            if options.prompts is not None:
                caption = layout.check_caption(options.prompts[spec.id], spec.id)
                caption = ensure_quality_prefix(caption)
            else:
                rgb, _ = layout.read_video(stage / paths["rgb"])
                caption = layout.check_caption(captioner_obj(rgb), spec.id)
                caption = ensure_quality_prefix(caption)
            layout.write_prompt(stage / paths["prompt"], caption)
            files = {}
            for key, relative in paths.items():
                target = split_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                (stage / relative).replace(target)
                files[key] = {"path": relative, "sha256": layout.sha256_file(target)}
            row = {"id": spec.id, "split": spec.split, "schema": layout.MANIFEST_SCHEMA,
                   "num_frames": options.num_frames, "fps": options.fps, "erp_size": list(options.out_size),
                   "intermediate_erp_size": list(options.intermediate_size), "files": files,
                   "prompt_source": caption_source, "caption": caption, "quality_prefix": QUALITY_PREFIX,
                   "pcd_masked": False,
                   "pi3": {"repo_id": PI3_REPO_ID, "revision": PI3_REVISION}}
            if erp:
                row["kind"] = "erp_video"
            row.update(info)
            rows_by_split[spec.split][spec.id] = row
            layout.write_manifest(split_dir, rows_by_split[spec.split])
            shutil.rmtree(stage)
            done += 1
            log(f"[done] {spec.split}/{spec.id}")
        except (layout.DataError, ValueError, RuntimeError, OSError) as error:
            failures[f"{spec.split}/{spec.id}"] = str(error)
            log(f"[failed] {spec.split}/{spec.id}: {error}")
    if captioner_obj is not None and hasattr(captioner_obj, "close"):
        captioner_obj.close()
    for split in layout.SPLITS:
        staging = out / split / ".staging"
        if staging.is_dir() and not any(staging.iterdir()):
            staging.rmdir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "failures.json").write_text(json.dumps(failures, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"prepared {done}/{len(specs)} clips, {len(failures)} failed" + (" (see failures.json)" if failures else ""))
    if not failures:
        log(f"Train with: pwp_train.py stage{1 if erp else 2} --data {out}/train " + ("" if erp else "--init PwP-Stage1-360 ") + "--out RUN")
    return len(failures)


def erp_relpaths(clip_id: str) -> dict:
    layout.check_clip_id(clip_id)
    return {"rgb": f"rgb_videos/{clip_id}.mp4", "pcd": f"pcd_videos/{clip_id}_pcd.mp4",
            "prompt": f"captions/{clip_id}.json"}


def prepare_erp_clip(spec, options, stage, src, cfg, pi3_loader, forward):
    import imageio
    from types import SimpleNamespace
    from .geometry import erp as erp_mod
    from .geometry.pi3_reconstruction import reconstruct_still
    from .geometry.renderer import render_erp_pcd_video
    from .geometry.trajectories import compose_with_camera0
    from .geometry.views import views_for_erp_input
    from .observation import _resize_erp_input, _video_views
    from .run import _video_trajectory

    path = spec.cameras["erp_video"]
    with imageio.get_reader(str(path), format="FFMPEG", output_params=["-vsync", "0"]) as reader:
        rate = float(reader.get_meta_data().get("fps", 0.0) or 0.0)
    if spec.cfr_fps is None and spec.timestamps is None:
        if not math.isfinite(rate) or rate <= 0:
            raise ClipError(f"{spec.id}: video has no valid frame rate")
        spec = replace(spec, cfr_fps=rate)
    window = select_window(spec, "erp_video", options.num_frames, options.fps, options.sampling)
    indices = window.indices["erp_video"]
    selected = []
    with imageio.get_reader(str(path), format="FFMPEG", output_params=["-vsync", "0"]) as reader:
        for index, frame in enumerate(reader):
            if index == indices[len(selected)]:
                selected.append(np.asarray(frame, dtype=np.uint8)[..., :3])
                if len(selected) == len(indices):
                    break
    if len(selected) < len(indices):
        raise ClipError(f"--video needs at least {options.num_frames} frames, found {len(selected)}")
    rgb = np.stack([erp_mod.normalize_erp(_resize_erp_input(frame), options.out_size) for frame in selected])
    # Observation and forward views use inference's normalization and projection at its fixed size.
    observation_erp = erp_mod.normalize_erp(_resize_erp_input(selected[0]))
    view_set = views_for_erp_input(observation_erp)
    observation = {"caption_images": list(view_set.images)}
    plan = SimpleNamespace(mode="erp", rig=None, video_path=path)
    views, ignored = _video_views(plan, observation, frames=selected, num_frames=options.num_frames)
    model = (pi3_loader or (lambda: split_video_load(options.device)))()
    try:
        recon = reconstruct_still(model, view_set.pi3_input(), forward=forward)
        relative, trajectory = _video_trajectory(model, recon, views, ignored, forward=forward)
        world = compose_with_camera0(recon.camera0_c2w, relative)
        pcd, _ = render_erp_pcd_video(recon.points, recon.colors, world, options.out_size,
                                      device=options.render_device)
    finally:
        del model
    if stage.exists():
        shutil.rmtree(stage)
    paths = erp_relpaths(spec.id)
    layout.write_video(stage / paths["rgb"], rgb, options.fps)
    layout.write_video(stage / paths["pcd"], pcd, options.fps)
    info = {"source_sha256": src, "config_sha256": cfg, "trajectory": trajectory,
            "timing": {"mode": window.mode, "sampling": window.sampling, "source_fps": window.source_fps,
                       "fps": options.fps, "target_times_ns": window.target_ns,
                       "frame_indices": window.indices, "decoded_fps": rate}}
    (stage / "stage.json").write_text(json.dumps(info, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return info


def validate_dataset(root):
    split_dirs = layout.find_split_dirs(root)
    kinds = [set(row.get("kind", "cameras") for row in layout.read_manifest(split).values()) for split in split_dirs]
    if not any("erp_video" in kind for kind in kinds):
        return layout.validate_dataset(root, log=lambda _line: None)
    checked = 0
    for split, kind in zip(split_dirs, kinds):
        if kind != {"erp_video"}:
            return layout.ValidationResult(False, checked, split.name, "mixed or unknown clip kinds")
        rows = layout.read_manifest(split)
        found = {"rgb_videos": layout._stems(split / "rgb_videos", "", ".mp4"),
                 "pcd_videos": layout._stems(split / "pcd_videos", "_pcd", ".mp4"),
                 "captions": layout._stems(split / "captions", "", ".json")}
        for clip_id in sorted(set(rows) | set().union(*found.values())):
            try:
                if clip_id not in rows:
                    raise layout.DataError("files present but no manifest row")
                missing = [folder for folder, ids in found.items() if clip_id not in ids]
                if missing:
                    raise layout.DataError(f"missing in {', '.join(missing)}")
                row = rows[clip_id]
                paths = erp_relpaths(clip_id)
                files = row.get("files", {})
                if {key: files.get(key, {}).get("path") for key in paths} != paths:
                    raise layout.DataError("manifest paths differ from Stage I loader layout")
                for key, relative in paths.items():
                    if layout.sha256_file(split / relative) != files[key].get("sha256"):
                        raise layout.DataError(f"{relative}: sha256 differs from manifest")
                layout.read_prompt(split / paths["prompt"])
                for key in ("rgb", "pcd"):
                    frames, fps = layout.read_video(split / paths[key])
                    if frames.shape != (row["num_frames"], row["erp_size"][1], row["erp_size"][0], 3):
                        raise layout.DataError(f"{paths[key]}: incorrect size or frame count")
                    if fps and abs(fps - row["fps"]) > 1e-3 * row["fps"]:
                        raise layout.DataError(f"{paths[key]}: incorrect fps")
            except (layout.DataError, OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                return layout.ValidationResult(False, checked, f"{split.name}/{clip_id}", str(error))
            checked += 1
    return layout.ValidationResult(True, checked)


def split_video_load(device: str):
    from .geometry.pi3_reconstruction import load_pi3

    return load_pi3(device=device)


# ----------------------------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pwp_prepare_data.py",
        description="Prepare PwP Stage I data from erp_video manifest rows or Stage II data from synchronized multi-camera videos and calibration, "
                    "or validate a prepared folder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Output per split: rgb_videos/<id>.mp4 (target, black where invalid), pcd_videos/<id>_pcd.mp4 "
            "(point-cloud control, not masked), mask/<id>_mask.mp4 (white = valid), prompts/<id>_prompt.json, "
            "manifest.jsonl. Train with: pwp_train.py stage2 --data <out>/train --init PwP-Stage1-360 --out RUN"
        ),
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path, help="JSONL, one clip per line (see the module docstring)")
    mode.add_argument("--validate", type=Path, metavar="DIR", help="decode and check a prepared folder (or split)")
    rig = parser.add_mutually_exclusive_group()
    rig.add_argument("--rig", choices=("nuscenes6", "waymo5", "av2_ring7"), help="calibration preset")
    rig.add_argument("--rig_json", type=Path, help="rig_json v1 calibration file")
    parser.add_argument("--rig_masks", choices=("on", "off"), default="on",
                        help="geometric observation masks for rig clips (default on)")
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument("--prompts", type=Path, help='captions: JSON {"<id>": "..."} or JSONL {"id","caption"} rows')
    prompt.add_argument("--auto_prompt", action="store_true", help="caption each prepared clip with Qwen2.5-VL")
    parser.add_argument("--out", type=Path, help="output folder (split folders are created inside)")
    parser.add_argument("--resume", action="store_true", help="skip clips whose source and config hashes match")
    parser.add_argument("--num_frames", type=int, default=layout.NUM_FRAMES, help="frames per clip (default 93)")
    parser.add_argument("--fps", type=float, default=layout.FPS,
                        help="output frame rate written to the videos (default 10); with --sampling resample also "
                             "the rate of the sampling time grid")
    parser.add_argument("--sampling", choices=SAMPLING_MODES, default=DEFAULT_SAMPLING,
                        help="consecutive (default): use matching consecutive source indices across cameras, labelled --fps; "
                             "resample: match source timestamps to output times at --fps")
    parser.add_argument("--device", default="cuda", help="Pi3 / Qwen device (default cuda)")
    parser.add_argument("--render_device", default="cpu", choices=("cpu", "cuda"),
                        help="PCD splatting device (default cpu: deterministic)")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.validate is not None:
        extra = [name for name in ("manifest", "rig", "rig_json", "prompts", "out") if getattr(args, name)]
        if extra or args.auto_prompt or args.resume:
            parser.error("--validate takes only the folder to check")
        try:
            result = validate_dataset(args.validate)
        except layout.DataError as error:
            print(f"FAIL: {error}", file=sys.stderr)
            return 1
        print(result.line())
        return 0 if result.ok else 1
    if args.prompts is None and not args.auto_prompt:
        parser.error("--manifest needs --prompts FILE or --auto_prompt")
    if args.out is None:
        parser.error("--manifest needs --out DIR")
    if args.num_frames != layout.NUM_FRAMES:
        print(f"warning: the Stage II loader reads {layout.NUM_FRAMES}-frame windows; --num_frames {args.num_frames} "
              "clips are only usable if they are at least that long", file=sys.stderr)
    try:
        specs_ids = None
        prompts = None
        if args.prompts is not None:
            specs_ids = [spec.id for spec in parse_manifest(args.manifest)]
            prompts = load_prompts(args.prompts, specs_ids)
        options = PrepareOptions(out=args.out, rig_name=args.rig, rig_json=args.rig_json, prompts=prompts,
                                 auto_prompt=args.auto_prompt, resume=args.resume, num_frames=args.num_frames,
                                 fps=args.fps, sampling=args.sampling, device=args.device,
                                 render_device=args.render_device, rig_masks=args.rig_masks)
        failed = prepare_dataset(args.manifest, options)
    except ManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 1 if failed else 0


__all__ = [
    "ClipError", "ClipSpec", "DEFAULT_SAMPLING", "ManifestError", "PrepareOptions", "QwenVideoCaptioner",
    "SAMPLING_MODES", "Window", "build_clip_frames", "consecutive_window",
    "build_parser", "caption_frame_indices", "config_hash", "load_prompts", "main", "observed_erp", "parse_caption_output",
    "parse_manifest", "prepare_dataset", "select_window", "source_hash",
]
