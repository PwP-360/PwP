# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""On-disk layout of PwP Stage II training data, its manifest, and ``pwp_prepare_data.py --validate``.

The layout is the one the Stage II loader reads (``SingleViewTransferDatasetTargetLossMask`` with the
``pwp_geometry_stage2`` experiment). Per split directory
(``--data`` of ``pwp_train.py stage2`` points at it)::

    <split>/rgb_videos/<id>.mp4          target RGB Y: partial ERP, black where the mask is invalid
    <split>/pcd_videos/<id>_pcd.mp4      point-cloud (PCD) control video, NOT masked
    <split>/mask/<id>_mask.mp4           target-validity mask video, white (>= 128) = valid
    <split>/prompts/<id>_prompt.json     {"caption": "..."}
    <split>/manifest.jsonl               one JSON row per clip (relative paths, sha256, timing, calibration,
                                         alignment stats, source/config hashes for --resume)

Stage II loader and encoder settings:

* folders / suffixes / threshold / white = valid / 93 frames:
  ``configs/vid2vid_transfer/defaults/dataloader_local_target_loss_mask.py:22,27-42`` and
  ``experiments/singleview/cosmos_singleview_target_loss_mask.py:57-69``;
  path patterns ``singleview_dataset_target_loss_mask.py:82-89,139-141``; mask decode ``:186-198``.
* ``pwp_train.py stage2`` sets ``dataloader_train.dataset.control_video_suffix=_pcd``.
* prompt JSON: the loader takes a non-empty ``caption``/``text``/``prompt`` string
  (``singleview_dataset_target_loss_mask.py:163-178``); the captioner writes ``{"caption": ...}``.
* black threshold 24 and invalid-non-black ratio 0.05 (the loader's strict masked-target diagnostic,
  ``dataloader_local_target_loss_mask.py:46-50``); minimum valid ratio 0.01
  (``cosmos_singleview_target_loss_mask.py:47``, ``target_loss_mask_min_valid_ratio``).
* Encode RGB frames as H.264 with ``macro_block_size=None``. Encode masks losslessly
  (``-qp 0``) so they decode to two levels (0 and either 253 or 255, depending on ffmpeg).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RGB_DIR = "rgb_videos"
PCD_DIR = "pcd_videos"
PCD_SUFFIX = "_pcd"
MASK_DIR = "mask"
MASK_SUFFIX = "_mask"
PROMPT_DIR = "prompts"
PROMPT_SUFFIX = "_prompt"
PROMPT_KEYS = ("caption", "text", "prompt")
MASK_THRESHOLD = 128
MASK_WHITE_IS_VALID = True
BLACK_THRESHOLD = 24
MAX_INVALID_NONBLACK_RATIO = 0.05
MIN_VALID_RATIO = 0.01
NUM_FRAMES = 93
FPS = 10.0            # PCD render rate in frames per second
ERP_SIZE = (1024, 512)
MANIFEST_NAME = "manifest.jsonl"
SPLITS = ("train", "val", "test")
MANIFEST_SCHEMA = "pwp-stage2-data-v1"
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")


class DataError(ValueError):
    """Invalid prepared data (the message names the clip)."""


# ----------------------------------------------------------------------------------------------- paths
def check_clip_id(clip_id) -> str:
    """Ids become file stems; the loader keys samples by ``Path(video).stem`` and strips ``.mp4``."""
    if not isinstance(clip_id, str) or not ID_PATTERN.match(clip_id):
        raise DataError(f"Invalid clip id {clip_id!r}: use 1-128 characters [A-Za-z0-9_-], starting with a letter "
                        "or digit (ids become file names)")
    return clip_id


def clip_relpaths(clip_id: str) -> dict:
    """Paths of one clip relative to its split directory, exactly as the Stage II loader builds them."""
    check_clip_id(clip_id)
    return {
        "rgb": f"{RGB_DIR}/{clip_id}.mp4",
        "pcd": f"{PCD_DIR}/{clip_id}{PCD_SUFFIX}.mp4",
        "mask": f"{MASK_DIR}/{clip_id}{MASK_SUFFIX}.mp4",
        "prompt": f"{PROMPT_DIR}/{clip_id}{PROMPT_SUFFIX}.json",
    }


def sha256_file(path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------- video I/O
def write_video(path, frames, fps: float, lossless: bool = False) -> None:
    """Write uint8 ``[T,H,W,3]`` frames as H.264 MP4."""
    import imageio

    frames = np.asarray(frames)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected uint8 [T, H, W, 3] frames, got {frames.dtype} {frames.shape}")
    kwargs = {"fps": float(fps), "codec": "libx264", "macro_block_size": None}
    if lossless:
        kwargs.update(quality=None, ffmpeg_params=["-qp", "0"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), format="FFMPEG", **kwargs)
    try:
        for frame in frames:
            writer.append_data(np.ascontiguousarray(frame))
    finally:
        writer.close()


def read_video(path, indices=None):
    """Decode a video sequentially; returns (uint8 ``[T,H,W,3]``, fps).

    ``indices`` (strictly increasing) keeps only those frames; decoding stops after the last one and a
    video that ends earlier raises ``DataError`` ("short").
    """
    import imageio

    wanted = None if indices is None else [int(i) for i in indices]
    if wanted is not None and any(b <= a for a, b in zip(wanted, wanted[1:])):
        raise ValueError("Frame indices must be strictly increasing")
    reader = imageio.get_reader(str(path), format="FFMPEG")
    frames = []
    decoded = 0
    try:
        fps = float(reader.get_meta_data().get("fps", 0.0) or 0.0)
        position = iter(wanted) if wanted is not None else None
        target = next(position, None) if position is not None else None
        for index, frame in enumerate(reader):
            decoded = index + 1
            if position is None:
                frames.append(np.asarray(frame)[..., :3])
                continue
            if index == target:
                frames.append(np.asarray(frame)[..., :3])
                target = next(position, None)
                if target is None:
                    break
    finally:
        reader.close()
    if wanted is not None and len(frames) != len(wanted):
        raise DataError(f"{Path(path).name}: video is too short, needs frame {wanted[len(frames)]} "
                        f"but has only {decoded} decodable frames")
    if not frames:
        raise DataError(f"{Path(path).name}: no decodable frames")
    return np.stack(frames).astype(np.uint8, copy=False), fps


def mask_to_frames(valid: np.ndarray) -> np.ndarray:
    """bool ``[T,H,W]`` (True = valid) -> uint8 ``[T,H,W,3]`` white = valid."""
    valid = np.asarray(valid, dtype=bool)
    return np.repeat((valid * np.uint8(255)).astype(np.uint8)[..., None], 3, axis=-1)


def frames_to_valid(frames: np.ndarray) -> np.ndarray:
    """Decoded mask frames -> bool valid ``[T,H,W]`` exactly as the loader (channel mean >= 128)."""
    gray = np.asarray(frames, dtype=np.float32)
    if gray.ndim == 4:
        gray = gray.mean(axis=-1)
    return gray >= MASK_THRESHOLD if MASK_WHITE_IS_VALID else gray < MASK_THRESHOLD


# --------------------------------------------------------------------------------------------- prompts
def write_prompt(path, caption: str) -> None:
    caption = check_caption(caption, Path(path).name)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"caption": caption}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_caption(caption, where: str) -> str:
    if not isinstance(caption, str) or not caption.strip():
        raise DataError(f"{where}: caption must be a non-empty string")
    return caption.strip()


def read_prompt(path) -> str:
    """Same rules as the loader's ``_load_caption``: JSON string, or a dict with caption/text/prompt."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, str):
        prompt = data
    elif isinstance(data, dict):
        prompt = data.get("caption", data.get("text", data.get("prompt", "")))
    else:
        prompt = ""
    return check_caption(prompt, Path(path).name)


# -------------------------------------------------------------------------------------------- manifest
def read_manifest(split_dir) -> dict:
    """``{id: row}`` of ``<split>/manifest.jsonl`` (empty if absent); duplicate ids are an error."""
    path = Path(split_dir) / MANIFEST_NAME
    rows = {}
    if not path.is_file():
        return rows
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise DataError(f"{MANIFEST_NAME}:{number}: invalid JSON ({error})") from error
        clip_id = check_clip_id(row.get("id"))
        if clip_id in rows:
            raise DataError(f"{MANIFEST_NAME}:{number}: duplicate clip id {clip_id!r}")
        rows[clip_id] = row
    return rows


def write_manifest(split_dir, rows: dict) -> None:
    """Atomically replace ``<split>/manifest.jsonl`` (rows sorted by id)."""
    path = Path(split_dir) / MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    text = "".join(json.dumps(rows[key], sort_keys=True, allow_nan=False) + "\n" for key in sorted(rows))
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


# -------------------------------------------------------------------------------------------- validate
@dataclass
class ValidationResult:
    ok: bool
    checked: int
    first_bad: str | None = None
    reason: str | None = None

    def line(self) -> str:
        if self.ok:
            return f"OK: {self.checked} clips valid"
        return f"FAIL {self.first_bad}: {self.reason}"


def find_split_dirs(root) -> list:
    root = Path(root)
    if (root / MANIFEST_NAME).is_file():
        return [root]
    splits = sorted(path for path in root.iterdir() if path.is_dir() and (path / MANIFEST_NAME).is_file()) \
        if root.is_dir() else []
    if not splits:
        raise DataError(f"No {MANIFEST_NAME} in {root} or its split folders; run pwp_prepare_data.py first")
    return splits


def _stems(directory: Path, suffix: str, extension: str) -> set:
    if not directory.is_dir():
        return set()
    ending = f"{suffix}{extension}"
    return {path.name[: -len(ending)] for path in directory.iterdir()
            if path.is_file() and path.name.endswith(ending) and len(path.name) > len(ending)}


def validate_clip(split_dir, row: dict) -> None:
    """Decode every stream of one clip and check it against the loader contract; raises ``DataError``."""
    split_dir = Path(split_dir)
    clip_id = check_clip_id(row.get("id"))
    paths = clip_relpaths(clip_id)
    files = row.get("files", {})
    if {key: files.get(key, {}).get("path") for key in paths} != paths:
        raise DataError(f"manifest paths {files} differ from the loader layout {paths}")
    for key, relative in paths.items():
        if not (split_dir / relative).is_file():
            raise DataError(f"missing {relative}")
        expected = files[key].get("sha256")
        if expected and sha256_file(split_dir / relative) != expected:
            raise DataError(f"{relative}: sha256 differs from the manifest (file changed after preparation)")
    read_prompt(split_dir / paths["prompt"])
    num_frames = int(row.get("num_frames", NUM_FRAMES))
    width, height = (int(v) for v in row.get("erp_size", ERP_SIZE))
    fps = float(row.get("fps", FPS))
    streams = {}
    for key in ("rgb", "pcd", "mask"):
        frames, stream_fps = read_video(split_dir / paths[key])
        if frames.shape[0] != num_frames:
            raise DataError(f"{paths[key]}: {frames.shape[0]} frames, expected {num_frames}")
        if frames.shape[1:3] != (height, width):
            raise DataError(f"{paths[key]}: {frames.shape[2]}x{frames.shape[1]}, expected {width}x{height}")
        if stream_fps and abs(stream_fps - fps) > 1e-3 * fps:
            raise DataError(f"{paths[key]}: {stream_fps} fps, expected {fps}")
        streams[key] = frames
    gray = streams["mask"].astype(np.float32).mean(axis=-1)
    ambiguous = float(((gray > BLACK_THRESHOLD) & (gray < 255 - BLACK_THRESHOLD)).mean())
    if ambiguous > MAX_INVALID_NONBLACK_RATIO:
        raise DataError(f"{paths['mask']}: not a binary mask ({ambiguous:.3%} of pixels are neither black nor white)")
    valid = frames_to_valid(streams["mask"])
    if not valid[0].any():
        raise DataError(f"{paths['mask']}: frame 0 has no valid (observed) pixel")
    ratio = float(valid.mean())
    if ratio < MIN_VALID_RATIO:
        raise DataError(f"{paths['mask']}: valid ratio {ratio:.4f} < {MIN_VALID_RATIO} (too little coverage)")
    invalid = ~valid
    if invalid.any():
        nonblack = streams["rgb"].max(axis=-1) > BLACK_THRESHOLD
        leak = float((nonblack & invalid).sum() / invalid.sum())
        if leak > MAX_INVALID_NONBLACK_RATIO:
            raise DataError(f"{paths['rgb']}: {leak:.3%} of invalid-mask pixels are not black (RGB/mask mismatch)")


def validate_dataset(root, log=print) -> ValidationResult:
    """Check pairing, then every clip in id order; stops at and reports the first bad clip."""
    checked = 0
    for split_dir in find_split_dirs(root):
        split = split_dir.name
        try:
            rows = read_manifest(split_dir)
        except DataError as error:
            return ValidationResult(False, checked, f"{split}/{MANIFEST_NAME}", str(error))
        ids = set(rows)
        found = {
            RGB_DIR: _stems(split_dir / RGB_DIR, "", ".mp4"),
            PCD_DIR: _stems(split_dir / PCD_DIR, PCD_SUFFIX, ".mp4"),
            MASK_DIR: _stems(split_dir / MASK_DIR, MASK_SUFFIX, ".mp4"),
            PROMPT_DIR: _stems(split_dir / PROMPT_DIR, PROMPT_SUFFIX, ".json"),
        }
        problems = {}
        for clip_id in sorted(ids | set().union(*found.values())):
            if clip_id not in ids:
                problems[clip_id] = "files present but no manifest row (unpaired or unfinished clip)"
                continue
            missing = [folder for folder, stems in found.items() if clip_id not in stems]
            if missing:
                problems[clip_id] = f"missing in {', '.join(missing)}"
        for clip_id in sorted(ids | set(problems)):
            reason = problems.get(clip_id)
            if reason is None:
                try:
                    validate_clip(split_dir, rows[clip_id])
                except (DataError, OSError, ValueError, json.JSONDecodeError) as error:
                    reason = str(error)
            if reason is not None:
                return ValidationResult(False, checked, f"{split}/{clip_id}", reason)
            checked += 1
            log(f"ok {split}/{clip_id}")
    return ValidationResult(True, checked)


__all__ = [
    "BLACK_THRESHOLD", "DataError", "ERP_SIZE", "FPS", "MANIFEST_NAME", "MASK_DIR", "MASK_SUFFIX", "MASK_THRESHOLD",
    "MAX_INVALID_NONBLACK_RATIO", "MIN_VALID_RATIO", "NUM_FRAMES", "PCD_DIR", "PCD_SUFFIX", "PROMPT_DIR",
    "PROMPT_SUFFIX", "RGB_DIR", "SPLITS", "ValidationResult", "check_clip_id", "clip_relpaths", "find_split_dirs",
    "frames_to_valid", "mask_to_frames", "read_manifest", "read_prompt", "read_video", "sha256_file", "sha256_json",
    "validate_clip", "validate_dataset", "write_manifest", "write_prompt", "write_video",
]
