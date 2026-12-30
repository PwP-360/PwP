# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Configuration and validation for inference runs."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import numpy as np

from . import inference, prompts, record, zoo
from .geometry.pi3_reconstruction import PI3_REVISION
from .geometry.rigs import PRESETS as RIG_PRESETS
from .geometry.rigs import Rig, RigError, load_preset, load_rig_json
from .geometry.single_view import DEFAULT_HFOV_DEG, HFOV_WARN_DEG
from .geometry.trajectories import PRESET_NAMES, load_poses_json

INPUT_MODES = ("erp", "image", "cameras")

MASK_PCD_CHOICES = ("auto", "on", "off")

FRAME_SCHEMA_VERSION = 1

DEFAULT_MAX_SKEW_NS = 50_000_000   # 50 ms: one 20 Hz lidar scan period, the camera trigger spread of driving rigs

_FRAME_TOP = {"schema_version", "capture_id", "timestamp_unit", "cameras"}

_FRAME_OPTIONAL = {"synchronized", "max_skew_ns", "notes"}

_FRAME_CAMERA = {"id", "image"}

_FRAME_CAMERA_OPTIONAL = {"timestamp_ns"}

_SHA = re.compile(r"^[0-9a-f]{40}$")

GUARDRAIL_NOTE = ("NVIDIA Open Model License, section 2.1: disabling or bypassing a guardrail of the model without a "
                  "substantially similar guardrail appropriate for your use case terminates your rights")

HFOV_AUTO = "auto"

INTERMEDIATES = "intermediates"

LOCAL_PRESET_ERROR = (
    "--model {name} is a local checkpoint, which does not say which stage it was trained as: pass "
    "--preset PwP-Stage1-360 or --preset PwP-Stage2-Driving (use PwP-Stage2-Driving for your own pwp_train.py "
    "stage2 checkpoints), or an explicit --mask_pcd on|off. The stages differ in the point-cloud control: Stage I "
    "trains with it black outside the frame-0 observation (--mask_pcd on), Stage II trains on the unmasked point "
    "cloud of pwp_prepare_data.py (--mask_pcd off), and inference must match the training.")

class ConfigError(ValueError):
    """Invalid pwp_run arguments (the CLI and the Gradio demo share this validator)."""

@dataclass(frozen=True)
class RunConfig:
    """User-level settings of one run; ``None`` means "use the default / the model preset"."""

    out: str
    erp: Optional[str] = None
    image: Optional[str] = None
    hfov: float | str | None = None    # degrees, or None/"auto" to resolve the FOV automatically
    cameras: Optional[str] = None
    rig: Optional[str] = None
    rig_json: Optional[str] = None
    trajectory: Optional[str] = None
    poses: Optional[str] = None
    prompt: Optional[str] = None
    auto_prompt: bool = False
    model: Optional[str] = None
    preset: Optional[str] = None
    seed: Optional[int] = None
    steps: Optional[int] = None
    guidance: Optional[float] = None
    erode_px: Optional[int] = None
    mask_pcd: str = "auto"
    disable_guardrails: bool = False
    pi3_revision: str = PI3_REVISION
    overwrite: bool = False
    keep_intermediates: bool = False
    negative_prompt: Optional[str] = None
    frame0_mode: str = "hardlock"
    lock_steps: Optional[int | list[int]] = None
    video: Optional[str] = None
    rig_masks: str = "on"

@dataclass(frozen=True)
class Plan:
    """A validated configuration for one inference run."""

    config: RunConfig
    mode: str
    input_path: Path
    hfov: Optional[float]              # explicit --hfov in degrees; otherwise resolve after Pi3
    rig: Optional[Rig]
    rig_source: Optional[str]
    rig_path: Optional[Path]
    frame: Optional[dict]
    trajectory: Optional[str]
    poses: Optional[np.ndarray]
    poses_path: Optional[Path]
    video_path: Optional[Path]
    prompt: Optional[str]
    auto_prompt: bool
    model: zoo.ModelSpec
    seed: int
    steps: int
    guidance: float
    frame0_mode: str
    erode_px: int
    mask_pcd: bool
    mask_pcd_source: str
    guardrails: bool
    pi3_revision: str
    out: Path
    overwrite: bool
    keep_intermediates: bool

@dataclass(frozen=True)
class RunResult:
    out: Path
    files: dict
    record: dict

def build_parser() -> argparse.ArgumentParser:
    names = zoo.model_names()
    parser = argparse.ArgumentParser(
        prog="pwp_run.py",
        description="Generate a 93-frame 360-degree PwP video from one still observation "
                    "(a panorama, one perspective image, or one synchronized multi-camera frame).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Outputs in --out: pwp.mp4 and pcd.mp4 (1024x512, 93 frames, 10 fps), comparison.mp4 (2048x512, "
               "PCD left, PwP right) and record.json. The default hardlock preserves the observation inside "
               "the frame-0 lock mask. Outside the mask, the model generates content in all frames, including frame 0.")
    source = parser.add_argument_group("input (exactly one)")
    source.add_argument("--erp", metavar="IMAGE", help="equirectangular 360 image, exactly 2:1")
    source.add_argument("--image", metavar="IMAGE", help="one perspective image")
    source.add_argument("--hfov", type=_hfov_arg, default=None, metavar="DEG",
                        help="horizontal field of view of --image in degrees (principal point at the centre). "
                             "With no camera calibration or numeric FOV, use the Pi3 estimate ('auto' or omit), "
                             f"falling back to {DEFAULT_HFOV_DEG:g} deg with a warning if unavailable. The estimate "
                             f"is recorded, and a difference over {HFOV_WARN_DEG:g} deg from a supplied FOV warns")
    source.add_argument("--cameras", metavar="FRAME.json",
                        help="one synchronized multi-camera frame: camera ids, image paths and capture times")
    source.add_argument("--rig", choices=RIG_PRESETS, help="camera rig preset for --cameras")
    source.add_argument("--rig_json", metavar="FILE",
                        help="camera rig description (rig_json v1) for --cameras, or one camera for --image")
    source.add_argument("--rig_masks", choices=("on", "off"), default="on",
                        help="geometric observation masks for --cameras and --image (default on)")
    motion = parser.add_argument_group("camera trajectory")
    motion.add_argument("--trajectory", choices=PRESET_NAMES, default=None,
                        help="driving path or in-place rotation (default straight)")
    motion.add_argument("--poses", metavar="FILE", help="custom 93 relative camera-to-world poses (poses v1 JSON)")
    motion.add_argument("--video", metavar="FILE",
                        help="follow a recording that starts at the input image (at least 93 frames)")
    text = parser.add_argument_group("prompt")
    prompt_source = text.add_mutually_exclusive_group()
    prompt_source.add_argument("--prompt", metavar="TEXT", help="text prompt")
    prompt_source.add_argument("--prompt_file", dest="prompt", type=_prompt_file_arg, metavar="FILE",
                               help="text prompt from a UTF-8 file")
    text.add_argument("--auto_prompt", action="store_true",
                      help="caption the observation with Qwen2.5-VL-7B-Instruct and add a camera-motion sentence "
                           "(needs the 'prompt' extra)")
    text.add_argument("--negative_prompt", metavar="TEXT", help="append text to the default negative prompt")
    model = parser.add_argument_group("model and sampling")
    model.add_argument("--model", metavar="NAME|LOCAL.pt", default=None,
                       help=f"released model ({', '.join(names)}; default {zoo.load_zoo()['default_model']}) "
                            "or a local checkpoint file (needs --preset or --mask_pcd on|off; pass --preset "
                            "PwP-Stage2-Driving for your own Stage II checkpoints)")
    model.add_argument("--preset", choices=names, default=None,
                       help="inference preset for a local --model checkpoint. "
                            "PwP-Stage1-360: point cloud black outside the observation (Stage I); "
                            "PwP-Stage2-Driving: unmasked point cloud, for checkpoints of pwp_train.py stage2")
    model.add_argument("--seed", type=int, default=None, help="random seed (default: model preset)")
    model.add_argument("--steps", type=int, default=None, help="denoising steps (default: model preset)")
    model.add_argument("--guidance", type=float, default=None, help="guidance scale (default: model preset)")
    model.add_argument("--frame0_mode", choices=inference.FRAME0_MODES, default="hardlock",
                       help="hardlock (default): faithful frame 0, locking observed pixels. "
                            "context: prompt can edit the scene; frame 0 is less faithful.")
    model.add_argument("--lock_steps", type=int, nargs="+", metavar="N", default=None,
                       help=f"hardlock only: 0..steps (clean default: {inference.DEFAULT_LOCK_STEPS}, clamped to steps); "
                            "fewer = smoother first frame, more = closer to the input")
    model.add_argument("--erode_px", type=int, default=None,
                       help="erode the frame-0 hardlock mask by this many pixels (default: model preset). "
                            "Only applies to hardlock with a partial observation.")
    model.add_argument("--mask_pcd", choices=MASK_PCD_CHOICES, default="auto",
                       help="make the point-cloud control black outside the frame-0 observation "
                            "(auto: model preset; on for Stage I, off for Stage II)")
    model.add_argument("--disable_guardrails", action="store_true",
                       help="turn off the Cosmos safety guardrails (on by default). " + GUARDRAIL_NOTE +
                            "; only use this with a substantially similar guardrail of your own")
    model.add_argument("--pi3_revision", default=PI3_REVISION, metavar="SHA|latest",
                       help="Pi3 WEIGHTS revision (HF yyfz233/Pi3); the Pi3 code version is fixed at install time "
                            "(pyproject pin). Default: the pinned weights commit; 'latest' = the newest weights, "
                            "recorded in record.json")
    output = parser.add_argument_group("output")
    output.add_argument("--out", required=True, metavar="DIR", help="output directory (must be new or empty)")
    output.add_argument("--overwrite", action="store_true",
                        help="replace a non-empty --out, only if it is a previous pwp_run output (record.json and "
                             "the output videos, nothing else)")
    output.add_argument("--keep_intermediates", action="store_true",
                        help="keep the request, control, mask and log files in <out>/intermediates "
                             "(they contain local paths)")
    return parser

def _prompt_file_arg(value: str) -> str:
    try:
        return Path(value).expanduser().read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise argparse.ArgumentTypeError(f"cannot read prompt file {value!r}: {error}") from error


def _hfov_arg(text: str) -> float | str:
    """Parse ``--hfov`` as degrees or the automatic FOV alias."""
    if text.strip().lower() == HFOV_AUTO:
        return HFOV_AUTO
    try:
        return float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected degrees or 'auto', got {text!r}") from error

def config_from_args(args: argparse.Namespace) -> RunConfig:
    values = {field.name: getattr(args, field.name) for field in fields(RunConfig)}
    return RunConfig(**values)

def _is_file(value: Optional[str], flag: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_file():
        raise ConfigError(f"{flag}: file not found: {value}")
    return path

def _inside(directory: Path, path: Path) -> bool:
    """``path`` is ``directory`` or lies below it (both resolved)."""
    return path == directory or directory in path.parents

def is_previous_output(directory: Path) -> bool:
    """A folder written by pwp_run: ``record.json`` with the run-record schema, otherwise only the output
    videos and ``intermediates/`` (``--overwrite`` replaces nothing else)."""
    directory = Path(directory)
    try:
        data = json.loads((directory / "record.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict) or data.get("schema") != record.SCHEMA:
        return False
    files = {*record.OUTPUT_NAMES, "record.json"}
    for entry in directory.iterdir():
        if entry.is_symlink():
            return False
        if not ((entry.name in files and entry.is_file()) or (entry.name == INTERMEDIATES and entry.is_dir())):
            return False
    return True

def _resolve_out(value: str, overwrite: bool, inputs=(), sweep_values=None) -> Path:
    """``--out`` as an absolute path; refuses folders whose replacement could delete anything but a previous output.

    Always refused: ``/``, the home directory, the current directory, the repository and any folder that holds
    them or an input file. An existing non-empty ``--out`` needs ``--overwrite`` and must be a previous pwp_run
    output (``is_previous_output``).
    """
    if not value or not str(value).strip():
        raise ConfigError("--out is required")
    out = Path(value).expanduser().absolute()
    if out.exists() and not out.is_dir():
        raise ConfigError(f"--out exists and is not a directory: {value}")
    real = out.resolve()
    for label, protected in (("the file system root", Path("/")), ("your home directory", Path.home()),
                             ("the current directory", Path.cwd()), ("the PwP repository", inference.REPO_ROOT)):
        if _inside(real, protected.resolve()):
            raise ConfigError(f"--out {value} is or contains {label}; give a new folder for the outputs")
    for item in inputs:
        if item is not None and _inside(real, Path(item).expanduser().resolve()):
            raise ConfigError(f"--out {value} contains the input file {Path(item).name}; give a folder that holds "
                              "no input")
    if out.exists():
        if any(out.iterdir()):
            if sweep_values is not None:
                if not overwrite or any(entry.is_symlink() or not entry.is_dir() or not is_previous_output(entry) or entry.name not in {f"lock_steps_{v}" for v in sweep_values} for entry in out.iterdir()):
                    raise ConfigError("With multiple --lock_steps values, use an empty --out directory or pass --overwrite for matching outputs.")
                return out
            if not overwrite:
                raise ConfigError(f"--out {value} is not empty; pass --overwrite to replace a previous pwp_run output")
            if not is_previous_output(out):
                raise ConfigError(f"--out {value} is not empty and is not a previous pwp_run output (record.json with "
                                  f"schema {record.SCHEMA} plus only {', '.join(record.OUTPUT_NAMES)} and "
                                  f"{INTERMEDIATES}/); --overwrite replaces only such a folder")
    return out

def validate_config(config: RunConfig) -> Plan:
    """Check every argument and resolve the defaults (no images decoded, no models loaded)."""
    if not isinstance(config, RunConfig):
        raise ConfigError("validate_config needs a RunConfig")
    if config.rig_masks not in ("on", "off"):
        raise ConfigError("--rig_masks must be 'on' or 'off'")
    given = [name for name in INPUT_MODES if getattr(config, name)]
    if len(given) != 1:
        raise ConfigError("Give exactly one input: --erp IMAGE, --image IMAGE or --cameras FRAME.json"
                          + (f" (got {', '.join('--' + name for name in given)})" if given else ""))
    mode = given[0]
    input_path = _is_file(getattr(config, mode), f"--{mode}")

    hfov, rig, rig_source, rig_path, frame = None, None, None, None, None
    explicit_hfov = config.hfov
    if explicit_hfov is not None and mode != "image":
        raise ConfigError("--hfov only applies to --image")
    if isinstance(explicit_hfov, str) and explicit_hfov.strip().lower() == HFOV_AUTO:
        explicit_hfov = None
    if mode == "cameras":
        if bool(config.rig) == bool(config.rig_json):
            raise ConfigError("--cameras needs exactly one of --rig {%s} or --rig_json FILE" % ",".join(RIG_PRESETS))
        try:
            if config.rig:
                rig, rig_source = load_preset(config.rig), "preset"
            else:
                rig_path = _is_file(config.rig_json, "--rig_json")
                rig, rig_source = load_rig_json(rig_path), "rig_json"
        except RigError as error:
            raise ConfigError(str(error)) from error
        frame = load_frame_json(input_path, rig)
    else:
        if config.rig:
            raise ConfigError("--rig only applies to --cameras")
        if config.rig_json:
            if mode != "image":
                raise ConfigError("--rig_json applies to --cameras (a rig) or --image (one camera)")
            if explicit_hfov is not None:
                raise ConfigError("--image takes --hfov or a one-camera --rig_json, not both")
            rig_path = _is_file(config.rig_json, "--rig_json")
            try:
                rig = load_rig_json(rig_path)
            except RigError as error:
                raise ConfigError(str(error)) from error
            if len(rig.cameras) != 1:
                raise ConfigError(f"--image with --rig_json needs exactly one camera, the rig has {len(rig.cameras)}")
            rig_source = "rig_json"
        if explicit_hfov is not None:
            try:
                hfov = float(explicit_hfov)
            except (TypeError, ValueError) as error:
                raise ConfigError(f"--hfov must be a number of degrees or 'auto', got {config.hfov!r}") from error
            if not math.isfinite(hfov) or not 0.0 < hfov < 180.0:
                raise ConfigError(f"--hfov must be in (0, 180) degrees, got {config.hfov}")

    poses, poses_path, trajectory, video_path = None, None, None, None
    if config.video is not None:
        for flag in ("poses", "trajectory"):
            if getattr(config, flag) is not None:
                raise ConfigError(f"Give --video or --{flag}, not both")
        video_path = _is_file(config.video, "--video")
    elif config.poses:
        if config.trajectory:
            raise ConfigError("Give --trajectory or --poses, not both")
        poses_path = _is_file(config.poses, "--poses")
        try:
            poses = load_poses_json(poses_path)
        except ValueError as error:
            raise ConfigError(str(error)) from error
    else:
        trajectory = config.trajectory or "straight"
        if trajectory not in PRESET_NAMES:
            raise ConfigError(f"--trajectory must be one of {list(PRESET_NAMES)}, got {trajectory!r}")

    has_prompt = config.prompt is not None
    if has_prompt and config.auto_prompt:
        raise ConfigError("--prompt TEXT and --auto_prompt cannot be used together")
    if not has_prompt:
        prompts.check_dependencies()
    prompt = None
    if has_prompt:
        prompt = str(config.prompt).strip()
        if not prompt:
            raise ConfigError("--prompt is empty")
        prompt = prompts.ensure_quality_prefix(prompt)
    if config.negative_prompt is not None and not isinstance(config.negative_prompt, str):
        raise ConfigError("--negative_prompt must be text")

    try:
        spec = zoo.resolve(config.model, preset=config.preset)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    if spec.is_local and config.preset is None and config.mask_pcd == "auto":
        raise ConfigError(LOCAL_PRESET_ERROR.format(name=spec.name))
    preset = spec.inference
    seed = int(preset["seed"] if config.seed is None else config.seed)
    steps = int(preset["steps"] if config.steps is None else config.steps)
    guidance = float(preset["guidance"] if config.guidance is None else config.guidance)
    erode_px = int(preset["erode_px"] if config.erode_px is None else config.erode_px)
    if seed < 0:
        raise ConfigError(f"--seed must be >= 0, got {seed}")
    if steps < 1:
        raise ConfigError(f"--steps must be >= 1, got {steps}")
    if not math.isfinite(guidance) or guidance < 0:
        raise ConfigError(f"--guidance must be a finite number >= 0, got {guidance}")
    values = resolved_lock_steps(config, steps)
    if not values:
        raise ConfigError("--lock_steps needs at least one value")
    if len(values) != len(set(values)):
        raise ConfigError("--lock_steps values must not contain duplicates")
    for value in values:
        if value is not None and (type(value) is not int or not 0 <= value <= steps):
            raise ConfigError(f"--lock_steps must be in 0..{steps} (effective --steps) with --frame0_mode {config.frame0_mode}, got {value!r}")
    try:
        for value in values:
            inference.validate_frame0_options(config.frame0_mode, value)
    except ValueError as error:
        raise ConfigError(str(error)) from error
    if erode_px < 0:
        raise ConfigError(f"--erode_px must be >= 0, got {erode_px}")
    if config.mask_pcd not in MASK_PCD_CHOICES:
        raise ConfigError(f"--mask_pcd must be one of {list(MASK_PCD_CHOICES)}, got {config.mask_pcd!r}")
    if config.mask_pcd == "auto":
        mask_pcd, mask_pcd_source = bool(preset["mask_pcd"]), "model preset"
    else:
        mask_pcd, mask_pcd_source = config.mask_pcd == "on", "--mask_pcd"
    revision = str(config.pi3_revision or "").strip()
    if revision != "latest" and not _SHA.match(revision):
        raise ConfigError("--pi3_revision must be 'latest' or a 40-character commit sha")
    inputs = [input_path, rig_path, poses_path, video_path, Path(spec.filename) if spec.is_local else None]
    if frame is not None:
        inputs += list(frame["cameras"].values())
    out = _resolve_out(config.out, config.overwrite, inputs, values if len(values) > 1 else None)
    if len(values) > 1:
        for value in values:
            _resolve_out(str(out / f"lock_steps_{value}"), config.overwrite, inputs)
    return Plan(config, mode, input_path, hfov, rig, rig_source, rig_path, frame, trajectory, poses, poses_path, video_path,
                prompt, not has_prompt, spec, seed, steps, guidance, config.frame0_mode, erode_px, mask_pcd,
                mask_pcd_source, not config.disable_guardrails, revision, out, bool(config.overwrite),
                bool(config.keep_intermediates))

def load_frame_json(path, rig: Rig) -> dict:
    """FRAME.json v1 -> ``{"capture_id", "cameras": {id: Path}, "timestamps_ns", "synchronized", ...}``.

    ::

        {"schema_version": 1, "capture_id": "...", "timestamp_unit": "ns",
         "cameras": [{"id": "<rig camera id>", "image": "relative/to/FRAME.json.jpg", "timestamp_ns": 123}, ...],
         "synchronized": true,      # optional; required when the cameras carry no timestamps
         "max_skew_ns": 50000000}   # optional, default 50 ms

    Every rig camera appears exactly once; with timestamps their spread must be <= max_skew_ns.
    Synchronization is never inferred from file names or order.
    """
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ConfigError(f"{path.name} is not a readable JSON file: {error}") from error
    if not isinstance(data, dict):
        raise ConfigError("FRAME.json must be a JSON object")
    missing, unknown = _FRAME_TOP - data.keys(), data.keys() - _FRAME_TOP - _FRAME_OPTIONAL
    if missing or unknown:
        raise ConfigError(f"FRAME.json keys: missing={sorted(missing)}, unknown={sorted(unknown)}")
    if data["schema_version"] != FRAME_SCHEMA_VERSION or isinstance(data["schema_version"], bool):
        raise ConfigError(f"FRAME.json schema_version must be {FRAME_SCHEMA_VERSION}")
    if not isinstance(data["capture_id"], str) or not data["capture_id"].strip():
        raise ConfigError("FRAME.json capture_id must be a non-empty string")
    if data["timestamp_unit"] != "ns":
        raise ConfigError("FRAME.json timestamp_unit must be 'ns'")
    synchronized = data.get("synchronized", False)
    if not isinstance(synchronized, bool):
        raise ConfigError("FRAME.json synchronized must be true or false")
    max_skew = data.get("max_skew_ns", DEFAULT_MAX_SKEW_NS)
    if isinstance(max_skew, bool) or not isinstance(max_skew, int) or max_skew < 0:
        raise ConfigError("FRAME.json max_skew_ns must be a non-negative integer")
    cameras = data["cameras"]
    if not isinstance(cameras, list) or not cameras:
        raise ConfigError("FRAME.json cameras must be a non-empty list")
    images, stamps = {}, {}
    for index, entry in enumerate(cameras):
        if not isinstance(entry, dict):
            raise ConfigError(f"FRAME.json cameras[{index}] must be an object")
        miss, extra = _FRAME_CAMERA - entry.keys(), entry.keys() - _FRAME_CAMERA - _FRAME_CAMERA_OPTIONAL
        if miss or extra:
            raise ConfigError(f"FRAME.json cameras[{index}] keys: missing={sorted(miss)}, unknown={sorted(extra)}")
        camera_id = entry["id"]
        if not isinstance(camera_id, str) or camera_id in images:
            raise ConfigError(f"FRAME.json camera id {camera_id!r} is invalid or duplicated")
        if not isinstance(entry["image"], str) or not entry["image"]:
            raise ConfigError(f"FRAME.json camera {camera_id!r} needs an image path")
        image_path = Path(entry["image"]).expanduser()
        if not image_path.is_absolute():
            image_path = path.parent / image_path
        if not image_path.is_file():
            raise ConfigError(f"FRAME.json camera {camera_id!r}: image not found: {entry['image']}")
        images[camera_id] = image_path
        if "timestamp_ns" in entry and entry["timestamp_ns"] is not None:
            stamp = entry["timestamp_ns"]
            if isinstance(stamp, bool) or not isinstance(stamp, int):
                raise ConfigError(f"FRAME.json camera {camera_id!r}: timestamp_ns must be an integer")
            stamps[camera_id] = stamp
    expected = set(rig.ids)
    missing_ids, unexpected = sorted(expected - images.keys()), sorted(images.keys() - expected)
    if missing_ids or unexpected:
        raise ConfigError(f"FRAME.json cameras do not match the rig: missing={missing_ids}, unexpected={unexpected}")
    if stamps and len(stamps) != len(images):
        raise ConfigError("FRAME.json: give timestamp_ns for every camera or for none")
    if stamps:
        spread = max(stamps.values()) - min(stamps.values())
        if spread > max_skew:
            raise ConfigError(f"FRAME.json cameras are {spread} ns apart (> max_skew_ns {max_skew}); "
                              "they are not one synchronized capture")
    elif not synchronized:
        raise ConfigError("FRAME.json has no timestamps: declare one shared capture with \"synchronized\": true")
    return {"capture_id": data["capture_id"], "cameras": {cid: images[cid] for cid in rig.ids},
            "timestamps_ns": {cid: stamps[cid] for cid in rig.ids} if stamps else None,
            "synchronized": bool(synchronized), "max_skew_ns": int(max_skew)}

def resolved_lock_steps(config: RunConfig, steps: int) -> list:
    if config.lock_steps is None:
        value = min(inference.DEFAULT_LOCK_STEPS, steps) if config.frame0_mode == "hardlock" else None
        return [value]
    return config.lock_steps if isinstance(config.lock_steps, (list, tuple)) else [config.lock_steps]
