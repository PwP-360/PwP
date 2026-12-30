# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Seven camera paths for still images and support for custom pose files.

Driving clips supply the shape and changing speed of the forward path, the left turn, and
the left lane change. Mirroring gives the right turn and right lane change. The backward
path uses the forward path's speed while moving directly backward and facing forward.
Travel distances scale with the median depth of the first view's confident scene points.
The in-place path turns a full circle to the left.

Each preset has 93 rigid camera-to-world poses in the first camera's right-down-forward axes.
The first pose is the identity.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from importlib.resources import files
from pathlib import Path

import numpy as np

from .poses import validate_se3

NUM_FRAMES = 93
TRAJECTORY_VERSION = "pwp-trajectory-v2"
PRESET_NAMES = ("straight", "left", "right", "lane_change_left", "lane_change_right", "backward", "rotate")
POSES_SCHEMA_VERSION = 1
_POSES_REQUIRED = {"schema_version", "convention", "axes", "relative_to", "units", "poses"}
_POSES_OPTIONAL = {"name", "description"}
_DRIVING_DATA = json.loads(files(__package__).joinpath("driving_paths.json").read_text(encoding="utf-8"))
_LENGTHS = _DRIVING_DATA["length_over_median_depth"]
_PATH_NAMES = {
    "straight": "straight",
    "left": "left_turn",
    "right": "left_turn",
    "lane_change_left": "left_lane_change",
    "lane_change_right": "left_lane_change",
    "backward": "straight",
}
_MIRROR_X = np.diag([-1.0, 1.0, 1.0, 1.0])


@dataclass(frozen=True)
class TrajectoryPreset:
    name: str
    length_over_median_depth: float
    num_frames: int = NUM_FRAMES
    total_heading_deg: float = 0.0
    version: str = TRAJECTORY_VERSION
    scale_reference: str = "median z of view-0 confident Pi3 points"


DEFAULT_PRESETS = {
    "straight": TrajectoryPreset("straight", _LENGTHS["straight"]),
    "left": TrajectoryPreset("left", _LENGTHS["turn"]),
    "right": TrajectoryPreset("right", _LENGTHS["turn"]),
    "lane_change_left": TrajectoryPreset("lane_change_left", _LENGTHS["lane_change"]),
    "lane_change_right": TrajectoryPreset("lane_change_right", _LENGTHS["lane_change"]),
    "backward": TrajectoryPreset("backward", _LENGTHS["backward"]),
    "rotate": TrajectoryPreset("rotate", 0.0, total_heading_deg=360.0),
}


def heading_rotation(theta: float) -> np.ndarray:
    """Rotation of a camera whose heading turned ``theta`` radians toward its left."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def _pose(rotation: np.ndarray, translation) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = translation
    return pose


def preset_poses(preset: TrajectoryPreset, median_depth: float) -> np.ndarray:
    """``[num_frames, 4, 4]`` float64 relative c2w of ``preset`` for a scene of ``median_depth``."""
    if preset.name not in PRESET_NAMES:
        raise ValueError(f"Unknown trajectory {preset.name!r}; choose one of {list(PRESET_NAMES)}")
    if not math.isfinite(median_depth) or median_depth <= 0:
        raise ValueError(f"median_depth must be positive and finite, got {median_depth}")
    count = preset.num_frames
    if count < 2:
        raise ValueError("A trajectory needs at least 2 frames")
    length = preset.length_over_median_depth * median_depth
    if not math.isfinite(length) or length < 0:
        raise ValueError(f"Path length must be nonnegative and finite, got {length}")
    if preset.name == "rotate":
        if length != 0:
            raise ValueError("The in-place rotation must have zero path length")
        total = math.radians(preset.total_heading_deg)
        progress = np.arange(count) / (count - 1)
        poses = np.stack([_pose(heading_rotation(total * s), (0.0, 0.0, 0.0)) for s in progress])
        poses[0] = np.eye(4)
    else:
        poses = np.array(_DRIVING_DATA["paths"][_PATH_NAMES[preset.name]], dtype=np.float64)
        if preset.name in ("right", "lane_change_right"):
            poses = _MIRROR_X @ poses @ _MIRROR_X
        elif preset.name == "backward":
            steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
            poses = np.repeat(np.eye(4)[None], len(poses), axis=0)
            poses[1:, 2, 3] = -np.cumsum(steps)
        poses[:, :3, 3] *= length
    return validate_se3(poses, count, f"{preset.name} trajectory")


def make_trajectory(name: str, median_depth: float, **overrides):
    """Preset poses plus the record (parameters, scale, version) for record.json."""
    if name not in DEFAULT_PRESETS:
        raise ValueError(f"Unknown trajectory {name!r}; choose one of {list(PRESET_NAMES)}")
    preset = replace(DEFAULT_PRESETS[name], **overrides)
    poses = preset_poses(preset, median_depth)
    record = asdict(preset)
    record.update(path_source="in-place rotation" if name == "rotate" else "real driving path",
                  median_depth=float(median_depth), path_length=float(preset.length_over_median_depth * median_depth),
                  convention="c2w", axes="right-down-forward", relative_to="camera0", units="pi3")
    return poses, record


def load_poses_json(path) -> np.ndarray:
    """Load and validate a ``--poses`` v1 file; returns ``[93, 4, 4]`` float64 relative c2w."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path.name} is not valid JSON: {error}") from error
    return parse_poses(data)


def parse_poses(data) -> np.ndarray:
    if not isinstance(data, dict):
        raise ValueError("--poses must be a JSON object")
    missing = _POSES_REQUIRED - data.keys()
    unknown = data.keys() - _POSES_REQUIRED - _POSES_OPTIONAL
    if missing or unknown:
        raise ValueError(f"--poses keys: missing={sorted(missing)}, unknown={sorted(unknown)}")
    expected = {"schema_version": POSES_SCHEMA_VERSION, "convention": "c2w", "axes": "right-down-forward",
                "relative_to": "camera0", "units": "pi3"}
    for key, value in expected.items():
        if data[key] != value or isinstance(data[key], bool):
            hint = " (convert metric poses to Pi3 units first)" if key == "units" else ""
            raise ValueError(f"--poses {key} must be {value!r}, got {data[key]!r}{hint}")
    try:
        poses = np.asarray(data["poses"], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("--poses poses must be a list of 4x4 numeric matrices") from error
    poses = validate_se3(poses, NUM_FRAMES, "--poses")
    if not np.allclose(poses[0], np.eye(4), atol=1e-6):
        raise ValueError("--poses pose 0 must be the identity (relative to camera 0)")
    return poses


def compose_with_camera0(camera0_c2w: np.ndarray, relative_c2w: np.ndarray) -> np.ndarray:
    """Multiply the camera-0 pose by the relative pose in float64 to obtain world c2w."""
    return np.asarray(camera0_c2w, dtype=np.float64) @ np.asarray(relative_c2w, dtype=np.float64)
