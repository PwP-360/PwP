# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Observation preparation and placement for inference runs."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import media
from .geometry import erp as erp_mod
from .geometry.rig_masks import observe_rig, rig_remove_mask
from .geometry.rigs import RIG_ERP_SIZE, Rig, RigError, project_rig_to_view
from .geometry.single_view import (DEFAULT_HFOV_DEG, HFOV_WARN_DEG, check_single_view, estimate_hfov_deg,
                                    known_camera_cloud, pi3_single_view, prepare_single_view, resize_for_pi3, scale_intrinsics,
                                    single_view_camera)
from .geometry.views import VIEW_HFOV_DEG, VIEW_SIZE, views_for_erp_input
from .prepare import PI3_PROJECTION, build_rig_anchor_views, center_only_rig, rig_anchor_cloud_masks
from .run_config import ConfigError, Plan

_SAFE_TEXT = re.compile(r"^[A-Za-z0-9_.:+-]{1,128}$")

CENTER_YAW_WARN_DEG = 10.0         # center_camera this far from ego +x: warn (yaw 0 of the ERP is ego +x)

def _file_entry(role: str, path: Path, image: Optional[np.ndarray] = None, resized_to=None) -> dict:
    entry = {"role": role, "sha256": media.sha256_file(path), "resized_to": resized_to}
    if image is not None:
        entry.update(width=int(image.shape[1]), height=int(image.shape[0]))
    return entry

def _resize_input(image: np.ndarray, width: int, height: int) -> np.ndarray:
    old_height, old_width = image.shape[:2]
    if (old_width, old_height) == (width, height):
        return image
    interpolation = cv2.INTER_AREA if width * height < old_width * old_height else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=interpolation)

def _resize_camera_input(image: np.ndarray, camera) -> np.ndarray:
    height, width = image.shape[:2]
    if 100 * abs(width * camera.height - height * camera.width) > height * camera.width:
        raise RigError(f"Camera {camera.id!r} declares {camera.width}x{camera.height}, image is "
                       f"{width}x{height}; crop or recalibrate")
    return _resize_input(image, camera.width, camera.height)

def _resize_erp_input(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if 100 * abs(width - 2 * height) > 2 * height:
        raise ValueError("a 360-degree panorama must be 2:1; stretching would distort it")
    target_height = round(width / 2)
    return _resize_input(image, 2 * target_height, target_height)

def _safe_text(value: str) -> str:
    return value if _SAFE_TEXT.match(value) else "sha256:" + hashlib.sha256(value.encode()).hexdigest()

def prepare_observation(plan: Plan) -> dict:
    """Frame-0 ERP observation, mask and the Pi3 input of the selected input mode."""
    if plan.mode == "erp":
        raw = media.read_image_rgb(plan.input_path)
        try:
            adjusted = _resize_erp_input(raw)
            observation = erp_mod.normalize_erp(adjusted)
        except ValueError as error:
            raise ConfigError(f"--erp: {error}") from error
        mask = np.ones(observation.shape[:2], dtype=bool)
        view_set = views_for_erp_input(observation)
        return {
            "erp": observation, "mask": mask, "pi3_input": view_set.pi3_input(), "valid_masks": None,
            "caption_images": list(view_set.images),
            "input": {"mode": "erp", "files": [_file_entry("erp", plan.input_path, raw,
                                                                  list(adjusted.shape[1::-1]) if adjusted is not raw else None)]},
            "projection": {"type": "erp_input", "source_size": [int(raw.shape[1]), int(raw.shape[0])],
                           "aspect_resize": (None if adjusted is raw else
                                             "cv2.INTER_AREA" if adjusted.size < raw.size
                                             else "cv2.INTER_CUBIC"),
                           "resize": "none" if adjusted.shape[:2] == observation.shape[:2] else "cv2.INTER_AREA"},
            "pi3": {"view_order": view_set.order, "view_yaws_deg": list(view_set.yaws_deg),
                    "view_size": list(VIEW_SIZE), "view_hfov_deg": VIEW_HFOV_DEG, "K": view_set.K},
        }
    if plan.mode == "image":
        # Place the observation after Pi3 runs so its FOV estimate is available if needed.
        raw = media.read_image_rgb(plan.input_path)
        camera = plan.rig.cameras[0] if plan.rig is not None else None
        try:
            adjusted = _resize_camera_input(raw, camera) if camera is not None else raw
            check_single_view(adjusted, camera)
            pi3_input, pi3_image = pi3_single_view(adjusted)
        except (RigError, ValueError) as error:
            raise ConfigError(f"--image: {error}") from error
        files = [_file_entry("image", plan.input_path, raw, [camera.width, camera.height] if adjusted is not raw else None)]
        if plan.rig_path is not None:
            files.append(_file_entry("rig_json", plan.rig_path))
        return {
            "erp": None, "mask": None, "pi3_input": pi3_input, "valid_masks": None,
            "caption_images": [pi3_image],
            "single_view": {"image": adjusted, "camera": camera},
            "input": {"mode": "image", "files": files},
            "projection": {"type": "single_view",
                           "camera": "rig_json" if camera is not None else "pinhole, principal point at the centre"},
            "pi3": {"view_order": "single", "view_yaws_deg": [0.0], "image_size": [int(adjusted.shape[1]), int(adjusted.shape[0])]},
        }
    frame = plan.frame
    warning = center_camera_warning(plan.rig)
    if warning is not None:
        _warn(warning)
    images = {}
    originals = {}
    masks_enabled = plan.config.rig_masks == "on"
    try:
        for camera_id, image_path in frame["cameras"].items():
            raw = media.read_image_rgb(image_path, exif_transpose=False)
            originals[camera_id] = raw
            images[camera_id] = _resize_camera_input(raw, plan.rig.camera(camera_id))
        big, keep, shares = observe_rig(images, plan.rig, RIG_ERP_SIZE, enabled=masks_enabled)
        view_set = build_rig_anchor_views(images, plan.rig, {})
        cloud_masks = rig_anchor_cloud_masks(images, plan.rig) if masks_enabled else None
    except RigError as error:
        raise ConfigError(f"--cameras: {error}") from error
    observation, mask = erp_mod.downsample_erp(big, keep)
    files = [_file_entry("frame_json", plan.input_path)]
    files += [_file_entry(f"camera:{cid}", frame["cameras"][cid], originals[cid],
                          [images[cid].shape[1], images[cid].shape[0]] if images[cid] is not originals[cid] else None) for cid in plan.rig.ids]
    if plan.rig_path is not None:
        files.append(_file_entry("rig_json", plan.rig_path))
    rig_record = {"source": plan.rig_source, "center_camera": plan.rig.center_camera,
                  "camera_ids": list(plan.rig.ids), "projection": plan.rig.projection,
                  "sha256": hashlib.sha256(json.dumps(plan.rig.to_json(), sort_keys=True).encode()).hexdigest()}
    if plan.rig_source == "preset":
        rig_record["preset"] = plan.config.rig
        rig_record.update({key: plan.rig.meta[key] for key in ("nominal", "revision") if key in plan.rig.meta})
    return {
        "erp": observation, "mask": mask, "pi3_input": view_set.pi3_input(), "valid_masks": cloud_masks,
        "rig_masks": {"applied": masks_enabled, "removed_shares": shares},
        "caption_images": list(view_set.images),
        "input": {"mode": "cameras", "files": files, "camera_ids": list(plan.rig.ids),
                  "capture_id": _safe_text(frame["capture_id"]), "timestamps_ns": frame["timestamps_ns"],
                  "synchronized": frame["synchronized"], "max_skew_ns": frame["max_skew_ns"]},
        "projection": {"type": "rig", "rig": rig_record, "intermediate_erp_size": list(RIG_ERP_SIZE),
                       "downsample": "cv2.INTER_AREA, mask covered only if all 2x2 source pixels are"},
        "pi3": {"view_order": view_set.order, "view_yaws_deg": list(view_set.yaws_deg), "view_size": list(VIEW_SIZE),
                "view_hfov_deg": VIEW_HFOV_DEG, "K": view_set.K, "pi3_projection": PI3_PROJECTION},
    }

def _warn(message: str) -> None:
    print(f"pwp_run: warning: {message}", file=sys.stderr)

def _video_views(plan: Plan, observation: dict, frames=None, num_frames=media.NUM_FRAMES) -> tuple[list[np.ndarray], int]:
    """Decode consecutive frames and keep only the Pi3 views that will be used."""
    import imageio

    views = [observation["caption_images"][0]]
    center_rig = center_only_rig(plan.rig) if plan.mode == "cameras" else None
    camera = center_rig.cameras[0] if center_rig is not None else None
    if plan.mode == "image":
        camera = observation["single_view"]["camera"]
    path = str(plan.video_path)
    try:
        if frames is not None:
            reader = iter(frames)
        else:
            try:
                # Preserve the original frames of recordings with variable frame rates.
                reader = imageio.get_reader(path, format="FFMPEG", output_params=["-vsync", "0"])
            except (ImportError, RuntimeError):
                reader = imageio.get_reader(path)
    except Exception as error:  # imageio uses several exception types for open failures
        raise ConfigError(f"--video: cannot open {plan.video_path.name}: {error}") from error
    count = 0
    frame_error = None
    try:
        for count, frame in enumerate(reader, start=1):
            if count == 1 or count > num_frames or frame_error is not None:
                continue
            frame = np.asarray(frame, dtype=np.uint8)
            try:
                check_single_view(frame)
                if camera is not None:
                    frame = _resize_camera_input(frame, camera)
                if plan.mode == "erp":
                    panorama = erp_mod.normalize_erp(_resize_erp_input(frame))
                    view = erp_mod.erp_to_perspective(panorama, 0.0, 0.0, VIEW_HFOV_DEG, VIEW_SIZE)
                elif center_rig is not None:
                    view, _ = project_rig_to_view({camera.id: frame}, center_rig, 0.0)
                else:
                    view = resize_for_pi3(frame)
                if view.shape != views[0].shape:
                    raise ValueError(f"Pi3 view size {view.shape[:2][::-1]} must match the input image's "
                                     f"Pi3 view size {views[0].shape[:2][::-1]}")
                views.append(view)
            except ValueError as error:
                frame_error = (count - 1, error)
    finally:
        if hasattr(reader, "close"):
            reader.close()
    if count < num_frames:
        raise ConfigError(f"--video needs at least {num_frames} frames, found {count}")
    if frame_error is not None:
        index, error = frame_error
        raise ConfigError(f"--video frame {index}: {error}") from error
    ignored = count - num_frames
    if ignored:
        print(f"--video: using the first {num_frames} frames; ignored {ignored} extra frames")
    return views, ignored

def center_camera_yaw_deg(rig: Rig) -> float:
    """Ego yaw (left positive) of the optical axis of ``rig.center_camera``."""
    forward = rig.camera(rig.center_camera).rotation[:, 2]
    return math.degrees(math.atan2(forward[1], forward[0]))

def center_camera_warning(rig: Rig) -> Optional[str]:
    """A warning when ``center_camera`` looks more than ``CENTER_YAW_WARN_DEG`` away from ego +x (else None).

    Yaw 0 of the ERP, the forward Pi3 view, the trajectories and the prepare B pass follow ego +x;
    ``center_camera`` is only the timing reference. A rig whose forward camera is not along +x still runs.
    """
    yaw = center_camera_yaw_deg(rig)
    if abs(yaw) <= CENTER_YAW_WARN_DEG:
        return None
    return (f"center_camera {rig.center_camera!r} looks {yaw:+.1f} deg away from ego +x. Yaw 0 of the 360 frame, "
            "the forward Pi3 view and the trajectories follow ego +x, not center_camera (it is only the timing "
            "reference). Put the forward camera along ego +x in T_ego_from_camera")

def single_view_fov(plan: Plan, observation: dict, recon, warn: bool = False) -> dict:
    """Resolve the placement FOV from user calibration, the Pi3 estimate, or the fallback, in that order."""
    raw, camera = observation["single_view"]["image"], observation["single_view"]["camera"]
    estimate = estimate_hfov_deg(recon.local_points[0], recon.cloud_mask[0])
    size = (int(raw.shape[1]), int(raw.shape[0]))
    if camera is not None:
        hfov, source = single_view_camera(size, camera=camera)[2], "rig_json"
    elif plan.hfov is not None:
        hfov, source = float(plan.hfov), "--hfov"
    elif estimate is not None:
        hfov, source = estimate, "pi3_estimate"
    else:
        hfov, source = DEFAULT_HFOV_DEG, "default"
        if warn:
            _warn(f"the horizontal FOV of --image could not be estimated from the Pi3 reconstruction; using "
                  f"{DEFAULT_HFOV_DEG:g} deg (pass --hfov DEG if you know it)")
    mismatch = (source in ("rig_json", "--hfov") and estimate is not None
                and abs(hfov - estimate) > HFOV_WARN_DEG)
    if mismatch and warn:
        _warn(f"--image is placed with a horizontal FOV of {hfov:.1f} deg ({source}); the Pi3 points imply "
              f"{estimate:.1f} deg (information only: the point cloud follows the given camera)")
    return {"hfov_deg": float(hfov), "hfov_source": source, "pi3_implied_hfov_deg": estimate,
            "hfov_warning": bool(mismatch)}

def single_view_cloud(plan: Plan, observation: dict, recon):
    """For ``--image``, rebuild Pi3's cloud from its depth along the rays of the placement camera."""
    single_input = observation.get("single_view")
    if single_input is None:
        return recon
    raw = single_input["image"]
    fov = single_view_fov(plan, observation, recon)
    size = (int(raw.shape[1]), int(raw.shape[0]))
    K, distortion, _ = single_view_camera(size, fov["hfov_deg"], single_input["camera"])
    pi3_size = (int(observation["pi3_input"].shape[3]), int(observation["pi3_input"].shape[2]))
    try:
        return known_camera_cloud(recon, scale_intrinsics(K, size, pi3_size), distortion)
    except ValueError as error:
        raise ConfigError(f"--image: {error}") from error

def place_observation(plan: Plan, observation: dict, recon) -> dict:
    """Place the frame-0 image using the same camera as the cloud, and record the FOV and its source."""
    single_input = observation.get("single_view")
    if single_input is None:
        return observation
    raw, camera = single_input["image"], single_input["camera"]
    fov = single_view_fov(plan, observation, recon, warn=True)
    try:
        single = prepare_single_view(raw, fov["hfov_deg"], camera)
    except (RigError, ValueError) as error:
        raise ConfigError(f"--image: {error}") from error
    # Single-view placement uses the calibrated intrinsics at yaw zero.
    placed_rig = None
    if camera is not None:
        placed_camera = replace(single.camera, ego_vehicle_boundary=camera.ego_vehicle_boundary)
        placed_rig = Rig((placed_camera,), placed_camera.id)
    masks_enabled = plan.config.rig_masks == "on"
    remove, shares = rig_remove_mask(placed_rig, single.erp.shape[1::-1], enabled=masks_enabled,
                                     extend_boundary=True)
    erp_image, mask = erp_mod.downsample_erp(single.erp, single.erp_mask & ~remove)
    placed = dict(observation, erp=erp_image, mask=mask,
                  rig_masks={"applied": masks_enabled, "removed_shares": shares})
    placed.pop("single_view")
    placed["projection"] = {"type": "single_view", **fov, "hfov_deg": single.hfov_deg,
                            "camera_yaw_deg": 0.0, "intermediate_erp_size": list(single.erp.shape[1::-1]),
                            "camera": observation["projection"]["camera"],
                            "point_cloud": "Pi3 depth z of the confident pixels back-projected along the rays of "
                                           "this camera, in Pi3's camera-0 world frame"}
    placed["pi3"] = {**observation["pi3"], "K": single.K_pi3}
    return placed
