#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Write Pi3 poses v1 for a 93-frame ERP clip."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pwp import media
from pwp.geometry.erp import erp_to_perspective, normalize_erp
from pwp.geometry.pi3_reconstruction import load_pi3
from pwp.geometry.poses import validate_se3
from pwp.geometry.trajectories import NUM_FRAMES, POSES_SCHEMA_VERSION, parse_poses
from pwp.geometry.video import pi3_forward
from pwp.geometry.views import VIEW_HFOV_DEG, VIEW_SIZE, images_to_pi3_tensor, views_for_erp_input


def write_clip_poses(clip, out, model):
    clip, out = Path(clip), Path(out)
    frames, _ = media.read_video(clip, max_frames=NUM_FRAMES + 1)
    if len(frames) != NUM_FRAMES:
        raise ValueError(f"{clip.name} must have exactly {NUM_FRAMES} frames")
    # Use the same frame-0 image as pwp_run when available.
    frame0_path = clip.with_name("frame0.png")
    frame0 = media.read_image_rgb(frame0_path) if frame0_path.exists() else frames[0]
    anchors = views_for_erp_input(normalize_erp(frame0))
    views = list(anchors.images)
    views.extend(erp_to_perspective(normalize_erp(frame), 0.0, hfov_deg=VIEW_HFOV_DEG, size=VIEW_SIZE)
                 for frame in frames[1:])
    prediction = pi3_forward(model, images_to_pi3_tensor(np.stack(views)))
    c2w = validate_se3(prediction["camera_poses"], len(views), "joint Pi3 poses")
    # The other frame-0 anchors are auxiliary views, not later clip frames.
    clip_c2w = c2w[np.r_[0, len(anchors.images):len(views)]]
    relative = np.linalg.inv(clip_c2w[0]) @ clip_c2w
    relative[0] = np.eye(4)
    data = {"schema_version": POSES_SCHEMA_VERSION, "convention": "c2w", "axes": "right-down-forward",
            "relative_to": "camera0", "units": "pi3", "poses": relative.tolist()}
    parse_poses(data)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not args.clip.is_file():
        parser.error(f"Clip does not exist: {args.clip}")
    try:
        write_clip_poses(args.clip, args.out, load_pi3("cuda"))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
