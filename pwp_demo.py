#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Local Gradio demo of PwP (``bash install.sh``; ``python pwp_demo.py``).

The page maps its inputs to the same ``pwp.run.RunConfig`` as ``pwp_run.py``, validates it with the same
``pwp.run.validate_config`` and calls the same ``pwp.run.run``. It listens on localhost by default, runs
one job at a time, and writes every request to its own ``outputs/demo/<id>/`` folder
(``inputs/`` for staged uploads, ``result/`` for pwp.mp4, pcd.mp4, comparison.mp4 and record.json).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import threading
import uuid
from pathlib import Path

from pwp import run as pwp_run
from pwp import zoo
from pwp.geometry.rigs import PRESETS as RIG_PRESETS
from pwp.geometry.rigs import Rig, RigError, load_preset, load_rig_json
from pwp.geometry.trajectories import PRESET_NAMES

DEMO_ROOT = Path("outputs") / "demo"
MODES = {"ERP panorama": "erp", "Single image": "image", "Multi-camera frame": "cameras"}
RIG_CUSTOM = "custom rig JSON"
POSES_CUSTOM = "custom poses JSON"
PROMPT_MODES = {"Text prompt": "text", "Automatic (Qwen2.5-VL)": "auto"}
RESULT_FILES = ("pwp.mp4", "pcd.mp4", "comparison.mp4", "record.json")
_JOB_LOCK = threading.Lock()


def _path(value):
    """A Gradio file value (path string, tempfile-like object or dict) -> path string or None."""
    if value is None or value == "":
        return None
    if isinstance(value, dict):
        value = value.get("path") or value.get("name")
    elif not isinstance(value, (str, Path)):
        value = getattr(value, "path", None) or getattr(value, "name", None)
    return str(value) if value else None


def _load_camera_rig(rig_choice, rig_json_path) -> Rig:
    if not rig_choice or (rig_choice == RIG_CUSTOM and not rig_json_path):
        raise pwp_run.ConfigError("Upload a rig JSON or pick a rig preset")
    try:
        return load_rig_json(rig_json_path) if rig_choice == RIG_CUSTOM else load_preset(rig_choice)
    except (RigError, OSError, UnicodeDecodeError) as error:
        raise pwp_run.ConfigError(str(error)) from error


def stage_cameras(rig: Rig, camera_files, destination) -> str:
    """Stage one image per rig camera and write the manifest for the shared capture."""
    camera_files = camera_files or {}
    unexpected = camera_files.keys() - set(rig.ids)
    if unexpected:
        raise pwp_run.ConfigError(f"Uploaded images for cameras outside the selected rig: {sorted(unexpected)}")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    cameras = []
    used_names = set()
    for index, camera_id in enumerate(rig.ids):
        upload = camera_files.get(camera_id)
        if isinstance(upload, (list, tuple)):
            raise pwp_run.ConfigError(f"Upload exactly one image for camera {camera_id!r}")
        source = _path(upload)
        if source is None:
            raise pwp_run.ConfigError(f"Upload an image for camera {camera_id!r}")
        name = re.sub(r"[^A-Za-z0-9._-]", "_", f"{camera_id}__{Path(source).name}")
        relative = Path(name)
        # Custom IDs and basenames can yield the same final name, including on case-insensitive disks.
        if name.lower() in used_names:
            relative = Path(str(index)) / name
            (destination / relative.parent).mkdir(exist_ok=True)
        used_names.add(name.lower())
        shutil.copyfile(source, destination / relative)
        cameras.append({"id": camera_id, "image": relative.as_posix(), "timestamp_ns": 0})
    data = {"schema_version": pwp_run.FRAME_SCHEMA_VERSION, "capture_id": "demo", "timestamp_unit": "ns",
            "synchronized": True, "cameras": cameras}
    staged = destination / "FRAME.json"
    staged.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return str(staged)


def ui_to_config(mode, erp_file=None, image_file=None, hfov=None, camera_files=None,
                 rig_choice=None, rig_json_file=None, trajectory="straight", poses_file=None, prompt_mode="text",
                 prompt_text="", model=None, seed=None, request_dir=None, *,
                 negative_prompt=None) -> pwp_run.RunConfig:
    """Demo inputs -> the RunConfig the equivalent ``pwp_run.py`` command line produces."""
    mode = MODES.get(mode, mode)
    if mode not in pwp_run.INPUT_MODES:
        raise pwp_run.ConfigError(f"Unknown input mode {mode!r}")
    request_dir = Path(request_dir if request_dir is not None else DEMO_ROOT / uuid.uuid4().hex)
    values = {"out": str(request_dir / "result"), "model": model or None, "negative_prompt": negative_prompt or None}
    if mode == "erp":
        values["erp"] = _path(erp_file)
        if values["erp"] is None:
            raise pwp_run.ConfigError("Upload an ERP panorama (2:1)")
    elif mode == "image":
        values["image"] = _path(image_file)
        if values["image"] is None:
            raise pwp_run.ConfigError("Upload a perspective image")
        values["hfov"] = float(hfov) if hfov not in (None, "") else None
    else:
        rig_json_path = _path(rig_json_file)
        rig = _load_camera_rig(rig_choice, rig_json_path)
        values["cameras"] = stage_cameras(rig, camera_files, request_dir / "inputs")
        if rig_choice == RIG_CUSTOM:
            values["rig_json"] = rig_json_path
        else:
            values["rig"] = rig_choice
    if trajectory == POSES_CUSTOM:
        values["poses"] = _path(poses_file)
        if values["poses"] is None:
            raise pwp_run.ConfigError("Upload a poses JSON or pick a trajectory preset")
    else:
        values["trajectory"] = trajectory
    prompt_mode = PROMPT_MODES.get(prompt_mode, prompt_mode)
    if prompt_mode == "auto":
        values["auto_prompt"] = True
    elif prompt_text and prompt_text.strip():
        values["prompt"] = prompt_text
    if seed not in (None, ""):
        if float(seed) != int(float(seed)):
            raise pwp_run.ConfigError(f"Seed must be an integer, got {seed}")
        values["seed"] = int(float(seed))
    return pwp_run.RunConfig(**values)


def generate(*args, demo_root=None, **kwargs):
    """One demo request: map, validate (same validator as the CLI), run (same API), return the files."""
    root = Path(demo_root) if demo_root is not None else DEMO_ROOT
    request_dir = root / uuid.uuid4().hex
    try:
        config = ui_to_config(*args, request_dir=request_dir, **kwargs)
        pwp_run.validate_config(config)
    except Exception:
        shutil.rmtree(request_dir, ignore_errors=True)
        raise
    with _JOB_LOCK:
        result = pwp_run.run(config)
    files = [str(result.files[name]) for name in RESULT_FILES]
    return files[0], files[2], files


def build_demo(negative_prompt=None):
    import gradio as gr

    models = zoo.model_names()
    with gr.Blocks(title="PwP") as demo:
        gr.Markdown("# PwP: a 360-degree video from one still observation\n"
                    "Outputs: the generated 360 video, the point-cloud control, a side-by-side comparison and a "
                    "record of every setting. Inside the observed region frame 0 equals the observation (hardlock); "
                    "outside it the model generates content in all frames, including frame 0.")
        with gr.Row():
            with gr.Column():
                mode = gr.Radio(list(MODES), value="ERP panorama", label="Input")
                erp_file = gr.File(label="ERP panorama (2:1 image)", file_types=["image"], type="filepath")
                image_file = gr.File(label="Perspective image", file_types=["image"], type="filepath")
                hfov = gr.Number(value=None, label="Horizontal FOV of the image (degrees, leave empty for automatic)")
                rig_choice = gr.Dropdown([*RIG_PRESETS, RIG_CUSTOM], value=RIG_PRESETS[0], label="Rig")
                rig_json_file = gr.File(label="Rig JSON (custom rig)", file_types=[".json"], type="filepath")
                with gr.Column():
                    @gr.render(inputs=[mode, rig_choice, rig_json_file])
                    def render_cameras(input_mode, selected_rig, uploaded_rig):
                        camera_ids = ()
                        rig_path = _path(uploaded_rig) if selected_rig == RIG_CUSTOM else None
                        if MODES[input_mode] == "cameras" and (selected_rig != RIG_CUSTOM or rig_path):
                            try:
                                camera_ids = _load_camera_rig(selected_rig, rig_path).ids
                            except pwp_run.ConfigError as error:
                                gr.Markdown(str(error))
                        camera_fields = [
                            gr.File(label=camera_id, file_count="single", file_types=["image"], type="filepath",
                                    key=(selected_rig, rig_path, camera_id))
                            for camera_id in camera_ids
                        ]

                        def on_generate(input_mode, erp, image, fov, selected_rig, uploaded_rig,
                                        trajectory, poses, prompt_mode, prompt, negative, model, seed, *uploads):
                            try:
                                return generate(input_mode, erp, image, fov, dict(zip(camera_ids, uploads)),
                                                selected_rig, uploaded_rig, trajectory, poses, prompt_mode, prompt,
                                                model, seed, negative_prompt=negative)
                            except (pwp_run.ConfigError, ValueError, RuntimeError, OSError) as error:
                                raise gr.Error(str(error)) from error

                        button.click(
                            on_generate,
                            inputs=[mode, erp_file, image_file, hfov, rig_choice, rig_json_file, trajectory,
                                    poses_file, prompt_mode, prompt_text, negative_prompt_text, model, seed,
                                    *camera_fields],
                            outputs=[pwp_video, comparison_video, result_files], concurrency_limit=1,
                        )
            with gr.Column():
                trajectory = gr.Dropdown([*PRESET_NAMES, POSES_CUSTOM], value="straight", label="Camera trajectory")
                poses_file = gr.File(label="Poses JSON (custom trajectory)", file_types=[".json"], type="filepath")
                prompt_mode = gr.Radio(list(PROMPT_MODES), value="Text prompt", label="Prompt")
                prompt_text = gr.Textbox(label="Prompt text", lines=3)
                negative_prompt_text = gr.Textbox(value=negative_prompt, label="Negative prompt (added to the default)")
                model = gr.Dropdown(models, value=zoo.load_zoo()["default_model"], label="Model")
                seed = gr.Number(value=None, precision=0, label="Seed (empty: model preset)")
                button = gr.Button("Generate", variant="primary")
        with gr.Row():
            pwp_video = gr.Video(label="PwP (pwp.mp4)")
            comparison_video = gr.Video(label="Point cloud | PwP (comparison.mp4)")
        result_files = gr.File(label="pwp.mp4, pcd.mp4, comparison.mp4, record.json", file_count="multiple")

    return demo


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Local Gradio demo of PwP (one job at a time).")
    parser.add_argument("--host", default="localhost", help="interface to listen on (default: localhost only)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--negative_prompt", metavar="TEXT", help="prefill text added to the default negative prompt")
    args = parser.parse_args(argv)
    try:
        demo = build_demo(args.negative_prompt)
    except ImportError as error:
        raise SystemExit(f"Install the demo dependencies with bash install.sh (uv sync --extra=cu128) ({error})")
    demo.queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()
