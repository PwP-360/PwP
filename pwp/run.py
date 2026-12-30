# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Inference orchestration for PwP runs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import uuid
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import inference, media, prompts, record, zoo
from .geometry import erp as erp_mod
from .geometry.pi3_reconstruction import ALLOWED_VIEW_COUNTS, CONF_THRES, PI3_REPO_ID, PI3_REVISION, load_pi3, reconstruct_still
from .geometry.renderer import render_erp_pcd_video
from .geometry.rigs import PRESETS as RIG_PRESETS
from .geometry.rigs import RIG_ERP_SIZE, Rig, RigError, load_preset, load_rig_json, project_rig_to_erp
from .geometry.single_view import (DEFAULT_HFOV_DEG, HFOV_WARN_DEG, check_single_view, estimate_hfov_deg,
                                    known_camera_cloud, pi3_single_view, prepare_single_view, scale_intrinsics,
                                    single_view_camera)
from .geometry.trajectories import (NUM_FRAMES, PRESET_NAMES, TRAJECTORY_VERSION, compose_with_camera0,
                                     load_poses_json, make_trajectory)
from .geometry.views import VIEW_HFOV_DEG, VIEW_SIZE, images_to_pi3_tensor, views_for_erp_input
from .prepare import PI3_PROJECTION, build_rig_anchor_views
from .run_config import (ConfigError, DEFAULT_MAX_SKEW_NS, FRAME_SCHEMA_VERSION, GUARDRAIL_NOTE, HFOV_AUTO, INPUT_MODES, INTERMEDIATES, LOCAL_PRESET_ERROR, MASK_PCD_CHOICES, Plan, RunConfig, RunResult, _FRAME_CAMERA, _FRAME_CAMERA_OPTIONAL, _FRAME_OPTIONAL, _FRAME_TOP, _SHA, _hfov_arg, _inside, _is_file, _resolve_out, build_parser, config_from_args, is_previous_output, load_frame_json, resolved_lock_steps, validate_config)
from .observation import (CENTER_YAW_WARN_DEG, _SAFE_TEXT, _file_entry, _resize_camera_input, _resize_input, _safe_text, _video_views, _warn, center_camera_warning, center_camera_yaw_deg, place_observation, prepare_observation, single_view_cloud, single_view_fov)

# The run record contains user-authored negative prompt text as well as the effective prompt.
record.USER_TEXT_FIELDS += ("record.inference.negative_prompt_user",)


# ----------------------------------------------------------------------------------------------- CLI


# ----------------------------------------------------------------------------------------- FRAME.json


# ------------------------------------------------------------------------------------------ pipeline

def check_gpus() -> None:
    """Check for a CUDA device before any model is loaded."""
    import torch

    if not torch.cuda.is_available():
        raise inference.InferenceError("PwP inference needs one CUDA GPU; found none")


def pi3_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def empty_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:  # pragma: no cover
        pass


def resolve_pi3_revision(requested: str) -> tuple[str, Optional[str]]:
    """(revision passed to the loader, resolved commit sha or None)."""
    if requested != "latest":
        return requested, requested
    try:
        from huggingface_hub import HfApi

        return "main", HfApi().model_info(PI3_REPO_ID, revision="main").sha
    except Exception:  # offline or hub unavailable: the loader still resolves "main"
        return "main", None


def fetch_checkpoint(spec: zoo.ModelSpec) -> Path:
    return zoo.fetch(spec)


def resolve_prompt(plan: Plan, observation: dict, video_poses: Optional[np.ndarray] = None) -> dict:
    if not plan.auto_prompt:
        user_text = str(plan.config.prompt)
        return {"text": plan.prompt, "source": "user", "user_text": user_text,
                "quality_prefix": prompts.QUALITY_PREFIX,
                "quality_prefix_added": not user_text.strip().startswith(prompts.QUALITY_PREFIX)}
    if video_poses is not None:
        motion = prompts.motion_sentence_for_poses(video_poses)
        motion_source = "--video (" + prompts.classify_poses(video_poses) + ")"
    elif plan.poses is not None:
        motion = prompts.motion_sentence_for_poses(plan.poses)
        motion_source = "--poses (" + prompts.classify_poses(plan.poses) + ")"
    else:
        motion = prompts.motion_sentence_for_preset(plan.trajectory)
        motion_source = f"trajectory preset {plan.trajectory}"
    qwen = zoo.load_zoo()["qwen"]
    result = prompts.auto_prompt(observation["caption_images"], motion, qwen["revision"])
    empty_cuda_cache()
    return {"text": result["text"], "source": "auto",
            "auto_reason": "--auto_prompt" if plan.config.auto_prompt else "no --prompt", "content_caption": result["content_caption"],
            "motion_sentence": motion, "motion_source": motion_source,
            "quality_prefix": prompts.QUALITY_PREFIX,
            "quality_prefix_added": True,
            "qwen": {"repo_id": qwen["repo_id"], "revision": qwen["revision"],
                     "views_captioned": len(observation["caption_images"])}}


def reconstruct(plan: Plan, observation: dict):
    recon, revision, resolved, _ = _reconstruct(plan, observation)
    return recon, revision, resolved


def _reconstruct(plan: Plan, observation: dict, video_input=None):
    revision, resolved = resolve_pi3_revision(plan.pi3_revision)
    model = load_pi3(pi3_device(), revision=revision)
    trajectory = None
    try:
        result = reconstruct_still(model, observation["pi3_input"], valid_masks=observation["valid_masks"])
        if video_input is not None:
            views, ignored = video_input
            trajectory = _video_trajectory(model, result, views, ignored)
    finally:
        del model
        empty_cuda_cache()
    return single_view_cloud(plan, observation, result), revision, resolved, trajectory


def _video_trajectory(model, recon, views: list[np.ndarray], frames_ignored: int, forward=None) -> tuple[np.ndarray, dict]:
    from .geometry import alignment, video

    pred_a = {key: getattr(recon, key) for key in ("local_points", "conf", "camera_poses")}
    pred_b = (forward or video.pi3_forward)(model, images_to_pi3_tensor(np.stack(views)))
    try:
        aligned, scale, count = (alignment.align_shared_camera(pred_a, pred_b) if len(views) == NUM_FRAMES
                                 else alignment.align_shared_camera(pred_a, pred_b, num_frames=len(views)))
    except ValueError as error:
        raise ConfigError(f"--video: {str(error).rstrip('.')}. Use --poses or --trajectory instead.") from error
    relative = np.linalg.inv(aligned[0]) @ aligned
    info = {"source": "video", "num_frames_used": len(views), "frames_ignored": frames_ignored,
            "scale": scale, "scale_pixels": count, "convention": "c2w", "axes": "right-down-forward",
            "relative_to": "camera0", "units": "pi3"}
    return relative, info


def view0_median_depth(plan: Plan, recon) -> Optional[float]:
    """The trajectory scale, computed once after Pi3 and before Cosmos.

    A preset trajectory needs it. For a poses file or video, an unavailable median depth is recorded as ``None``.
    """
    try:
        return recon.median_depth()
    except ValueError:
        if plan.poses is not None or plan.video_path is not None:
            return None
        raise


def _trajectory(plan: Plan, median_depth: Optional[float]) -> tuple[np.ndarray, dict]:
    if plan.poses is not None:
        relative = plan.poses
        info = {"source": "poses_file", "sha256": media.sha256_file(plan.poses_path), "num_frames": NUM_FRAMES,
                "convention": "c2w", "axes": "right-down-forward", "relative_to": "camera0", "units": "pi3"}
    else:
        relative, info = make_trajectory(plan.trajectory, median_depth)
        info = {"source": "preset", **info}
    return relative, info


def check_model_stamp(spec: zoo.ModelSpec) -> list:
    """Refuse a checkpoint whose PwP method stamp is not ``pwp`` (before any model is loaded); returns the stamp."""
    try:
        return zoo.checkpoint_stamp(spec)
    except zoo.CheckpointStampError as error:
        raise ConfigError(f"--model {spec.name}: {error}") from error


def _model_record(spec: zoo.ModelSpec, checkpoint: Path, details: dict, stamp: list) -> dict:
    entry = zoo.load_zoo()["models"].get(spec.name)
    preset = {"preset": spec.preset, "preset_source": spec.preset_source}
    if spec.is_local or entry is None:
        return {"name": spec.name, "local": True, "sha256": media.sha256_file(checkpoint), **preset, "stamp": stamp,
                "checkpoint_method": details.get("checkpoint_method")}
    return {"name": spec.name, "local": False, "repo_id": spec.repo_id,
            "revision": spec.revision, "filename": spec.filename, "sha256": spec.sha256, "sha256_verified": True,
            **preset, "stamp": entry.get("stamp"), "checkpoint_method": details.get("checkpoint_method")}


def keep_generated_videos(tmp: Path, out: Path, run_id: str) -> Optional[Path]:
    """After a failure: move the videos the run already generated to ``<out>.failed-<id>/`` (None if there are none)."""
    candidates = [tmp / INTERMEDIATES / "cosmos" / f"{inference.REQUEST_NAME}.mp4"]
    candidates += [tmp / name for name in record.OUTPUT_NAMES]
    found = [path for path in candidates if path.is_file()]
    if not found:
        return None
    failed = out.with_name(f"{out.name}.failed-{run_id}")
    failed.mkdir(parents=True, exist_ok=True)
    for path in found:
        shutil.move(str(path), str(failed / path.name))
    return failed


def publish(tmp: Path, out: Path, overwrite: bool) -> None:
    """Rename the finished ``tmp`` directory to ``out`` (replacing an empty ``out`` or, with overwrite, a previous
    pwp_run output; anything else is left untouched)."""
    if out.exists():
        if not out.is_dir():
            raise FileExistsError(f"--out exists and is not a directory: {out.name}")
        if any(out.iterdir()):
            if not overwrite:
                raise FileExistsError(f"--out {out.name} became non-empty during the run; nothing was replaced")
            if not is_previous_output(out):
                raise FileExistsError(f"--out {out.name} is no longer a previous pwp_run output; nothing was replaced")
            old = out.with_name(f"{out.name}.old-{uuid.uuid4().hex[:12]}")
            os.rename(out, old)
            os.rename(tmp, out)
            shutil.rmtree(old, ignore_errors=True)
            return
        out.rmdir()
    os.rename(tmp, out)


@dataclass
class PreparedInputs:
    plan: Plan
    tmp: Path
    work: Path
    run_id: str
    data: dict


def prepare_inputs(plan: Plan) -> PreparedInputs:
    """Compute observation, reconstruction and controls once for a validated plan."""
    config = plan.config
    check_gpus()
    stamp = check_model_stamp(plan.model)
    out = plan.out
    out.parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:12]
    tmp = out.with_name(f"{out.name}.tmp-{run_id}")
    tmp.mkdir()
    work = tmp / INTERMEDIATES
    work.mkdir()
    try:
        observation = prepare_observation(plan)
        if observation["mask"] is not None and not observation["mask"].any():
            raise ConfigError("The input covers no pixel of the 360 frame")
        if observation["pi3_input"].shape[0] not in ALLOWED_VIEW_COUNTS:
            raise RuntimeError("internal error: Pi3 input must be 1 or 8 views")
        if plan.video_path is None:
            prompt = resolve_prompt(plan, observation)
            recon, loader_revision, resolved_revision = reconstruct(plan, observation)
        else:
            recon, loader_revision, resolved_revision, trajectory = _reconstruct(
                plan, observation, _video_views(plan, observation))
            relative, trajectory_info = trajectory
            video_file = _file_entry("video", plan.video_path)
            trajectory_info["sha256"] = video_file["sha256"]
            observation["input"]["files"].append(video_file)
            prompt = resolve_prompt(plan, observation, video_poses=relative)
        negative_prompt, negative_prompt_source = inference.resolve_negative_prompt(prompt["text"], config.negative_prompt, plan.mode)
        observation = place_observation(plan, observation, recon)  # --image: after Pi3 (records its implied FOV)
        if not observation["mask"].any():
            raise ConfigError("The input covers no pixel of the 360 frame")
        median_depth = view0_median_depth(plan, recon)            # before Cosmos: a failure costs no video
        if plan.video_path is None:
            relative, trajectory_info = _trajectory(plan, median_depth)
        world_c2w = compose_with_camera0(recon.camera0_c2w, relative)
        pcd_frames, _ = render_erp_pcd_video(recon.points, recon.colors, world_c2w, media.ERP_SIZE)

        observation_png = media.write_png(work / "observation.png", observation["erp"])
        mask_png = media.write_png(work / "mask.png", media.mask_to_rgb(observation["mask"]))
        mask_video = media.write_mask_video(work / "mask.mp4", mask_png)
        control = media.write_video(work / "pcd_control.mp4", pcd_frames)
        image_context = inference.prepare_image_context(work, observation_png, mask_video)
        inference.write_prompt_json(work / "prompt.json", prompt["text"])
        local_values = locals()
        data = {name: local_values[name] for name in (
            "stamp", "observation", "prompt", "negative_prompt", "negative_prompt_source", "recon",
            "loader_revision", "resolved_revision", "median_depth", "relative", "trajectory_info", "world_c2w",
            "pcd_frames", "image_context", "control", "mask_video")}
        return PreparedInputs(plan, tmp, work, run_id, data)
    except BaseException:
        if plan.keep_intermediates:
            print(f"pwp_run: failed; intermediates kept in {tmp}", file=sys.stderr)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
        raise


def generate_video(prepared: PreparedInputs, lock_steps: int | None, out: Path, echo: bool = True) -> RunResult:
    """Launch one inference from reusable prepared controls and publish its outputs."""
    plan = prepared.plan
    config = plan.config
    out = Path(out)
    data = prepared.data
    stamp, observation, prompt = data["stamp"], data["observation"], data["prompt"]
    negative_prompt, negative_prompt_source = data["negative_prompt"], data["negative_prompt_source"]
    recon, loader_revision, resolved_revision = data["recon"], data["loader_revision"], data["resolved_revision"]
    median_depth, relative, trajectory_info, world_c2w = (data[k] for k in ("median_depth", "relative", "trajectory_info", "world_c2w"))
    pcd_frames = data["pcd_frames"]
    if out == plan.out:
        tmp, work, run_id = prepared.tmp, prepared.work, prepared.run_id
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:12]
        tmp = out.with_name(f"{out.name}.tmp-{run_id}")
        try:
            shutil.copytree(prepared.tmp, tmp)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        work = tmp / INTERMEDIATES
    image_context = work / Path(data["image_context"]).name
    control = work / Path(data["control"]).name
    mask_video = work / Path(data["mask_video"]).name
    try:
        request = inference.make_request(inference.REQUEST_NAME, prompt["text"], plan.seed, plan.guidance, plan.steps,
                                         image_context, control, mask_video, plan.erode_px,
                                         negative_prompt=negative_prompt, frame0_mode=plan.frame0_mode,
                                         mask_pcd=plan.mask_pcd, lock_steps=lock_steps)
        _, spec_path = inference.write_request_files(request, work)

        checkpoint = fetch_checkpoint(plan.model)
        cosmos_out = work / "cosmos"
        command = inference.build_command(spec_path, cosmos_out, checkpoint, plan.mask_pcd,
                                          plan.guardrails, inference.free_port())
        log_path = work / "cosmos_inference.log"
        return_code = inference.launch(command, log_path, env=inference.child_environment(), echo=echo)
        if return_code != 0:
            raise inference.InferenceError(f"PwP inference exited with {return_code}\n{inference.log_tail(log_path)}")
        generated, details = inference.collect_output(cosmos_out)
        sampler = details.get("sampler")
        if sampler is None:
            from cosmos_transfer2._src.transfer2.pwp_geometry.inference_techniques import PWP_SAMPLER

            sampler = PWP_SAMPLER.copy()
        pwp_info = media.check_video(generated, what="Generated pwp.mp4")

        files = {name: tmp / name for name in record.OUTPUT_NAMES}
        shutil.move(str(generated), files["pwp.mp4"])
        if plan.mask_pcd:
            pcd_display = media.mask_frames(pcd_frames, observation["mask"])
            media.write_video(files["pcd.mp4"], pcd_display)
        else:
            pcd_display = pcd_frames
            shutil.copyfile(control, files["pcd.mp4"])
        pwp_frames, _ = media.read_video(files["pwp.mp4"])
        media.write_video(files["comparison.mp4"], media.side_by_side(pcd_display, pwp_frames))
        media.check_video(files["pcd.mp4"], what="pcd.mp4")
        media.check_video(files["comparison.mp4"], size=media.COMPARISON_SIZE, what="comparison.mp4")
        guided_mask_applied = "guided_generation_mask" in request
        psnr_mask = observation["mask"]
        full = bool(psnr_mask.all())
        lock_steps_effective = lock_steps is not None and lock_steps < plan.steps
        erode_effective = guided_mask_applied and not full and plan.erode_px > 0
        if guided_mask_applied:
            psnr_mask = media.erode_mask_wrap(psnr_mask, plan.erode_px)
            erode_note = ("no-op: a full 360 input has an all-white mask" if full else
                          "frame-0 hardlock mask eroded with horizontal wrap-around" if erode_effective else
                          "no-op: erode_px is zero")
            frame0_note = ("inside the observed region frame 0 equals the observation (hardlock; PSNR of "
                           "pwp.mp4 frame 0 vs the observation inside the mask eroded by erode_px, capped "
                           f"at {media.PSNR_CAP_DB:g} dB); outside it the model generates content in all "
                           "frames, including frame 0")
            if lock_steps_effective:
                frame0_note = ("frame-0 PSNR inside the observation mask eroded by erode_px "
                               f"(capped at {media.PSNR_CAP_DB:g} dB), with the lock schedule "
                               "specified in inference settings")
        else:
            erode_note = f"no-op: {plan.frame0_mode} uses no guided mask"
            frame0_note = ("frame-0 PSNR inside the original observation mask "
                           f"(capped at {media.PSNR_CAP_DB:g} dB), comparison only, not a lock check")
        frame0_psnr = media.masked_psnr(pwp_frames[0], observation["erp"], psnr_mask)
        run_record = {
            "schema": record.SCHEMA, "schema_version": record.SCHEMA_VERSION, "created_utc": record.utc_now(),
            "software": record.software_versions(inference.REPO_ROOT, {"ffmpeg": media.ffmpeg_version(),
                                                                       **record.environment_note()}),
            "input": observation["input"],
            "projection": observation["projection"],
            "observation": {"size": list(media.ERP_SIZE), "coverage_fraction": float(observation["mask"].mean()),
                            "full_360": full, "observation_sha256": media.sha256_array(observation["erp"]),
                            "mask_sha256": media.sha256_array(observation["mask"]),
                            **({"rig_masks": observation["rig_masks"]} if "rig_masks" in observation else {})},
            "pi3": {**observation["pi3"], "input_shape": list(observation["pi3_input"].shape),
                    "num_forwards": 2 if plan.video_path is not None else 1,
                    "temporal_pass": plan.video_path is not None, "conf_threshold": CONF_THRES,
                    "num_points": int(recon.points.shape[0]), "median_depth_view0": median_depth,
                    "code": {"pinned": zoo.load_zoo()["pi3"]["code"], "installed_commit": record.pi3_commit()},
                    "weights": {"repo_id": PI3_REPO_ID, "requested_revision": plan.pi3_revision,
                                "loader_revision": loader_revision, "resolved_revision": resolved_revision,
                                "pinned_revision": PI3_REVISION}},
            "trajectory": {**trajectory_info, "version": trajectory_info.get("version", TRAJECTORY_VERSION),
                           "relative_c2w": relative, "camera0_c2w": recon.camera0_c2w, "c2w": world_c2w},
            "prompt": prompt,
            "model": _model_record(plan.model, checkpoint, details, stamp),
            "inference": {"method": "pwp", "sampler": sampler,
                          "seed": plan.seed, "steps": plan.steps, "guidance": plan.guidance,
                          "negative_prompt": negative_prompt, "negative_prompt_source": negative_prompt_source,
                          "negative_prompt_user": (config.negative_prompt or "").strip() or None,
                          "frame0_mode": plan.frame0_mode, "num_conditional_frames": request["num_conditional_frames"],
                          "guided_mask_applied": guided_mask_applied,
                          "lock_steps": lock_steps, "lock_steps_effective": lock_steps_effective,
                          "lock_steps_source": ("user" if config.lock_steps is not None else
                                                "default" if lock_steps is not None else None),
                          "lock_steps_clamped": (config.lock_steps is None and lock_steps is not None and
                                                 plan.steps < inference.DEFAULT_LOCK_STEPS),
                          "erode_px": plan.erode_px, "erode_effective": erode_effective, "erode_note": erode_note,
                          "mask_pcd": plan.mask_pcd, "mask_pcd_source": plan.mask_pcd_source,
                          "mask_pcd_effective": plan.mask_pcd and not full,
                          "guardrails": plan.guardrails,
                          "guardrails_note": None if plan.guardrails else GUARDRAIL_NOTE,
                          "num_gpus": 1, "frame_size": inference.FRAME_SIZE,
                          "experiment": inference.EXPERIMENT, "launcher": "torch.distributed.run",
                          "request": {key: request[key] for key in (
                              "resolution", "max_frames", "num_conditional_frames", "num_video_frames_per_chunk",
                              "keep_input_resolution", "guided_generation_mask_first_frame_only",
                              "guided_generation_mask_erode_px", "guided_generation_step_threshold",
                              "lock_steps")
                                      if key in request} |
                          {"depth_control_weight": inference.DEPTH_CONTROL_WEIGHT, "image_context": "masked frame 0"}},
            "video": {"width": media.ERP_SIZE[0], "height": media.ERP_SIZE[1], "fps": media.FPS,
                      "frames": media.NUM_FRAMES, "pwp_decoded": pwp_info,
                      "comparison": {"width": media.COMPARISON_SIZE[0], "height": media.COMPARISON_SIZE[1],
                                     "layout": "pcd left, pwp right"},
                      "pcd_video": "rendered point-cloud control" + (", black outside the frame-0 observation "
                                                                      "(as the model sees it)" if plan.mask_pcd else ""),
                      "frame0_inside_observation_psnr": frame0_psnr,
                      "frame0_note": frame0_note},
            "outputs": [{"name": name, "sha256": media.sha256_file(path), "bytes": path.stat().st_size}
                        for name, path in files.items()],
        }
        files["record.json"] = record.write_record(tmp / "record.json", run_record,
                                                   extra_forbidden=(str(tmp), str(out), str(work)))
        if not plan.keep_intermediates:
            shutil.rmtree(work)
        publish(tmp, out, plan.overwrite)
    except BaseException:
        if plan.keep_intermediates and tmp.exists():
            print(f"pwp_run: failed; intermediates kept in {tmp}", file=sys.stderr)
        else:
            try:
                kept = keep_generated_videos(tmp, out, run_id)
            except OSError as error:
                kept = None
                print(f"pwp_run: could not keep the generated videos: {error}", file=sys.stderr)
            if kept is not None:
                print(f"pwp_run: failed after the video was generated; the generated videos are in {kept}",
                      file=sys.stderr)
            shutil.rmtree(tmp, ignore_errors=True)
        raise
    final = {name: out / name for name in (*record.OUTPUT_NAMES, "record.json")}
    return RunResult(out, final, json.loads((out / "record.json").read_text(encoding="utf-8")))


def run(config: RunConfig, echo: bool = True) -> RunResult | list[RunResult]:
    """Prepare once and generate one or more lock schedules."""
    plan = validate_config(config)
    values = resolved_lock_steps(config, plan.steps)
    prepared = prepare_inputs(plan)
    try:
        if len(values) == 1:
            return generate_video(prepared, values[0], plan.out, echo)
        return [generate_video(prepared, value, plan.out / f"lock_steps_{value}", echo) for value in values]
    finally:
        if not plan.keep_intermediates or len(values) > 1:
            shutil.rmtree(prepared.tmp, ignore_errors=True)


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = config_from_args(args)
    try:
        validate_config(config)
    except ConfigError as error:
        parser.error(str(error))
    try:
        result = run(config)
    except (ConfigError, media.MediaError, inference.InferenceError, prompts.PromptDependencyError, RigError,
            OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    for item in result if isinstance(result, list) else [result]:
        print(f"PwP: wrote {', '.join(sorted(item.files))} to {item.out}")


__all__ = ["ConfigError", "Plan", "RunConfig", "RunResult", "build_parser", "check_model_stamp", "config_from_args",
           "PreparedInputs", "prepare_inputs", "generate_video", "is_previous_output", "keep_generated_videos", "load_frame_json", "main", "place_observation", "run",
           "single_view_cloud", "single_view_fov", "validate_config"]


if __name__ == "__main__":  # pragma: no cover
    main()
