# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""``--auto_prompt``: a Qwen2.5-VL caption of the frame-0 view(s) plus one camera-motion sentence.

Qwen2.5-VL-7B-Instruct takes one image list per request and returns JSON using greedy
decoding with a 160-token limit. The caption uses a fixed quality prefix. For a still observation the model sees the
eight frame-0 views (ERP / rig input) or the single image, and the instruction asks for the visible
scene only; the camera motion comes from the trajectory instead, as one sentence appended at the end:

    "<QUALITY_PREFIX> <content caption> <motion sentence>"

The model is loaded at the pinned revision of ``pwp/model_zoo.json`` and unloaded (and the CUDA cache
emptied) before Pi3 and Cosmos run. These dependencies are included by ``bash install.sh``
(``uv sync --extra=cu128``; use ``--extra=cu130`` for CUDA 13.0).
"""

from __future__ import annotations

import gc
import importlib.util
import json
import math
import re

import numpy as np

from .geometry.trajectories import PRESET_NAMES

QWEN_REPO_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
QUALITY_PREFIX = "A realistic high-quality 360-degree equirectangular video."
MAX_NEW_TOKENS = 160
STILL_INSTRUCTION = (
    "These images show one scene at a single instant, seen from one camera position{views}. "
    "Write one concise English content caption for training a video generation model, describing only the "
    "visible scene, lighting, important objects, and environment details. Do not describe camera motion. "
    "Do not include the fixed quality prefix. Do not mention images, views or frame numbers. Do not guess "
    'identities. Output only valid JSON in this exact format: {"content_caption": "..."}'
)
MOTION_SENTENCES = {
    "straight": "The camera moves forward.",
    "backward": "The camera moves backward.",
    "left": "The camera moves forward while turning left.",
    "right": "The camera moves forward while turning right.",
    "lane_change_left": "The camera moves forward while changing lanes to the left.",
    "lane_change_right": "The camera moves forward while changing lanes to the right.",
    "rotate": "The camera stays in place and turns a full circle to the left.",
    "rotate_left": "The camera stays in place and turns to the left.",
    "rotate_right": "The camera stays in place and turns to the right.",
    "static": "The camera stays still.",
}
TURN_THRESHOLD_DEG = 15.0      # net heading change that makes a custom path a turn
ROTATE_THRESHOLD_DEG = 5.0     # accumulated heading change of an in-place path that makes it a rotation
IN_PLACE_PATH_LENGTH = 1e-6    # Pi3 units
LANE_CHANGE_MAX_HEADING_DEG = 5.0
LANE_CHANGE_MIN_LATERAL_FRACTION = 0.05  # fraction of the total path length


class PromptDependencyError(ImportError):
    """--auto_prompt was requested without the optional captioning dependencies."""


def motion_sentence_for_preset(name: str) -> str:
    if name not in PRESET_NAMES:
        raise ValueError(f"Unknown trajectory preset {name!r}")
    return MOTION_SENTENCES[name]


def _heading_deg(rotation: np.ndarray) -> float:
    """Heading of a camera-0-relative rotation, positive toward the camera's left."""
    forward = rotation[:, 2]
    return math.degrees(math.atan2(-forward[0], forward[2]))


def classify_poses(relative_c2w) -> str:
    """Classify a custom or recorded path by its translation and heading changes."""
    poses = np.asarray(relative_c2w, dtype=np.float64)
    positions = poses[:, :3, 3]
    path_length = float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
    headings = np.array([_heading_deg(pose[:3, :3]) for pose in poses])
    steps = (np.diff(headings) + 180.0) % 360.0 - 180.0
    net = float(steps.sum())
    total = float(np.abs(steps).sum())
    if path_length < IN_PLACE_PATH_LENGTH:
        if total < ROTATE_THRESHOLD_DEG:
            return "static"
        return "rotate_left" if net >= 0 else "rotate_right"
    if abs(net) >= TURN_THRESHOLD_DEG:
        return "left" if net > 0 else "right"
    lateral, _, forward = positions[-1] - positions[0]
    if forward > 0 and abs(net) < LANE_CHANGE_MAX_HEADING_DEG:
        if abs(lateral) >= LANE_CHANGE_MIN_LATERAL_FRACTION * path_length:
            return "lane_change_left" if lateral < 0 else "lane_change_right"
    return "straight" if forward >= 0 else "backward"


def motion_sentence_for_poses(relative_c2w) -> str:
    return MOTION_SENTENCES[classify_poses(relative_c2w)]


def parse_content_caption(model_output: str) -> str:
    """Content caption from the model answer (JSON, embedded JSON, or plain text), normalised like the tool."""
    text = str(model_output).strip()
    data = None
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except (json.JSONDecodeError, ValueError):
                data = None
    if isinstance(data, dict) and ("content_caption" in data or "caption" in data):
        caption = str(data.get("content_caption", data.get("caption", "")))
    else:
        caption = re.sub(r"^```(?:json)?|```$", "", text, flags=re.IGNORECASE).strip()
        caption = re.sub(r"^caption\s*:\s*", "", caption, flags=re.IGNORECASE).strip().strip('"')
    caption = caption.strip()
    if caption.startswith(QUALITY_PREFIX):
        caption = caption[len(QUALITY_PREFIX):].strip()
    caption = re.sub(r"\s+", " ", caption)
    if caption and caption[0].islower():
        caption = caption[0].upper() + caption[1:]
    if caption and caption[-1] not in ".!?":
        caption += "."
    return caption


def ensure_quality_prefix(text: str) -> str:
    text = text.strip()
    return text if text.startswith(QUALITY_PREFIX) else f"{QUALITY_PREFIX} {text}"


def compose_prompt(content_caption: str, motion_sentence: str) -> str:
    return ensure_quality_prefix(" ".join(part for part in (content_caption.strip(), motion_sentence.strip()) if part))


def instruction_for(num_views: int) -> str:
    views = f" ({num_views} views around it)" if num_views > 1 else ""
    # Not str.format: the instruction contains a literal JSON example with braces.
    return STILL_INSTRUCTION.replace("{views}", views)


def check_dependencies() -> None:
    if any(importlib.util.find_spec(name) is None for name in ("transformers", "accelerate")):
        raise PromptDependencyError(
            "Install the captioning dependencies with bash install.sh "
            "(uv sync --extra=cu128), or pass --prompt TEXT")


def load_qwen(revision: str, device: str | None = None):
    """Processor + model at ``revision`` (bf16 on CUDA, float32 on CPU, as the captioning tool)."""
    try:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    except ImportError as error:
        raise PromptDependencyError(
            "Install the --auto_prompt dependencies (transformers, accelerate) with bash install.sh "
            "(uv sync --extra=cu128), or pass --prompt TEXT instead") from error
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    processor = AutoProcessor.from_pretrained(QWEN_REPO_ID, revision=revision)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        QWEN_REPO_ID, revision=revision, torch_dtype=dtype,
        device_map={"": device} if device.startswith("cuda") else None)
    if not device.startswith("cuda"):
        model = model.to(device)
    model.eval()
    return {"torch": torch, "processor": processor, "model": model, "device": device}


def unload(backend: dict | None) -> None:
    """Drop the captioning model and empty the CUDA cache before Pi3 / Cosmos."""
    torch = backend.get("torch") if backend else None
    if backend:
        backend.clear()
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_content_caption(images, backend: dict, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    from PIL import Image

    frames = [Image.fromarray(np.asarray(image, dtype=np.uint8)) for image in images]
    torch, processor, model = backend["torch"], backend["processor"], backend["model"]
    content = [{"type": "image", "image": frame} for frame in frames]
    content.append({"type": "text", "text": instruction_for(len(frames))})
    messages = [{"role": "user", "content": content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=frames, padding=True, return_tensors="pt").to(backend["device"])
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    generated = generated[:, inputs.input_ids.shape[1]:]
    output = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return parse_content_caption(output)


def caption_views(images, revision: str, device: str | None = None) -> str:
    """Load Qwen, caption the frame-0 view(s), unload. Returns the content caption."""
    backend = load_qwen(revision, device)
    try:
        caption = generate_content_caption(images, backend)
    finally:
        unload(backend)
    if not caption:
        raise RuntimeError("Qwen returned an empty caption; pass --prompt TEXT instead")
    return caption


def auto_prompt(images, motion_sentence: str, revision: str, device: str | None = None) -> dict:
    """Caption + motion sentence -> ``{"text", "content_caption", "motion_sentence"}``."""
    content = caption_views(images, revision, device)
    return {"text": compose_prompt(content, motion_sentence), "content_caption": content,
            "motion_sentence": motion_sentence}


__all__ = [
    "MOTION_SENTENCES", "PromptDependencyError", "QUALITY_PREFIX", "QWEN_REPO_ID", "auto_prompt", "caption_views",
    "classify_poses", "compose_prompt", "ensure_quality_prefix", "load_qwen", "motion_sentence_for_poses", "motion_sentence_for_preset",
    "parse_content_caption", "unload",
]
