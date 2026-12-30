# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.

"""Released PwP checkpoints (pwp/model_zoo.json): name lookup, pinned download, sha256 and method-stamp checks."""

import functools
import hashlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

ZOO_PATH = Path(__file__).with_name("model_zoo.json")
# The checkpoint-stamp code (standard library only); loaded by path, so no torch and no CUDA extra are needed.
METHOD_PY = Path(__file__).resolve().parents[1] / "cosmos_transfer2/_src/transfer2/pwp_geometry/method.py"
# Buffers that hold the PwP method stamp in a saved state dict (regular and, in a full checkpoint, EMA network).
STAMP_KEYS = ("net.pwp_method_stamp", "net_ema.pwp_method_stamp")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    revision: str
    filename: str
    sha256: Optional[str]
    inference: dict[str, Any]
    preset: str = ""            # zoo model whose inference preset is used
    preset_source: str = ""     # "model zoo" (released model), "--preset" or "default model" (local file)

    @property
    def is_local(self) -> bool:
        return not self.repo_id


def load_zoo(path: Path = ZOO_PATH) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def model_names(zoo: Optional[dict[str, Any]] = None) -> list[str]:
    return list((zoo or load_zoo())["models"])


def resolve(name_or_path: Optional[str], zoo: Optional[dict[str, Any]] = None,
            preset: Optional[str] = None) -> ModelSpec:
    """A released model name (default: the zoo's default model) or a local checkpoint file.

    A released model is found by its name or current HF ``repo_id`` and uses its own inference preset.
    A local file uses the preset of the released model named by
    ``preset`` (``--preset``); without it, the default model's preset, and the caller must decide whether that
    is allowed (``pwp_run`` then requires an explicit ``--mask_pcd``).
    """
    zoo = zoo or load_zoo()
    name = name_or_path or zoo["default_model"]
    models = zoo["models"]
    if preset is not None and preset not in models:
        raise ValueError(f"Unknown --preset {preset!r}: use one of {sorted(models)}.")
    for key, entry in models.items():
        if name in (key, entry["repo_id"]):
            if preset is not None and preset != key:
                raise ValueError(f"--preset applies to a local checkpoint; {key} always uses its own preset.")
            return ModelSpec(key, entry["repo_id"], entry["revision"], entry["filename"], entry["sha256"],
                             dict(entry["inference"]), key, "model zoo")
    path = Path(name).expanduser()
    if path.is_file():
        source = "--preset" if preset is not None else "default model"
        preset = preset or zoo["default_model"]
        return ModelSpec(path.name, "", "", str(path), None, dict(models[preset]["inference"]), preset, source)
    raise ValueError(f"Unknown model {name!r}: use one of {sorted(models)} or a local checkpoint file.")


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def fetch(spec: ModelSpec, verify: bool = True) -> Path:
    """Download (or reuse from the HF cache) the pinned checkpoint file and check its sha256."""
    if spec.is_local:
        return Path(spec.filename)
    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(spec.repo_id, spec.filename, revision=spec.revision))
    if verify and spec.sha256 and sha256_of(path) != spec.sha256:
        raise RuntimeError(f"{spec.name}: sha256 mismatch for {path}; delete it from the HF cache and retry.")
    return path


class CheckpointStampError(ValueError):
    """A checkpoint whose PwP method stamp is missing, unreadable or not ``pwp``."""


@functools.lru_cache(maxsize=1)
def stamp_codec():
    """``pwp_geometry/method.py`` (stamp format, ``PwPMethod``, ``check_public_checkpoint``) as a standalone module."""
    name = "pwp._method_stamp_codec"
    spec = importlib.util.spec_from_file_location(name, METHOD_PY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_checkpoint_stamps(path) -> dict[str, list[int]]:
    """Only the method-stamp buffers of a saved state dict (memory-mapped: the weights are not read)."""
    import torch

    path = Path(path)
    try:
        state = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
    except Exception as error:  # not a torch zip checkpoint, truncated, or not loadable with weights_only
        raise CheckpointStampError(f"cannot read the PwP method stamp of {path.name} "
                                   f"({type(error).__name__}: {error})") from error
    if not isinstance(state, dict):
        raise CheckpointStampError(f"{path.name} is not a state dict")
    stamps = {key: [int(value) for value in state[key].reshape(-1).tolist()] for key in STAMP_KEYS if key in state}
    del state
    return stamps


def require_pwp_stamp(stamps: dict[str, Any], what: str) -> list[int]:
    """The stamp of ``stamps`` (``{buffer: stamp}``) if it decodes to ``pwp``; ``CheckpointStampError`` otherwise.

    Same decoding as the models: unset stamps are ignored, the regular and EMA networks must agree.
    """
    codec = stamp_codec()
    distinct = {tuple(int(v) for v in stamp) for stamp in stamps.values()} - {tuple(codec.STAMP_UNSET)}
    if len(distinct) > 1:
        raise CheckpointStampError(f"{what}: the regular and EMA networks carry different PwP stamps {sorted(distinct)}")
    stamp = list(distinct.pop()) if distinct else list(codec.STAMP_UNSET)
    try:
        codec.check_public_checkpoint(codec.PwPMethod.from_stamp(stamp), what)
    except ValueError as error:
        raise CheckpointStampError(str(error)) from error
    return stamp


def checkpoint_stamp(spec: ModelSpec) -> list[int]:
    """Method stamp of a released model (``model_zoo.json``) or of a local file (its buffers); must be ``pwp``."""
    if spec.is_local:
        return require_pwp_stamp(read_checkpoint_stamps(spec.filename), f"Checkpoint {spec.name}")
    entry = load_zoo()["models"][spec.name]
    return require_pwp_stamp({"model_zoo.json": entry["stamp"]}, f"Released model {spec.name}")


__all__ = ["CheckpointStampError", "METHOD_PY", "ModelSpec", "STAMP_KEYS", "ZOO_PATH", "checkpoint_stamp", "fetch",
           "load_zoo", "model_names", "read_checkpoint_stamps", "require_pwp_stamp", "resolve", "sha256_of",
           "stamp_codec"]
