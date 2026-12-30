# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.

"""PwP geometry method switches, the stamp stored in checkpoints, method names and run records.

The public method ``pwp`` uses sphere-area loss, circular VAE padding and XYZ position embeddings.
"""

import hashlib
import json
import logging
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

UNSET = "unset"
# Frozen: never reorder or remove entries. Checkpoints store indices into these tuples (stamp below).
AREA_LOSS_CHOICES = ("off", "sphere_area")
VAE_W_PADDING_CHOICES = ("zero", "circular")
SPHERE_POS_EMB_CHOICES = ("off", "xyz")
# Frame size is a data setting shared by all methods (see frame_size.py), not part of the method or its stamp.
NATIVE_FRAME_SIZE = "1280x640"
FRAME_SIZE_CHOICES = (NATIVE_FRAME_SIZE,)

# Overrides that select each switch on the training / inference command line.
OVERRIDE_KEYS = {
    "area_loss": "model.config.pwp_area_loss",
    "vae_w_padding": "model.config.pwp_vae_w_padding",
    "sphere_pos_emb": "model.config.pwp_sphere_pos_emb",
    "frame_size": "model.config.pwp_frame_size",
}
_CHOICES = {
    "area_loss": AREA_LOSS_CHOICES,
    "vae_w_padding": VAE_W_PADDING_CHOICES,
    "sphere_pos_emb": SPHERE_POS_EMB_CHOICES,
    "frame_size": FRAME_SIZE_CHOICES,
}
# Fields of the stamp after the version, in stamp order, with their frozen choices.
_STAMP_FIELDS = (
    ("area_loss", AREA_LOSS_CHOICES),
    ("vae_w_padding", VAE_W_PADDING_CHOICES),
    ("sphere_pos_emb", SPHERE_POS_EMB_CHOICES),
)

# Checkpoint stamp: [version, area_loss, vae_w_padding, sphere_pos_emb] as indices into the choices.
# Frozen: version 1 and length 4. A freshly initialized network holds STAMP_UNSET, so a checkpoint without a stamp
# leaves it unchanged.
STAMP_VERSION = 1
STAMP_LENGTH = 4
STAMP_UNSET = (-1,) * STAMP_LENGTH

# Map checkpoint method names to their settings. The public CLI accepts the ``pwp`` settings.
PUBLIC_METHOD = "pwp"
PUBLIC_METHOD_NAMES = (PUBLIC_METHOD,)
LEGACY_METHOD_ALIASES = {"baseline_arealoss_seam": PUBLIC_METHOD}
_METHOD_SWITCHES = {
    PUBLIC_METHOD: ("sphere_area", "circular", "xyz"),
    "baseline": ("off", "zero", "off"),
    "baseline_arealoss": ("sphere_area", "zero", "off"),
    "baseline_seam": ("off", "circular", "xyz"),
    "baseline_vaecircular": ("off", "circular", "off"),
    "baseline_xyzpos": ("off", "zero", "xyz"),
    "baseline_arealoss_vaecircular": ("sphere_area", "circular", "off"),
    "baseline_arealoss_xyzpos": ("sphere_area", "zero", "xyz"),
}
INTERNAL_METHOD_NAMES = tuple(name for name in _METHOD_SWITCHES if name not in PUBLIC_METHOD_NAMES)
_logger = logging.getLogger("pwp")
_deprecated_names_logged: set[str] = set()


def resolve_method_name(name: str) -> str:
    """Resolve a checkpoint method name to its canonical name."""
    if name in LEGACY_METHOD_ALIASES:
        canonical = LEGACY_METHOD_ALIASES[name]
        if name not in _deprecated_names_logged:
            _deprecated_names_logged.add(name)
            _logger.warning(f"Using checkpoint method {canonical!r}.")
        return canonical
    if name not in _METHOD_SWITCHES:
        raise ValueError(f"Unknown PwP method {name!r}; expected {PUBLIC_METHOD!r}.")
    return name


def check_choice(field: str, value: str) -> str:
    """Return ``value`` if it is a valid choice for ``field``; explain the missing override otherwise."""
    choices = _CHOICES[field]
    if value == UNSET:
        raise ValueError(
            f"PwP setting '{field}' is not set. Add {OVERRIDE_KEYS[field]}={'|'.join(choices)} to the command."
        )
    if value not in choices:
        raise ValueError(f"Invalid {OVERRIDE_KEYS[field]}={value!r}; expected one of {choices}.")
    return value


@dataclass(frozen=True)
class PwPMethod:
    """The three geometry switches of one run. Stage 2's target loss mask is a property of the stage, not here."""

    area_loss: str
    vae_w_padding: str
    sphere_pos_emb: str

    def __post_init__(self) -> None:
        for field, value in asdict(self).items():
            check_choice(field, value)

    @property
    def uses_area_loss(self) -> bool:
        return self.area_loss == "sphere_area"

    @property
    def uses_circular_vae(self) -> bool:
        return self.vae_w_padding == "circular"

    @property
    def uses_sphere_pos_emb(self) -> bool:
        return self.sphere_pos_emb == "xyz"

    def run_name(self) -> str:
        """Return the method name for this combination of settings."""
        for name, switches in _METHOD_SWITCHES.items():
            if switches == (self.area_loss, self.vae_w_padding, self.sphere_pos_emb):
                return name
        raise AssertionError(f"No name for {self}")  # unreachable: the table covers every valid combination

    @classmethod
    def from_name(cls, name: str) -> "PwPMethod":
        """Return the settings associated with a method name."""
        area_loss, vae_w_padding, sphere_pos_emb = _METHOD_SWITCHES[resolve_method_name(name)]
        return cls(area_loss=area_loss, vae_w_padding=vae_w_padding, sphere_pos_emb=sphere_pos_emb)

    def to_stamp(self) -> list[int]:
        return [
            STAMP_VERSION,
            AREA_LOSS_CHOICES.index(self.area_loss),
            VAE_W_PADDING_CHOICES.index(self.vae_w_padding),
            SPHERE_POS_EMB_CHOICES.index(self.sphere_pos_emb),
        ]

    @classmethod
    def from_stamp(cls, stamp: Sequence[int]) -> Optional["PwPMethod"]:
        """Decode a checkpoint stamp; ``None`` means the checkpoint has no method stamp.

        Every index is bounds-checked (negative and too-large indices raise with the field name and value).
        """
        values = []
        for value in stamp:
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"PwP checkpoint stamp {list(stamp)} holds a non-integer value {value!r}")
            values.append(int(value))
        if tuple(values) == STAMP_UNSET:
            return None
        if len(values) != STAMP_LENGTH:
            raise ValueError(f"PwP checkpoint stamp {values} has length {len(values)}; expected {STAMP_LENGTH}")
        if values[0] != STAMP_VERSION:
            raise ValueError(f"PwP checkpoint stamp {values} has version={values[0]}; expected {STAMP_VERSION}")
        switches = {}
        for (field, choices), index in zip(_STAMP_FIELDS, values[1:]):
            if not 0 <= index < len(choices):
                raise ValueError(
                    f"PwP checkpoint stamp {values}: {field}={index} is out of range [0, {len(choices) - 1}]"
                )
            switches[field] = choices[index]
        return cls(**switches)

    def as_dict(self) -> dict[str, str]:
        return {**asdict(self), "run_name": self.run_name()}


def checkpoint_mismatches(
    checkpoint_method: Optional[PwPMethod],
    expected: dict[str, str],
) -> list[str]:
    """Describe every ``expected`` switch that differs from the checkpoint's stamp.

    An unstamped checkpoint matches the ``off`` and ``zero`` settings.
    """
    if checkpoint_method is None:
        trained = PwPMethod(area_loss="off", vae_w_padding="zero", sphere_pos_emb="off")
        source = "a checkpoint without a PwP method stamp"
    else:
        trained = checkpoint_method
        source = "a checkpoint"
    messages = []
    for field, value in expected.items():
        trained_value = getattr(trained, field)
        if value != trained_value:
            messages.append(
                f"{OVERRIDE_KEYS[field]}={value}, but this is {source} ({field}={trained_value})"
            )
    return messages


def public_method(name: str) -> PwPMethod:
    """Validate the method requested on the public CLI and return its settings."""
    canonical = resolve_method_name(name) if name in _METHOD_SWITCHES or name in LEGACY_METHOD_ALIASES else None
    if canonical not in PUBLIC_METHOD_NAMES:
        raise ValueError(f"Unknown PwP method {name!r}; expected {PUBLIC_METHOD!r}.")
    return PwPMethod.from_name(canonical)


def check_public_checkpoint(loaded: Optional[PwPMethod], what: str = "The loaded checkpoint") -> PwPMethod:
    """Public inference and Stage 2 starts take only checkpoints stamped as ``pwp``; raise for any other stamp.

    Check all three stamp fields, including the area loss setting, which inference does not use.
    """
    expected = PwPMethod.from_name(PUBLIC_METHOD).to_stamp()
    if loaded is None:
        raise ValueError(
            f"{what} has no PwP method stamp; "
            f"a checkpoint stamped as {PUBLIC_METHOD!r} {expected} is required."
        )
    if loaded.run_name() != PUBLIC_METHOD:
        raise ValueError(
            f"{what} carries the PwP method stamp {loaded.to_stamp()}; "
            f"a checkpoint stamped as {PUBLIC_METHOD!r} {expected} is required."
        )
    return loaded


def run_name_resolver(stage: str, area_loss: str, vae_w_padding: str, sphere_pos_emb: str, frame_size: str) -> str:
    """OmegaConf resolver used for ``job.name``: ``<stage>_<method run name>``, e.g. ``stage1_pwp``."""
    method = PwPMethod(area_loss=area_loss, vae_w_padding=vae_w_padding, sphere_pos_emb=sphere_pos_emb)
    check_choice("frame_size", frame_size)
    return f"{stage}_{method.run_name()}"


def git_state(repo_dir: Path) -> dict[str, Any]:
    """Commit, dirty flag and a hash of the uncommitted changes; empty if git is unavailable."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo_dir, capture_output=True, text=True, check=True, timeout=30
        ).stdout

    try:
        commit = run("rev-parse", "HEAD").strip()
        diff = run("diff", "HEAD")
        untracked = run("ls-files", "--others", "--exclude-standard")
    except (OSError, subprocess.SubprocessError):
        return {}
    changes = diff + "\n--untracked--\n" + untracked
    return {
        "commit": commit,
        "dirty": bool(diff.strip() or untracked.strip()),
        "uncommitted_sha256": hashlib.sha256(changes.encode()).hexdigest() if changes.strip() else None,
    }


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


__all__ = [
    "AREA_LOSS_CHOICES",
    "FRAME_SIZE_CHOICES",
    "INTERNAL_METHOD_NAMES",
    "LEGACY_METHOD_ALIASES",
    "NATIVE_FRAME_SIZE",
    "OVERRIDE_KEYS",
    "PUBLIC_METHOD",
    "PUBLIC_METHOD_NAMES",
    "PwPMethod",
    "SPHERE_POS_EMB_CHOICES",
    "STAMP_LENGTH",
    "STAMP_UNSET",
    "STAMP_VERSION",
    "UNSET",
    "VAE_W_PADDING_CHOICES",
    "append_jsonl",
    "check_choice",
    "check_public_checkpoint",
    "checkpoint_mismatches",
    "git_state",
    "public_method",
    "resolve_method_name",
    "run_name_resolver",
]
