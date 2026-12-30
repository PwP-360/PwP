# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""``record.json`` of a ``pwp_run.py`` run: what was run, on which inputs, with which software and weights.

The record is portable: input files appear only as sha256 digests, outputs by their relative names, and
``check_portable`` rejects absolute paths, home directories, the host name and the run's own temporary
paths before the file is written. No shell command line is stored. The host name is compared only when it
has at least ``HOST_MIN_LENGTH`` characters, and never with the schema-fixed strings (every key, the schema
name, the output names and the platform / machine values), so a host called ``linux``, ``cpu`` or ``pwp``
does not make a valid record fail.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import socket
import subprocess
import time
from pathlib import Path

SCHEMA = "pwp-run-record"
SCHEMA_VERSION = 1
TOP_LEVEL_KEYS = ("schema", "schema_version", "created_utc", "software", "input", "projection", "observation",
                  "pi3", "trajectory", "prompt", "model", "inference", "video", "outputs")
OUTPUT_NAMES = ("pwp.mp4", "pcd.mp4", "comparison.mp4")
HOST_MIN_LENGTH = 6
_WINDOWS_ABS = re.compile(r"^[A-Za-z]:[\\/]")
_UNIX_ROOTS = re.compile(r"(?:^|[\s'\"=(:,])/(?:Users|home|root|private|tmp|var|workspace|mnt|opt|data|Volumes)(?:/|\b)")


def _version(distribution: str):
    try:
        from importlib import metadata

        return metadata.version(distribution)
    except Exception:  # not installed or unreadable metadata
        return None


def pi3_commit():
    """Commit of an installed ``pi3`` VCS distribution (only the sha; no URLs of local installs)."""
    try:
        from importlib import metadata

        direct = metadata.distribution("pi3").read_text("direct_url.json")
        info = json.loads(direct or "{}").get("vcs_info", {})
        commit = info.get("commit_id")
        return commit if isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{7,64}", commit) else None
    except Exception:
        return None


def _git_commit(root: Path):
    if not (root / ".git").exists():
        return None
    try:
        completed = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    sha = completed.stdout.strip()
    return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None


def software_versions(repo_root: Path, extra: dict | None = None) -> dict:
    import pwp

    versions = {
        "pwp": pwp.__version__,
        "pwp_git_commit": _git_commit(Path(repo_root)),
        "python": platform.python_version(),
        "numpy": _version("numpy"),
        "torch": _version("torch"),
        "opencv": _version("opencv-python") or _version("opencv-python-headless"),
        "pillow": _version("pillow"),
        "imageio": _version("imageio"),
        "imageio_ffmpeg": _version("imageio-ffmpeg"),
        "pi3": _version("pi3"),
        "pi3_commit": pi3_commit(),
    }
    versions.update(extra or {})
    return versions


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def to_jsonable(value):
    """numpy scalars / arrays and tuples -> plain JSON values (floats finite)."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if np is not None and isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if np is not None and isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"record.json values must be finite, got {value}")
    if isinstance(value, Path):
        raise ValueError("record.json must not contain filesystem paths")
    return value


def _strings(value, where="record"):
    """(location, text, is_key) of every key and string value."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{where}.{key}", str(key), True
            yield from _strings(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _strings(item, f"{where}[{index}]")
    elif isinstance(value, str):
        yield where, value, False


def host_name() -> str:
    """This machine's host name if it is long enough to be compared (``HOST_MIN_LENGTH``), else ``""``."""
    try:
        host = socket.gethostname()
    except OSError:
        return ""
    if len(host) < HOST_MIN_LENGTH or host.lower() in ("localhost", "localhost.localdomain"):
        return ""
    return host


def forbidden_fragments(extra=()) -> list[str]:
    """Local path fragments (home directory and ``extra``, e.g. the run's own folders) and the host name."""
    fragments = [str(Path.home())]
    host = host_name()
    if host:
        fragments.append(host)
    fragments.extend(str(item) for item in extra if item)
    return [fragment for fragment in fragments if fragment and fragment not in ("/", ".")]


def schema_fixed_strings() -> frozenset:
    """String values that the schema fixes on every machine; they are never compared with the host name."""
    env = environment_note()
    return frozenset({SCHEMA, *OUTPUT_NAMES, "record.json", str(env["platform"]), str(env["machine"])})


# User-written text is recorded verbatim (a caption may well contain an ordinary word equal to a host name).
USER_TEXT_FIELDS = ("record.prompt.text", "record.prompt.user_text", "record.prompt.content_caption",
                    "record.inference.negative_prompt")


def _pattern(fragment: str):
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(fragment) + r"(?![A-Za-z0-9])")


def check_portable(record: dict, extra_forbidden=(), fixed_strings=()) -> None:
    """Raise ValueError if any string looks like a local absolute path, home directory or host name.

    Paths (home directory, ``extra_forbidden``) are looked for in every key and value. The host name is
    looked for only in values that are not schema-fixed (``schema_fixed_strings()`` plus ``fixed_strings``).
    """
    host = host_name()
    paths = [_pattern(fragment) for fragment in forbidden_fragments(extra_forbidden) if fragment != host]
    host_pattern = _pattern(host) if host else None
    fixed = schema_fixed_strings() | frozenset(fixed_strings)
    for where, text, is_key in _strings(record):
        if where in USER_TEXT_FIELDS and not is_key:
            continue
        if text.startswith(("/", "~", "\\\\")) or _WINDOWS_ABS.match(text) or _UNIX_ROOTS.search(text):
            raise ValueError(f"record.json {where} contains an absolute path: {text[:80]!r}")
        if any(pattern.search(text) for pattern in paths):
            raise ValueError(f"record.json {where} contains local machine information")
        if host_pattern is not None and not is_key and text not in fixed and host_pattern.search(text):
            raise ValueError(f"record.json {where} contains local machine information (the host name)")


def write_record(path, record: dict, extra_forbidden=()) -> Path:
    record = to_jsonable(record)
    missing = [key for key in TOP_LEVEL_KEYS if key not in record]
    if missing:
        raise ValueError(f"record.json is missing {missing}")
    check_portable(record, extra_forbidden)
    path = Path(path)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return path


def environment_note() -> dict:
    """Non-identifying runtime facts (no host or user names)."""
    return {"platform": platform.system().lower(), "machine": platform.machine(), "cpu_count": os.cpu_count()}


__all__ = ["HOST_MIN_LENGTH", "OUTPUT_NAMES", "SCHEMA", "SCHEMA_VERSION", "TOP_LEVEL_KEYS", "USER_TEXT_FIELDS",
           "check_portable", "environment_note", "forbidden_fragments", "host_name", "pi3_commit",
           "schema_fixed_strings", "software_versions", "to_jsonable", "utc_now", "write_record"]
