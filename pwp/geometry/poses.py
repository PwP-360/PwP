# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""SE(3) helpers shared by the split geometry: validation, c2w -> w2c, pose text files.

Conventions (Pi3 / OpenCV camera axes right-down-forward, column-vector 4x4 matrices):
``c2w`` maps camera coordinates to world coordinates; ``w2c = inv(c2w)``.
Invert c2w in float64 and serialize w2c with eight decimal places.
"""

from __future__ import annotations

import io

import numpy as np

POSE_TEXT_FORMAT = "%.8f"


def validate_se3(poses: np.ndarray, count: int | None, description: str,
                 homogeneous_atol: float = 1e-6, rotation_atol: float = 1e-4) -> np.ndarray:
    """Return ``poses`` as float64 ``[N,4,4]`` after checking finite rigid SE(3) matrices.

    Check the homogeneous row to 1e-6 and rotation orthonormality and determinant to 1e-4.
    """
    poses = np.asarray(poses)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"Invalid {description}: expected shape (N, 4, 4), got {poses.shape}")
    if count is not None and poses.shape[0] != count:
        raise ValueError(f"Invalid {description}: expected exactly {count} poses, got {poses.shape[0]}")
    if not np.issubdtype(poses.dtype, np.number) or not np.isfinite(poses).all():
        raise ValueError(f"Invalid {description}: all entries must be finite numbers")
    poses = poses.astype(np.float64, copy=False)
    if not np.allclose(poses[:, 3], [0.0, 0.0, 0.0, 1.0], atol=homogeneous_atol):
        raise ValueError(f"Invalid {description}: last row must be [0, 0, 0, 1]")
    rotations = poses[:, :3, :3]
    if not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=rotation_atol):
        raise ValueError(f"Invalid {description}: rotation blocks are not orthonormal")
    if not np.allclose(np.linalg.det(rotations), 1.0, atol=rotation_atol):
        raise ValueError(f"Invalid {description}: rotation determinant must be +1 (no reflections)")
    return poses


def c2w_to_w2c(c2w: np.ndarray) -> np.ndarray:
    """Compute the rigid inverse ``[R^T, -R^T t]`` in float64."""
    c2w = np.asarray(c2w)
    rotation_t = c2w[:3, :3].T
    w2c = np.eye(4)
    w2c[:3, :3] = rotation_t
    w2c[:3, 3] = -rotation_t @ c2w[:3, 3]
    return w2c


def pose_text(matrix: np.ndarray) -> str:
    """Text of one 4x4 pose file, identical to ``np.savetxt(path, matrix, fmt='%.8f')``."""
    buffer = io.StringIO()
    np.savetxt(buffer, np.asarray(matrix, dtype=np.float64), fmt=POSE_TEXT_FORMAT)
    return buffer.getvalue()


def text_roundtrip(matrix: np.ndarray) -> np.ndarray:
    """Read a matrix back after serializing it to eight decimal places."""
    return np.loadtxt(io.StringIO(pose_text(matrix)), dtype=np.float64).reshape(4, 4)


def render_w2c(c2w: np.ndarray, pose_text_roundtrip: bool = True) -> np.ndarray:
    """Invert c2w matrices ``[N,4,4]`` to w2c and optionally round to eight decimal places."""
    c2w = np.asarray(c2w, dtype=np.float64)
    out = []
    for pose in c2w:
        w2c = c2w_to_w2c(pose)
        out.append(text_roundtrip(w2c) if pose_text_roundtrip else w2c)
    return np.stack(out)
