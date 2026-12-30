# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.

"""Frame size of the PwP pipeline, shared by training and inference.

``1280x640`` is the only frame size: the native 2:1 ERP frame. Training resizes the 2:1 video to exactly 1280x640
(no reflection padding, ``padding_mask`` all zero); inference reads the 2:1 inputs at 1280x640 (no stretch).

The native size is a new resolution key whose every aspect-ratio bucket is 1280x640. It is added to the size
tables of this process when first used; the existing resolutions ("720", ...) are never changed.
"""

from cosmos_transfer2._src.predict2.datasets.utils import IMAGE_RES_SIZE_INFO, VIDEO_RES_SIZE_INFO
from cosmos_transfer2._src.transfer2.pwp_geometry.method import NATIVE_FRAME_SIZE, check_choice

# The native key gets the aspect-ratio buckets of this existing key (all of them mapped to 1280x640).
_BUCKET_TEMPLATE_RESOLUTION = "720"
NATIVE_RESOLUTION = "pwp_erp_1280x640"
NATIVE_WIDTH, NATIVE_HEIGHT = 1280, 640


def register_native_resolution() -> str:
    """Add the ``pwp_erp_1280x640`` key to the video and image size tables (idempotent)."""
    for table in (VIDEO_RES_SIZE_INFO, IMAGE_RES_SIZE_INFO):
        if NATIVE_RESOLUTION not in table:
            table[NATIVE_RESOLUTION] = {
                key: (NATIVE_WIDTH, NATIVE_HEIGHT) for key in table[_BUCKET_TEMPLATE_RESOLUTION]
            }
    return NATIVE_RESOLUTION


def resolution_for_frame_size(frame_size: str) -> str:
    """Resolution key used by the datasets and inference readers; also the OmegaConf resolver of the dataset."""
    check_choice("frame_size", frame_size)
    return register_native_resolution()


def check_native_erp_input(height: int, width: int, source: str, tolerance: float = 0.01) -> None:
    """The native size resizes without padding, so a non-2:1 input would be stretched; refuse it."""
    if abs(width / height - 2.0) > 2.0 * tolerance:
        raise ValueError(
            f"{source} is {width}x{height}, not 2:1. Frame size {NATIVE_FRAME_SIZE} only takes 2:1 ERP videos."
        )


__all__ = [
    "NATIVE_RESOLUTION",
    "check_native_erp_input",
    "register_native_resolution",
    "resolution_for_frame_size",
]
