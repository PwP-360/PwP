# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Image and video I/O for ``pwp_run.py``.

* Encode PCD and comparison videos at 10 fps with libx264 and ``macro_block_size=None``.
* Encode the 93 hardlock mask frames with lossless libx264 (``-qp 0``, yuv420p).
  A binary mask decodes to two levels
  (0 and 253 or 255: white goes through limited-range YUV; the level depends on the ffmpeg build).
* Image context: frame 0 extracted with ffmpeg and multiplied with frame 0 of the mask
  (``blend=all_mode=multiply``).
* ``masked_psnr`` / ``erode_mask_wrap``: the frame-0 check of ``record.json`` (inside the eroded observation mask
  frame 0 equals the observation; outside it frame 0 is generated).
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np

FPS = 10.0
NUM_FRAMES = 93
ERP_SIZE = (1024, 512)          # (width, height) of pwp.mp4 / pcd.mp4
COMPARISON_SIZE = (2048, 512)   # PCD left, PwP right
FFMPEG_TIMEOUT_S = 300          # ffmpeg timeout in seconds
PSNR_CAP_DB = 100.0             # masked_psnr of identical pixels (record.json holds no infinity)


class MediaError(RuntimeError):
    """A media file could not be read, written or validated."""


def ffmpeg_exe() -> str:
    """The ffmpeg used for every call (imageio-ffmpeg's; ``IMAGEIO_FFMPEG_EXE`` overrides it)."""
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def ffmpeg_version() -> str:
    import imageio_ffmpeg

    return str(imageio_ffmpeg.get_ffmpeg_version())


def sha256_file(path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(f"{array.dtype.str}{array.shape}".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def read_image_rgb(path, exif_transpose: bool = True) -> np.ndarray:
    """Any PIL-readable image -> RGB uint8 ``[H, W, 3]`` (alpha dropped; EXIF orientation applied)."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(Path(path)) as image:
            if exif_transpose:
                image = ImageOps.exif_transpose(image)
            return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    except (OSError, UnidentifiedImageError) as error:
        raise MediaError(f"Cannot read image {Path(path).name}: {error}") from error


def write_png(path, image: np.ndarray) -> Path:
    from PIL import Image

    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise MediaError(f"PNG data must be uint8 [H, W] or [H, W, 3], got {image.dtype} {image.shape}")
    path = Path(path)
    Image.fromarray(np.ascontiguousarray(image)).save(path, format="PNG")
    return path


def mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    """Bool ``[H, W]`` -> RGB uint8 white (observed) / black."""
    mask = np.asarray(mask, dtype=bool)
    return np.repeat((mask * np.uint8(255)).astype(np.uint8)[..., None], 3, axis=2)


def write_video(path, frames, fps: float = FPS) -> Path:
    """Encode RGB uint8 frames as H.264 MP4."""
    import imageio

    path = Path(path)
    writer = imageio.get_writer(str(path), fps=fps, codec="libx264", macro_block_size=None)
    try:
        count = 0
        for frame in frames:
            frame = np.asarray(frame)
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
                raise MediaError(f"Video frames must be RGB uint8 [H, W, 3], got {frame.dtype} {frame.shape}")
            writer.append_data(frame)
            count += 1
    finally:
        writer.close()
    if count == 0:
        raise MediaError(f"No frames written to {path.name}")
    return path


def run_ffmpeg(arguments: list[str], what: str, timeout_s: int = FFMPEG_TIMEOUT_S) -> None:
    command = [ffmpeg_exe(), *arguments]
    try:
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                   timeout=timeout_s, check=False)
    except subprocess.TimeoutExpired as error:
        raise MediaError(f"ffmpeg timed out after {timeout_s}s ({what})") from error
    if completed.returncode != 0:
        tail = "\n".join(completed.stderr.splitlines()[-12:])
        raise MediaError(f"ffmpeg failed ({what}), exit={completed.returncode}\n{tail}")


def _require_file(path: Path, what: str) -> Path:
    if not path.is_file() or path.stat().st_size == 0:
        raise MediaError(f"Missing or empty {what}: {path.name}")
    return path


def write_mask_video(path, mask_png, num_frames: int = NUM_FRAMES, fps: float = FPS) -> Path:
    """Static hardlock mask video from a mask PNG: lossless libx264, yuv420p, ``num_frames`` frames."""
    path = Path(path)
    fps_text = f"{fps:g}"
    run_ffmpeg(["-y", "-v", "error", "-loop", "1", "-framerate", fps_text, "-i", str(mask_png),
                "-frames:v", str(num_frames), "-an", "-vf", "format=yuv420p", "-c:v", "libx264", "-qp", "0",
                str(path)], "mask video")
    return _require_file(path, "mask video")


def extract_first_frame(source, destination) -> Path:
    """Extract the first frame of a video or image to PNG."""
    destination = Path(destination)
    run_ffmpeg(["-y", "-v", "error", "-i", str(source), "-frames:v", "1", str(destination)], "extract frame 0")
    return _require_file(destination, "extracted frame 0")


def make_masked_frame(rgb_frame, mask_frame, destination) -> Path:
    """Multiply the frame-0 RGB and mask images with ffmpeg."""
    destination = Path(destination)
    run_ffmpeg(["-y", "-v", "error", "-i", str(rgb_frame), "-i", str(mask_frame), "-filter_complex",
                "[0:v][1:v]blend=all_mode=multiply:all_opacity=1", "-frames:v", "1", str(destination)],
               "masked frame 0")
    return _require_file(destination, "masked frame 0")


def read_video(path, max_frames: int | None = None):
    """Decode an MP4 -> (RGB uint8 ``[T, H, W, 3]``, fps)."""
    import imageio

    try:
        reader = imageio.get_reader(str(path))
    except Exception as error:  # imageio raises several types for unreadable files
        raise MediaError(f"Cannot open video {Path(path).name}: {error}") from error
    try:
        fps = float(reader.get_meta_data().get("fps", 0.0))
        frames = []
        for index, frame in enumerate(reader):
            if max_frames is not None and index >= max_frames:
                break
            frames.append(np.asarray(frame, dtype=np.uint8))
    finally:
        reader.close()
    if not frames:
        raise MediaError(f"No frames decoded from {Path(path).name}")
    return np.stack(frames), fps


def probe_video(path) -> dict:
    """Width, height, decoded frame count and fps of an MP4."""
    import imageio_ffmpeg

    frames, fps = read_video(path)
    nframes, _ = imageio_ffmpeg.count_frames_and_secs(str(path))
    return {"width": int(frames.shape[2]), "height": int(frames.shape[1]), "frames": int(frames.shape[0]),
            "container_frames": int(nframes), "fps": fps}


def check_video(path, size=ERP_SIZE, num_frames: int = NUM_FRAMES, fps: float = FPS, what: str = "video") -> dict:
    info = probe_video(path)
    expected = (int(size[0]), int(size[1]), int(num_frames))
    if (info["width"], info["height"], info["frames"]) != expected:
        raise MediaError(f"{what} must be {expected[0]}x{expected[1]} with {expected[2]} frames, got "
                         f"{info['width']}x{info['height']} with {info['frames']} frames")
    if abs(info["fps"] - float(fps)) > 1e-3:
        raise MediaError(f"{what} must have fps {fps:g}, got {info['fps']:g}")
    return info


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """``[T,H,W,3]`` + ``[T,H,W,3]`` -> ``[T,H,2W,3]`` (left | right)."""
    left = np.asarray(left)
    right = np.asarray(right)
    if left.shape != right.shape or left.ndim != 4:
        raise MediaError(f"Comparison halves must have the same [T,H,W,3] shape, got {left.shape} and {right.shape}")
    return np.concatenate([left, right], axis=2)


def mask_frames(frames: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Frames black outside a bool ``[H, W]`` mask (PCD as conditioned when ``mask_pcd`` is on)."""
    mask = np.asarray(mask, dtype=bool)
    return (np.asarray(frames) * mask[None, :, :, None]).astype(np.uint8)


def erode_mask_wrap(mask: np.ndarray, erode_px: int) -> np.ndarray:
    """Erode a bool ``[H, W]`` ERP mask with a square ``2 * erode_px + 1`` kernel, wrapping around horizontally
    (the image border itself does not erode, as the pipeline's max-pool erosion of the hardlock mask)."""
    mask = np.asarray(mask, dtype=bool)
    erode_px = int(erode_px)
    if erode_px <= 0 or mask.all() or not mask.any():
        return mask.copy()
    import cv2

    pad = min(erode_px, mask.shape[1])
    wrapped = np.concatenate([mask[:, -pad:], mask, mask[:, :pad]], axis=1).astype(np.uint8)
    kernel = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
    eroded = cv2.erode(wrapped, kernel, borderType=cv2.BORDER_REPLICATE)
    return eroded[:, pad:pad + mask.shape[1]].astype(bool)


def masked_psnr(image: np.ndarray, reference: np.ndarray, mask: np.ndarray):
    """PSNR (dB, peak 255) of ``image`` vs ``reference`` over the pixels of a bool mask; None if the mask is
    empty, ``PSNR_CAP_DB`` if they are identical there."""
    image, reference = np.asarray(image), np.asarray(reference)
    mask = np.asarray(mask, dtype=bool)
    if image.shape != reference.shape or image.shape[:2] != mask.shape:
        raise MediaError(f"masked_psnr shapes differ: {image.shape}, {reference.shape}, mask {mask.shape}")
    if not mask.any():
        return None
    error = image[mask].astype(np.float64) - reference[mask].astype(np.float64)
    mse = float(np.mean(error * error))
    if mse == 0.0:
        return PSNR_CAP_DB
    return float(min(PSNR_CAP_DB, 10.0 * np.log10(255.0 ** 2 / mse)))


__all__ = [
    "COMPARISON_SIZE", "ERP_SIZE", "FPS", "MediaError", "NUM_FRAMES", "PSNR_CAP_DB", "check_video",
    "erode_mask_wrap", "extract_first_frame", "ffmpeg_exe", "ffmpeg_version", "make_masked_frame", "mask_frames",
    "mask_to_rgb", "masked_psnr", "probe_video", "read_image_rgb", "read_video", "run_ffmpeg", "sha256_array",
    "sha256_file", "side_by_side", "write_mask_video", "write_png", "write_video",
]
