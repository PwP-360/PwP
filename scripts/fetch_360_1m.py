#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""Download 93 consecutive native frames of a YouTube 360 video as a PwP ERP clip."""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import imageio_ffmpeg
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pwp import media
from pwp.geometry.erp import RIG_ERP_SIZE, normalize_erp

PROJECT_PAGE_IDS = {
    "doKpo7akhFs", "HkJuUk-Zq88", "LtBFbvENglI", "sFgft01e3jE",
    "Jux4yomy88s", "hlS73NQv5Zo", "R3abveaaR6g", "xymKyukAkLY",
}
# These untagged HLS renditions contain ERP even though their DASH counterparts use EAC.
ERP_HLS_FORMATS = {("LtBFbvENglI", "625"), ("R3abveaaR6g", "628")}


def run_command(command, timeout):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        message = re.sub(r"https?://[^\s]+", "[URL]", result.stderr)
        raise RuntimeError(f"{Path(command[0]).name} failed:\n" + "\n".join(message.strip().splitlines()[-8:]))
    return result.stdout


def video_formats(info):
    candidates = [fmt for fmt in info["formats"] if fmt.get("acodec") == "none" and
                  fmt.get("vcodec") not in (None, "none", "images") and
                  all(fmt.get(key) for key in ("width", "height", "fps"))]
    formats = []
    for fmt in candidates:
        notes = (fmt.get("format_note") or "").lower().split(", ")
        if "equi" in notes or "equirectangular" in notes or (info.get("id"), fmt["format_id"]) in ERP_HLS_FORMATS:
            formats.append((fmt, "erp"))
        elif "mesh" in notes:
            formats.append((fmt, "eac"))
    return sorted(formats, key=lambda pair: (pair[0]["width"] * pair[0]["height"],
                                             pair[0]["fps"], pair[0]["protocol"] == "https"), reverse=True)


def video_timing(source, start=None):
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json"]
    fields = "stream=r_frame_rate"
    if start is not None:
        fields += ":frame=best_effort_timestamp_time"
        command += ["-show_frames"]
    data = json.loads(run_command([*command, "-show_entries", fields, str(source)], timeout=120))
    try:
        fps = Fraction(data["streams"][0]["r_frame_rate"])
    except (IndexError, KeyError, ValueError, ZeroDivisionError) as error:
        raise ValueError("Could not determine the native video frame rate") from error
    if fps <= 0:
        raise ValueError("The native video frame rate must be positive")
    if start is None:
        return float(fps), None

    # A copied section keeps source timestamps and can begin at an earlier keyframe.
    # Check the decoded frames against the native grid before using that offset.
    try:
        positions = [float(Fraction(frame["best_effort_timestamp_time"]) * fps) for frame in data["frames"]]
        first = round(positions[0])
    except (IndexError, KeyError, ValueError) as error:
        raise ValueError("The section has no usable source frame timestamps") from error
    offset = start - first
    end = offset + media.NUM_FRAMES
    if (first < 0 or offset < 0 or end > len(positions) or
            any(abs(position - index) >= 0.1 for index, position in enumerate(positions[:end], first))):
        raise ValueError("The section does not cover the requested native frame grid")
    return float(fps), offset


def download_source(video_id, start, directory):
    downloader = shutil.which("yt-dlp")
    if not downloader:
        raise RuntimeError("yt-dlp is required. Install it with: pip install yt-dlp")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} is required on PATH")
    url = f"https://www.youtube.com/watch?v={video_id}"
    command = [downloader, "--ignore-config", "--no-plugin-dirs", "--no-cache-dir", "--no-playlist",
               "--socket-timeout", "20", "--no-progress"]
    try:
        info = json.loads(run_command([*command, "--dump-single-json", "--skip-download", url], timeout=90))
    except (RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Video {video_id} is unavailable: {error}") from error
    formats = video_formats(info)
    if not formats:
        raise RuntimeError(f"Video {video_id} has no available video-only 360 stream")

    errors = []
    # For an unverified source, count from the beginning rather than assuming a
    # constant frame rate before the requested section.
    formats = formats[:2]
    download_modes = (True, False) if video_id in PROJECT_PAGE_IDS else (False,)
    for section in download_modes:
        for fmt, projection in formats:
            format_id = fmt["format_id"]
            source = directory / f"{'section' if section else 'full'}-{format_id}.{fmt['ext']}"
            options = []
            if section:
                time = start / fmt["fps"]
                pad = max(2, time * 0.002)
                lower = max(0, time - pad)
                upper = (start + media.NUM_FRAMES) / fmt["fps"] + pad
                options = ["--download-sections", f"*{lower:.6f}-{upper:.6f}",
                           "--downloader-args", "ffmpeg:-copyts -avoid_negative_ts disabled"]
            try:
                run_command([*command, "-f", f"{format_id}[acodec=none]", "-o", str(source), *options, url],
                            timeout=120 if section else 900)
                fps, offset = video_timing(source, start if section else None)
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as error:
                errors.append(f"{format_id}: {error}")
                source.unlink(missing_ok=True)
                continue
            print(f"Using YouTube format {format_id} ({projection}, {fps:.6g} fps)")
            return source, fps, offset if section else start, projection
    raise RuntimeError(f"Video {video_id} is unavailable or could not be downloaded:\n" + "\n".join(errors))


def decode_frames(source, start, projection):
    filters = [f"select=gte(n\\,{start})"]
    width, height = RIG_ERP_SIZE
    if projection == "eac":
        filters.append(f"v360=eac:equirect:w={width}:h={height}")
    else:
        filters.append(f"scale={width}:{height}:flags=area")
    reader = imageio_ffmpeg.read_frames(
        str(source), input_params=["-noautorotate"],
        output_params=["-vf", ",".join(filters), "-fps_mode", "passthrough", "-frames:v", str(media.NUM_FRAMES)],
    )
    try:
        width, height = next(reader)["size"]
        for frame in reader:
            yield np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
    finally:
        reader.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, help="YouTube video ID")
    parser.add_argument("--start", required=True, type=int, help="zero-based native source frame index")
    parser.add_argument("--out", required=True, type=Path, help="output directory")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", args.id):
        parser.error("--id must be an 11-character YouTube video ID")
    if args.start < 0:
        parser.error("--start must be nonnegative")
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".fetch-360-", dir=args.out.parent) as temporary:
            directory = Path(temporary)
            source, fps, offset, projection = download_source(args.id, args.start, directory)
            frames = [normalize_erp(frame) for frame in decode_frames(source, offset, projection)]
            if len(frames) != media.NUM_FRAMES:
                raise ValueError(f"Expected {media.NUM_FRAMES} frames starting at {args.start}, decoded {len(frames)}")
            media.write_png(directory / "frame0.png", frames[0])
            media.write_video(directory / "clip.mp4", frames, fps=media.FPS)
            metadata = {"id": args.id, "start": args.start, "native_fps": fps, "resolution": list(media.ERP_SIZE)}
            (directory / "source.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            args.out.mkdir(exist_ok=True)
            for name in ("frame0.png", "clip.mp4", "source.json"):
                (directory / name).replace(args.out / name)
    except (OSError, RuntimeError, ValueError, StopIteration) as error:
        parser.exit(1, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
