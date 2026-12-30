#!/usr/bin/env python3
"""Input preparation for the 360-degree video SR model.

An equirectangular (ERP) clip of 1024x512 is padded circularly by 128 px on its left and right side (-> 1280x512), so
that the model sees a continuous picture across the +-180 degree boundary. The padding is cut off again after the
super-resolution (postprocess.py). The padded clip is stored losslessly (libx264 -qp 0, yuv444p) at the clip's own
frame rate; the model reads that file.

The motion segments are those of STCDiT's own detector (stcdit/Inference/video_motion_detection.py) on the padded clip,
with a minimal segment length of 9 frames. When the detector stops early or returns nothing, the uncovered frames are
split into 9-frame chunks and the result is flagged "seg_fallback".

Needs OpenCV, NumPy and an ffmpeg binary on PATH (the detector also needs Pillow and imageio).

usage: python preprocess.py <clip.mp4> <work dir>      (writes <work dir>/lr_pad.mp4 and <work dir>/meta.json)
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LR_SIZE = (1024, 512)      # width, height of the model input
PAD_PX = 128               # circular padding on each side, at the input scale
MIN_SEGMENT = 9            # minimal motion segment length (frames)
MAX_ROUNDTRIP_DIFF = 4     # BGR -> yuv444p -> BGR rounding of the lossless padded clip (grey levels)


def read_frames(path):
    """all frames of a video as BGR uint8 arrays, and its frame rate"""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def write_lr_pad(frames, fps, path, pad=PAD_PX):
    """the circularly padded clip: [last `pad` columns | frame | first `pad` columns], lossless yuv444p"""
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{w + 2 * pad}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                             "-qp", "0", "-pix_fmt", "yuv444p", path], stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(np.concatenate([frame[:, -pad:], frame, frame[:, :pad]], 1)).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed while writing the padded clip")


def check_lr_pad(path, frames, pad=PAD_PX):
    """decode the padded clip back (as the model will) and check it against the input frames"""
    back, fps = read_frames(path)
    h, w = frames[0].shape[:2]
    if len(back) != len(frames):
        raise RuntimeError(f"padded clip has {len(back)} frames, the input {len(frames)}")
    if back[0].shape != (h, w + 2 * pad, 3):
        raise RuntimeError(f"padded clip is {back[0].shape[1]}x{back[0].shape[0]}, expected {w + 2 * pad}x{h}")
    wrap = centre = 0
    for padded, frame in zip(back, frames):
        c = padded[:, pad:-pad].astype(np.int16)
        wrap = max(wrap, int(np.abs(padded[:, :pad].astype(np.int16) - c[:, -pad:]).max()),
                   int(np.abs(padded[:, -pad:].astype(np.int16) - c[:, :pad]).max()))
        centre = max(centre, int(np.abs(c - frame.astype(np.int16)).max()))
    # lossless yuv444p: only the BGR <-> YUV rounding of the round trip (a few grey levels) is allowed
    if wrap > MAX_ROUNDTRIP_DIFF or centre > MAX_ROUNDTRIP_DIFF:
        raise RuntimeError(f"padded clip does not match the input: wrap diff {wrap}, centre diff {centre}")
    return dict(frames=len(back), fps=float(fps), size=[back[0].shape[1], back[0].shape[0]], pad_px=pad,
                wrap_max_abs_diff=wrap, centre_max_abs_diff=centre, bytes=os.path.getsize(path))


def motion_segments(path, n_frames, min_segment=MIN_SEGMENT):
    """STCDiT's motion segmentation of a clip as [(start, end), ...] covering every frame, and a flag
    ("" or "seg_fallback" when the detector did not cover all frames and 9-frame chunks filled the rest)"""
    detector_dir = os.path.join(HERE, "stcdit", "Inference")
    if not os.path.isfile(os.path.join(detector_dir, "video_motion_detection.py")):
        raise SystemExit(f"{detector_dir}/video_motion_detection.py is missing. Fetch the STCDiT code once with:  "
                         "bash sr/scripts/fetch_stcdit.sh")
    if detector_dir not in sys.path:
        sys.path.insert(0, detector_dir)
    from video_motion_detection import analyze_video_motion
    with contextlib.redirect_stdout(io.StringIO()):
        seg = analyze_video_motion(path, minimal_segment_length=min_segment)
    seg = [(int(s), int(e)) for s, e in (seg or [])]
    flag = ""
    if not seg or seg[0][0] != 0 or seg[-1][1] != n_frames:
        flag = "seg_fallback"
        seg = [s for s in seg if s[1] <= n_frames]
        start = seg[-1][1] if seg else 0
        while start < n_frames:
            seg.append((start, min(start + min_segment, n_frames)))
            start += min_segment
    ok = (seg[0][0] == 0 and seg[-1][1] == n_frames and all(a[1] == b[0] for a, b in zip(seg, seg[1:]))
          and all(e > s for s, e in seg))
    if not ok:
        raise RuntimeError(f"motion segments do not cover the clip: {seg}")
    return seg, flag


def prepare(src, work_dir, allow_resize=False, lr_size=LR_SIZE, pad=PAD_PX, min_segment=MIN_SEGMENT):
    """padded model input of one clip -> <work_dir>/lr_pad.mp4; returns a dict of facts and checks (also meta.json)"""
    t0 = time.time()
    os.makedirs(work_dir, exist_ok=True)
    lr_pad = os.path.join(work_dir, "lr_pad.mp4")
    frames, fps = read_frames(src)
    n = len(frames)
    if n < min_segment:
        raise ValueError(f"{src}: only {n} frames, the model needs at least {min_segment}")
    h, w = frames[0].shape[:2]
    resized = False
    if (w, h) != tuple(lr_size):
        if allow_resize and abs(w / h - 2) < 0.02:
            frames = [cv2.resize(f, tuple(lr_size), interpolation=cv2.INTER_AREA) for f in frames]
            resized = True
        else:
            raise ValueError(f"{src}: {w}x{h}; the model input must be an equirectangular clip of "
                             f"{lr_size[0]}x{lr_size[1]} (use --allow-resize for other 2:1 sizes)")
    write_lr_pad(frames, fps, lr_pad, pad)
    checks = check_lr_pad(lr_pad, frames, pad)
    meta = dict(src=os.path.abspath(src), frames=n, fps=float(fps), size=[w, h], resized=resized, lr_pad=lr_pad,
                lr_pad_checks=checks, seconds=round(time.time() - t0, 1))
    json.dump(meta, open(os.path.join(work_dir, "meta.json"), "w"), indent=1)
    return meta


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    meta = prepare(sys.argv[1], sys.argv[2])
    seg, flag = motion_segments(meta["lr_pad"], meta["frames"])
    c = meta["lr_pad_checks"]
    print(f"{meta['frames']} frames, {meta['fps']:.3f} fps, {meta['size'][0]}x{meta['size'][1]} -> {meta['lr_pad']} "
          f"{c['size'][0]}x{c['size'][1]} (wrap diff {c['wrap_max_abs_diff']}, centre diff {c['centre_max_abs_diff']}) | "
          f"{len(seg)} motion segments{' ' + flag if flag else ''}")


if __name__ == "__main__":
    main()
