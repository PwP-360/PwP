#!/usr/bin/env python3
"""Output of the 360-degree video SR model: cut the circular padding off and write the result.

The model's raw output is 4800x1920 (the 3840x1920 panorama plus 480 px of circular padding on each side), lossless
yuv444p at the input's frame rate.

  crop_lossless    the centre 3840 columns -> lossless H.264 (libx264 -qp 0, yuv444p, no colour conversion), checked frame
                   by frame against the crop of the raw output (framemd5). This is the master.
  encode_playable  the master -> H.264 that every player and browser decodes: yuv420p, BT.709 matrix and tags, limited
                   range, High profile, preset slow, faststart.

Needs ffmpeg and ffprobe on PATH.

usage: python postprocess.py <raw 4800x1920 .mp4> <out lossless .mp4> [<out playable .mp4> [crf]]
"""
import json
import subprocess
import sys

OUT_W, OUT_H, CROP_PX = 3840, 1920, 480
FFMPEG = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-y"]
PLAYABLE = ["-c:v", "libx264", "-preset", "slow", "-profile:v", "high",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-movflags", "+faststart", "-map_metadata", "-1", "-an"]
# the model output is untagged (BT.601 matrix, limited range, as decoders assume); the playable file is BT.709
TO_BT709 = "in_color_matrix=bt601:in_range=tv:out_color_matrix=bt709:out_range=tv"


def run(cmd):
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{' '.join(cmd[:10])} ...: exit code {r.returncode}: {r.stderr[-400:]}")
    return r.stdout


def probe(path):
    """frame count, size, pixel format and frame rate of a video"""
    j = json.loads(run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,pix_fmt,avg_frame_rate,nb_read_frames", "-of", "json", path]))["streams"][0]
    a, b = (int(x) for x in j["avg_frame_rate"].split("/"))
    return dict(frames=int(j["nb_read_frames"]), w=int(j["width"]), h=int(j["height"]), pix_fmt=j["pix_fmt"],
                fps=a / b if b else 0.0)


def framemd5(path, vf=None):
    """md5 of every decoded frame (yuv444p), optionally after a filter"""
    out = run(FFMPEG[:-1] + ["-i", path] + (["-vf", vf] if vf else []) + ["-pix_fmt", "yuv444p", "-f", "framemd5", "-"])
    return [line.rsplit(",", 1)[1].strip() for line in out.splitlines() if line and not line.startswith("#")]


def crop_lossless(raw, out, n_frames=None, out_w=OUT_W, out_h=OUT_H, crop_px=CROP_PX):
    """raw (out_w + 2 * crop_px) x out_h -> its centre out_w columns, lossless; returns the facts of the check"""
    p = probe(raw)
    if (p["w"], p["h"]) != (out_w + 2 * crop_px, out_h) or (n_frames is not None and p["frames"] != n_frames):
        raise RuntimeError(f"raw output is {p['w']}x{p['h']} with {p['frames']} frames, expected "
                           f"{out_w + 2 * crop_px}x{out_h}" + (f" with {n_frames} frames" if n_frames is not None else ""))
    crop = f"crop={out_w}:{out_h}:{crop_px}:0"
    run(FFMPEG + ["-i", raw, "-vf", crop, "-c:v", "libx264", "-preset", "medium", "-qp", "0", "-pix_fmt", "yuv444p",
                  "-an", out])
    h_raw, h_out = framemd5(raw, crop), framemd5(out)
    if h_raw != h_out or len(h_out) != p["frames"]:
        raise RuntimeError(f"the lossless crop differs from the raw output ({len(h_out)} vs {len(h_raw)} frames)")
    return dict(frames=p["frames"], fps=p["fps"], size=[out_w, out_h], framemd5_equal=True)


def encode_playable(master, out, crf=18, fps=None, out_w=OUT_W, out_h=OUT_H):
    """lossless master -> widely playable H.264 (yuv420p, BT.709). fps: re-time every frame to this rate (default: keep)"""
    retime = f",setpts=N/({fps:.6f}*TB)" if fps else ""
    vf = f"scale={out_w}:{out_h}:flags=lanczos:{TO_BT709},format=yuv420p{retime}"
    run(FFMPEG + ["-i", master, "-vf", vf] + (["-r", f"{fps:.6f}"] if fps else []) + ["-crf", str(crf)] + PLAYABLE + [out])
    q = probe(out)
    n = probe(master)["frames"]
    if q["frames"] != n or (q["w"], q["h"]) != (out_w, out_h):
        raise RuntimeError(f"playable file has {q['frames']} frames at {q['w']}x{q['h']}, expected {n} at {out_w}x{out_h}")
    return dict(frames=q["frames"], fps=round(q["fps"], 3), size=[q["w"], q["h"]], crf=crf)


def main():
    if len(sys.argv) not in (3, 4, 5):
        raise SystemExit(__doc__)
    print(crop_lossless(sys.argv[1], sys.argv[2]))
    if len(sys.argv) >= 4:
        print(encode_playable(sys.argv[2], sys.argv[3], crf=int(sys.argv[4]) if len(sys.argv) == 5 else 18))


if __name__ == "__main__":
    main()
