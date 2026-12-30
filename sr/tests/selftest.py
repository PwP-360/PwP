#!/usr/bin/env python3
"""Install check without a GPU and without model files: everything around the model on a synthetic panorama.

  1. a 24-frame 1024x512 test clip (a panning pattern that is continuous across the +-180 degree boundary);
  2. preprocess: circular padding, lossless round trip, motion segments of STCDiT's detector;
  3. a stand-in for the model: the padded clip upscaled x3.75 with Lanczos (as model.py prepares the model input),
     written with the same lossless writer;
  4. postprocess: lossless crop (frame md5 against the raw output), playable H.264;
  5. the result is 3840x1920 with all frames, and its left and right edges still meet (the boundary stays continuous);
  6. the checkpoint lookup, and the entry point's refusal to write over its own input.

    python sr/tests/selftest.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image

SR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SR_DIR)
import model        # noqa: E402
import postprocess  # noqa: E402
import preprocess   # noqa: E402

N, W, H, FPS, SCALE = 24, 1024, 512, 10, 3.75


def test_clip(path):
    """a periodic pattern (period = the image width) that pans 8 px per frame, written losslessly"""
    x = np.arange(W)[None, :]
    y = np.arange(H)[:, None]
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-qp", "0",
                             "-pix_fmt", "yuv444p", path], stdin=subprocess.PIPE)
    for k in range(N):
        ph = 2 * np.pi * (x + 8 * k) / W
        img = np.stack([127 + 100 * np.sin(4 * ph) * np.cos(np.pi * y / H),
                        127 + 100 * np.sin(9 * ph + y / 40.0),
                        127 + 100 * np.cos(2 * ph) * np.ones_like(y)], -1)
        blocks = (((x + 8 * k) % W // 64 + y // 64) % 2) * 40      # corners for the motion detector
        proc.stdin.write(np.clip(img + blocks[..., None], 0, 255).astype(np.uint8).tobytes())
    proc.stdin.close()
    assert proc.wait() == 0


def main():
    work = tempfile.mkdtemp(prefix="pwp_sr_selftest_")
    try:
        clip = os.path.join(work, "in.mp4")
        test_clip(clip)
        meta = preprocess.prepare(clip, work)
        c = meta["lr_pad_checks"]
        assert meta["frames"] == N and c["size"] == [W + 2 * preprocess.PAD_PX, H], meta
        seg, flag = preprocess.motion_segments(meta["lr_pad"], N)
        assert seg[0][0] == 0 and seg[-1][1] == N
        print(f"preprocess ok: {N} frames -> {c['size'][0]}x{c['size'][1]} (wrap diff {c['wrap_max_abs_diff']}, centre "
              f"diff {c['centre_max_abs_diff']}), {len(seg)} motion segment(s){' ' + flag if flag else ''}")

        padded, fps = preprocess.read_frames(meta["lr_pad"])
        tw, th = int(round(padded[0].shape[1] * SCALE / 16)) * 16, int(round(H * SCALE / 16)) * 16
        up = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.LANCZOS) for f in padded]
        raw = os.path.join(work, "raw.mp4")
        model.save_lossless(up, raw, fps)
        master = os.path.join(work, "master.mp4")
        chk = postprocess.crop_lossless(raw, master, N)
        assert chk["size"] == [3840, 1920] and chk["framemd5_equal"], chk
        out = os.path.join(work, "out.mp4")
        pl = postprocess.encode_playable(master, out)
        assert pl["frames"] == N and pl["size"] == [3840, 1920], pl
        p = postprocess.probe(out)
        assert p["pix_fmt"] == "yuv420p", p
        print(f"postprocess ok: lossless crop = raw output frame by frame; playable {p['w']}x{p['h']} {p['pix_fmt']}, "
              f"{p['frames']} frames at {p['fps']:.2f} fps")

        frames, _ = preprocess.read_frames(master)
        g = cv2.cvtColor(frames[N // 2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        inner = float(np.abs(np.diff(g, axis=1)).mean())
        wrap = float(np.abs(g[:, -1] - g[:, 0]).mean())
        assert wrap < 4 * max(inner, 1.0), (wrap, inner)
        print(f"boundary ok: column step across +-180 degrees {wrap:.2f} vs {inner:.2f} between neighbouring columns")
        import hashlib
        import weights
        mine, other = os.path.join(work, "a.ckpt"), os.path.join(work, "b.ckpt")
        open(mine, "wb").write(b"a" * 1000); open(other, "wb").write(b"b" * 1000)      # same size, other content
        ck = {"checkpoint": {"hf_repo": None, "bytes": 1000, "sha256": hashlib.sha256(b"a" * 1000).hexdigest()}}
        assert weights.find_checkpoint(ck, mine) == (mine, True) and weights.find_checkpoint(ck, other) == (other, False)
        print("checkpoint lookup ok: the released file is recognised by size and sha256, any other file is accepted as yours")

        import sr_infer
        before = hashlib.md5(open(clip, "rb").read()).hexdigest()
        for bad in (["--input", clip, "--output", clip],
                    ["--input", clip, "--output", os.path.join(work, "o.mp4"), "--save-lossless", os.path.join(work, "o.mp4")],
                    ["--input", clip, "--output", os.path.join(work, "o.mp4"), "--save-lossless", clip]):
            try:
                sr_infer.main(bad + ["--dry-run"])
            except SystemExit as e:
                assert "same file" in str(e) or "write over" in str(e), e
            else:
                raise AssertionError(f"not refused: {bad}")
        assert hashlib.md5(open(clip, "rb").read()).hexdigest() == before
        dry = sr_infer.main(["--input", clip, "--output", os.path.join(work, "o.mp4"), "--dry-run"])
        assert dry[0]["dry_run"] and dry[0]["frames"] == N and not os.path.exists(os.path.join(work, "o.mp4")), dry
        print("entry point ok: a run that would write over its input is refused; --dry-run writes nothing")
        print("SELFTEST PASSED (the model itself was not run: that needs a GPU and the model files)")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
