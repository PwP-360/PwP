#!/usr/bin/env python3
"""Training tensors whose low-quality side comes from a DEGRADED 1024x512 input (degrade_inputs.py) instead of the clean
LR. Everything else is prepare_tensors.py: the same GT, the same roll, the same VAE tiles, and the degraded clip goes
through exactly what the inference does with an input video (read_frames -> circular padding -> lr_pad.mp4). The motion
segments are computed on the degraded lr_pad.mp4 (as the inference will), so a clip's window can differ from its clean
tensors' window. A degraded clip whose PSNR to the clean LR is outside [DEG_PSNR_MIN, DEG_PSNR_MAX] (default 18..52 dB;
frames 0, 46, 92) is refused: it is the wrong clip or a broken file.
The tensors' "meta" dict gets lq_degrade and lq_psnr_vs_clean.

usage: as prepare_tensors.py plus --lr-dir <dir of degraded mp4>   (--out must be a directory of its own)
"""
import os, sys, threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare_tensors as B   # noqa: E402

if "--lr-dir" not in sys.argv:
    sys.exit("prepare_tensors_degraded.py needs --lr-dir <dir>")
_i = sys.argv.index("--lr-dir")
LR_DIR = sys.argv[_i + 1]
del sys.argv[_i:_i + 2]
assert os.path.isdir(LR_DIR), LR_DIR
# DEG_PSNR_MIN / DEG_PSNR_MAX / DEG_TAG can be set in the environment
PSNR_MIN, PSNR_MAX = float(os.environ.get("DEG_PSNR_MIN", "18")), float(os.environ.get("DEG_PSNR_MAX", "52"))
DEG_TAG = os.environ.get("DEG_TAG", "wan21vae_bf16_untiled+x264_crf25 (degrade_inputs.py)")
_cur = threading.local()
_read, _pair, _cpu = B.read_frames, B.make_pair, B.cpu_stage


def read_frames(path):
    _cur.name = os.path.basename(path)
    return _read(path)


def psnr(a, b):
    m = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def make_pair(frames, top=0, bot=0):
    gts, lrs = _pair(frames, top, bot)
    p = os.path.join(LR_DIR, _cur.name)
    assert os.path.exists(p), f"no degraded LR {p}"
    deg, _ = _read(p)
    assert len(deg) == len(lrs) == B.FRAMES and deg[0].shape == lrs[0].shape == (B.LR[1], B.LR[0], 3), (len(deg), deg[0].shape)
    ps = [psnr(deg[k], lrs[k]) for k in (0, 46, 92)]
    assert PSNR_MIN <= min(ps) and max(ps) <= PSNR_MAX, f"degraded LR vs clean LR PSNR {ps} outside [{PSNR_MIN}, {PSNR_MAX}]"
    _cur.psnr = [round(float(v), 2) for v in ps]   # Python floats: the trainer loads tensors with weights_only=True
    return gts, deg


def cpu_stage(name, a):
    c = _cpu(name, a)
    c["meta"]["lq_degrade"] = DEG_TAG
    c["meta"]["lq_psnr_vs_clean"] = _cur.psnr
    return c


B.read_frames, B.make_pair, B.cpu_stage = read_frames, make_pair, cpu_stage

if __name__ == "__main__":
    print(f"degraded LQ from {LR_DIR}", flush=True)
    B.main()
