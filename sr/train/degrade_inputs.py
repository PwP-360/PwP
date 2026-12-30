#!/usr/bin/env python3
"""Degraded low-resolution inputs for the fine-tune: the 1024x512 LR of a clip -> Wan2.1 VAE encode / decode -> x264
crf 25. This imitates what the video generator does to its own outputs (they are decoded from Wan2.1 VAE latents and
stored as compressed video), so that the SR model is trained on the kind of input it will get.

  1. LR frames (BGR). --src-kind raw: the pair of prepare_tensors.py (GT = INTER_AREA to 3840x1920, LR = GT INTER_AREA
     to 1024x512). --src-kind lr: the frames of a 1024x512 video as they are;
  2. written libx264 -qp 0 yuv444p, read back as rgb24;
  3. Wan2.1 VAE encode -> decode, bfloat16, not tiled, all 93 frames at once (93 = 1 + 4*23, 1024x512 = 8 * 128x64);
  4. written -qp 0 yuv444p, read back as bgr24, written libx264 -preset medium -crf 25 yuv420p -> <out>/<name>.
One JSON line per clip in <out>/degrade_log.jsonl (mean abs difference clean vs degraded, seconds). Existing outputs are
skipped; --claim-dir lets one worker per GPU share a list. The VAE is loaded once per worker.

usage: python sr/train/degrade_inputs.py --list names.txt --src <dir> --out <dir> --work <tmp dir>
           --vae <.../Wan2.1_VAE.pth> [--src-kind raw|lr] [--claim-dir <dir>] [--wait-src 0]
"""
import argparse, json, os, subprocess, sys, time, traceback

import numpy as np
import torch

SR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(SR_DIR, "stcdit", "Inference"), os.path.join(SR_DIR, "stcdit"), SR_DIR,
           os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
LR, FRAMES = (1024, 512), 93


def ff_write(frames, fps, path, pix_in, mode):
    """rawvideo (bgr24 / rgb24) -> libx264; mode qp0 = -qp 0 yuv444p, crf25 = -preset medium -crf 25 yuv420p"""
    h, w = frames[0].shape[:2]
    enc = ["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p"] if mode == "qp0" else \
          ["-c:v", "libx264", "-preset", "medium", "-crf", "25", "-pix_fmt", "yuv420p"]
    p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-"] + enc + ["-f", "mp4", path], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close()
    assert p.wait() == 0, f"ffmpeg failed: {path}"


def ff_read(path, pix):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", pix, "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, LR[1], LR[0], 3)


def lr_frames(path, kind):
    import cv2
    import prepare_tensors as B
    frames, fps = B.read_frames(path)
    assert len(frames) == FRAMES, f"{len(frames)} frames"
    if kind == "lr":
        assert frames[0].shape == (LR[1], LR[0], 3), frames[0].shape
        # a 1024x512 video given as it is: decoded with ffmpeg, and the VAE reads the file itself (step 2 skipped)
        return list(ff_read(path, "bgr24")), fps, path
    assert frames[0].shape[1] >= B.HR[0], f"{frames[0].shape[1]} px wide, at least {B.HR[0]} are needed"
    top, bot = B.letterbox(frames)
    _, lrs = B.make_pair(frames, top, bot)
    return lrs, fps, None


def degrade(lrs, fps, vae, work, name, direct=None):
    os.makedirs(work, exist_ok=True)
    a, b = os.path.join(work, name + ".clean_qp0.mp4"), os.path.join(work, name + ".vae_qp0.mp4")
    if direct is None:
        ff_write(lrs, fps, a, "bgr24", "qp0")                                    # 2
    vid = ff_read(direct or a, "rgb24")
    assert vid.shape[0] == FRAMES and (FRAMES - 1) % 4 == 0, vid.shape
    x = torch.from_numpy(np.ascontiguousarray(vid)).permute(3, 0, 1, 2).to(torch.bfloat16) / 127.5 - 1.0   # C T H W
    with torch.no_grad():                                                        # 3
        z = vae.encode([x], device="cuda", tiled=False)
        y = vae.decode(z, device="cuda", tiled=False)[0]
    rec = ((y.float().clamp(-1, 1) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()
    assert rec.shape == vid.shape and tuple(z.shape[-3:]) == (24, 64, 128), (rec.shape, tuple(z.shape))
    del x, y, z
    ff_write(list(rec), fps, b, "rgb24", "qp0")                                  # 4
    out_frames = ff_read(b, "bgr24")
    clean_bgr = np.stack(lrs)
    for f in (a, b):
        if os.path.exists(f):
            os.remove(f)
    return out_frames, float(np.abs(out_frames.astype(np.int16) - clean_bgr.astype(np.int16)).mean())


def claim(name, a):
    if os.path.exists(os.path.join(a.out, name)):
        return False
    if not a.claim_dir:
        return True
    try:
        os.close(os.open(os.path.join(a.claim_dir, name + ".claim"), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--src-kind", choices=["raw", "lr"], default="raw")
    ap.add_argument("--claim-dir", default="")
    ap.add_argument("--vae", required=True, help="path of Wan2.1_VAE.pth")
    ap.add_argument("--wait-src", type=float, default=0)
    a = ap.parse_args()
    names = [l.split("\t")[0].strip() for l in open(a.list) if l.strip() and not l.startswith("#")]
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    if a.claim_dir:
        os.makedirs(a.claim_dir, exist_ok=True)
    from diffsynth import ModelManager
    mm = ModelManager(device="cpu")
    mm.load_models([a.vae], torch_dtype=torch.bfloat16)
    vae = mm.fetch_model("wan_video_vae").to("cuda")
    logf = open(os.path.join(a.out, "degrade_log.jsonl"), "a")
    worker, ok, bad = f"w{os.getpid()}", 0, 0
    for name in names:
        if not claim(name, a):
            continue
        t0 = time.time()
        try:
            src = os.path.join(a.src, name)
            waited = 0.0
            while not os.path.exists(src) and waited < a.wait_src:
                time.sleep(5); waited += 5
            lrs, fps, direct = lr_frames(src, a.src_kind)
            deg, mad = degrade(lrs, fps, vae, a.work, f"{worker}_{name}", direct)
            tmp = os.path.join(a.out, name + ".tmp")
            ff_write(list(deg), fps, tmp, "bgr24", "crf25")
            os.replace(tmp, os.path.join(a.out, name))
            rec = dict(name=name, ok=True, fps=float(fps), mad_vae_vs_clean=round(mad, 3),
                       kB=round(os.path.getsize(os.path.join(a.out, name)) / 1e3), sec=round(time.time() - t0, 1))
            ok += 1
        except Exception as e:
            rec = dict(name=name, ok=False, error=f"{type(e).__name__}: {e}"[:300], trace=traceback.format_exc()[-1200:])
            bad += 1
            torch.cuda.empty_cache()
        rec["worker"] = worker
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"[{worker}] {name} " + (f"ok mad {rec['mad_vae_vs_clean']} {rec['kB']} kB {rec['sec']} s" if rec["ok"]
                                         else "FAILED " + rec["error"]), flush=True)
    print(f"DEGRADE_DONE {worker}: ok {ok} failed {bad}", flush=True)


if __name__ == "__main__":
    main()
