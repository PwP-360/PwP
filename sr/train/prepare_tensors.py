#!/usr/bin/env python3
"""Training tensors for the 360-degree SR fine-tune: one file per 93-frame clip of a native-4K equirectangular video.

The seed and clip name determine all random choices. For each clip:
  1. the 93 frames of the source mp4. Letterbox: when the top and bottom rows are black in every frame (max <= 20) and
     cutting them leaves exactly 2:1 (+-1 %), they are cut first (a 2:1 panorama stored in 16:9 with bars);
  2. the pair: GT = INTER_AREA to 3840x1920, LR = GT INTER_AREA to 1024x512; lr_pad.mp4 = LR circularly padded by
     128 px, libx264 -qp 0 yuv444p at the source fps (the file the inference reads, preprocess.py);
  3. motion segments of lr_pad.mp4 as the inference computes them (minimal length 9). When the detector returns
     nothing or stops early, the frames it does not cover are cut into 9-frame chunks (flag seg_fallback);
  4. one yaw roll m (units of 32 LR px, m in 0..31) and a window of consecutive whole segments starting at a random
     segment, at least --t-need latent frames long. Segments are VAE-encoded independently (as in the inference), so the
     window's latents are exactly the inference's latents for those frames;
  5. LQ = the decoded padded LR of the window, rolled by 32m px, LANCZOS to 4800x1920; GT = the 3840x1920 frames rolled
     by 120m px, circular pad 480; both encoded per segment with VAE tiles --lq-tiles / --gt-tiles (default 64x64 at
     stride 56x56). The LQ tiles must equal the inference's (configs/final.json: tiling.lq_encode_*). Both latents are
     cropped to the central 480 latent columns;
  6. saved atomically as <out>/<name>.tensors.pth in STCDiT's format (latents, lq_latents, video_chunk_idx, prompt_emb of
     the empty caption) plus a "meta" dict with what was done. One JSON line per clip goes to <out>/prep_log.jsonl
     (errors too); existing outputs are skipped.
The CPU stage of the next clip runs in a helper thread while the GPU encodes the current one; --claim-dir lets several
workers (one per GPU) share a list through atomic claim files; --wait-src waits for source clips that do not exist yet.

usage: python sr/train/prepare_tensors.py --list names.txt --src <dir of mp4> --out <dir> --work <tmp dir>
           --base-model <folder with models_t5_umt5-xxl-enc-bf16.pth and Wan2.1_VAE.pth>
           [--t-need 9] [--seed 0] [--shard i/n | --claim-dir <dir>] [--wait-src 3600] [--keep-work]
           [--lq-tiles 64 64 56 56 | inference] [--gt-tiles 64 64 56 56 | inference]
"""
import argparse, contextlib, hashlib, io, json, os, random, subprocess, sys, time, traceback
os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("STC_PREP_THREADS", "8"))   # set before numpy / torch start

import cv2
import numpy as np
import torch
from PIL import Image

SR_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(SR_DIR, "stcdit", "Inference"), os.path.join(SR_DIR, "stcdit"), SR_DIR,
           os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from preprocess import read_frames, write_lr_pad, motion_segments   # noqa: E402  (the inference's own)

HR, LR, PAD_LR, FRAMES, MIN_SEG = (3840, 1920), (1024, 512), 128, 93, 9
S_UP = HR[0] / LR[0]                                                  # 3.75
CANVAS = (int(round((LR[0] + 2 * PAD_LR) * S_UP / 16)) * 16, int(round(LR[1] * S_UP / 16)) * 16)   # 4800x1920
PAD_HR = (CANVAS[0] - HR[0]) // 2                                     # 480
UNIT = int(round(32 * S_UP))                                          # one roll unit: 32 LR px = 120 HR px = 15 latents
TILES = dict(tiled=True, tile_size=(30, 52), tile_stride=(15, 26))    # STCDiT's motion detection defaults
assert CANVAS == (HR[0] + 2 * PAD_HR, HR[1]) and PAD_HR % 8 == 0


def letterbox(frames, black=20, tol=0.01):
    """rows to cut (top, bottom) when the frame is a 2:1 picture between black bars, else (0, 0)"""
    rowmax = np.max([f.max(axis=(1, 2)) for f in frames], axis=0)
    h, w = frames[0].shape[:2]
    if rowmax.max() <= black:
        return 0, 0
    top, bot = int(np.argmax(rowmax > black)), int(np.argmax(rowmax[::-1] > black))
    if top >= 4 and bot >= 4 and abs(w / (h - top - bot) - 2) <= 2 * tol:
        return top, bot
    return 0, 0


def make_pair(frames, top=0, bot=0):  # GT = INTER_AREA to 3840x1920, LR = GT INTER_AREA to 1024x512 (BGR)
    gts, lrs = [], []
    for fr in frames:
        if top or bot:
            fr = np.ascontiguousarray(fr[top:fr.shape[0] - bot])
        gt = cv2.resize(fr, HR, interpolation=cv2.INTER_AREA) if (fr.shape[1], fr.shape[0]) != HR else fr
        gts.append(gt)
        lrs.append(cv2.resize(gt, LR, interpolation=cv2.INTER_AREA))
    return gts, lrs


def n_latents(f):  # encode_and_padding_video: pad to 4k+1 frames by repeating the last one, then 1 + 4 frames per latent
    if f % 4 != 1:
        f = ((f + 2) // 4) * 4 + 1
    return (f - 1) // 4 + 1


def pick_window(seg, rng, t_need, force_start=None):
    lat = [n_latents(e - s) for s, e in seg]
    starts = [k for k in range(len(seg)) if sum(lat[k:]) >= t_need]
    assert starts, f"clip too short for {t_need} latent frames: {sum(lat)}"
    k0 = rng.choice(starts) if force_start is None else force_start
    assert k0 in starts, (k0, starts)
    k1, tot = k0, 0
    while tot < t_need:
        tot += lat[k1]
        k1 += 1
    return seg[k0:k1]


def to_tensor(frames):  # list of HxWx3 uint8 RGB -> [1, C, T, H, W] in [-1, 1]
    x = torch.from_numpy(np.stack(frames)).float().div(127.5).sub(1.0)
    return x.permute(3, 0, 1, 2).unsqueeze(0)


def cpu_stage(name, a):
    """everything before the VAE: frames, pair, lr_pad.mp4, segments, window, roll, the window's LQ / GT frames (CPU only,
    runs in a helper thread for the next clip while the GPU encodes the current one)"""
    t = {"t0": time.time()}
    src = os.path.join(a.src, name)
    waited = 0.0
    while not os.path.exists(src) and waited < a.wait_src:   # --wait-src: wait until the source clip exists
        time.sleep(5); waited += 5
    rng = random.Random(int(hashlib.md5(f"{a.seed}:{name}".encode()).hexdigest()[:12], 16))
    m = rng.randrange(LR[0] // 32) if a.force_roll is None else a.force_roll
    frames, fps = read_frames(src)
    assert len(frames) == FRAMES, f"{len(frames)} frames"
    src_size = [frames[0].shape[1], frames[0].shape[0]]
    assert src_size[0] >= HR[0], f"{src_size[0]} px wide, at least {HR[0]} are needed (the ground truth is not upscaled)"
    top, bot = letterbox(frames)
    gts, lrs = make_pair(frames, top, bot)
    del frames
    work = os.path.join(a.work, name[:-4])
    os.makedirs(work, exist_ok=True)
    lr_pad = os.path.join(work, "lr_pad.mp4")
    write_lr_pad(lrs, fps, lr_pad)
    t["pair"] = time.time()
    seg, flag = motion_segments(lr_pad, FRAMES)
    win = pick_window(seg, rng, a.t_need, a.force_start)
    f0, f1 = win[0][0], win[-1][1]
    t["seg"] = time.time()
    from decord import VideoReader, cpu
    vr = VideoReader(lr_pad, ctx=cpu(0), num_threads=1)
    lrp = [vr[k].asnumpy() for k in range(len(vr))]  # decoded padded input, RGB, as the inference reads it
    del vr
    assert len(lrp) == FRAMES and lrp[0].shape == (LR[1], LR[0] + 2 * PAD_LR, 3), (len(lrp), lrp[0].shape)
    lq_frames, gt_frames = [], []
    for k in range(f0, f1):
        c = np.roll(lrp[k][:, PAD_LR:-PAD_LR], 32 * m, axis=1)
        pf = np.concatenate([c[:, -PAD_LR:], c, c[:, :PAD_LR]], 1)
        lq_frames.append(np.array(Image.fromarray(pf).resize(CANVAS, Image.LANCZOS)))
        g = np.roll(cv2.cvtColor(gts[k], cv2.COLOR_BGR2RGB), UNIT * m, axis=1)
        gt_frames.append(np.concatenate([g[:, -PAD_HR:], g, g[:, :PAD_HR]], 1))
    del gts, lrs, lrp
    if not a.keep_work:
        os.remove(lr_pad); os.rmdir(work)
    t["frames"] = time.time()
    meta = {"name": name, "src_size": src_size, "fps": float(fps), "letterbox": [top, bot], "roll_lr_px": 32 * m,
            "frames": [f0, f1], "segments": [list(x) for x in win], "seg_flag": flag, "n_segments_clip": len(seg),
            "t_need": a.t_need, "seed": a.seed, "gt_tiles": a.gt_tiles_str, "lq_tiles": a.lq_tiles_str}
    return {"name": name, "win": win, "f0": f0, "lq_frames": lq_frames, "gt_frames": gt_frames, "meta": meta, "t": t,
            "waited_src": waited}


def patch_vae_gpu(vae):
    """env STC_VAE_GPU=1 (default): the official WanVideoVAE.encode moves the video to the CPU, slices every tile there,
    copies it back to the GPU and accumulates on the CPU, which makes several workers CPU-bound. This is the same code
    with the video, the tiles and the accumulation kept on the GPU (same ops, same order, same dtypes).
    Adapted from WanVideoVAE.tiled_encode and WanVideoVAE.encode in diffsynth/models/wan_video_vae.py of
    DiffSynth-Studio (Apache License 2.0, see ../NOTICE); the change is where the tensors live."""
    import types

    def tiled_encode(self, video, device, tile_size, tile_stride):
        _, _, T, H, W = video.shape
        size_h, size_w = tile_size
        stride_h, stride_w = tile_stride
        tasks = []
        for h in range(0, H, stride_h):
            if (h - stride_h >= 0 and h - stride_h + size_h >= H): continue
            for w in range(0, W, stride_w):
                if (w - stride_w >= 0 and w - stride_w + size_w >= W): continue
                tasks.append((h, h + size_h, w, w + size_w))
        data_device = computation_device = device   # official: data_device = "cpu"
        out_T = (T + 3) // 4
        weight = torch.zeros((1, 1, out_T, H // self.upsampling_factor, W // self.upsampling_factor), dtype=video.dtype, device=data_device)
        values = torch.zeros((1, 16, out_T, H // self.upsampling_factor, W // self.upsampling_factor), dtype=video.dtype, device=data_device)
        for h, h_, w, w_ in tasks:
            hidden_states_batch = video[:, :, :, h:h_, w:w_].to(computation_device)
            hidden_states_batch = self.model.encode(hidden_states_batch, self.scale).to(data_device)
            mask = self.build_mask(hidden_states_batch, is_bound=(h == 0, h_ >= H, w == 0, w_ >= W),
                                   border_width=((size_h - stride_h) // self.upsampling_factor, (size_w - stride_w) // self.upsampling_factor)
                                   ).to(dtype=video.dtype, device=data_device)
            th, tw = h // self.upsampling_factor, w // self.upsampling_factor
            values[:, :, :, th:th + hidden_states_batch.shape[3], tw:tw + hidden_states_batch.shape[4]] += hidden_states_batch * mask
            weight[:, :, :, th:th + hidden_states_batch.shape[3], tw:tw + hidden_states_batch.shape[4]] += mask
        return values / weight

    def encode(self, videos, device, tiled=False, tile_size=(34, 34), tile_stride=(18, 16)):
        hidden_states = []
        for video in videos:                        # official: videos = [video.to("cpu") for video in videos]
            video = video.to(device).unsqueeze(0)
            if tiled:
                tile_size = (tile_size[0] * 8, tile_size[1] * 8)
                tile_stride = (tile_stride[0] * 8, tile_stride[1] * 8)
                hidden_state = tiled_encode(self, video, device, tile_size, tile_stride)
            else:
                hidden_state = self.single_encode(video, device)
            hidden_states.append(hidden_state.squeeze(0))
        return torch.stack(hidden_states)

    vae.encode = types.MethodType(encode, vae)


def gpu_stage(c, a, pipe, prompt_emb):
    name, win, f0, t = c["name"], c["win"], c["f0"], c["t"]
    t["gpu0"] = time.time()
    out = os.path.join(a.out, f"{name}.tensors.pth")
    dev = lambda fr: to_tensor(fr).to(dtype=pipe.torch_dtype, device="cuda")
    with torch.no_grad():
        lq = dev(c.pop("lq_frames"))
        lq_parts = [pipe.encode_and_padding_video(lq[:, :, s - f0:e - f0], **a.lq_tk)[0] for s, e in win]
        del lq
        gt = dev(c.pop("gt_frames"))
        gt_parts = [pipe.encode_and_padding_video(gt[:, :, s - f0:e - f0], **a.gt_tk)[0] for s, e in win]
        del gt
    c0 = PAD_HR // 8
    lq_lat = torch.cat(lq_parts, dim=1)[..., c0:c0 + HR[0] // 8].to(dtype=pipe.torch_dtype).cpu().contiguous()
    lat = torch.cat(gt_parts, dim=1)[..., c0:c0 + HR[0] // 8].to(dtype=pipe.torch_dtype).cpu().contiguous()
    chunk = [p.shape[1] for p in lq_parts]
    assert chunk == [p.shape[1] for p in gt_parts] == [n_latents(e - s) for s, e in win], chunk
    assert lat.shape == lq_lat.shape == (16, sum(chunk), HR[1] // 8, HR[0] // 8), (lat.shape, lq_lat.shape)
    assert torch.isfinite(lat.float()).all() and torch.isfinite(lq_lat.float()).all(), "non-finite latents"
    t["enc"] = time.time()
    meta = c["meta"]
    data = {"video_chunk_idx": chunk, "video_shape": [win[-1][1] - f0, HR[1], HR[0]], "latents": lat, "lq_latents": lq_lat,
            "prompt_emb": prompt_emb, "neg_prompt_emb": {}, "image_emb": {}, "meta": meta}
    torch.save(data, out + ".tmp")
    os.replace(out + ".tmp", out)
    t["save"] = time.time()
    sec = {"cpu": round(t["frames"] - t["t0"], 1), "wait_gpu_free": round(t["gpu0"] - t["frames"], 1),
           "enc": round(t["enc"] - t["gpu0"], 1), "save": round(t["save"] - t["enc"], 1)}
    return dict(meta, ok=True, T=sum(chunk), chunk=chunk, MB=round(os.path.getsize(out) / 1e6, 1), sec=sec,
                waited_src=c["waited_src"])


def claim(name, a):
    """True when this worker may take the clip: no output yet, and (with --claim-dir) nobody else took it first"""
    if os.path.exists(os.path.join(a.out, f"{name}.tensors.pth")):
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
    ap.add_argument("--base-model", dest="wan", required=True,
                    help="folder with models_t5_umt5-xxl-enc-bf16.pth and Wan2.1_VAE.pth (the Wan2.1-I2V-14B-720P folder)")
    ap.add_argument("--t-need", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="0/1", help="static split i/n of the list (ignored with --claim-dir)")
    ap.add_argument("--claim-dir", default="", help="dynamic split: workers take the next unclaimed clip (atomic claim files)")
    ap.add_argument("--wait-src", type=float, default=0, help="seconds to wait for a clip that is still downloading")
    ap.add_argument("--stop-file", default="", help="when this file appears, take no new clip (finish the current ones and exit)")
    ap.add_argument("--keep-work", action="store_true")
    ap.add_argument("--force-roll", type=int, default=None)
    ap.add_argument("--force-start", type=int, default=None)
    ap.add_argument("--gt-tiles", nargs="+", default=["64", "64", "56", "56"])
    ap.add_argument("--lq-tiles", nargs="+", default=["64", "64", "56", "56"],
                    help="must equal the inference's LQ tiles (configs/final.json; 'inference' = the pipeline's 30x52/15x26)")
    a = ap.parse_args()

    def tk(v):
        if v == ["inference"]:
            return dict(TILES)
        th, tw, sh, sw = (int(x) for x in v)
        return dict(tiled=True, tile_size=(th, tw), tile_stride=(sh, sw))
    a.gt_tk, a.lq_tk = tk(a.gt_tiles), tk(a.lq_tiles)
    a.gt_tiles_str = f"{a.gt_tk['tile_size']}/{a.gt_tk['tile_stride']}"
    a.lq_tiles_str = f"{a.lq_tk['tile_size']}/{a.lq_tk['tile_stride']}"
    names = [l.split("\t")[0].strip() for l in open(a.list) if l.strip()]
    if not a.claim_dir:
        i, n = (int(v) for v in a.shard.split("/"))
        names = names[i::n]
    worker = a.claim_dir and f"w{os.getpid()}" or a.shard
    os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    if a.claim_dir:
        os.makedirs(a.claim_dir, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    from diffsynth import ModelManager
    from diffsynth.pipelines.wan_video_i2v_large import WanVideoPipeline_i2v_large as WanVideoPipeline
    mm = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    mm.load_models([os.path.join(a.wan, "models_t5_umt5-xxl-enc-bf16.pth"), os.path.join(a.wan, "Wan2.1_VAE.pth")])
    pipe = WanVideoPipeline.from_model_manager(mm)
    pipe.to("cuda"); pipe.device = "cuda"
    if os.environ.get("STC_VAE_GPU", "1") == "1":   # same values as the official path
        patch_vae_gpu(pipe.vae); print("VAE encode on the GPU (STC_VAE_GPU=1)", flush=True)
    with torch.no_grad():
        prompt_emb = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in pipe.encode_prompt("").items()}
    logf = open(os.path.join(a.out, "prep_log.jsonl"), "a")
    ok = bad = 0
    pending = iter(names)

    def next_claim():
        if a.stop_file and os.path.exists(a.stop_file):
            return None
        for nm in pending:
            if claim(nm, a):
                return nm
        return None
    pool = ThreadPoolExecutor(max_workers=1)   # prefetch: the CPU stage of the next clip overlaps the GPU stage
    nm = next_claim()
    fut = pool.submit(cpu_stage, nm, a) if nm else None
    j = 0
    while fut is not None:
        cur, cur_fut = nm, fut
        nm = next_claim()
        fut = pool.submit(cpu_stage, nm, a) if nm else None
        j += 1
        try:
            rec = gpu_stage(cur_fut.result(), a, pipe, prompt_emb)
            ok += 1
        except Exception as e:
            rec = {"name": cur, "ok": False, "error": f"{type(e).__name__}: {e}"[:300], "trace": traceback.format_exc()[-1500:]}
            bad += 1
            torch.cuda.empty_cache()
        rec["worker"] = worker
        logf.write(json.dumps(rec) + "\n"); logf.flush()
        print(f"[{worker} #{j}] {cur} " + ("ok " + json.dumps({k: rec.get(k) for k in ("T", "MB", "sec", "seg_flag", "letterbox")})
                                          if rec["ok"] else "FAILED " + rec["error"]), flush=True)
    pool.shutdown()
    print(f"PREP_DONE {worker}: ok {ok} failed {bad}", flush=True)


if __name__ == "__main__":
    main()
