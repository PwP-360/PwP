#!/usr/bin/env python3
"""360-degree video super-resolution: an equirectangular clip of 1024x512 -> 3840x1920.

    python sr/sr_infer.py --input in.mp4 --output out_4k.mp4

The defaults are the released setting (configs/final.json): STCDiT-Large with the panoramic fine-tune,
10 sampling steps, sigma shift 0.5, cfg 1, empty prompt, seed 42. On first use the model files are downloaded from the
Hugging Face Hub (see weights.py).

Steps for one clip:
  1. preprocess.py   circular padding by 128 px on each side (1280x512), stored losslessly;
  2. model.py        upscale x3.75 (Lanczos) to 4800x1920, STCDiT-Large on its own motion segments;
  3. postprocess.py  cut the padding off (3840x1920, lossless master), then write the output file.

Output: by default a widely playable H.264 file (yuv420p, BT.709, --crf 18). --lossless writes the lossless master
(H.264 4:4:4, qp 0) instead; --save-lossless PATH keeps the master next to the playable file.
--input may be a folder: every .mp4 in it is processed with one model load, and --output is then a folder.

One GPU with about 96 GB of memory is needed for the final setting (see README.md). Pick the GPU with
CUDA_VISIBLE_DEVICES.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import postprocess  # noqa: E402
import preprocess   # noqa: E402
import weights      # noqa: E402


def log(msg):
    print(f"[pwp-sr] {msg}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="PwP 360-degree video super-resolution (1024x512 ERP -> 3840x1920)",
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--input", required=True, help="an equirectangular .mp4 of 1024x512, or a folder of them")
    ap.add_argument("--output", required=True, help="the output .mp4 (a folder when --input is a folder)")
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "final.json"), help="the setting to run")
    ap.add_argument("--checkpoint", default=None, help="local SR checkpoint (default: download from the Hugging Face Hub)")
    ap.add_argument("--base-model", default=None,
                    help="local folder with the Wan2.1-I2V-14B-720P files (default: download from the Hugging Face Hub)")
    ap.add_argument("--verify-base", action="store_true", help="also check the sha256 of the base model files (slow)")
    ap.add_argument("--lossless", action="store_true", help="write the lossless master (H.264 4:4:4, qp 0) as the output")
    ap.add_argument("--save-lossless", default=None, metavar="PATH",
                    help="also keep the lossless master here (a folder when --input is a folder)")
    ap.add_argument("--crf", type=int, default=18, help="quality of the playable output (lower = better, larger file)")
    ap.add_argument("--allow-resize", action="store_true",
                    help="resize other 2:1 inputs to 1024x512 first (area interpolation)")
    ap.add_argument("--offload", action="store_true",
                    help="keep idle parts of the pipeline on the CPU (slower, less GPU memory)")
    ap.add_argument("--work-dir", default=None, help="keep the intermediate files here instead of a temporary folder")
    ap.add_argument("--dry-run", action="store_true",
                    help="prepare the inputs and print what would run; loads no model and downloads nothing")
    return ap.parse_args(argv)


def jobs_of(args):
    """[(input .mp4, output .mp4, lossless path or None)]"""
    if os.path.isdir(args.input):
        clips = sorted(f for f in os.listdir(args.input) if f.lower().endswith(".mp4"))
        if not clips:
            raise SystemExit(f"no .mp4 in {args.input}")
        os.makedirs(args.output, exist_ok=True)
        if args.save_lossless:
            os.makedirs(args.save_lossless, exist_ok=True)
        return [(os.path.join(args.input, c), os.path.join(args.output, c[:-4] + "_4k.mp4"),
                 os.path.join(args.save_lossless, c[:-4] + "_4k_lossless.mp4") if args.save_lossless else None)
                for c in clips]
    if not os.path.isfile(args.input):
        raise SystemExit(f"input not found: {args.input}")
    if os.path.isdir(args.output):
        raise SystemExit(f"--output is a folder, but --input is a single file: {args.output}")
    for p in (args.output, args.save_lossless):
        if p and os.path.dirname(os.path.abspath(p)):
            os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    return [(args.input, args.output, args.save_lossless)]


def check_paths(jobs, args):
    """refuse a run that would write over one of its own inputs, or write two results to one path"""
    real = os.path.realpath
    inputs = {real(src) for src, _, _ in jobs}
    taken = {}
    for src, dst, lossless_dst in jobs:
        if lossless_dst and real(lossless_dst) == real(dst) and not args.lossless:
            raise SystemExit(f"--output and --save-lossless are the same file: {dst}")
        for p in {real(dst)} | ({real(lossless_dst)} if lossless_dst else set()):
            if p in inputs:
                raise SystemExit(f"this run would write over one of its inputs: {p}. Choose another output path.")
            if p in taken:
                raise SystemExit(f"{os.path.basename(src)} and {os.path.basename(taken[p])} would both be written to {p}")
            taken[p] = src


def run_clip(pipe, cfg, src, dst, lossless_dst, args, work):
    geo = cfg["geometry"]
    t0 = time.time()
    meta = preprocess.prepare(src, work, allow_resize=args.allow_resize, lr_size=(cfg["input"]["width"], cfg["input"]["height"]),
                              pad=geo["pad_px"], min_segment=cfg["segmentation"]["minimal_segment_length"])
    c = meta["lr_pad_checks"]
    log(f"{os.path.basename(src)}: {meta['frames']} frames, {meta['fps']:.3f} fps, {meta['size'][0]}x{meta['size'][1]}"
        f"{' (resized to 1024x512)' if meta['resized'] else ''} -> padded {c['size'][0]}x{c['size'][1]} "
        f"(wrap diff {c['wrap_max_abs_diff']}, centre diff {c['centre_max_abs_diff']})")
    if pipe is None:   # --dry-run
        seg, flag = preprocess.motion_segments(meta["lr_pad"], meta["frames"], cfg["segmentation"]["minimal_segment_length"])
        log(f"dry run: {len(seg)} motion segments{' (' + flag + ')' if flag else ''}; would write {dst}")
        return dict(input=src, output=dst, frames=meta["frames"], segments=len(seg), seg_flag=flag, dry_run=True)

    import model
    frames, fps, segments, flag = model.super_resolve(pipe, meta["lr_pad"], cfg, log)
    raw = os.path.join(work, "raw_4800x1920.mp4")
    model.save_lossless(frames, raw, fps)
    del frames
    master = dst if args.lossless else os.path.join(work, "master_3840x1920.mp4")
    chk = postprocess.crop_lossless(raw, master, meta["frames"], geo["output"][0], geo["output"][1], geo["crop_px"])
    os.remove(raw)
    if not args.lossless:
        postprocess.encode_playable(master, dst, args.crf, None, geo["output"][0], geo["output"][1])
    if lossless_dst and os.path.abspath(lossless_dst) != os.path.abspath(master):
        shutil.copyfile(master, lossless_dst)
    out = dict(input=src, output=dst, lossless=lossless_dst or (dst if args.lossless else None), frames=chk["frames"],
               fps=round(chk["fps"], 3), size=chk["size"], segments=len(segments), seg_flag=flag,
               seconds=round(time.time() - t0, 1))
    log(f"done: {dst} | {out['frames']} frames, {out['size'][0]}x{out['size'][1]}, {out['segments']} segments, "
        f"{out['seconds']:.0f} s")
    return out


def main(argv=None):
    args = parse_args(argv)
    cfg = json.load(open(args.config, encoding="utf-8"))
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not found on PATH")
    jobs = jobs_of(args)
    check_paths(jobs, args)
    smp = cfg["sampler"]
    log(f"setting {cfg['name']}: {smp['num_inference_steps']} steps, sigma shift {smp['sigma_shift']}, cfg {smp['cfg_scale']}, "
        f"seed {smp['seed']} | {len(jobs)} clip(s)")

    pipe = None
    if not args.dry_run:
        checkpoint, released = weights.find_checkpoint(cfg, args.checkpoint)
        base = weights.find_base_model(cfg, args.base_model, verify_sha256=args.verify_base)
        log(f"checkpoint {checkpoint} ({'sha256 ok' if released else 'not the released file: sha256 not checked'}) | "
            f"base model {base}")
        import model
        # the number of tensors is checked for every checkpoint: one written by train/train.sh holds the same tensors
        pipe = model.load_pipeline(base, checkpoint, cfg, offload=args.offload, log=log,
                                   expect_tensors=cfg["checkpoint"].get("tensors"))

    results = []
    for src, dst, lossless_dst in jobs:
        work = os.path.join(args.work_dir, os.path.splitext(os.path.basename(src))[0]) if args.work_dir \
            else tempfile.mkdtemp(prefix="pwp_sr_")
        try:
            results.append(run_clip(pipe, cfg, src, dst, lossless_dst, args, work))
        finally:
            if not args.work_dir:
                shutil.rmtree(work, ignore_errors=True)
    return results


if __name__ == "__main__":
    main()
