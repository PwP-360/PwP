"""STCDiT-Large with the PwP 360-degree SR weights: loading the pipeline and super-resolving one padded clip.

Load the fine-tuned checkpoint on top of Wan2.1-I2V-14B-720P and check the number of loaded tensors.
Keep the pipeline on the GPU unless --offload is set. The default configuration uses Lanczos to scale
the padded input from 1280x512 to 4800x1920 (3.75x), encodes it with 64x64 VAE tiles at stride 56,
and samples with a sigma shift of 0.5. If motion segmentation stops early, use 9-frame chunks for the
remaining frames. Write the output losslessly (libx264 -qp 0, yuv444p) at the input's frame rate.

torch, diffsynth and decord are imported inside the functions, so that the rest of the package (and --dry-run) works
without them.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STCDIT_DIR = os.path.join(HERE, "stcdit")

DIT_SHARDS = [f"diffusion_pytorch_model-{i:05d}-of-00007.safetensors" for i in range(1, 8)]
TEXT_ENCODER = "models_t5_umt5-xxl-enc-bf16.pth"
VAE = "Wan2.1_VAE.pth"


def _use_stcdit():
    if not os.path.isdir(os.path.join(STCDIT_DIR, "diffsynth")):
        raise SystemExit(f"{STCDIT_DIR}/diffsynth is missing. Fetch the STCDiT code once with:  bash sr/scripts/fetch_stcdit.sh")
    if STCDIT_DIR not in sys.path:
        sys.path.insert(0, STCDIT_DIR)


def load_pipeline(base_model_dir, checkpoint, cfg, offload=False, log=print, expect_tensors=None):
    """the STCDiT-Large pipeline (bfloat16, on the GPU) with the SR checkpoint loaded.
    expect_tensors: the number of tensors the checkpoint must hold (1053 for the released one); None = not checked"""
    _use_stcdit()
    import torch
    from diffsynth import ModelManager
    from diffsynth.pipelines.wan_video_i2v_large import WanVideoPipeline_i2v_large
    from peft import LoraConfig

    t0 = time.time()
    model_manager = ModelManager(device="cpu")
    model_manager.load_models(
        [
            [os.path.join(base_model_dir, name) for name in DIT_SHARDS],
            os.path.join(base_model_dir, TEXT_ENCODER),
            os.path.join(base_model_dir, VAE),
        ],
        torch_dtype=torch.bfloat16,
    )
    pipe = WanVideoPipeline_i2v_large.from_model_manager(model_manager, torch_dtype=torch.bfloat16, device="cuda")
    pipe.denoising_model_enable_lq_input()

    lora = cfg["lora"]
    lora_config = LoraConfig(
        r=lora["rank"],
        lora_alpha=lora["alpha"],
        init_lora_weights=False,
        target_modules=lora["target_modules"].split(","),
    )
    pipe.denoising_model_load_lora(lora_config)

    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    replace_state_dict = {
        k.replace("pipe.dit.", "", 1): v.detach().clone().cpu() for k, v in state_dict.items()
        if isinstance(v, torch.Tensor)
    }
    missing, unexpected = pipe.denoising_model().load_state_dict(replace_state_dict, strict=False)
    log(f"weights: {len(replace_state_dict)} tensors loaded, {len(missing)} missing, {len(unexpected)} unexpected")
    if unexpected or (expect_tensors and len(replace_state_dict) != expect_tensors):
        raise RuntimeError(f"the checkpoint does not fit the model: {len(replace_state_dict)} tensors "
                           f"(expected {expect_tensors}), {len(unexpected)} unexpected")
    pipe.denoising_model().to(dtype=torch.bfloat16)
    if offload:
        pipe.enable_cpu_offload()
    else:
        pipe.to("cuda")
        pipe.device = "cuda"

    # VAE tiles of the low-quality encode: the tiling of the training tensors. Only the LQ encode changes; the final
    # VAE decode keeps the pipeline's own tiles.
    lq_tile_size = tuple(cfg["tiling"]["lq_encode_tile_size"])
    lq_tile_stride = tuple(cfg["tiling"]["lq_encode_tile_stride"])
    orig_encode_and_padding_video = pipe.encode_and_padding_video

    def encode_and_padding_video(input_video, tiled=True, tile_size=None, tile_stride=None):
        return orig_encode_and_padding_video(input_video, tiled=True, tile_size=lq_tile_size, tile_stride=lq_tile_stride)

    pipe.encode_and_padding_video = encode_and_padding_video
    log(f"LQ encode tiles: {lq_tile_size[0]},{lq_tile_size[1]},{lq_tile_stride[0]},{lq_tile_stride[1]} | pipeline ready "
        f"in {time.time() - t0:.0f} s")
    return pipe


def load_video_scaled(path, scale):
    """every frame of a video as a PIL image, resized by `scale` (Lanczos) to multiples of 16"""
    from decord import VideoReader, cpu
    from PIL import Image

    reader = VideoReader(path, ctx=cpu(0), num_threads=1)
    frames = []
    for k in range(len(reader)):
        img = Image.fromarray(reader[k].asnumpy())
        w, h = img.size
        tw, th = int(round(w * scale / 16)) * 16, int(round(h * scale / 16)) * 16
        frames.append(img.resize((tw, th), Image.LANCZOS))
    fps = float(reader.get_avg_fps()) or 24.0
    return frames, fps, (tw, th)


def save_lossless(frames, path, fps):
    """PIL frames -> libx264 -qp 0, yuv444p, at the given frame rate"""
    import imageio
    import numpy as np

    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=None, pixelformat="yuv444p",
                                ffmpeg_params=["-qp", "0"], macro_block_size=None)
    for frame in frames:
        writer.append_data(np.array(frame))
    writer.close()


def super_resolve(pipe, lr_pad, cfg, log=print):
    """the padded 1280x512 clip -> the 4800x1920 SR frames (PIL), the clip's frame rate and its motion segments"""
    import preprocess

    geo, smp, til = cfg["geometry"], cfg["sampler"], cfg["tiling"]
    min_segment = cfg["segmentation"]["minimal_segment_length"]
    t0 = time.time()
    video, fps, target_size = load_video_scaled(lr_pad, geo["scale"])
    if list(target_size) != list(geo["canvas"]):
        raise RuntimeError(f"upscaled input is {target_size[0]}x{target_size[1]}, expected {geo['canvas'][0]}x{geo['canvas'][1]}")
    n_in = len(video)
    segments, flag = preprocess.motion_segments(lr_pad, n_in, min_segment)
    log(f"{n_in} frames at {target_size[0]}x{target_size[1]}, {len(segments)} motion segments{' (' + flag + ')' if flag else ''}")

    width, height = video[0].size
    num_frames = len(video)
    tile_frame_kernel = til["tile_frame_kernel"]
    if width < til["max_process_width"]:
        width_kernel = width // 8
    else:
        width_kernel = til["max_process_width"] // 8
    if height < til["max_process_height"]:
        height_kernel = height // 8
    else:
        height_kernel = til["max_process_height"] // 8

    video = pipe.test_tlc_seg(
        input_lq=video,
        segments=segments,
        prompt=smp["prompt"],
        negative_prompt=smp["negative_prompt"],
        num_inference_steps=smp["num_inference_steps"],
        cfg_scale=smp["cfg_scale"],
        width=width,
        height=height,
        num_frames=num_frames,
        tiled=True,
        tile_kernel=(tile_frame_kernel, height_kernel, width_kernel),
        seed=smp["seed"],
        sigma_shift=smp["sigma_shift"],
    )
    if len(video) != n_in:
        raise RuntimeError(f"the model returned {len(video)} frames for {n_in} input frames")
    log(f"seed {smp['seed']} shift {smp['sigma_shift']} steps {smp['num_inference_steps']} cfg {smp['cfg_scale']} | "
        f"{n_in} frames in, {len(video)} out, {time.time() - t0:.0f} s")
    return video, fps, segments, flag
