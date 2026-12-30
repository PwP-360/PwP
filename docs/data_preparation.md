# Data preparation: `pwp_prepare_data.py`

`pwp_prepare_data.py` prepares Stage I training clips from full 360-degree ERP videos and Stage II
training clips from synchronized multi-camera videos with calibration. Both include a target video,
a point-cloud (PCD) control video and a caption. Stage II clips also include a validity mask.

```bash
python pwp_prepare_data.py --manifest my_data/clips.jsonl --rig_json my_data/rig.json \
  --prompts my_data/prompts.json --out data/my_rig
python pwp_prepare_data.py --validate data/my_rig
```

## Options

| Option | Meaning |
|---|---|
| `--manifest MANIFEST` | JSONL file, one clip per line (below) |
| `--validate DIR` | decode and check a prepared folder (or one split) instead of preparing |
| `--rig {nuscenes6,waymo5,av2_ring7}` | calibration preset (nominal layouts, not real calibration) |
| `--rig_json RIG_JSON` | rig_json v1 calibration file (schema: [inference.md](inference.md#multi-camera-frame---cameras)) |
| `--rig_masks {on,off}` | geometric observation masks in rig clips (default `on`) |
| `--prompts PROMPTS` | captions: a JSON object `{"<id>": "caption"}` or JSONL rows `{"id": ..., "caption": ...}` |
| `--auto_prompt` | caption each prepared clip with Qwen2.5-VL (8 uniform frames). Needs the `prompt` extra |
| `--out OUT` | output folder; split folders (`train/`, `val/`, `test/`) are created inside |
| `--resume` | skip clips whose source and config hashes match the existing output |
| `--num_frames NUM_FRAMES` | frames per clip (default 93) |
| `--fps FPS` | frame rate written to the videos (default 10); with `--sampling resample` also the rate of the sampling grid |
| `--sampling {consecutive,resample}` | how source frames are picked (below; default `consecutive`) |
| `--device DEVICE` | Pi3 / Qwen device (default `cuda`) |
| `--render_device {cpu,cuda}` | PCD splatting device (default `cpu`, deterministic) |

Give exactly one of `--manifest` / `--validate`. With `--manifest`, give exactly one of
`--prompts` / `--auto_prompt`. Every clip needs a caption. For `cameras` rows, also give exactly
one of `--rig` / `--rig_json`. For `erp_video` rows, omit both rig options.

PwP adds the training quality prefix `A realistic high-quality 360-degree equirectangular video.`
to custom and automatic captions unless they already start with it.

## Manifest (`clips.jsonl`)

One JSON object per line. Relative paths resolve against the manifest's folder. Use one row kind per
manifest. `cameras` and `erp_video` rows cannot be mixed.
Template: [examples/templates/clips.jsonl](../examples/templates/clips.jsonl) (with
[examples/templates/prompts.json](../examples/templates/prompts.json)).

```json
{"id": "clip_0001", "split": "train",
 "cameras": {"cam_000": "videos/clip_0001/cam_000.mp4", "cam_045": "videos/clip_0001/cam_045.mp4"},
 "timestamps": {"cam_000": "videos/clip_0001/cam_000.txt", "cam_045": "videos/clip_0001/cam_045.txt"},
 "start_frame": 0,
 "masks": {"cam_000": "masks/cam_000.png"},
 "calibration": "calib/clip_0001.json"}
```

| Key | Required | Meaning |
|---|---|---|
| `id` | yes | 1-128 characters `[A-Za-z0-9_-]`, starting with a letter or digit; becomes the file name |
| `split` | yes | `train`, `val` or `test` |
| `cameras` | yes | camera id -> video or still image file; exactly the rig's camera ids |
| `timestamps` | one of the two | camera id -> text file with one integer nanosecond timestamp per frame (or an inline list); strictly increasing |
| `timebase` | one of the two | `{"synchronized": true, "fps": F}`: a declaration that frame i of every camera was captured at i / F |
| `start_frame` or `start_time_ns` | no | where the clip starts (default frame 0) |
| `masks` | no | camera id -> mask image or video, white = valid (for example to remove the ego vehicle) |
| `calibration` | no | a rig_json file for this clip, overriding `--rig` / `--rig_json` |

## Stage I clips from 360-degree videos

Use an `erp_video` row for each full 360-degree video. The source must be 2:1 within 1% and
cover the selected frame window. By default, the window starts at frame 0 and uses the video's
own frame rate as its timebase. To override this, use `start_frame` or `start_time_ns` and,
optionally, `timebase` or `timestamps` for the single video. For `timestamps`, supply the inline
list of nanosecond timestamps or the path to a timestamp file directly. ERP rows do not accept
`masks` or `calibration`.

```json
{"id": "clip_0001", "split": "train", "erp_video": "videos/clip_0001.mp4"}
```

Copy the [ERP manifest template](../examples/templates/clips_erp.jsonl) and add your video paths.
Prepare the clips with either caption option:

```bash
python pwp_prepare_data.py --manifest my_data/clips_erp.jsonl --prompts my_data/prompts.json --out data/my_360
python pwp_prepare_data.py --validate data/my_360
python pwp_train.py stage1 --data data/my_360/train --out RUN
```

Pi3 reconstructs a point cloud from the first frame and renders it along the camera path
estimated from the video, as in [`pwp_run.py --video`](inference.md#camera-path-from-a-video).
The entire ERP window is the target. Both output videos are 1024x512 H.264, with the selected
frame count and output frame rate (93 frames at 10 fps by default).

```text
<split>/rgb_videos/<id>.mp4       full ERP target
<split>/pcd_videos/<id>_pcd.mp4   point-cloud control video
<split>/captions/<id>.json        {"caption": "..."}
<split>/manifest.jsonl            one row per clip with hashes, timing and camera path stats
```

## Sampling

Every clip has `--num_frames` (93) output frames.

- `consecutive` (default): every camera uses the same consecutive source frame indices. The clip starts
  at `start_frame` or the centre frame nearest `start_time_ns`. If the timestamps differ by more than
  half the other camera's median frame period, that camera gets a warning and the indices stay the same.
  The output is labelled with `--fps` (default 10).
- `resample`: output frame k is taken at `t0 + k / fps` on the centre camera's clock, so the motion
  per second is the same for any source frame rate. Unmatched or duplicate frames fail the clip.

In the all-frames form, every camera must cover the selected window.
When each side camera supplies a still image or a one-frame video, that input is used only for output frame 0. The centre camera covers the window.

## What one clip goes through

1. Per output frame, the cameras are projected to a 2048x1024 partial ERP and a coverage mask. The
   frame-0 rig rules remove camera seam strips, pixels outside `|elevation| < 35°`, and calibrated
   ego-vehicle silhouettes from every frame. Your per-camera validity masks apply as well.
   The prepared manifest records whether the rig rules were applied and each rule's share of the
   intermediate ERP. Both the ERP and its coverage are downsampled to 1024x512; a pixel stays
   valid only if all its source pixels are. Invalid pixels are black; nothing is filled in.
2. Pi3 A: the eight frame-0 views are rendered directly from all camera images using their rotations.
   Calibrated ego-vehicle pixels are excluded from the Pi3 anchor cloud. Other confident anchor
   pixels contribute points, including pixels outside camera coverage. Pi3 B uses A's forward
   view (yaw 0 = ego +x) at frame 0. Every later
   forward view uses only the rig's `center_camera`. B is aligned to A on the shared frame-0 view,
   and A's cloud is rendered along the aligned poses.
3. The PCD video is not masked (Stage II trains with the unmasked point cloud).
4. The caption comes from `--prompts` or `--auto_prompt`. Qwen is loaded only after Pi3 is released.

## Coverage requirement and the alignment failure

The B-to-A alignment needs at least 500 pixels with frame-0 run confidence >= 0.3 and finite positive depths in both runs. Pi3's
confidence is low on views that are mostly black, so rigs that cover little of the sphere can fail
with:

```text
Alignment requires >= 500 confident frame-0 pixels; found <count>
```

If alignment fails, check forward view overlap and exposure. Wider lenses or additional cameras can improve coverage. A failed clip
is listed in `<out>/failures.json` and the other clips are still prepared; the command exits with 1
if any clip failed.

## Output layout

Per split folder (`<out>/train/` is the `--data` of `pwp_train.py stage2`):

```text
<split>/rgb_videos/<id>.mp4          target RGB: partial ERP, black where invalid
<split>/pcd_videos/<id>_pcd.mp4      point-cloud control video, not masked
<split>/mask/<id>_mask.mp4           validity mask video, white = valid
<split>/prompts/<id>_prompt.json     {"caption": "..."}
<split>/manifest.jsonl               one row per clip: paths, sha256, timing, calibration, alignment stats, hashes
```

- All videos are 1024x512, 93 frames, 10 fps, H.264.
- Masks are written losslessly. They decode as 0 and 253 or 255 (white), depending on the ffmpeg build.
  The loader treats values >= 128 as valid, so both builds give the same mask.
- A clip needs at least 1% valid pixels.

## `--validate`

`--validate DIR` decodes every clip of a prepared folder (or one split) and checks the file set, captions,
the sha256 recorded in `manifest.jsonl`, and the frame count and size. For Stage II, it also checks
the mask levels and that invalid pixels of the target are black. Run it before training on data you copied
or edited.

## `--resume`

`--resume` skips a clip only if its `manifest.jsonl` row records the same source hash (the manifest row
and every source file) and the same config hash (rig, frames, fps, sampling, sizes, caption source and
text, Pi3 revision, render device), and every output file still has the recorded sha256.
Everything else is prepared again.
