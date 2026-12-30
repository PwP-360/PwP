# Inference: `pwp_run.py`

`pwp_run.py` turns one still observation into a 93-frame 360-degree video:

1. The input becomes a frame-0 ERP observation (1024x512) and a binary observation mask.
2. Pi3 runs on the observation (eight 90-degree views for an ERP or a rig, the photo itself for
   `--image`) and gives a point cloud.
3. A trajectory preset, your `--poses` file, or a second Pi3 run on your `--video` gives 93 camera poses.
4. The cloud is rendered along the poses into a 93-frame point-cloud (PCD) video.
5. PwP generates the video from the masked frame 0, the PCD video and the prompt.

Run every command from the repository root inside the activated environment
(`source .venv/bin/activate`). `pwp_run.py` starts `torchrun` itself; do not wrap it in `torchrun`.

## Options

Exactly one input and `--out` are required; the prompt is optional.

### Input (exactly one)

| Option | Meaning |
|---|---|
| `--erp IMAGE` | equirectangular 360-degree image, within 1% of 2:1 |
| `--image IMAGE` | one perspective image |
| `--hfov DEG` | horizontal field of view of `--image` in degrees, with the principal point at the centre. Omit it or pass `auto` to let PwP use the Pi3 estimate when no calibration is supplied. If Pi3 has no estimate, PwP uses 90 degrees and warns |
| `--cameras FRAME.json` | one synchronized multi-camera frame (camera ids, image paths, capture times) |
| `--rig {nuscenes6,waymo5,av2_ring7}` | rig preset for `--cameras` |
| `--rig_json FILE` | rig calibration (rig_json v1) for `--cameras`, or a one-camera rig_json for `--image` |
| `--rig_masks {on,off}` | geometric observation masks for `--cameras` and `--image` (default `on`) |

ERP images within 1% of 2:1 are resized to exact 2:1; other aspect ratios are rejected.

Perspective images without calibration accept any resolution without changing the field of view.

Calibrated perspective and multi-camera images within 1% of the declared aspect ratio are resized to the declared size; otherwise crop or recalibrate.

### Camera trajectory

| Option | Meaning |
|---|---|
| `--trajectory {straight,left,right,lane_change_left,lane_change_right,backward,rotate}` | driving path or in-place rotation (default `straight`) |
| `--poses FILE` | your own 93 relative camera-to-world poses (poses v1 JSON) |
| `--video FILE` | estimate the camera path from a recording that starts at the input image |

Choose at most one camera trajectory option.

### Prompt (optional)

| Option | Meaning |
|---|---|
| `--prompt TEXT` | text prompt. If neither prompt option is given, PwP captions the observation automatically |
| `--prompt_file FILE` | read a UTF-8 text prompt from a file. Use either this or `--prompt` |
| `--auto_prompt` | caption the observation with Qwen2.5-VL-7B-Instruct and add a camera-motion sentence. The dependencies are included by `bash install.sh` (`uv sync --extra=cu128`) |
| `--negative_prompt TEXT` | append text to the default negative prompt |

PwP adds the training quality prefix `A realistic high-quality 360-degree equirectangular video.`
to custom and automatic prompts unless they already start with it.

The default negative prompt includes pedestrian terms for all inputs. For `--cameras` and `--image`, it also includes
terms for the ego vehicle's hood, roof, and car body; panoramas keep their own car body.
`--negative_prompt TEXT` appends your own terms to the negative prompt. In `record.json`,
`inference.negative_prompt` stores the exact text and `inference.negative_prompt_source` is
`default`, `default+ego_vehicle`, or either followed by `+--negative_prompt`; `inference.negative_prompt_user` contains the added text or null.

### Model and sampling

| Option | Meaning |
|---|---|
| `--model NAME\|LOCAL.pt` | `PwP-Stage1-360` (default), `PwP-Stage2-Driving`, or a local checkpoint file |
| `--preset {PwP-Stage1-360,PwP-Stage2-Driving}` | model defaults for a local `--model` file. Use `PwP-Stage2-Driving` for checkpoints from `pwp_train.py stage2` |
| `--seed SEED` | random seed (default: model preset, 2025) |
| `--steps STEPS` | denoising steps (default: model preset, 35) |
| `--guidance GUIDANCE` | guidance scale (default: model preset, 7.0) |
| `--erode_px ERODE_PX` | erode the frame-0 hardlock mask by this many pixels (default: model preset, 8). No effect in other modes or on a full 360-degree input |
| `--mask_pcd {auto,on,off}` | make the PCD control black outside the frame-0 observation. `auto` = model preset: on for Stage I, off for Stage II |
| `--disable_guardrails` | turn off the Cosmos safety guardrails (on by default). See below |
| `--pi3_revision SHA\|latest` | revision of the Pi3 weights (HF `yyfz233/Pi3`). Default: the pinned commit. `latest` uses the newest weights and records the resolved commit in `record.json`. The Pi3 code version is fixed at install time |

For a local `--model` file, set `--preset` to select the PCD mask setting or pass
`--mask_pcd on|off` explicitly.

| Option | Frame-0 handling |
|---|---|
| `--frame0_mode hardlock` (default) | One conditional frame with guided pixel locking inside the observation mask |
| `--frame0_mode context` | Zero conditional frames. The observation guides appearance as image context alongside the prompt |

Use `hardlock` (default) to faithfully reproduce a real scene: the observed part of frame 0 stays as in the input, while the prompt shapes only the unobserved part and later frames. Use `context` to edit or restyle a scene: the observation guides appearance but is not locked, so the prompt can change details such as weather, season, or style, and frame 0 is less faithful to the input.
| `--lock_steps N [N ...]` | Hardlock only, each N in 0..steps; default 20, clamped to steps. Fewer steps give a smoother first frame; more stay closer to the input. Multiple values share preparation and write complete outputs to `lock_steps_N/` |

Hardlock helps keep observed objects in frame 0. Releasing the lock early gives later steps room to
reconcile the observation with generated regions. This can yield smoother frame 0 transitions with weaker preservation. `--mask_pcd` works independently in both modes.

### Output

| Option | Meaning |
|---|---|
| `--out DIR` | output folder; must be new or empty |
| `--overwrite` | replace a non-empty `--out`, only if it holds a previous `pwp_run.py` output (record.json and the output videos, nothing else) |
| `--keep_intermediates` | keep the request, control, mask and log files in `<out>/intermediates`. They contain local paths: do not share them |

The run writes to a temporary folder `<out>.tmp-<id>` next to `--out` and renames it to `--out` at
the end. A failed run leaves nothing at `--out`:

- Without `--keep_intermediates`, videos that were already generated (for example the Cosmos output
  when a later step fails) are moved to `<out>.failed-<id>/` next to `--out` (a warning names that
  folder), and the temporary folder is removed.
- With `--keep_intermediates`, the whole `<out>.tmp-<id>/` is kept (request, control, mask, log
  files and any generated video) for debugging; a warning names it.

## Guardrails

The Cosmos guardrails are on by default. `--disable_guardrails` turns them off. NVIDIA Open Model
License, section 2.1: bypassing or disabling a guardrail of the model without a substantially similar
guardrail appropriate for your use case terminates your rights under the license. Only use
`--disable_guardrails` together with a substantially similar guardrail of your own. `record.json` stores the setting (`inference.guardrails`).

## Input formats

### ERP panorama (`--erp`)

An image within 1% of a 2:1 aspect ratio, for example 2048x1024. The centre of the image is the
forward direction (yaw 0). The observation mask is all white, so `--erode_px` and `--mask_pcd` have no
effect.

```bash
python pwp_run.py --erp my_panorama.jpg --prompt "A beach at sunset." --out outputs/erp
```

### One perspective image (`--image`)

PwP places the photo at yaw 0 using a one-camera `--rig_json` with intrinsics and distortion, or a
numeric `--hfov` for a rectified pinhole photo. With neither supplied, PwP uses Pi3's FOV estimate
and falls back to 90 degrees with a warning if no estimate is available. `--hfov auto` is equivalent
to omitting the flag.

Pi3's depth is back-projected along the rays of the placement camera, so frame 0 of the point cloud
lines up with the photo. Everything outside the photo is generated, frame 0 included.

```bash
python pwp_run.py --image my_photo.jpg --trajectory left --prompt "A living room." --out outputs/image
```

For an example of the one-camera schema, see [the AV2 front camera calibration](../examples/single_view_example1/rig.json).
`record.json` includes `hfov_deg`, `hfov_source` (`rig_json`, `--hfov`, `pi3_estimate`, or `default`),
and `pi3_implied_hfov_deg`. If you supplied calibration or a numeric FOV and it differs from the Pi3
estimate by more than 15 degrees, PwP prints a warning and uses your camera for placement.

### Multi-camera frame (`--cameras`)

`FRAME.json` (v1) lists one synchronized capture. Image paths are relative to the file.
Template: [examples/templates/frame.json](../examples/templates/frame.json).

```json
{"schema_version": 1, "capture_id": "my_capture_0001", "timestamp_unit": "ns",
 "cameras": [{"id": "cam_000", "image": "images/cam_000.jpg", "timestamp_ns": 1700000000000000000}],
 "synchronized": true,
 "max_skew_ns": 50000000,
 "notes": "optional"}
```

- Every rig camera appears exactly once, and no other camera.
- Give `timestamp_ns` for every camera or for none. With timestamps, their spread must be at most
  `max_skew_ns` (default 50 ms). Without timestamps, set `"synchronized": true`.
- Synchronization is never guessed from file names or order.

The calibration comes from `--rig` (preset) or `--rig_json` (yours). The presets `nuscenes6`,
`waymo5` and `av2_ring7` are nominal public layouts (level cameras, one shared optical centre), not
calibration values. For real data pass the real calibration with `--rig_json`.

rig_json v1 (unknown keys are rejected). Template with eight cameras:
[examples/templates/rig_dense8.json](../examples/templates/rig_dense8.json).

```json
{
  "schema_version": 1,
  "ego_axes": "forward-left-up", "camera_axes": "right-down-forward", "length_unit": "m",
  "center_camera": "cam_000",
  "projection": {"type": "common_center_sphere", "center": "mean_camera_center",
                 "sphere_radius_m": 100.0, "blend": "winner", "feather_px": 32.0},
  "cameras": [{"id": "cam_000", "width": 1232, "height": 812, "model": "pinhole",
               "K": [[616.0, 0, 615.5], [0, 616.0, 405.5], [0, 0, 1]],
               "T_ego_from_camera": [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.6], [0, 0, 0, 1]],
               "rectified": true}],
  "name": "optional", "source": "optional", "nominal": false, "revision": "optional", "notes": "optional"
}
```

- Ego axes: x forward, y left, z up, metres. Camera axes: x right, y down, z forward (OpenCV).
- `K` uses the OpenCV pixel convention (integer coordinates are pixel centres), zero skew.
- `T_ego_from_camera` maps camera coordinates to ego coordinates (4x4, column vectors).
- Each camera has `"rectified": true` or a `"distortion": {"model": "radial_k1k2k3", "coefficients": [k1, k2, k3]}`.
- A camera can specify `"ego_vehicle_boundary": {"sample_scale": s, "rows": [...]}`: the ego-vehicle
  silhouette sampled on an image scaled by `s` (0 < s <= 1), one row value (or `null` for no vehicle)
  per scaled column, `round(width * s)` values. Pixel (u, v) is ego vehicle when
  `c = floor((u + 0.5) * s - 0.5)` has a value and `(v + 0.5) * s - 0.5 >= rows[c]`.
- Yaw 0 of the ERP (its centre column) is ego +x, not a camera. The forward Pi3 view, the trajectory
  direction and the `pwp_prepare_data.py` B pass follow ego +x, so put the forward camera along +x.
- `center_camera` is only the timing reference (the clock of the clip window in `pwp_prepare_data.py`)
  and is written to `record.json`. Both tools print a warning when its optical axis is more than 10
  degrees from ego +x.
- `projection` is optional; the values above are the defaults.

For `--cameras`, every pixel of the 2048x1024 ERP takes one bilinear sample from the camera whose
optical axis is closest to the pixel direction among the cameras that see it (rotation only, no
blending), then the ERP is downsampled to 1024x512 (a pixel is observed only if its four source
pixels are). The observation keeps elevations with `|elevation| < 35°`.

By default (`--rig_masks on`) it also excludes:

- Camera seams: for each pair of neighbouring cameras (ordered by optical-axis azimuth), the columns
  where both see the scene, widened by four columns on each side, over the whole elevation band.
- The ego vehicle: pixels whose camera sees them below that camera's `ego_vehicle_boundary`, grown
  four rows upward and filled down to the bottom of the elevation band. For `--cameras`, the same
  boundaries also exclude ego-vehicle points from the Pi3 anchor cloud.

For `--image`, only the elevation band and the optional calibrated silhouette apply
to the observation. `--erp` keeps its full observation. `--rig_masks off` keeps the seams and the
ego vehicle (and, for `--image`, the pixels outside the elevation band). The observation entry in `record.json` records whether
the rules were applied and the fraction of the intermediate ERP selected by each
rule, including any pixels already outside camera coverage.

```bash
python pwp_run.py --cameras my_capture/FRAME.json --rig av2_ring7 --model PwP-Stage2-Driving --prompt "A car is driving on a road with snow covered ground." --out outputs/rig
```

Use `PwP-Stage2-Driving` for car rigs and `PwP-Stage1-360` for everything else.

## Trajectories

All trajectories have 93 poses. Pose 0 is the identity (the observation camera). The driving
presets use the shapes and changing speeds of paths measured from 2,800 driving clips. Multiply
the factor below by the median depth of the forward view's confident Pi3 points to get the path
length for the scene.

| `--trajectory` | Path | Path length / median depth |
|---|---|---:|
| `straight` (default) | forward driving | 5.5 |
| `left` | forward through a left turn | 5.2 |
| `right` | forward through a right turn, mirrored from the left turn | 5.2 |
| `lane_change_left` | forward with a lane change to the left | 5.5 |
| `lane_change_right` | forward with a lane change to the right, mirrored from the left lane change | 5.5 |
| `backward` | straight backward while facing forward, at the speed of the forward path | 5.5 |
| `rotate` | 360-degree turn to the left in place | 0 |

### `--poses` (poses v1)

```json
{"schema_version": 1, "convention": "c2w", "axes": "right-down-forward",
 "relative_to": "camera0", "units": "pi3",
 "name": "optional", "description": "optional",
 "poses": [[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]]}
```

- `poses` holds exactly 93 rigid 4x4 camera-to-world matrices, relative to the observation camera.
- Pose 0 must be the identity. The last row must be `[0, 0, 0, 1]`; rotations must be orthonormal with
  determinant +1.
- Axes: x right, y down, z forward. Units are Pi3 units, not metres: Pi3's scale is arbitrary, so a
  metric path must be rescaled first. `record.json` stores the median depth of each run
  (`pi3.median_depth_view0`, `null` when view 0 has no confident depth), which tells you the scale of the scene.

The example uses the `straight` preset with a median depth of 1.0.
[examples/templates/poses_straight.json](../examples/templates/poses_straight.json).

```bash
python pwp_run.py --erp my_panorama.jpg --poses examples/templates/poses_straight.json --prompt "A forest trail." --out outputs/poses
```

### Camera path from a video

Pass `--video FILE` with an MP4 or another supported video file that starts at the input image.
Supply the frame-0 image or camera set with the usual input flag. The recording must have at least
93 frames. PwP uses the input image's forward view as frame 0 and takes frames 1 through 92
from the recording in order, without resampling. If the recording is longer, PwP reports how many
frames it ignored. A short recording gives `--video needs at least 93 frames, found N`.

- With `--erp`, frames must be 2:1 within 1%. PwP resizes and normalizes them like the input panorama,
  then extracts the level, forward-facing 90-degree view at yaw 0.
- With `--cameras`, the recording must come from the rig's centre camera. PwP resizes each frame to
  the calibrated camera size and projects it to the rig's forward view at yaw 0.
- With `--image`, use a recording from the same perspective camera. PwP applies the same calibrated
  resize, if supplied, and the same Pi3 resize as for the input image. The resulting frame sizes must match.

The first Pi3 run on the frame-0 views builds the point cloud. The second Pi3 run on the 93 forward
frames estimates the path. PwP uses the median depth ratio across at least 500 confident pixels in
the shared first view to put the path in the same units as the cloud. If alignment fails, PwP reports
`--video: <message>. Use --poses or --trajectory instead.`

## Project-page examples

See the [example commands](../examples/README.md) for AV2 rigs, a single AV2 image and 360-1M panoramas.

### Project-page 360-1M scenes

The first scene is used in the fetch and run example in [the repository README](../README.md).
Matching poses and prompts are included under `examples/full_view_example1/ through examples/full_view_example5/ and examples/text_edit_example1/`.

| YouTube ID | Start frame |
|---|---:|
| `doKpo7akhFs` | 2982 |
| `hlS73NQv5Zo` | 1883 |
| `sFgft01e3jE` | 15689 |
| `Jux4yomy88s` | 1553 |
| `xymKyukAkLY` | 10107 |

## Outputs

| File | Content |
|---|---|
| `pwp.mp4` | generated video, 1024x512, 93 frames, 10 fps |
| `pcd.mp4` | point-cloud control as the model sees it (black outside the observation when `--mask_pcd` is on) |
| `comparison.mp4` | 2048x512, PCD left, PwP right |
| `record.json` | the run record (below) |

With default `hardlock`, frame 0 of `pwp.mp4` is locked to the observation inside the mask for the first
20 denoising steps, then released. Outside the
mask, the model generates content in every frame, including frame 0.

### `record.json`

The record identifies input files by SHA-256 digest and preserves the prompt text sent to Cosmos.
Top-level keys:

| Key | Content |
|---|---|
| `schema`, `schema_version`, `created_utc` | `pwp-run-record`, version 1, time of the run |
| `software` | versions of pwp (and its git commit), Python, numpy, torch, OpenCV, Pillow, imageio, ffmpeg, Pi3 |
| `input` | input mode and the sha256 and size of each input file |
| `projection` | how the input became the ERP observation |
| `observation` | size, `coverage_fraction`, `full_360`, sha256 of the observation and its mask |
| `pi3` | views, intrinsics, confidence threshold (0.3), number of points, `median_depth_view0` (the scale used by presets), pinned and installed code commit, weights revision |
| `trajectory` | preset, poses file or video source, relative and world poses, and source-specific settings. Presets include `path_source`; video includes its SHA-256, frames used and ignored, depth scale and number of pixels used to estimate it |
| `prompt` | final text, `source` (`user` or `auto`), and for `auto` the `auto_reason` (`--auto_prompt` or `no --prompt`), caption, motion sentence and Qwen revision |
| `model` | name, repo, revision, file, `sha256` and `sha256_verified`, preset, method stamp |
| `inference` | `method` (`pwp`), `sampler` (`latent_rotation`, `rotation_ensemble`, `ensemble_weighting`), seed, steps, guidance, `negative_prompt`, `negative_prompt_user`, and `negative_prompt_source` (`default`, `default+ego_vehicle`, or either with `+--negative_prompt`), `frame0_mode`, effective `num_conditional_frames`, `guided_mask_applied`, `erode_px`, `lock_steps`, `lock_steps_source` (`default`, `user`, or `null`), `lock_steps_clamped`, their effect flags, `mask_pcd`, `guardrails`, `num_gpus` (1), frame size `1280x640`, request settings |
| `video` | size, fps, frames, decoded check of `pwp.mp4`, `frame0_inside_observation_psnr` |
| `outputs` | name, sha256 and size of `pwp.mp4`, `pcd.mp4`, `comparison.mp4` |

`video.frame0_inside_observation_psnr` compares frame 0 of `pwp.mp4` with the observation inside the
eroded mask in `hardlock` mode. In `context` mode, it measures agreement with the original observation mask.

## Gradio demo

A local web page with the main options of `pwp_run.py` and the same validation and run code: the
three input modes, a rig preset or rig JSON, a trajectory preset or poses JSON, text or automatic
prompt, an optional negative prompt override, the released model and the seed. Leave the negative
prompt field empty to use the automatic default. You can prefill it with `pwp_demo.py --negative_prompt TEXT`.
It has no `--video`, `--preset`/local `--model`,
`--steps`, `--guidance`, `--frame0_mode`, `--lock_steps`, `--erode_px`, `--mask_pcd`, `--disable_guardrails`,
`--pi3_revision` or `--keep_intermediates`. Leave the single-image FOV field empty for automatic
estimation or enter the FOV in degrees. Use the CLI for the options above and for single-image
inference with a one-camera `--rig_json`.

For a multi-camera frame, select a rig preset or upload a custom rig JSON. The demo shows one image
upload field per camera, labelled with its ID and listed in rig order. Upload one image from the same
capture in every field. Images can share an original file name because the demo prefixes each staged
file name with its camera ID and generates `FRAME.json` automatically.

```bash
bash install.sh
python pwp_demo.py --port 7860
```

It listens on localhost only (`--host` changes that), runs one job at a time, and writes each request
to `outputs/demo/<id>/` (`inputs/` for uploads, `result/` for the four output files).

## GPU memory and runtime

Inference needs a GPU with at least 64 GB of memory. A run takes roughly 20–25 minutes on a recent 80–96 GB GPU. The first run takes longer because it downloads weights and compiles kernels.

- Downloads include the gated NVIDIA components, the 5.5 GB PwP checkpoint and the Pi3 weights. The NVIDIA components are the
  `nvidia/Cosmos-Predict2.5-2B` tokenizer, the `nvidia/Cosmos-Reason1-7B` text encoder (about 16 GB
  on its own) and, with the guardrails on, `nvidia/Cosmos-Guardrail1` plus the public
  `Qwen/Qwen3Guard-Gen-0.6B` and `google/siglip-so400m-patch14-384`. `--auto_prompt` also downloads
  Qwen2.5-VL-7B-Instruct.
