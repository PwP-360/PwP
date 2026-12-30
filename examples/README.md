# Examples

Argoverse 2 (CC BY-NC-SA 4.0), log ids `18bdf01b-6ba6-30a8-a707-1f1458529d3d`, `194b6c89-8060-3174-b402-308f72cb1c15`, and `0c3bad78-9f1e-395d-a376-2eb7499229fd`. The images are not covered by the Apache License of the code; see the [license](../THIRD_PARTY_LICENSES/Argoverse2_CC-BY-NC-SA-4.0.md).

| Example | What it shows | Source |
|---|---|---|
| [full_view_example1](full_view_example1/) | 360-1M panorama | YouTube `doKpo7akhFs`, start frame 2982 |
| [full_view_example2](full_view_example2/) | 360-1M panorama | YouTube `hlS73NQv5Zo`, start frame 1883 |
| [full_view_example3](full_view_example3/) | 360-1M panorama | YouTube `sFgft01e3jE`, start frame 15689 |
| [full_view_example4](full_view_example4/) | 360-1M panorama | YouTube `Jux4yomy88s`, start frame 1553 |
| [full_view_example5](full_view_example5/) | 360-1M panorama | YouTube `xymKyukAkLY`, start frame 10107 |
| [text_edit_example1](text_edit_example1/) | Text editing | YouTube `gr0ziN4uWpc`, start frame 1932 |
| [single_view_example1](single_view_example1/) | One perspective image | AV2 log `18bdf01b-6ba6-30a8-a707-1f1458529d3d` |
| [multi_view_example1](multi_view_example1/) | Multi-camera frame | AV2 log `194b6c89-8060-3174-b402-308f72cb1c15` |
| [camera_control_example1](camera_control_example1/) | Recorded, left-turn, and straight trajectories | AV2 log `0c3bad78-9f1e-395d-a376-2eb7499229fd` |

See the [Quickstart](../README.md#quickstart) for the first panorama, AV2 examples, and text editing.
Use [the measured front-camera calibration](single_view_example1/rig.json) for the single image.
The camera-control example pairs [one rig frame](camera_control_example1/FRAME.json) with the three trajectories.

## 360-1M panoramas

Run from the repository root with the PwP environment active and `yt-dlp`, `ffmpeg` and `ffprobe` on
your PATH. The videos are on YouTube under their owners’ terms. Start frames are zero-based native
frame indices. Each example includes prompts and camera poses.

### full_view_example2

```bash
python -m scripts.fetch_360_1m \
  --id hlS73NQv5Zo \
  --start 1883 \
  --out inputs/full_view_example2

python pwp_run.py \
  --erp inputs/full_view_example2/frame0.png \
  --poses examples/full_view_example2/poses.json \
  --prompt_file examples/full_view_example2/prompt.txt \
  --model PwP-Stage2-Driving \
  --erode_px 0 \
  --out outputs/full_view_example2
```

### full_view_example3

```bash
python -m scripts.fetch_360_1m \
  --id sFgft01e3jE \
  --start 15689 \
  --out inputs/full_view_example3

python pwp_run.py \
  --erp inputs/full_view_example3/frame0.png \
  --poses examples/full_view_example3/poses.json \
  --prompt_file examples/full_view_example3/prompt.txt \
  --model PwP-Stage2-Driving \
  --erode_px 0 \
  --out outputs/full_view_example3
```

### full_view_example4

```bash
python -m scripts.fetch_360_1m \
  --id Jux4yomy88s \
  --start 1553 \
  --out inputs/full_view_example4

python pwp_run.py \
  --erp inputs/full_view_example4/frame0.png \
  --poses examples/full_view_example4/poses.json \
  --prompt_file examples/full_view_example4/prompt.txt \
  --model PwP-Stage2-Driving \
  --erode_px 0 \
  --out outputs/full_view_example4
```

### full_view_example5

```bash
python -m scripts.fetch_360_1m \
  --id xymKyukAkLY \
  --start 10107 \
  --out inputs/full_view_example5

python pwp_run.py \
  --erp inputs/full_view_example5/frame0.png \
  --poses examples/full_view_example5/poses.json \
  --prompt_file examples/full_view_example5/prompt.txt \
  --model PwP-Stage2-Driving \
  --erode_px 0 \
  --out outputs/full_view_example5
```

## Text editing

Frame 1932 of `gr0ziN4uWpc` has its [original caption](text_edit_example1/prompt.txt) and three edits:
[cloudy](text_edit_example1/prompt_cloudy.txt), [snowy](text_edit_example1/prompt_snowy.txt), and
[autumn](text_edit_example1/prompt_autumn.txt). The [Text editing](../README.md#5-text-editing)
commands share one fetched frame and trajectory.

## Your own data

```bash
python pwp_run.py \
  --erp my_panorama.jpg \
  --out outputs/erp_demo
```

Without `--prompt`, `--prompt_file` or `--poses`, PwP writes the prompt and uses a preset trajectory.

## Templates

| File | Used by | Content |
|---|---|---|
| [templates/rig_dense8.json](templates/rig_dense8.json) | `--rig_json` | rig_json v1: eight level pinhole cameras 45 degrees apart, 1232x812, 90-degree HFOV, one optical centre. Nominal geometry, not a calibration |
| [templates/frame.json](templates/frame.json) | `pwp_run.py --cameras` | FRAME.json v1: one synchronized capture of the eight cameras |
| [templates/poses_straight.json](templates/poses_straight.json) | `pwp_run.py --poses` | poses v1: 93 poses from the real-driving `straight` preset, covering 5.5 Pi3 units at a median depth of 1.0 |
| [templates/clips.jsonl](templates/clips.jsonl) | `pwp_prepare_data.py --manifest` | two clips of the eight-camera rig: one with per-frame timestamps, one with a declared frame rate |
| [templates/prompts.json](templates/prompts.json) | `pwp_prepare_data.py --prompts` | one caption per clip id of `clips.jsonl` |

Template paths are relative to the containing file.

## Your own inputs

### A panorama

Any 2:1 equirectangular image, for example 2048x1024. The image centre is the forward direction.

```bash
python pwp_run.py \
  --erp my_inputs/panorama.jpg \
  --prompt "A harbour in the morning." \
  --out outputs/panorama
```

### A perspective photo

PwP estimates the horizontal field of view with Pi3 and falls back to 90 degrees with a warning if
there is no estimate. For a rectified pinhole photo with a known FOV, pass `--hfov DEG`. If you have
the intrinsics and distortion, pass a one-camera `--rig_json`.

```bash
python pwp_run.py \
  --image my_inputs/photo.jpg \
  --prompt "A mountain road." \
  --out outputs/photo
```

### A multi-camera frame

1. Copy [templates/rig_dense8.json](templates/rig_dense8.json) and replace the cameras with your
   calibration: one entry per camera with its image size, `K` and `T_ego_from_camera`
   (camera to ego, ego axes forward-left-up, camera axes right-down-forward, metres).
2. Copy [templates/frame.json](templates/frame.json) next to your images and list one image per camera
   id, with capture times in nanoseconds (or `"synchronized": true` without times).
3. Run:

```bash
python pwp_run.py \
  --cameras my_inputs/capture/frame.json \
  --rig_json my_inputs/rig.json \
  --model PwP-Stage2-Driving \
  --prompt "A car drives through a city." \
  --out outputs/rig
```

The schemas are in [../docs/inference.md](../docs/inference.md). Rigs that cover little of the sphere
work for inference, but may fail the alignment step of `pwp_prepare_data.py`
([../docs/data_preparation.md](../docs/data_preparation.md#coverage-requirement-and-the-alignment-failure)).

### Training clips

Copy [templates/clips.jsonl](templates/clips.jsonl) and [templates/prompts.json](templates/prompts.json),
point them at your videos, and run:

```bash
python pwp_prepare_data.py \
  --manifest my_inputs/clips.jsonl \
  --rig_json my_inputs/rig.json \
  --prompts my_inputs/prompts.json \
  --out data/my_rig
```
