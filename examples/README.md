# Examples

Argoverse 2 (CC BY-NC-SA 4.0), log ids `18bdf01b-6ba6-30a8-a707-1f1458529d3d`, `194b6c89-8060-3174-b402-308f72cb1c15`, and `0c3bad78-9f1e-395d-a376-2eb7499229fd`. The images are not covered by the Apache License of the code; see the [license](../THIRD_PARTY_LICENSES/Argoverse2_CC-BY-NC-SA-4.0.md).

## AV2 multi-camera frame

### Log 18bdf01b

```bash
python pwp_run.py --cameras examples/av2_18bdf01b/FRAME.json --rig_json examples/av2_18bdf01b/rig.json \
  --poses examples/av2_18bdf01b/poses.json --prompt_file examples/av2_18bdf01b/prompt.txt \
  --model PwP-Stage2-Driving --out outputs/av2_18bdf01b
```

### Log 194b6c89

```bash
python pwp_run.py --cameras examples/av2_194b6c89/FRAME.json --rig_json examples/av2_194b6c89/rig.json \
  --poses examples/av2_194b6c89/poses.json --prompt_file examples/av2_194b6c89/prompt.txt \
  --model PwP-Stage2-Driving --out outputs/av2_194b6c89
```

## AV2 camera control

Log `0c3bad78` pairs [one rig frame](av2_0c3bad78/FRAME.json) with recorded, left-turn, and straight
trajectories. See [Camera control](../README.md#4-camera-control) for the three commands.

## AV2 single image

Use [the measured front-camera calibration](av2_18bdf01b_front_rig.json) for this photo.

```bash
python pwp_run.py --image examples/av2_18bdf01b_front.jpg --rig_json examples/av2_18bdf01b_front_rig.json \
  --poses examples/av2_18bdf01b_front_poses.json --prompt_file examples/av2_18bdf01b/prompt.txt \
  --model PwP-Stage2-Driving --out outputs/image_demo
```

## 360-1M panoramas

The [360-1M examples](p360/README.md) include prompts, camera poses and the fetch and run commands.

## Your own data

```bash
python pwp_run.py --erp my_panorama.jpg --out outputs/erp_demo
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
python pwp_run.py --erp my_inputs/panorama.jpg --prompt "A harbour in the morning." --out outputs/panorama
```

### A perspective photo

PwP estimates the horizontal field of view with Pi3 and falls back to 90 degrees with a warning if
there is no estimate. For a rectified pinhole photo with a known FOV, pass `--hfov DEG`. If you have
the intrinsics and distortion, pass a one-camera `--rig_json`.

```bash
python pwp_run.py --image my_inputs/photo.jpg --prompt "A mountain road." --out outputs/photo
```

### A multi-camera frame

1. Copy [templates/rig_dense8.json](templates/rig_dense8.json) and replace the cameras with your
   calibration: one entry per camera with its image size, `K` and `T_ego_from_camera`
   (camera to ego, ego axes forward-left-up, camera axes right-down-forward, metres).
2. Copy [templates/frame.json](templates/frame.json) next to your images and list one image per camera
   id, with capture times in nanoseconds (or `"synchronized": true` without times).
3. Run:

```bash
python pwp_run.py --cameras my_inputs/capture/frame.json --rig_json my_inputs/rig.json --model PwP-Stage2-Driving --prompt "A car drives through a city." --out outputs/rig
```

The schemas are in [../docs/inference.md](../docs/inference.md). Rigs that cover little of the sphere
work for inference, but may fail the alignment step of `pwp_prepare_data.py`
([../docs/data_preparation.md](../docs/data_preparation.md#coverage-requirement-and-the-alignment-failure)).

### Training clips

Copy [templates/clips.jsonl](templates/clips.jsonl) and [templates/prompts.json](templates/prompts.json),
point them at your videos, and run:

```bash
python pwp_prepare_data.py --manifest my_inputs/clips.jsonl --rig_json my_inputs/rig.json --prompts my_inputs/prompts.json --out data/my_rig
```
