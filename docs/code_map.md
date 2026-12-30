# Code map

## Entry points

- `pwp_run.py` → `pwp/run.py`: inference from a still observation.
- `pwp_prepare_data.py` → `pwp/prepare.py`: Stage II training data preparation.
- `pwp_train.py` → `pwp/train.py`: Stage I and Stage II training commands.
- `pwp_demo.py` → `pwp_demo.py`: Gradio interface, calling `pwp/run.py` for inference.
- `scripts/fetch_360_1m.py`: download a 360-1M source clip and prepare its ERP frames.
- `scripts/erp_clip_poses.py`: estimate poses for a 93-frame ERP clip in one Pi3 pass and write poses v1 JSON.

## Inference flow

- run() — `pwp/run.py`: validate the configuration and resolve lock values — `pwp/run_config.py`.
  - prepare_inputs() — `pwp/run.py`: prepare shared inputs once.
    - Observation and resize — `pwp/observation.py`, `pwp/media.py`, `pwp/geometry/single_view.py`, `pwp/geometry/rigs.py`.
    - Prompt — `pwp/run.py`, `pwp/prompts.py`; negative prompt — `pwp/inference.py`, `pwp/prompt_defaults.py`.
    - Pi3 reconstruction — `pwp/geometry/pi3_reconstruction.py`, `pwp/geometry/views.py`.
    - Trajectory from a preset or poses JSON — `pwp/geometry/trajectories.py`. Recorded path — `pwp/observation.py`, `pwp/run.py`, `pwp/geometry/video.py`, `pwp/geometry/alignment.py`.
    - Point-cloud render — `pwp/geometry/renderer.py`; write controls — `pwp/media.py`, `pwp/inference.py`.
  - generate_video() per lock value — `pwp/run.py`.
    - Build request and launch torchrun on `scripts/pwp_infer_cli.py` — `pwp/inference.py`.
    - Collect and publish outputs — `pwp/run.py`, `pwp/media.py`; write record.json — `pwp/record.py`.

Training data preparation in `pwp/prepare.py` is separate from inference's prepare_inputs().

## PwP modules

| Module | Responsibility |
|---|---|
| `pwp/__init__.py` | Package metadata. |
| `pwp/data.py` | Training data layout and validation. |
| `pwp/inference.py` | Inference requests and launcher. |
| `pwp/media.py` | Image and video I/O. |
| `pwp/prepare.py` | Stage II training data preparation. |
| `pwp/prompt_defaults.py` | Shared prompt defaults. |
| `pwp/prompts.py` | Automatic Qwen captions. |
| `pwp/record.py` | Portable inference record. |
| `pwp/run.py` | Inference orchestration. |
| `pwp/run_config.py` | Inference configuration and validation. |
| `pwp/observation.py` | Observation preparation and placement. |
| `pwp/train.py` | Training command construction and launch. |
| `pwp/zoo.py` | Model checkpoint lookup and verification. |

| Geometry module | Responsibility |
|---|---|
| `pwp/geometry/__init__.py` | Geometry package. |
| `pwp/geometry/alignment.py` | Align temporal reconstruction to the anchor. |
| `pwp/geometry/erp.py` | Equirectangular projection conventions. |
| `pwp/geometry/poses.py` | Pose validation and transformations. |
| `pwp/geometry/pi3_reconstruction.py` | Pi3 still reconstruction. |
| `pwp/geometry/renderer.py` | Point-cloud rendering. |
| `pwp/geometry/rigs.py` | Camera rigs and projections. |
| `pwp/geometry/single_view.py` | Single-view input and cloud. |
| `pwp/geometry/trajectories.py` | Camera trajectories. |
| `pwp/geometry/video.py` | Pi3 video processing for training data. |
| `pwp/geometry/views.py` | Anchor views for Pi3. |

## PwP inside Cosmos

`cosmos_transfer2/_src/transfer2/pwp_geometry/` contains the area-weighted loss, circular VAE padding, sphere position embedding, sampler, masks, and model/inference assembly. `cosmos_transfer2/_src/transfer2/models/vid2vid_model_control_vace_rectified_flow_partial_hardlock.py` implements frame-0 lock and lock_steps release. `cosmos_transfer2/inference_pwp_hardlock_no_video_path.py` and `cosmos_transfer2/config_no_video_path.py` define the request schema. Other PwP changes to the Cosmos code are listed in [docs/UPSTREAM.md](UPSTREAM.md).

## Tests

