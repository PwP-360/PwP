# Third-party code in this folder

`diffsynth/` and `Inference/` are not stored in this repository. `bash sr/scripts/fetch_stcdit.sh` puts them here from
**STCDiT**, https://github.com/JyChen9811/STCDiT, commit `7c4be6e2774b1bdf51658d1e495a0a3a3ace3772`.
The files are unmodified.

Files fetched by the script:

- `diffsynth/` — STCDiT's copy of DiffSynth-Studio with the STCDiT pipelines and models
  (`diffsynth/pipelines/wan_video_i2v_large.py` is the one used here);
- `Inference/video_motion_detection.py` — the motion segmentation.

Left out of the upstream tree: `diffsynth/tokenizer_configs/` (tokenizers of other models, 39 MB, not used by the Wan
pipeline, whose tokenizer comes with the Wan2.1 base model), compiled `__pycache__` files and packaging metadata, the
example videos, the Tiny pipeline's scripts and the caption model.

```bash
bash sr/scripts/fetch_stcdit.sh            # fetch the commit and copy this subset into sr/stcdit/
bash sr/scripts/fetch_stcdit.sh --check    # fetch it again and compare file by file
```

The same script creates `sr/train/train_stcdit_large.py` from STCDiT's `train/train_wan_i2v_large.py` and
`sr/train/train_stcdit_large.patch`.
`sr/model.py` loads the STCDiT pipeline and runs super-resolution on the padded clips.

STCDiT builds on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) (Apache License 2.0) and
[Wan2.1](https://github.com/Wan-Video/Wan2.1) (Apache License 2.0).
