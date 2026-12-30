# 360-1M panoramas

Run from the repository root with the PwP environment active and `yt-dlp`, `ffmpeg` and `ffprobe` on
your PATH. The videos are on YouTube under their owners’ terms. Start frames are zero-based native
frame indices.

```bash
python -m scripts.fetch_360_1m --id doKpo7akhFs --start 2982 --out inputs/doKpo7akhFs_2982 &&
python pwp_run.py --erp inputs/doKpo7akhFs_2982/frame0.png --poses examples/p360/doKpo7akhFs_2982/poses.json \
  --prompt_file examples/p360/doKpo7akhFs_2982/prompt.txt --model PwP-Stage2-Driving --erode_px 0 \
  --out outputs/doKpo7akhFs
```

## Project-page 360-1M scenes

For another scene, replace the ID and start frame in the fetch command and use the matching
`<id>_<start>` directory for the image, poses and prompt. Set the run output to `outputs/<id>`.

| YouTube ID | Start frame |
|---|---:|
| `doKpo7akhFs` | 2982 |
| `hlS73NQv5Zo` | 1883 |
| `sFgft01e3jE` | 15689 |
| `Jux4yomy88s` | 1553 |
| `xymKyukAkLY` | 10107 |
| `gr0ziN4uWpc` | 1932 |

## Text editing

Frame 1932 of `gr0ziN4uWpc` has its [original caption](gr0ziN4uWpc_1932/prompt.txt) and three edits:
[cloudy](gr0ziN4uWpc_1932/prompt_cloudy.txt), [snowy](gr0ziN4uWpc_1932/prompt_snowy.txt), and
[autumn](gr0ziN4uWpc_1932/prompt_autumn.txt). The [Text editing](../../README.md#5-text-editing)
commands share one fetched frame and trajectory.
