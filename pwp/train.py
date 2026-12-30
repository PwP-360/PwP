# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 The PwP Authors.
"""``pwp_train.py stage1|stage2``: Build and run the PwP training command with one torchrun launch.

Standard library only: ``--dry_run`` prints the exact command and the resolved overrides without
importing torch or downloading anything.

Tool defaults:

* stage2: AdamW lr 2e-5, 1120 steps, scheduler cycle follows the step count, save every 280,
  weights-only start from the Stage I EMA, warm-up 100, EMA 0.1,
  target-loss guard 8/1/0.01, PCD unmasked, sampler seed 0. The start must carry the ``pwp`` method
  stamp: a released model is checked from ``model_zoo.json``, a local file at launch (not by ``--dry_run``).
* stage1: lr 1e-4, 1250 steps, save every 625, weights-only start from the official Cosmos-Transfer2.5
  depth checkpoint.
* both: 8 GPUs, ``--master_port=29501``, ``model.config.fsdp_shard_size`` = GPU count,
  ``model_parallel.context_parallel_size=1``, method switches of ``pwp`` at 1280x640,
  ``trainer.seed`` 0 (``imaginaire/config.py:417``; emitted only when changed), W&B disabled unless
  ``--wandb online``.
* ``--resume``: the first start saves its options to ``<out>/pwp_train_args.json``; a resume must repeat
  the saved options and is refused when ``--gpus``, ``--max_steps``, ``--lr`` or
  ``--save_every`` differ from that file.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = "cosmos_transfer2/pwp_geometry_config.py"
METHOD_OVERRIDES = (
    "model.config.pwp_area_loss=sphere_area",
    "model.config.pwp_vae_w_padding=circular",
    "model.config.pwp_sphere_pos_emb=xyz",
    "model.config.pwp_frame_size=1280x640",
)
DEFAULT_GPUS = 8
DEFAULT_MASTER_PORT = 29501
DEFAULT_SEED = 0
STAGE_DEFAULTS = {
    "stage1": {"lr": "1e-4", "max_steps": 1250, "save_every": 625},
    "stage2": {"lr": "2e-5", "max_steps": 1120, "save_every": 280},
}
EMA_WEIGHTS = "model_ema_bf16.pt"
# The launch options of each stage's first start, saved in --out; --resume must repeat the checked ones.
ARGS_FILE = "pwp_train_args.json"
RESUME_CHECKED_OPTIONS = ("gpus", "max_steps", "lr", "save_every")
JOB_PROJECT, JOB_GROUP = "cosmos_transfer2_posttrain", "pwp_geometry"
# Official Cosmos-Transfer2.5 depth checkpoint (packages/cosmos-oss/cosmos_oss/checkpoints_transfer2.py:52-68).
COSMOS_DEPTH = {
    "name": "cosmos-transfer2.5-depth",
    "repo_id": "nvidia/Cosmos-Transfer2.5-2B",
    "revision": "dea7737ca29dd8d9086413c6dc5724b8250a0bb4",
    "filename": "general/depth/626e6618-bfcd-4d9a-a077-1409e2ce353f_ema_bf16.pt",
}
STAGE1_MASK_SAMPLER = "cosmos_transfer2/_src/transfer2/pwp_geometry/anyview_masks.py"
STAGE1_MASK_CONFIG = "scripts/pwp_geometry/anyview_mask_sampler_config.json"

STEPS_HELP = """\
Steps, batch and GPUs: every step each GPU trains on one 93-frame clip (batch 1, gradient
accumulation 1, context parallel 1), so the effective batch is --gpus clips per step and one epoch
is floor(clips / gpus) steps. To train for E epochs and save once per epoch, set --max_steps to
E * floor(clips / gpus) and --save_every to floor(clips / gpus). For stage2 the LR cycle follows
--max_steps (scheduler.cycle_lengths=[max_steps]). The 100-step warm-up is fixed.
Changing --gpus changes the effective batch; keep the LR or rescale it yourself."""


class TrainError(ValueError):
    """Invalid training request (message is printed, exit code 2)."""


@dataclass
class TrainPlan:
    stage: str
    argv: list                         # torchrun ... -- overrides (what is executed)
    env: dict                          # extra environment (IMAGINAIRE_OUTPUT_ROOT)
    out: Path
    job_dir: Path
    log_path: Path
    init: dict | None = None           # resolved weights-only start
    resume: Path | None = None
    notes: list = field(default_factory=list)
    problems: list = field(default_factory=list)   # filesystem checks (errors on a real run)
    options: dict = field(default_factory=dict)    # launch options saved to <out>/pwp_train_args.json

    def command_text(self) -> str:
        """Format the command as a shell block."""
        env = " ".join(f"{key}={shlex.quote(value)}" for key, value in self.env.items())
        head, overrides = self.argv[:self.argv.index("--") + 1], self.argv[self.argv.index("--") + 1:]
        lines = [f"{env} " + " ".join(shlex.quote(token) for token in head[:5]),
                 "  " + " ".join(shlex.quote(token) for token in head[5:])]
        lines += ["  " + shlex.quote(token) for token in overrides]
        return " \\\n".join(lines)


# ------------------------------------------------------------------------------------------- parsing
def _positive_float_text(text: str) -> str:
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from error
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0: {text!r}")
    return text


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from error
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1: {text!r}")
    return value


def _seed(text: str) -> int:
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from error
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0: {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pwp_train.py",
        description="Train PwP: stage1 (general 360-degree prior) or stage2 (adapt to a camera domain, "
                    "e.g. data from pwp_prepare_data.py). Launches one torchrun.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=STEPS_HELP,
    )
    stages = parser.add_subparsers(dest="stage", required=True, metavar="{stage1,stage2}")
    helps = {
        "stage1": "Stage I from the Cosmos-Transfer2.5 depth checkpoint (any-view masks from --mask_pool)",
        "stage2": "Stage II from a Stage I checkpoint, loss on valid target pixels only",
    }
    for stage, text in helps.items():
        defaults = STAGE_DEFAULTS[stage]
        sub = stages.add_parser(stage, help=text, description=text, epilog=STEPS_HELP,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
        sub.add_argument("--data", required=True, type=Path,
                         help="split folder with rgb_videos/ pcd_videos/ " + ("captions/" if stage == "stage1"
                                                                                else "mask/ prompts/"))
        sub.add_argument("--out", required=True, type=Path, help="output root (IMAGINAIRE_OUTPUT_ROOT)")
        start = sub.add_mutually_exclusive_group()
        if stage == "stage2":
            start.add_argument("--init", help="weights-only start: PwP-Stage1-360 (or a zoo name / HF repo id) or "
                                              f"a local {EMA_WEIGHTS}")
        else:
            start.add_argument("--init", default=COSMOS_DEPTH["name"],
                               help=f"weights-only start: {COSMOS_DEPTH['name']} (default, official depth "
                                    "checkpoint) or a local .pt file")
        start.add_argument("--resume", type=Path, metavar="CKPT_DIR",
                           help="continue an interrupted run with its full state (model + EMA, optimizer, "
                                "scheduler, iteration, data order): the newest checkpoints/iter_<N> folder")
        if stage == "stage1":
            sub.add_argument("--mask_pool", type=Path, default=REPO_ROOT / "assets/mask_pool",
                             help="mask pool root with <split>/driving_real/*.png (default: the masks shipped in assets/mask_pool)")
        sub.add_argument("--gpus", type=_positive_int, default=DEFAULT_GPUS, help="GPUs on this machine (default 8)")
        sub.add_argument("--max_steps", type=_positive_int, default=defaults["max_steps"],
                         help=f"training steps (default {defaults['max_steps']}; see below)")
        sub.add_argument("--lr", type=_positive_float_text, default=defaults["lr"],
                         help=f"learning rate (default {defaults['lr']})")
        sub.add_argument("--save_every", type=_positive_int, default=defaults["save_every"],
                         help=f"checkpoint interval in steps (default {defaults['save_every']})")
        sub.add_argument("--seed", type=_seed, default=DEFAULT_SEED, help="trainer and data-order seed (default 0)")
        sub.add_argument("--wandb", choices=("disabled", "online"), default="disabled",
                         help="Weights & Biases logging (default disabled)")
        sub.add_argument("--master_port", type=_positive_int, default=DEFAULT_MASTER_PORT,
                         help=f"torchrun rendezvous port (default {DEFAULT_MASTER_PORT})")
        sub.add_argument("--dry_run", action="store_true", help="print the command and resolved settings, then exit")
    return parser


# ---------------------------------------------------------------------------------- start resolution
def hf_cache_path(repo_id: str, revision: str, filename: str) -> Path:
    """Where ``huggingface_hub.hf_hub_download`` stores a file pinned to a commit (no network)."""
    if os.environ.get("HF_HUB_CACHE"):
        cache = Path(os.environ["HF_HUB_CACHE"])
    elif os.environ.get("HF_HOME"):
        cache = Path(os.environ["HF_HOME"]) / "hub"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        cache = (Path(xdg) if xdg else Path.home() / ".cache") / "huggingface" / "hub"
    return cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision / filename


def resolve_init(stage: str, value: str) -> dict:
    """Name / repo id / local path -> ``{"kind", "path", "repo_id", "revision", "filename", "sha256", "name"}``."""
    from .zoo import load_zoo, resolve

    if stage == "stage1" and value in (COSMOS_DEPTH["name"], COSMOS_DEPTH["repo_id"]):
        entry = dict(COSMOS_DEPTH, kind="hf", sha256=None)
        entry["path"] = hf_cache_path(entry["repo_id"], entry["revision"], entry["filename"])
        return entry
    zoo = load_zoo()
    known = any(value in (key, model["repo_id"]) for key, model in zoo["models"].items())
    if known:
        spec = resolve(value, zoo)  # released zoo files are EMA weights
        if stage == "stage2":
            from .zoo import CheckpointStampError, require_pwp_stamp

            try:
                require_pwp_stamp({"model_zoo.json": zoo["models"][spec.name]["stamp"]}, f"--init {spec.name}")
            except CheckpointStampError as error:
                raise TrainError(f"stage2 starts from a pwp checkpoint: {error}") from error
        return {"kind": "zoo", "name": spec.name, "repo_id": spec.repo_id, "revision": spec.revision,
                "filename": spec.filename, "sha256": spec.sha256,
                "path": hf_cache_path(spec.repo_id, spec.revision, spec.filename)}
    path = Path(value).expanduser()
    if path.is_dir():
        if (path / EMA_WEIGHTS).is_file():
            path = path / EMA_WEIGHTS
        elif (path / "model").is_dir():
            raise TrainError(f"--init {value} is a distributed checkpoint folder: use --resume to continue that run, "
                             f"or convert it with scripts/convert_distcp_to_pt.py and pass its {EMA_WEIGHTS}")
    if path.suffix == ".pt" and (path.is_file() or not path.exists()):
        released = {Path(model["filename"]).name for model in zoo["models"].values()}
        if stage == "stage2" and path.name != EMA_WEIGHTS and path.name not in released:
            raise TrainError(f"--init for stage2 must be EMA weights ({EMA_WEIGHTS} of a converted run, or a "
                             f"released file: {', '.join(sorted(released))}), got {path.name}")
        return {"kind": "local", "name": path.name, "path": path.resolve() if path.exists() else path,
                "repo_id": None, "revision": None, "filename": path.name, "sha256": None}
    names = sorted(zoo["models"]) + ([COSMOS_DEPTH["name"]] if stage == "stage1" else [])
    raise TrainError(f"--init {value!r}: use one of {names} or a local .pt file")


def check_resume(path: Path, job_dir: Path) -> list:
    """Check that the full-state checkpoint directory can be used with --resume."""
    problems = []
    if not path.is_dir():
        return [f"--resume {path}: folder not found"]
    for sub in ("model", "optim"):
        if not (path / sub).is_dir():
            problems.append(f"--resume {path.name}: missing {sub}/ (not a full training checkpoint)")
    latest = path.parent / "latest_checkpoint.txt"
    if latest.is_file():
        name = latest.read_text(encoding="utf-8").strip()
        if name != path.name:
            problems.append(f"--resume {path.name}: latest_checkpoint.txt names {name}; Cosmos would load {name} "
                            "while the data order resumes at the folder you gave. Pass the newest checkpoint.")
    else:
        problems.append(f"--resume {path.name}: no latest_checkpoint.txt next to it")
    try:
        path.resolve().relative_to((job_dir / "checkpoints").resolve())
    except ValueError:
        problems.append(f"--resume is not under {job_dir.name}/checkpoints of --out; the run would continue in "
                        "a different job folder")
    return problems


def launch_options(args) -> dict:
    """The options that define a run (saved at the first start, compared on --resume)."""
    return {"gpus": int(args.gpus), "max_steps": int(args.max_steps), "lr": str(args.lr),
            "save_every": int(args.save_every), "seed": int(args.seed), "wandb": str(args.wandb)}


def _same_option(name: str, saved, given) -> bool:
    if name == "lr":
        try:
            return float(saved) == float(given)
        except (TypeError, ValueError):
            return False
    return saved == given


def check_resume_options(out: Path, stage: str, options: dict) -> list:
    """--resume: refuse when a checked option differs from the first start; returns notes."""
    path = out / ARGS_FILE
    if not path.is_file():
        return [f"no {ARGS_FILE} in --out (run started without it): the options are not checked; repeat every "
                "option used for the checkpoint (--gpus, --max_steps, --lr, --save_every, --seed)"]
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))["stages"][stage]
    except (OSError, ValueError, KeyError, TypeError):
        return [f"{ARGS_FILE} in --out has no {stage} entry: the options are not checked; repeat every option "
                "used for the checkpoint"]
    differ = [name for name in RESUME_CHECKED_OPTIONS if not _same_option(name, saved.get(name), options[name])]
    if differ:
        first = " ".join(f"--{name} {saved.get(name)}" for name in differ)
        given = " ".join(f"--{name} {options[name]}" for name in differ)
        raise TrainError(f"--resume: saved {stage} options are {first} (see <out>/{ARGS_FILE}). "
                         f"This command gives {given}. Match the saved options. --gpus sets the "
                         "number of processes and the effective batch, --max_steps the LR cycle and the end, "
                         "--lr and --save_every the schedule and the checkpoints")
    return []


def save_launch_options(plan: TrainPlan) -> Path:
    """First start: record the launch options of this stage in <out>/pwp_train_args.json (other stages kept)."""
    path = plan.out / ARGS_FILE
    data = {"schema_version": 1, "stages": {}}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded.get("stages"), dict):
                data["stages"] = loaded["stages"]
        except (OSError, ValueError, AttributeError):
            pass
    data["stages"][plan.stage] = dict(plan.options)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


# --------------------------------------------------------------------------------------------- plan
def build_plan(args) -> TrainPlan:
    stage = args.stage
    out = Path(args.out).expanduser()
    out = out.resolve() if out.exists() else Path(os.path.abspath(out))
    data = Path(args.data).expanduser()
    data = data.resolve() if data.exists() else Path(os.path.abspath(data))
    job_dir = out / JOB_PROJECT / JOB_GROUP / f"{stage}_pwp"
    plan_problems, notes = [], []
    init = None
    options = launch_options(args)
    if args.resume is not None:
        resume = Path(args.resume).expanduser()
        resume = resume.resolve() if resume.exists() else Path(os.path.abspath(resume))
        plan_problems += check_resume(resume, job_dir)
        notes += check_resume_options(out, stage, options)
        load = [f"checkpoint.load_path={resume}", "checkpoint.load_training_state=True",
                "checkpoint.strict_resume=False"]
    else:
        resume = None
        if args.init is None:
            raise TrainError("stage2 needs --init (weights-only start, e.g. PwP-Stage1-360) or --resume CKPT_DIR")
        init = resolve_init(stage, args.init)
        load = [f"checkpoint.load_path={init['path']}", "checkpoint.load_training_state=False",
                "checkpoint.strict_resume=False"]
        if (job_dir / "checkpoints").exists():
            plan_problems.append(f"{job_dir.name}/checkpoints already exists under --out: use --resume with its newest "
                                 "iter_<N> folder, or a new --out")
    torchrun = ["torchrun", f"--nproc_per_node={args.gpus}", f"--master_port={args.master_port}", "-m",
                "scripts.train", f"--config={CONFIG}", "--"]
    overrides = [f"experiment=pwp_geometry_{stage}", *METHOD_OVERRIDES,
                 f"dataloader_train.dataset.dataset_dir={data}",
                 "dataloader_train.sampler.dataset=${dataloader_train.dataset}"]
    if stage == "stage1":
        overrides += [
            "dataloader_train.dataset.input_video_dir=pcd_videos",
            "dataloader_train.dataset.target_video_dir=rgb_videos",
            "dataloader_train.dataset.input_video_suffix=_pcd",
            "dataloader_train.dataset.control_video_dir_override=pcd_videos",
            "dataloader_train.dataset.control_video_suffix=_pcd",
            "dataloader_train.dataset.use_image_context=True",
            "dataloader_train.dataset.image_context_from_rgb_first_frame=True",
            "dataloader_train.dataset.mask_image_context=True",
            "dataloader_train.dataset.mask_depth_control=True",
            f"dataloader_train.dataset.mask_pool_root={Path(os.path.abspath(Path(args.mask_pool).expanduser()))}",
            "dataloader_train.dataset.mask_pool_use_dynamic=True",
            f"dataloader_train.dataset.mask_pool_sampler_py={REPO_ROOT / STAGE1_MASK_SAMPLER}",
            f"dataloader_train.dataset.mask_pool_sampler_kwargs_json={REPO_ROOT / STAGE1_MASK_CONFIG}",
            "model.config.freeze_base_model=False",
            "model.config.hint_keys=depth",
            "model.config.min_num_conditional_frames=1",
            "model.config.max_num_conditional_frames=1",
            f"model.config.fsdp_shard_size={args.gpus}",
            "model_parallel.context_parallel_size=1",
            "~trainer.callbacks.every_n_sample_reg",
            "~trainer.callbacks.every_n_sample_ema",
            f"optimizer.lr={args.lr}",
            f"trainer.max_iter={args.max_steps}",
            f"checkpoint.save_iter={args.save_every}",
        ]
    else:
        overrides += [
            "dataloader_train.dataset.control_video_suffix=_pcd",
            f"model.config.fsdp_shard_size={args.gpus}",
            "model_parallel.context_parallel_size=1",
            f"optimizer.lr={args.lr}",
            f"scheduler.cycle_lengths=[{args.max_steps}]",
            f"trainer.max_iter={args.max_steps}",
            f"checkpoint.save_iter={args.save_every}",
        ]
    overrides += load
    if args.seed != DEFAULT_SEED:
        overrides.append(f"trainer.seed={args.seed}")
    overrides.append(f"job.wandb_mode={args.wandb}")

    if not data.is_dir():
        plan_problems.append(f"--data {data.name}: folder not found")
    else:
        wanted = ("rgb_videos", "pcd_videos", "captions") if stage == "stage1" else ("rgb_videos", "pcd_videos", "mask", "prompts")
        missing = [name for name in wanted if not (data / name).is_dir()]
        if missing:
            plan_problems.append(f"--data is missing {', '.join(missing)}/ (expected the {stage} layout)")
    if stage == "stage1" and not Path(args.mask_pool).expanduser().is_dir():
        plan_problems.append("--mask_pool: folder not found")
    if args.save_every > args.max_steps:
        notes.append(f"--save_every {args.save_every} > --max_steps {args.max_steps}: only the final state is saved")
    if args.gpus != DEFAULT_GPUS:
        notes.append(f"{args.gpus} GPUs: effective batch {args.gpus} clips/step")
    log_path = out / f"pwp_train_{stage}.log"
    return TrainPlan(stage, torchrun + overrides, {"IMAGINAIRE_OUTPUT_ROOT": str(out)}, out, job_dir, log_path,
                     init, resume, notes, plan_problems, options)


def describe(plan: TrainPlan) -> list:
    lines = ["# run from the repository root; output and logs go to --out",
             f"# job folder: <out>/{JOB_PROJECT}/{JOB_GROUP}/{plan.job_dir.name}; console log: <out>/{plan.log_path.name}"]
    if plan.resume is not None:
        lines.append(f"# start: full-state resume from {plan.resume.name} (model + EMA, optimizer, scheduler, "
                     "iteration, data order)")
    elif plan.init is not None:
        init = plan.init
        if init["kind"] == "local":
            lines.append(f"# start: weights only from local {init['filename']}")
            if plan.stage == "stage2":
                lines.append("#        its PwP method stamp is checked at launch (must be pwp); --dry_run does not "
                             "open the file")
        else:
            cached = Path(init["path"]).is_file()
            lines.append(f"# start: weights only from HF {init['repo_id']} @ {init['revision']} / {init['filename']}"
                         + (f" (sha256 {init['sha256']})" if init.get("sha256") else ""))
            lines.append("#        " + ("already in the local HF cache" if cached else
                                         "not downloaded by --dry_run; a real run downloads it to the HF cache path above"))
    lines.append("# fixed: PwP method (sphere-area loss, circular VAE padding, XYZ position embedding), 1280x640, "
                 "context parallel 1, batch 1 per GPU" + (", PCD unmasked, target-loss mask" if plan.stage == "stage2"
                                                           else ", masked PCD + first frame, full RGB target"))
    lines += [f"# note: {note}" for note in plan.notes]
    lines += [f"# check: {problem}" for problem in plan.problems]
    return lines


# --------------------------------------------------------------------------------------------- run
def _inside_torchrun() -> bool:
    return any(key in os.environ for key in ("TORCHELASTIC_RUN_ID", "LOCAL_RANK", "GROUP_RANK"))


def _torchrun_binary() -> str:
    sibling = Path(sys.executable).with_name("torchrun")
    return str(sibling) if sibling.is_file() else (shutil.which("torchrun") or "torchrun")


def run(plan: TrainPlan) -> int:
    if plan.problems:
        raise TrainError("; ".join(plan.problems))
    if plan.init is not None and plan.init["kind"] != "local":
        from .zoo import ModelSpec, fetch

        spec = ModelSpec(plan.init["name"], plan.init["repo_id"], plan.init["revision"], plan.init["filename"],
                         plan.init.get("sha256"), {})
        path = fetch(spec, verify=bool(plan.init.get("sha256")))
        plan.argv = [f"checkpoint.load_path={path}" if token.startswith("checkpoint.load_path=") else token
                     for token in plan.argv]
    elif plan.init is not None and not Path(plan.init["path"]).is_file():
        raise TrainError(f"--init {plan.init['filename']}: file not found")
    elif plan.init is not None and plan.stage == "stage2":
        check_local_init_stamp(Path(plan.init["path"]))
    plan.out.mkdir(parents=True, exist_ok=True)
    if plan.resume is None and plan.options:
        save_launch_options(plan)
    argv = [_torchrun_binary()] + plan.argv[1:]
    env = dict(os.environ, **plan.env)
    print(plan.command_text(), flush=True)
    with plan.log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(argv, cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = process.wait()
    for line in next_steps(plan, code):
        print(line, flush=True)
    return code


def check_local_init_stamp(path: Path) -> list:
    """stage2 ``--init`` file: only its method-stamp buffers are read (memory-mapped); it must be ``pwp``."""
    from .zoo import CheckpointStampError, read_checkpoint_stamps, require_pwp_stamp

    try:
        return require_pwp_stamp(read_checkpoint_stamps(path), f"--init {path.name}")
    except CheckpointStampError as error:
        raise TrainError(f"stage2 starts from a pwp checkpoint: {error}") from error


def next_steps(plan: TrainPlan, code: int) -> list:
    """End-of-run message: how to turn the newest checkpoint into a file for ``pwp_run.py``."""
    preset = "PwP-Stage2-Driving" if plan.stage == "stage2" else "PwP-Stage1-360"
    head = "# training finished" if code == 0 else f"# training exited with code {code}"
    checkpoints = f"<out>/{JOB_PROJECT}/{JOB_GROUP}/{plan.job_dir.name}/checkpoints"
    return [
        f"{head}; checkpoints in {checkpoints}/iter_<N> (newest: {checkpoints}/latest_checkpoint.txt)",
        f"# inference: python scripts/convert_distcp_to_pt.py {checkpoints}/iter_<N>/model CONVERTED  "
        f"(writes CONVERTED/{EMA_WEIGHTS}), then",
        f"#   python pwp_run.py --model CONVERTED/{EMA_WEIGHTS} --preset {preset} ...  "
        f"(--preset {preset}: your own {plan.stage} checkpoint"
        + (" was trained on the unmasked point cloud)" if plan.stage == "stage2" else
           " was trained with the point cloud masked outside the observation)"),
    ]


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if _inside_torchrun():
        print("error: pwp_train.py starts torchrun itself; run it with python, not under torchrun", file=sys.stderr)
        return 2
    try:
        plan = build_plan(args)
    except TrainError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(plan.command_text())
        for line in describe(plan):
            print(line)
        return 0
    for line in describe(plan):
        print(line, flush=True)
    try:
        return run(plan)
    except TrainError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


__all__ = ["ARGS_FILE", "COSMOS_DEPTH", "STAGE_DEFAULTS", "TrainError", "TrainPlan", "build_parser", "build_plan",
           "check_local_init_stamp", "check_resume_options", "launch_options", "main", "next_steps", "resolve_init",
           "save_launch_options"]
