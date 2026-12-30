"""Model files of the 360-degree video SR model: where they are, download on first use, integrity checks.

Two things are needed:
  * the SR checkpoint (one file, 2.6 GB): the fine-tuned layers of STCDiT-Large (LoRA + the low-quality-input layers);
  * the base model Wan2.1-I2V-14B-720P (about 77 GB): the 7 transformer shards, the umT5 text encoder and tokenizer and
    the Wan2.1 VAE. The CLIP image encoder of that repository is not used and not downloaded.

Both are fetched from the Hugging Face Hub into its normal cache on first use (set HF_HOME to move the cache), or taken
from local paths (--checkpoint / --base-model, or the environment variables PWP_SR_CHECKPOINT / PWP_SR_BASE_MODEL).
"""
import hashlib
import json
import os


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _verified(path, want_sha, want_bytes):
    """size and sha256 of a file against the config; the sha256 of an unchanged file is computed only once
    (remembered in <file>.sha256.json next to it, or in ~/.cache/pwp_sr when that folder is read-only)"""
    real = os.path.realpath(path)
    size = os.path.getsize(real)
    if want_bytes and size != want_bytes:
        raise RuntimeError(f"{path}: {size} bytes, expected {want_bytes}. The download is incomplete or it is another file.")
    if not want_sha:
        return
    st = os.stat(real)
    stamp = dict(size=size, mtime=int(st.st_mtime), sha256=want_sha)
    notes = [real + ".sha256.json",
             os.path.join(os.path.expanduser("~/.cache/pwp_sr"), hashlib.sha1(real.encode()).hexdigest() + ".json")]
    for note in notes:
        try:
            if json.load(open(note)) == stamp:
                return
        except (OSError, ValueError):
            pass
    got = sha256_file(real)
    if got != want_sha:
        raise RuntimeError(f"{path}: sha256 {got}, expected {want_sha}")
    for note in notes:
        try:
            os.makedirs(os.path.dirname(note), exist_ok=True)
            json.dump(stamp, open(note, "w"))
            break
        except OSError:
            continue


def find_checkpoint(cfg, override=None, download=True):
    """(path of the SR checkpoint, released) - released is True for the checkpoint of the config (size and sha256
    match) and False for any other file given with --checkpoint, e.g. your own fine-tune (not checked further)"""
    ck = cfg["checkpoint"]
    path = override or os.environ.get("PWP_SR_CHECKPOINT")
    if not path:
        if not ck.get("hf_repo"):
            raise SystemExit("The SR checkpoint is not on the Hugging Face Hub yet (configs/final.json: checkpoint.hf_repo "
                             "is empty). Pass --checkpoint <path to the .ckpt> or set PWP_SR_CHECKPOINT.")
        if not download:
            return None, True
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(ck["hf_repo"], ck["filename"], revision=ck.get("hf_revision"))
        _verified(path, ck.get("sha256"), ck.get("bytes"))     # a download has to be the released file, intact
        return path, True
    if not os.path.isfile(path):
        raise SystemExit(f"SR checkpoint not found: {path}")
    # A file given by hand is the released checkpoint only if its size and sha256 match. A checkpoint written by
    # train/train.sh holds the same tensors, so it has the same size and differs in the sha256 alone.
    try:
        _verified(path, ck.get("sha256"), ck.get("bytes"))
    except RuntimeError:
        return path, False
    return path, True


def find_base_model(cfg, override=None, download=True, verify_sha256=False):
    """folder with the Wan2.1-I2V-14B-720P files the pipeline loads; sizes are always checked, sha256 on request"""
    base = cfg["base_model"]
    path = override or os.environ.get("PWP_SR_BASE_MODEL")
    if not path:
        if not download:
            return None
        from huggingface_hub import snapshot_download
        path = snapshot_download(base["hf_repo"], revision=base.get("hf_revision"), allow_patterns=base["allow_patterns"])
    missing = [f for f in base["files"] if not os.path.isfile(os.path.join(path, f))]
    if not os.path.isfile(os.path.join(path, "google", "umt5-xxl", "tokenizer.json")):
        missing.append("google/umt5-xxl/tokenizer.json")
    if missing:
        raise SystemExit(f"base model folder {path} lacks: {', '.join(missing)}")
    for name, want in base["files"].items():
        _verified(os.path.join(path, name), want.get("sha256") if verify_sha256 else None, want.get("bytes"))
    return path


def main():
    """python weights.py [base|checkpoint]: download (if needed), check, and print the path"""
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = json.load(open(os.path.join(here, "configs", "final.json"), encoding="utf-8"))
    what = sys.argv[1] if len(sys.argv) > 1 else "base"
    if what == "base":
        print(find_base_model(cfg))
    elif what == "checkpoint":
        print(find_checkpoint(cfg)[0])
    else:
        raise SystemExit(main.__doc__)


if __name__ == "__main__":
    main()
