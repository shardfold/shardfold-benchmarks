"""Populate the official checkpoint cache from the pinned Hugging Face revisions."""

import argparse
import json
import os
import tempfile
from pathlib import Path

from filelock import FileLock
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import enable_progress_bars

from run import ROOT, digest


def matches(path, model):
    return (path.is_file() and path.stat().st_size == model["bytes"]
            and digest(path) == model["sha256"])


def main():
    manifest = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    models = {model["id"]: model for model in manifest}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["all", *models], default=["all"])
    parser.add_argument("--cache", type=Path, default=Path("/bench/checkpoints"))
    args = parser.parse_args()
    selected = list(models) if "all" in args.models else list(dict.fromkeys(args.models))
    args.cache.mkdir(parents=True, exist_ok=True)
    # Explicit False keeps anonymous requests from looking up any saved token.
    token = os.environ.get("HF_TOKEN") or False
    enable_progress_bars()
    downloaded = 0
    for index, name in enumerate(selected, 1):
        model = models[name]
        path = args.cache / f"{name}.safetensors"
        label = f"[{index}/{len(selected)}]"
        with FileLock(str(path) + ".lock"):
            if matches(path, model):
                print(f"{label} {path.name}: cache hit, SHA-256 PASS (0 bytes downloaded)", flush=True)
                continue
            print(f"{label} Downloading {model['repo_id']}/{model['filename']} "
                  f"({model['bytes'] / 1024**2:.1f} MiB)", flush=True)
            with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=args.cache) as staging:
                candidate = Path(hf_hub_download(
                    repo_id=model["repo_id"], filename=model["filename"],
                    revision=model["revision"], token=token, local_dir=staging,
                ))
                if not matches(candidate, model):
                    raise ValueError(f"Downloaded size or SHA-256 mismatch: {name}")
                candidate.replace(path)
            downloaded += model["bytes"]
            print(f"{label} {path.name}: SHA-256 PASS", flush=True)
    print(f"Checkpoint payload: {downloaded} bytes downloaded", flush=True)


if __name__ == "__main__":
    main()
