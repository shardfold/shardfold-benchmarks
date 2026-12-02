"""Run one verified in-memory decode per route on SmolLM2-135M."""

import argparse
import csv
import ctypes as c
import hashlib
import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from run import RELEASE_VERSION, ROOT, checkpoint, prepare_release, select_cpus
from run_memory_linux import SHM, bind, decoder, stage


BANNER = "QUICK SMOKE TEST — not a replacement for the full v1.2.3 audit"
TOOLS = ("shardfold-ram", "shardfold", "zipnn", "lz4-1", "zstd-3")


def format_summary(rows):
    lines = [BANNER, f"{'Model':<8} {'Codec':<15} {'Stored':>8} {'Decode MB/s':>12} {'SHA-256':>8}"]
    for row in rows:
        lines.append(f"{row['model']:<8} {row['tool']:<15} "
                     f"{row['stored_percent']:>7.2f}% {row['decode_mb_s']:>12.2f} {row['sha256_status']:>8}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("/bench/checkpoints"))
    parser.add_argument("--results", type=Path, default=Path("/bench/results"))
    parser.add_argument("--release-archive", type=Path, required=True)
    parser.add_argument("--checksums", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cpus = select_cpus(sorted(os.sched_getaffinity(0)), args.workers)
    if args.workers < 1 or len(cpus) != args.workers:
        parser.error("--workers must fit the available distinct CPU cores")
    os.sched_setaffinity(0, cpus)
    os.environ["RAYON_NUM_THREADS"] = str(len(cpus))

    print(BANNER, flush=True)
    args.results.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    model = next(model for model in manifest if model["id"] == "smol")
    source, _ = checkpoint(model, args.cache)
    rows = []
    with ExitStack() as resources:
        release, archive_hash = prepare_release(resources, archive=args.release_archive,
                                                checksums=args.checksums)
        cli, library = release / "bin/shardfold-eval", release / "lib/libshardfold.so"
        if bind(c.CDLL(str(library)), "shardfold_version", c.c_char_p)().decode() != RELEASE_VERSION:
            raise RuntimeError(f"Expected ShardFold v{RELEASE_VERSION}")
        for tool in TOOLS:
            print(f"smol / {tool}: staging and decoding", flush=True)
            with tempfile.TemporaryDirectory(dir=SHM, prefix="shardfold-smoke-") as scratch:
                payload = Path(scratch) / "smol.compressed"
                with (args.results / f"{tool}.log").open("w", encoding="utf-8") as log:
                    stage(tool, source, payload, model["zipnn_dtype"], cli, log)
                decompress = decoder(tool, library, payload, model["bytes"], model["zipnn_dtype"])
                start = perf_counter()
                restored = decompress()
                elapsed = perf_counter() - start
                actual = hashlib.sha256(restored).hexdigest()
                if len(restored) != model["bytes"] or actual != model["sha256"]:
                    raise ValueError(f"{tool}: restored SHA-256 {actual}, expected {model['sha256']}")
                del restored, decompress
                packed_bytes = payload.stat().st_size
            print(f"smol / {tool}: SHA-256 PASS", flush=True)
            rows.append(dict(model="smol", tool=tool, workers=len(cpus), original_bytes=model["bytes"],
                             compressed_bytes=packed_bytes, stored_percent=100 * packed_bytes / model["bytes"],
                             decode_seconds=elapsed, decode_mb_s=model["bytes"] / 1e6 / elapsed,
                             source_sha256=model["sha256"], restored_sha256=actual, sha256_status="PASS",
                             release_sha256=archive_hash))
    with (args.results / "quick_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = format_summary(rows)
    (args.results / "quick_summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary, end="", flush=True)


if __name__ == "__main__":
    main()
