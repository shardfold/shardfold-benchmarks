"""Run the requested reproduction and print the harness summary."""

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

from run import ARCHIVE_NAME, select_cpus, verify_archive


CACHE = Path("/bench/checkpoints")
RESULTS = Path("/bench/results")
ARCHIVE = Path("/release") / ARCHIVE_NAME
CHECKSUMS = Path("/release/SHA256SUMS.txt")
HARNESS = {"quick": "quick_smoke.py", "full-memory": "run_memory_linux.py", "full-cli": "run.py"}


def print_full_summary(mode):
    memory = mode == "full-memory"
    path = RESULTS / "in_memory_summary.csv" if memory else RESULTS / "cli" / "summary.csv"
    print(f"\n{'Model':<10} {'Codec':<15} {'Stored':>8} {'Decode MB/s':>12} {'SHA-256':>8}", flush=True)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            rate = row["median_mb_s"] if memory else row["decompress_mb_s"]
            status = row["sha256_status"] if memory else ("PASS" if row["sha256_match"] == "True" else "FAIL")
            print(f"{row['model']:<10} {row['tool']:<15} {float(row['stored_percent']):>7.2f}% "
                  f"{float(rate):>12.2f} {status:>8}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=HARNESS)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--image-id", required=True)
    args = parser.parse_args()
    quick = args.mode == "quick"
    available = select_cpus(sorted(os.sched_getaffinity(0)), 12 if args.workers is None else args.workers)
    workers = min(len(available), 4 if quick else 12) if args.workers is None else args.workers
    if not 1 <= workers <= len(available):
        parser.error("--workers must fit the available distinct CPU cores")
    print(f"Reproduction mode: {args.mode}, workers: {workers}, image: {args.image_id}", flush=True)
    verify_archive(ARCHIVE, CHECKSUMS)
    subprocess.run([sys.executable, "prefetch.py", "--models", "smol" if quick else "all",
                    "--cache", str(CACHE)], check=True)
    command = [sys.executable, HARNESS[args.mode], "--workers", str(workers),
               "--cache", str(CACHE), "--results", str(RESULTS),
               "--release-archive", str(ARCHIVE), "--checksums", str(CHECKSUMS)]
    if not quick:
        command += ["--image-id", args.image_id]
    if args.mode == "full-cli":
        command += ["--run-id", "cli"]
    subprocess.run(command, check=True)
    if not quick:
        print_full_summary(args.mode)


if __name__ == "__main__":
    main()
