"""Reproduce ShardFold file-to-file benchmarks with pinned public inputs."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from contextlib import ExitStack
from datetime import datetime, timezone

import psutil


ROOT = Path(__file__).resolve().parent
TOOLS = ("shardfold", "zipnn", "zstd-3", "zstd-19", "lz4-1")
BLOCK = 8 * 1024**2
RELEASE_VERSION = "1.2.3"
# Commit referenced by the public distribution tag.
RELEASE_COMMIT = "2d439782bfe9ab0b415c0ab53deeba987fcd33eb"
ARCHIVE_SHA256 = "44e15e7399eb769b74a1e346718ee533f700f9d4a61eee8a4851af8402d72ad0"
RELEASE_BASE = "https://shardfold.com/api/releases"
ARCHIVE_NAME = f"shardfold-{RELEASE_VERSION}-linux-x86_64.tar.gz"
CHECKSUM_NAME = f"shardfold-{RELEASE_VERSION}-SHA256SUMS.txt"
RELEASE_MEMBERS = ("bin/shardfold-eval", "lib/libshardfold.so", "include/shardfold.h")


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_file(path, data):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def dtypes(path):
    with path.open("rb") as source:
        length = struct.unpack("<Q", source.read(8))[0]
        if not 0 < length <= min(100_000_000, path.stat().st_size - 8):
            raise ValueError(f"Invalid SafeTensors header size in {path}")
        header = json.loads(source.read(length))
    counts = {}
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        info = counts.setdefault(tensor["dtype"], {"tensors": 0, "bytes": 0})
        start, end = tensor["data_offsets"]
        info["tensors"] += 1
        info["bytes"] += end - start
    return dict(sorted(counts.items()))


def download(url, path):
    request = urllib.request.Request(url, headers={"User-Agent": "ShardFold-Benchmarks/1.0"})
    with urllib.request.urlopen(request, timeout=120) as source, path.open("xb") as target:
        shutil.copyfileobj(source, target, BLOCK)


def verify_archive(archive, checksums):
    pattern = rf"([0-9a-fA-F]{{64}})[ \t]+\*?{re.escape(ARCHIVE_NAME)}"
    matches = [match[1] for line in checksums.read_text(encoding="ascii").splitlines()
               if (match := re.fullmatch(pattern, line))]
    actual = digest(archive)
    if len(matches) != 1 or actual != matches[0].lower():
        raise ValueError("Linux release archive SHA-256 mismatch against SHA256SUMS.txt")
    if actual != ARCHIVE_SHA256:
        raise ValueError(f"Unexpected SHA-256 for the pinned v{RELEASE_VERSION} archive: {actual}")
    return actual


def prepare_release(resources, release=None, archive=None, checksums=None):
    if archive is None:
        directory = Path(resources.enter_context(tempfile.TemporaryDirectory(prefix="shardfold-release-")))
        archive = directory / ARCHIVE_NAME
        checksums = directory / CHECKSUM_NAME
        download(f"{RELEASE_BASE}/{CHECKSUM_NAME}", checksums)
        download(f"{RELEASE_BASE}/{ARCHIVE_NAME}", archive)
    release_sha256 = verify_archive(archive, checksums)
    print(f"{ARCHIVE_NAME}: SHA-256 PASS ({release_sha256})", flush=True)
    with tarfile.open(archive, "r:gz") as package:
        members = [package.getmember(name) for name in RELEASE_MEMBERS]
        if not all(member.isfile() for member in members):
            raise ValueError("Expected regular files in the official Linux archive")
        if release is None:
            release = Path(resources.enter_context(tempfile.TemporaryDirectory(prefix="shardfold-bin-")))
            package.extractall(release, members=members, filter="data")
        for member in members:
            with package.extractfile(member) as original:
                packaged_sha256 = hashlib.file_digest(original, "sha256").hexdigest()
            if digest(release / member.name) != packaged_sha256:
                raise ValueError(f"Extracted release member SHA-256 mismatch: {member.name}")
    return release, release_sha256


def checkpoint(model, cache):
    path = cache / f'{model["id"]}.safetensors'
    if not path.exists():
        url = f'https://huggingface.co/{model["repo_id"]}/resolve/{model["revision"]}/{model["filename"]}?download=true'
        with tempfile.TemporaryDirectory(prefix="checkpoint-", dir=cache) as scratch:
            part = Path(scratch) / path.name
            download(url, part)
            if part.stat().st_size != model["bytes"] or digest(part) != model["sha256"]:
                raise ValueError(f"Downloaded hash or size mismatch: {model['id']}")
            part.replace(path)
    if path.stat().st_size != model["bytes"] or digest(path) != model["sha256"]:
        raise ValueError(f"Cached hash or size mismatch: {model['id']}")
    counts = dtypes(path)
    if "dtypes" in model and counts != model["dtypes"]:
        raise ValueError(f'Dtype manifest mismatch: {model["id"]}')
    return path, counts


def probe(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=20)
        return {"exit_code": result.returncode, "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def native_versions(tools):
    versions = {}
    for name in ("zstd", "lz4"):
        if any(tool.startswith(name + "-") for tool in tools):
            output = probe(name, "--version")
            version = re.search(r"v(\d+\.\d+\.\d+)", output.get("stdout", "") + output.get("stderr", ""))
            if output.get("exit_code") != 0 or not version:
                raise RuntimeError(f"Could not verify the {name} command-line version: {output}")
            versions[name] = version.group(1)
    return versions


def select_cpus(available, workers):
    if platform.system() != "Linux":
        return available[:workers]
    distinct_cores = {}
    for cpu in available:
        siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        key = siblings.read_text().strip() if siblings.exists() else str(cpu)
        distinct_cores.setdefault(key, cpu)
    return list(distinct_cores.values())[:workers]


def environment(args, release_banner, release_version, cli_hash, archive_hash, cpu_ids):
    system = platform.system()
    hardware = {}
    if system == "Windows":
        for name, command in {
            "cpu": "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors",
            "disks": "Get-PhysicalDisk | Select-Object Model,MediaType,BusType",
            "video": "Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion",
        }.items():
            hardware[name] = probe("powershell.exe", "-NoProfile", "-Command", command + " | ConvertTo-Json -Compress")
    elif system == "Darwin":
        hardware = {"disks": probe("diskutil", "info", args.cache.anchor)}
        hardware["cpu"] = probe("sysctl", "machdep.cpu.brand_string", "hw.physicalcpu", "hw.logicalcpu", "hw.memsize")
    else:
        hardware = {"cpu": probe("lscpu"), "disks": probe("lsblk", "-d", "-o", "NAME,SIZE,ROTA,TRAN,MODEL"),
                    "cache_mount": probe("findmnt", "-T", str(args.cache), "-o", "FSTYPE,SOURCE,TARGET"),
                    "thp": probe("cat", "/sys/kernel/mm/transparent_hugepage/enabled")}
    if args.host_spec:
        hardware["physical_host"] = json.loads(args.host_spec.read_text(encoding="utf-8"))
    packages = {}
    for name in ("psutil", "zipnn", "torch", "numpy", "safetensors"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "os": platform.platform(), "machine": platform.machine(), "python": sys.version,
        "os_release": platform.freedesktop_os_release() if system == "Linux" else None,
        "cpu": platform.processor(), "logical_cpus": psutil.cpu_count(),
        "physical_cores": psutil.cpu_count(logical=False), "ram_bytes": psutil.virtual_memory().total,
        "hardware": hardware, "shardfold_version": release_version, "shardfold_banner": release_banner,
        "shardfold_archive_sha256": archive_hash,
        "shardfold_binary_sha256": cli_hash, "shardfold_compiler": "not embedded in the release binary",
        "packages": packages, "native_libraries": native_versions(args.tools),
        "compiler_in_environment": probe("cc", "--version"),
        "nvidia": probe("nvidia-smi"),
        "nvidia_operating_state": probe("nvidia-smi", "--query-gpu=name,driver_version,compute_cap,power.draw,power.limit,clocks.current.graphics,clocks.current.memory,pcie.link.gen.current,pcie.link.width.current", "--format=csv"),
        "cuda_compiler_in_environment": probe("nvcc", "--version"),
        "protocol": {"scope": "warm-cache file-to-file, output close without fsync",
                     "iterations": args.iterations, "warmups": 1, "cpu_affinity": cpu_ids,
                     "seed": 121, "tools": args.tools, "hash": "SHA-256 of the complete restored file after timing",
                     "compression_workers": args.workers,
                     "shardfold_workers": "release default on the shared CPU affinity",
                     "native_timing": "process launch through exit for ShardFold, zstd and LZ4",
                     "zipnn_timing": "file open through output close, after imports",
                     "peak_rss": "process working set sampled every 2 ms, including runtime"},
    }


def zipnn_adapter(phase, source, target, dtype, workers):
    """Use the whole-file byte API and exclude Python imports from timing."""
    from zipnn import ZipNN
    codec = ZipNN(input_format="byte", method="AUTO", bytearray_dtype=dtype, threads=workers)

    print("ready", flush=True)
    if sys.stdin.readline().strip() != "go":
        raise RuntimeError("Missing timing signal")
    start = time.perf_counter()
    data = source.read_bytes()
    output = codec.compress(data) if phase == "compress" else codec.decompress(data)
    with target.open("xb") as outgoing:
        outgoing.write(output)
    print(json.dumps({"seconds": time.perf_counter() - start}), flush=True)


def prefetch(path):
    with path.open("rb") as source:
        while source.read(BLOCK):
            pass


def operation(tool, phase, source, target, dtype, cli, log, workers):
    prefetch(source)
    native = tool != "zipnn"
    if tool == "shardfold":
        command = [str(cli), phase, str(source), str(target)]
    elif native:
        name, level = tool.split("-")
        flags = ["-z", f"-{level}", f"-T{workers}"] if phase == "compress" else ["-d"]
        command = [name, "-q", *flags, str(source), "-o", str(target)] if name == "zstd" else [
            name, "-q", *flags, str(source), str(target)]
    else:
        command = [sys.executable, str(Path(__file__).resolve()), "_zipnn", phase,
                   str(source), str(target), dtype, str(workers)]
    # Keep transient absolute paths and interpreter locations out of public logs.
    record = {"tool": tool, "phase": phase,
              "argv": [Path(arg).name if Path(arg).is_absolute() else arg for arg in command]}
    stdout = subprocess.PIPE if not native else None
    with log.open("a", encoding="utf-8") as out:
        out.write(json.dumps(record) + "\n")
        out.flush()
        start = time.perf_counter()
        with subprocess.Popen(command, stdin=subprocess.PIPE if not native else subprocess.DEVNULL,
                              stdout=stdout if not native else out, stderr=out,
                              text=True, encoding="utf-8", errors="replace") as process:
            if not native:
                ready = process.stdout.readline()
                if ready.strip() != "ready":
                    raise RuntimeError(f"{tool} did not initialize. See {log}")
                start = time.perf_counter()
                process.stdin.write("go\n")
                process.stdin.flush()
            try:
                observed = psutil.Process(process.pid)
            except psutil.NoSuchProcess:
                observed = None
            peak = 0
            while process.poll() is None:
                try:
                    if observed:
                        memory = observed.memory_info()
                        peak = max(peak, getattr(memory, "peak_wset", memory.rss))
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                time.sleep(0.002)
            elapsed = time.perf_counter() - start
            if not native:
                status = process.stdout.read().strip()
                out.write(status + "\n")
                if not status:
                    raise RuntimeError(f"{tool} did not finish. See {log}")
                elapsed = json.loads(status)["seconds"]
            if process.returncode:
                raise RuntimeError(f"{tool} exited {process.returncode}. See {log}")
    return {"seconds": elapsed, "peak_rss_bytes": peak or None}


def summarize(samples):
    rows = []
    for (model, tool) in dict.fromkeys((s["model"], s["tool"]) for s in samples):
        group = [s for s in samples if s["model"] == model and s["tool"] == tool and s["iteration"] > 0]
        if not group:
            continue
        original = group[0]["original_bytes"]
        stored_sizes = {s["compressed_bytes"] for s in group}
        if len(stored_sizes) != 1:
            raise ValueError(f"Unexpected size variation for {model}/{tool}")
        stored = stored_sizes.pop()
        row = {"model": model, "tool": tool, "iterations": len(group), "original_bytes": original,
               "compressed_bytes": stored, "stored_percent": original and 100 * stored / original,
               "compression_ratio": original / stored, "source_sha256": group[0]["source_sha256"],
               "restored_sha256": group[0]["restored_sha256"], "sha256_match": True}
        for phase in ("compress", "decompress"):
            rates = [original / 1e6 / s[phase]["seconds"] for s in group]
            row.update({f"{phase}_mb_s": statistics.median(rates),
                        f"{phase}_min_mb_s": min(rates), f"{phase}_max_mb_s": max(rates),
                        f"{phase}_peak_rss_bytes": max((s[phase]["peak_rss_bytes"] or 0 for s in group), default=0) or None})
        rows.append(row)
    return rows


def cuda_runs(args, metadata, run_dir, model, source, scratch):
    """Keep CUDA event timing and CLI archive hash verification distinct."""
    if not args.cuda_bin:
        return
    banner = metadata["nvidia"].get("stdout", "")
    runtime = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", banner)
    caps = metadata["nvidia_operating_state"].get("stdout", "").splitlines()
    if not runtime or tuple(map(int, runtime.groups())) < (12, 8) or len(caps) < 2:
        raise RuntimeError("CUDA pack needs an NVIDIA driver compatible with CUDA 12.8 or later")
    capability = caps[1].split(",")[2].strip()
    if tuple(map(int, capability.split("."))) < (7, 5):
        raise RuntimeError("CUDA pack needs NVIDIA compute capability 7.5 or later")
    packed = scratch / "gpu.sfld"
    restored = scratch / "gpu-restored.safetensors"
    subprocess.run([str(args.cli), "compress", "--profile", "gpu", str(source), str(packed)], check=True)
    subprocess.run([str(args.cli), "decompress", str(packed), str(restored)], check=True)
    restored_hash = digest(restored)
    if restored_hash != model["sha256"]:
        raise RuntimeError("CPU restoration of GPU-profile archive failed SHA-256")
    rows = []
    for index in range(args.iterations + 1):
        result = subprocess.run([str(args.cuda_bin), str(packed), str(source)], check=True, capture_output=True, text=True)
        with (run_dir / f'{model["id"]}-cuda.log').open("a", encoding="utf-8") as log:
            log.write(result.stdout + result.stderr)
        row = json.loads(result.stdout)
        if row["exact_match"] is not True:
            raise RuntimeError("CUDA reconstructed bytes diverged")
        rows.append({"iteration": index, **row})
    json_file(run_dir / f'{model["id"]}-cuda.json',
              {"benchmark_sha256": digest(args.cuda_bin), "source_sha256": model["sha256"],
               "cpu_restored_gpu_profile_sha256": restored_hash, "compressed_bytes": packed.stat().st_size,
               "gpu_verification": "whole output memcmp against the SHA-256-verified input", "samples": rows})
    packed.unlink()
    restored.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, help="Use a local official CLI instead of downloading the Linux release")
    parser.add_argument("--cli-sha256", help="SHA-256 of the executable supplied with --cli")
    parser.add_argument("--release-archive", type=Path, help="Use a local official archive instead of downloading")
    parser.add_argument("--checksums", type=Path, help="Official SHA256SUMS.txt for a local archive")
    parser.add_argument("--image-id", help="Docker image ID to record in the environment")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--host-spec", type=Path, help="Optional JSON identifying the physical host under virtualization")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--tools", nargs="+", choices=TOOLS, default=list(TOOLS))
    parser.add_argument("--models", nargs="+", help="Optional subset of manifest IDs")
    parser.add_argument("--cuda-bin", type=Path)
    parser.add_argument("--unbound", action="store_true", help="Explicitly allow OS scheduling where hard affinity is unavailable")
    args = parser.parse_args()
    if args.iterations < 5 or args.workers < 1 or not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id):
        parser.error("Use at least five iterations, a positive worker count and a simple run ID")
    if (args.cli is None) != (args.cli_sha256 is None):
        parser.error("Supply --cli and --cli-sha256 together when using a local executable")
    if (args.release_archive is None) != (args.checksums is None) or (args.cli and args.release_archive):
        parser.error("Supply --release-archive and --checksums together and omit --cli")
    packaged_release = args.cli is None
    if packaged_release and (platform.system() != "Linux" or platform.machine() != "x86_64"):
        parser.error("The official Linux package requires x86-64 Linux. Use Docker or supply a verified --cli.")
    with ExitStack() as resources:
        archive_hash = None
        release = None
        if packaged_release:
            release, archive_hash = prepare_release(resources, archive=args.release_archive, checksums=args.checksums)
            args.cli = release / "bin/shardfold-eval"
        else:
            args.cli = args.cli.resolve(strict=True)
        cli_hash = digest(args.cli)
        if not packaged_release and cli_hash != args.cli_sha256.lower():
            parser.error(f"ShardFold executable SHA-256 mismatch: {cli_hash}")
        version_probe = probe(str(args.cli), "--version")
        release_banner = "\n".join(version_probe.get(key, "") for key in ("stdout", "stderr")).strip()
        version_pattern = rf"^Shardfold Evaluation Binary v({re.escape(RELEASE_VERSION)})(?=\s|$)"
        match = re.search(version_pattern, release_banner, re.MULTILINE)
        # The evaluation CLI prints its version in the usage banner and exits 1.
        if version_probe.get("exit_code") not in (0, 1) or not match:
            parser.error(f"ShardFold executable version check failed: {version_probe}")
        print(f"ShardFold v{match[1]} executable: SHA-256 PASS ({cli_hash})", flush=True)
        run_benchmark(args, parser, release_banner, match[1], cli_hash, archive_hash, release)


def run_benchmark(args, parser, release_banner, release_version, cli_hash, archive_hash, release):
    args.cuda_bin = args.cuda_bin.resolve(strict=True) if args.cuda_bin else None
    args.cache = args.cache.resolve()
    args.cache.mkdir(parents=True, exist_ok=True)
    selected = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    if args.models:
        known = {model["id"] for model in selected}
        if not set(args.models) <= known:
            parser.error("Unknown model ID")
        selected = [model for model in selected if model["id"] in args.models]
    process = psutil.Process()
    cpu_ids = None
    if not args.unbound:
        if not hasattr(process, "cpu_affinity"):
            parser.error("This platform has no hard affinity API. Use --unbound and label results separately.")
        cpu_ids = select_cpus(process.cpu_affinity(), args.workers)
        if len(cpu_ids) != args.workers:
            parser.error("Insufficient CPU affinity slots. Reduce --workers to fit available cores.")
        process.cpu_affinity(cpu_ids)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    run_dir = args.results / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    metadata = environment(args, release_banner, release_version, cli_hash, archive_hash, cpu_ids)
    if release is not None:
        metadata.update(shardfold_release_commit=RELEASE_COMMIT,
                        shardfold_library_sha256=digest(release / "lib/libshardfold.so"),
                        shardfold_header_sha256=digest(release / "include/shardfold.h"))
    metadata.update(status="running", container_image_id=args.image_id,
                    harness_sha256=digest(Path(__file__)), model_manifest_sha256=digest(ROOT / "models.json"))
    json_file(run_dir / "environment.json", metadata)
    samples = []
    manifest = []
    rng = random.Random(121)
    with tempfile.TemporaryDirectory(prefix="run-", dir=args.cache) as directory:
        scratch = Path(directory)
        packed, restored = scratch / "compressed", scratch / "restored.safetensors"
        for model in selected:
            source, counts = checkpoint(model, args.cache)
            manifest.append({**model, "dtypes": counts})
            json_file(run_dir / "checkpoints.json", manifest)
            for iteration in range(args.iterations + 1):
                tools = list(dict.fromkeys(args.tools))
                rng.shuffle(tools)
                for tool in tools:
                    print(f'{model["id"]} {tool} iteration {iteration}/{args.iterations}', flush=True)
                    log = run_dir / f'{model["id"]}-{tool}.log'
                    compressed = operation(tool, "compress", source, packed, model["zipnn_dtype"], args.cli, log, args.workers)
                    decompressed = operation(tool, "decompress", packed, restored, model["zipnn_dtype"], args.cli, log, args.workers)
                    restored_hash = digest(restored)
                    if restored_hash != model["sha256"] or restored.stat().st_size != model["bytes"]:
                        raise RuntimeError(f'SHA-256 mismatch: {model["id"]}/{tool}/{iteration}')
                    samples.append({"model": model["id"], "tool": tool, "iteration": iteration,
                                    "original_bytes": model["bytes"], "compressed_bytes": packed.stat().st_size,
                                    "source_sha256": model["sha256"], "restored_sha256": restored_hash,
                                    "compress": compressed, "decompress": decompressed})
                    json_file(run_dir / "samples.json", samples)
                    packed.unlink()
                    restored.unlink()
            cuda_runs(args, metadata, run_dir, model, source, scratch)
    rows = summarize(samples)
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_file(run_dir / "summary.json", rows)
    metadata.update(status="complete", measured_combinations=len(rows))
    json_file(run_dir / "environment.json", metadata)


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "_zipnn":
        zipnn_adapter(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5], int(sys.argv[6]))
    else:
        main()
