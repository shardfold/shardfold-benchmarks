"""Benchmark the official v1.2.3 Linux decoders without writing restored files."""

import argparse
import csv
import ctypes as c
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack

import psutil

from run import (RELEASE_COMMIT, RELEASE_VERSION, ROOT, TOOLS, checkpoint, digest, json_file, native_versions,
                 prefetch, prepare_release, select_cpus)


SHM = Path("/dev/shm")
ITERATIONS = 5
WARMUPS = 2
MEMORY_TOOLS = ("shardfold-ram", *TOOLS)
ROUTES = {
    "shardfold-ram": "resident bytes → caller pre-allocated buffer (CRC32C)",
    "shardfold": "tmpfs pathname → caller pre-allocated buffer (CRC32C)",
    "zipnn": "resident bytes → internally allocated buffer",
    "zstd-3": "resident bytes → caller pre-allocated buffer",
    "zstd-19": "resident bytes → caller pre-allocated buffer",
    "lz4-1": "resident bytes → caller pre-allocated buffer",
}


def bind(lib, name, result, *args):
    function = getattr(lib, name)
    function.restype = result
    function.argtypes = args
    return function


def zip_codec(dtype):
    from zipnn import ZipNN

    return ZipNN(input_format="byte", method="AUTO", bytearray_dtype=dtype, threads=len(os.sched_getaffinity(0)))


def stage(tool, source, payload, dtype, cli, log):
    if tool in ("shardfold", "shardfold-ram"):
        command = [str(cli), "compress", str(source), str(payload)]
    elif tool == "zipnn":
        command = [sys.executable, __file__, "_pack_zipnn", str(source), str(payload), dtype]
    else:
        name, level = tool.split("-")
        command = [name, "-q", "-z", f"-{level}", f"-T{len(os.sched_getaffinity(0))}", str(source)]
        command += ["-o", str(payload)] if name == "zstd" else [str(payload)]
    argv = [Path(arg).name if Path(arg).is_absolute() else arg for arg in command]
    log.write(json.dumps({"phase": "stage", "argv": argv}) + "\n")
    log.flush()
    subprocess.run(command, check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log)


def decoder(tool, library, payload, size, dtype):
    if tool == "zipnn":
        codec = zip_codec(dtype)
        packed = payload.read_bytes()
        return lambda: codec.decompress(packed)

    output = bytearray(size)
    for index in range(0, size, os.sysconf("SC_PAGE_SIZE")):
        output[index] = 0
    destination = c.addressof(c.c_char.from_buffer(output))
    if tool in ("shardfold", "shardfold-ram"):
        lib = c.CDLL(str(library))
        last_error = bind(lib, "shardfold_last_error", c.c_char_p)
        dst_args = (c.c_void_p, c.c_size_t, c.POINTER(c.c_size_t))
        if tool == "shardfold-ram":
            packed = payload.read_bytes()
            argument = (c.c_char_p(packed), len(packed))
            decode = bind(lib, "shardfold_decompress_into", c.c_int32, c.c_void_p, c.c_size_t, *dst_args)
        else:
            argument = (os.fsencode(payload),)
            decode = bind(lib, "shardfold_decompress_file_into", c.c_int32, c.c_char_p, *dst_args)
            prefetch(payload)
        written = c.c_size_t()
        written_ptr = c.byref(written)

        def decode_shardfold():
            status = decode(*argument, destination, size, written_ptr)
            if status or written.value != size:
                raise RuntimeError(f"ShardFold decode failed ({status}, {written.value} bytes): {last_error()!r}")
            return output

        return decode_shardfold

    packed = payload.read_bytes()
    source = c.cast(c.c_char_p(packed), c.c_void_p)
    source_size = len(packed)
    if tool.startswith("zstd"):
        lib = c.CDLL("libzstd.so.1")
        decode = bind(lib, "ZSTD_decompress", c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t)
        error = bind(lib, "ZSTD_getErrorName", c.c_char_p, c.c_size_t)

        def decode_zstd():
            written = decode(destination, size, source, source_size)
            if written != size:
                raise RuntimeError(f"zstd decoded {written} bytes: {error(written)!r}")
            return output

        return decode_zstd

    lib = c.CDLL("liblz4.so.1")
    context = c.c_void_p()
    create = bind(lib, "LZ4F_createDecompressionContext", c.c_size_t, c.POINTER(c.c_void_p), c.c_uint)
    decode = bind(lib, "LZ4F_decompress", c.c_size_t, c.c_void_p, c.c_void_p, c.POINTER(c.c_size_t),
                  c.c_void_p, c.POINTER(c.c_size_t), c.c_void_p)
    is_error = bind(lib, "LZ4F_isError", c.c_uint, c.c_size_t)
    error = bind(lib, "LZ4F_getErrorName", c.c_char_p, c.c_size_t)
    status = create(c.byref(context), 100)  # LZ4F_VERSION
    if is_error(status):
        raise RuntimeError(error(status))

    def decode_lz4():
        read = written = 0
        while read < source_size:
            consumed = c.c_size_t(source_size - read)
            produced = c.c_size_t(size - written)
            hint = decode(context, destination + written, c.byref(produced),
                          source.value + read, c.byref(consumed), None)
            if is_error(hint):
                raise RuntimeError(error(hint))
            if consumed.value == produced.value == 0:
                raise RuntimeError("LZ4 decoder made no progress")
            read += consumed.value
            written += produced.value
        if hint or written != size:
            raise RuntimeError(f"Incomplete LZ4 decode: {written} of {size} bytes")
        return output

    return decode_lz4


def decode_worker(tool, library, payload, size, dtype, expected):
    size = int(size)
    decompress = decoder(tool, library, Path(payload), size, dtype)
    print("ready", flush=True)
    for iteration in range(ITERATIONS + WARMUPS):
        if sys.stdin.readline().strip() != "go":
            raise RuntimeError("Decode worker did not receive timing signal")
        # Reset Linux's exact process high-water mark to its current RSS before each decode.
        Path("/proc/self/clear_refs").write_text("5\n", encoding="ascii")
        cpu_start = time.process_time_ns()
        start = time.perf_counter_ns()
        restored = decompress()
        elapsed = time.perf_counter_ns() - start
        cpu_elapsed = time.process_time_ns() - cpu_start
        rss_line = next(line for line in Path("/proc/self/status").read_text().splitlines()
                        if line.startswith("VmHWM:"))
        peak_rss_bytes = int(rss_line.split()[1]) * 1024
        actual = hashlib.sha256(restored).hexdigest()
        if len(restored) != size or actual != expected:
            raise ValueError(f"{tool}, iteration {iteration}: restored SHA-256 {actual}, expected {expected}")
        del restored
        print(json.dumps({"iteration": iteration, "warmup": iteration < WARMUPS, "elapsed_ns": elapsed,
                          "seconds": elapsed / 1e9, "cpu_elapsed_ns": cpu_elapsed,
                          "peak_rss_bytes": peak_rss_bytes, "restored_sha256": actual,
                          "sha256_status": "PASS", "mb_s": size * 1e3 / elapsed,
                          "gb_s": size / elapsed}), flush=True)


def measure(model, tool, library, payload, log):
    size = model["bytes"]
    compressed = payload.stat().st_size
    command = [sys.executable, __file__, "_decode", tool, str(library), str(payload), str(size),
               model["zipnn_dtype"], model["sha256"]]
    log.write(json.dumps({"phase": "decode", "route": ROUTES[tool]}) + "\n")
    log.flush()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as worker:
        try:
            if worker.stdout.readline().strip() != "ready":
                raise RuntimeError(f"{tool} decoder did not initialize")
            process = psutil.Process(worker.pid)
            samples = []
            for _ in range(ITERATIONS + WARMUPS):
                idle_threads = process.num_threads()
                peak_threads = idle_threads
                worker.stdin.write("go\n")
                worker.stdin.flush()
                while not select.select([worker.stdout], [], [], 0.002)[0]:
                    peak_threads = max(peak_threads, process.num_threads())
                line = worker.stdout.readline()
                if not line:
                    raise RuntimeError(f"{model['id']}/{tool} worker exited before reporting the sample")
                sample = json.loads(line)
                sample.update(model=model["id"], tool=tool, route=ROUTES[tool], original_bytes=size,
                              compressed_bytes=compressed, source_sha256=model["sha256"],
                              idle_process_threads=idle_threads, sampled_peak_process_threads=peak_threads)
                samples.append(sample)
                log.write(json.dumps(sample, ensure_ascii=False) + "\n")
            if worker.wait() != 0:
                raise RuntimeError(f"{model['id']}/{tool} worker failed")
            return samples
        finally:
            if worker.poll() is None:
                worker.terminate()


def summarize(group, workers):
    samples = [sample for sample in group if not sample["warmup"]]
    first = samples[0]
    row = {key: first[key] for key in ("model", "tool", "route", "original_bytes", "compressed_bytes",
                                       "source_sha256", "restored_sha256", "sha256_status")}
    tool = row["tool"]
    row.update(iterations=len(samples), stored_percent=100 * row["compressed_bytes"] / row["original_bytes"],
               decode_thread_policy={"shardfold": f"{workers} CPU ceiling, release decoder",
                                     "shardfold-ram": f"{workers} CPU ceiling, release decoder",
                                     "zipnn": f"{workers} configured workers",
                                     "zstd-3": "1 (native single frame)", "zstd-19": "1 (native single frame)",
                                     "lz4-1": "1 (native frame decoder)"}[tool],
               observed_peak_process_threads=max(s["sampled_peak_process_threads"] for s in samples),
               observed_idle_process_threads_min=min(s["idle_process_threads"] for s in samples),
               peak_rss_bytes=max(s["peak_rss_bytes"] for s in samples),
               median_cpu_equivalents=statistics.median(s["cpu_elapsed_ns"] / s["elapsed_ns"] for s in samples))
    for metric in ("seconds", "mb_s", "gb_s"):
        values = [sample[metric] for sample in samples]
        row.update({f"median_{metric}": statistics.median(values), f"min_{metric}": min(values),
                    f"max_{metric}": max(values)})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--release", type=Path, help="Optional pre-extracted official Linux release")
    parser.add_argument("--release-archive", type=Path, help="Use a local official archive instead of downloading")
    parser.add_argument("--checksums", type=Path, help="Official SHA256SUMS.txt for a local archive")
    parser.add_argument("--results", type=Path, required=True, help="Output directory for this run")
    parser.add_argument("--image-id", help="Docker image ID to record in the environment")
    parser.add_argument("--workers", type=int, default=12, help="Number of distinct CPU cores")
    args = parser.parse_args()

    if (args.release_archive is None) != (args.checksums is None) or (args.release and args.release_archive is None):
        parser.error("Supply --release-archive and --checksums together when using local release files")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("The official Linux x86-64 package requires x86-64 Linux")
    if args.workers < 1:
        parser.error("--workers must be positive")
    cpus = select_cpus(sorted(os.sched_getaffinity(0)), args.workers)
    if len(cpus) != args.workers:
        parser.error("Insufficient distinct CPU cores in the affinity mask. Adjust the mask or reduce --workers.")
    mount = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE,OPTIONS", "-T", str(SHM)], text=True).strip()
    if not mount.startswith("tmpfs ") or shutil.disk_usage(SHM).free < 4 * 1024**3:
        parser.error("/dev/shm must be tmpfs with at least 4 GiB free")
    swap_limit = Path("/sys/fs/cgroup/memory.swap.max")
    swap_used = Path("/sys/fs/cgroup/memory.swap.current")
    if psutil.swap_memory().total and (not swap_limit.is_file() or swap_limit.read_text().strip() != "0"
                                       or swap_used.read_text().strip() != "0"):
        parser.error("Swap must be disabled for the benchmark container")
    with ExitStack() as resources:
        release, release_sha256 = prepare_release(resources, args.release, args.release_archive, args.checksums)
        run_benchmark(args, cpus, mount, swap_limit, swap_used, release, release_sha256)


def run_benchmark(args, cpus, mount, swap_limit, swap_used, release, release_sha256):
    os.sched_setaffinity(0, cpus)
    os.environ["RAYON_NUM_THREADS"] = str(len(cpus))
    cli = release / "bin/shardfold-eval"
    library = release / "lib/libshardfold.so"
    lib = c.CDLL(str(library))
    native_version = bind(lib, "shardfold_version", c.c_char_p)().decode()
    if native_version != RELEASE_VERSION or version("zipnn") != "0.5.4":
        raise RuntimeError(f"ShardFold v{RELEASE_VERSION} and ZipNN 0.5.4 are required")

    packages = {name: version(name) for name in ("zipnn", "torch", "numpy", "safetensors", "psutil", "zstandard", "lz4")}
    libraries = {"libzstd.so.1": bind(c.CDLL("libzstd.so.1"), "ZSTD_versionString", c.c_char_p)().decode(),
                 "liblz4.so.1": bind(c.CDLL("liblz4.so.1"), "LZ4_versionString", c.c_char_p)().decode()}
    environment = {
        "status": "running", "container_image_id": args.image_id, "os": platform.platform(),
        "os_release": platform.freedesktop_os_release(), "python": sys.version, "ram_bytes": psutil.virtual_memory().total,
        "host_swap_bytes": psutil.swap_memory().total,
        "container_swap_max": swap_limit.read_text().strip() if swap_limit.is_file() else None,
        "container_swap_current": swap_used.read_text().strip() if swap_used.is_file() else None,
        "cpu_model": next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                          if line.startswith("model name")),
        "packages": packages, "native_libraries": libraries, "payload_preparation_cli_versions": native_versions(TOOLS),
        "shardfold_version": native_version, "shardfold_archive_sha256": release_sha256,
        "shardfold_release_commit": RELEASE_COMMIT, "harness_sha256": digest(Path(__file__)),
        "shared_harness_sha256": digest(ROOT / "run.py"), "model_manifest_sha256": digest(ROOT / "models.json"),
        "shardfold_cli_sha256": digest(cli), "shardfold_library_sha256": digest(library),
        "shardfold_header_sha256": digest(release / "include/shardfold.h"),
        "protocol": {"cpu_affinity": cpus, "rayon_num_threads": len(cpus), "shm_mount": mount,
                     "iterations": ITERATIONS, "warmups": WARMUPS, "seed": 121, "routes": ROUTES,
                     "thread_observation": "Process thread count sampled every ~2 ms from go through post-decode verification. Includes idle threads and can miss short-lived threads. CPU equivalents are process CPU time divided by decode wall time.",
                     "peak_rss": "Linux VmHWM reset before each decode and read before SHA-256. Includes resident input copies, preallocated output and process runtime. tmpfs backing pages are not attributed to RSS unless mapped.",
                     "payloads": "Encoded once per combination outside timing with the prior run's options. Only one encoded payload at a time in /dev/shm.",
                     "hash": "SHA-256 over the entire restored buffer, after every decode including the warmup",
                     "scope": "Decompression calls only. No subprocess startup, compressed staging, file output or hashing is timed.",
                     "units": "Decimal MB and GB"},
    }
    args.results.mkdir(parents=True, exist_ok=True)
    env_path = args.results / "environment.json"
    if any(args.results.iterdir()):
        raise ValueError("Output directory must be empty")
    json_file(env_path, environment)
    samples = []
    rows = []
    randomizer = random.Random(121)
    extensions = dict(zip(MEMORY_TOOLS, ("sfld", "sfld", "znn", "zst", "zst", "lz4")))
    models = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    args.cache.mkdir(parents=True, exist_ok=True)
    verified_models = [(model, checkpoint(model, args.cache)[0]) for model in models]
    for model, source in verified_models:
        tools = list(MEMORY_TOOLS)
        randomizer.shuffle(tools)
        for tool in tools:
            print(f"{model['id']} / {tool}: staging and decoding", flush=True)
            with tempfile.TemporaryDirectory(dir=SHM, prefix="shardfold-") as scratch:
                payload = Path(scratch) / f"{model['id']}.{extensions[tool]}"
                with (args.results / f"{model['id']}-{tool}.log").open("w", encoding="utf-8") as log:
                    stage(tool, source, payload, model["zipnn_dtype"], cli, log)
                    group = measure(model, tool, library, payload, log)
            samples.extend(group)
            row = summarize(group, len(cpus))
            rows.append(row)
            print(f"{row['median_mb_s']:.1f} MB/s, SHA-256 PASS", flush=True)
            json_file(args.results / "in_memory_samples.json", samples)
    rows.sort(key=lambda row: ([model["id"] for model in models].index(row["model"]), MEMORY_TOOLS.index(row["tool"])))
    with (args.results / "in_memory_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    environment.update(status="complete", checkpoints=models, measured_combinations=len(rows))
    json_file(env_path, environment)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_pack_zipnn"]:
        source, payload, dtype = sys.argv[2:]
        Path(payload).write_bytes(zip_codec(dtype).compress(Path(source).read_bytes()))
    elif sys.argv[1:2] == ["_decode"]:
        decode_worker(*sys.argv[2:])
    else:
        main()
