# ShardFold benchmarks

Reproduction kit for the ShardFold v1.2.3 benchmarks on an Intel Xeon E5-2680 v4 under Docker/WSL2, with one hardware thread on each of 12 physical cores. The three SafeTensors checkpoints are pinned by revision, byte count, full-file SHA-256 and tensor dtype inventory. [Checkpoint manifest](models.json)

## In-Memory Decompression (Cold-Start / Model Loading)

During model loading, the inference runtime needs decoded weights in memory before it can use them. This benchmark measures the decoder call with compressed bytes already resident and includes a ShardFold tmpfs input route. Storage reads, GPU transfers and runtime initialization can add to end-to-end cold-start time.

| Checkpoint | Codec / input route | Stored (%) | Median decode (GB/s) | SHA-256 |
|---|---|---:|---:|---|
| SmolLM2-135M BF16 | ShardFold v1.2.3 (RAM) | 66.46 | 7.82 | PASS |
| SmolLM2-135M BF16 | ShardFold v1.2.3 (tmpfs) | 66.46 | 6.46 | PASS |
| SmolLM2-135M BF16 | ZipNN | 66.68 | 6.44 | PASS |
| SmolLM2-135M BF16 | zstd -3 | 78.22 | 0.87 | PASS |
| SmolLM2-135M BF16 | zstd -19 | 75.74 | 0.24 | PASS |
| SmolLM2-135M BF16 | LZ4 -1 | 99.99 | 2.70 | PASS |
| Qwen2.5-0.5B BF16 | ShardFold v1.2.3 (RAM) | 66.41 | 6.72 | PASS |
| Qwen2.5-0.5B BF16 | ShardFold v1.2.3 (tmpfs) | 66.41 | 5.54 | PASS |
| Qwen2.5-0.5B BF16 | ZipNN | 66.62 | 5.73 | PASS |
| Qwen2.5-0.5B BF16 | zstd -3 | 77.83 | 0.89 | PASS |
| Qwen2.5-0.5B BF16 | zstd -19 | 75.88 | 0.26 | PASS |
| Qwen2.5-0.5B BF16 | LZ4 -1 | 99.74 | 2.67 | PASS |
| Qwen3-0.6B FP8 | ShardFold v1.2.3 (RAM) | 74.25 | 7.91 | PASS |
| Qwen3-0.6B FP8 | ShardFold v1.2.3 (tmpfs) | 74.25 | 6.45 | PASS |
| Qwen3-0.6B FP8 | ZipNN | 80.49 | 4.93 | PASS |
| Qwen3-0.6B FP8 | zstd -3 | 80.01 | 0.91 | PASS |
| Qwen3-0.6B FP8 | zstd -19 | 78.55 | 0.33 | PASS |
| Qwen3-0.6B FP8 | LZ4 -1 | 99.80 | 2.64 | PASS |

**126/126 exact SHA-256 matches** across three checkpoints and six decoder routes, with two warm-ups and five timed decodes per combination. The harness hashes the full restored buffer, including the SafeTensors header, after each decode. ShardFold verifies CRC32C while writing to a caller-allocated buffer. zstd and LZ4 also write to preallocated buffers. ZipNN allocates its output during decode.

[Summary CSV](results/20261130-v123-xeon-linux-mem/in_memory_summary.csv) · [Individual samples](results/20261130-v123-xeon-linux-mem/in_memory_samples.json) · [Environment and component hashes](results/20261130-v123-xeon-linux-mem/environment.json) · [Per-codec logs](results/20261130-v123-xeon-linux-mem/)

## v1.2.3 CLI on disk (File-to-File)

Warm-cache file-to-file medians on the same 12-core affinity mask. Stored size is a percentage of the original file. Throughput uses decimal MB/s.

| Checkpoint | Codec | Stored (%) | Median compress (MB/s) | Median decompress (MB/s) |
|---|---|---:|---:|---:|
| SmolLM2-135M BF16 | ShardFold v1.2.3 | 66.46 | 852.68 | 1133.65 |
| SmolLM2-135M BF16 | ZipNN | 66.68 | 443.23 | 705.88 |
| SmolLM2-135M BF16 | zstd -3 | 78.22 | 768.30 | 544.28 |
| SmolLM2-135M BF16 | zstd -19 | 75.74 | 9.27 | 167.49 |
| SmolLM2-135M BF16 | LZ4 -1 | 99.99 | 1140.29 | 1089.83 |
| Qwen2.5-0.5B BF16 | ShardFold v1.2.3 | 66.41 | 855.90 | 805.50 |
| Qwen2.5-0.5B BF16 | ZipNN | 66.62 | 301.16 | 338.74 |
| Qwen2.5-0.5B BF16 | zstd -3 | 77.83 | 898.57 | 572.48 |
| Qwen2.5-0.5B BF16 | zstd -19 | 75.88 | 10.47 | 175.95 |
| Qwen2.5-0.5B BF16 | LZ4 -1 | 99.74 | 1086.73 | 311.75 |
| Qwen3-0.6B FP8 | ShardFold v1.2.3 | 74.25 | 779.45 | 772.08 |
| Qwen3-0.6B FP8 | ZipNN | 80.49 | 219.21 | 282.00 |
| Qwen3-0.6B FP8 | zstd -3 | 80.01 | 916.75 | 573.32 |
| Qwen3-0.6B FP8 | zstd -19 | 78.55 | 11.82 | 200.39 |
| Qwen3-0.6B FP8 | LZ4 -1 | 99.80 | 1125.13 | 547.56 |

LZ4 -1 stores about 99.8% of the original bytes across these checkpoints, yielding negligible size savings.

**90/90 exact SHA-256 matches** across three checkpoints, five codecs, one warm-up and five timed repetitions. Timing includes file I/O through output close. Native CLI timings include subprocess startup. ZipNN imports and setup occur before timing. The CLI run resumed after an I/O failure when the Windows host ran out of disk space. The final results retain all 70 verified pairs from before the interruption and add the 20 remaining timed pairs in the original order after Docker restarted.

[Summary CSV](results/20261130-v123-xeon-wsl2/summary.csv) · [Individual samples](results/20261130-v123-xeon-wsl2/samples.json) · [Environment and component hashes](results/20261130-v123-xeon-wsl2/environment.json) · [Per-codec logs](results/20261130-v123-xeon-wsl2/)

## Reproduce the results

Use Linux x86-64 containers, 12 distinct CPU cores and at least 10 GiB of free Docker storage. Allow 7 GiB of container RAM and disable container swap on a cgroup v2 host or VM. The memory run needs 4 GiB of tmpfs at /dev/shm. The build uses Docker Hub, Debian, PyPI and PyTorch. The harness downloads and verifies the pinned checkpoints from Hugging Face on first use.

Obtain the official Linux x86-64 archive and `SHA256SUMS.txt` from the public v1.2.3 release (tag commit `2d439782bfe9ab0b415c0ab53deeba987fcd33eb`). Place both in a directory named `release` beside this README. Both harnesses check the archive against the manifest and the pinned SHA-256 `44e15e7399eb769b74a1e346718ee533f700f9d4a61eee8a4851af8402d72ad0`. [ShardFold v1.2.3 release](https://github.com/shardfold/shardfold/releases/tag/v1.2.3)

The published environment files record the SHA-256 of the LF-encoded public `models.json`. The original measurement logs used the same manifest with CRLF line endings. The checkpoint revisions, sizes, and SHA-256 digests are identical. The recorded harness hashes refer to the scripts used for the measurements.

```sh
docker build --platform linux/amd64 -t shardfold-bench:repro .
image_id="$(docker image inspect shardfold-bench:repro --format '{{.Id}}')"

docker run --name shardfold-memory --platform linux/amd64 \
  --shm-size=4g --memory=7g --memory-swap=7g \
  --mount "type=bind,source=$PWD/release,target=/release,readonly" \
  shardfold-bench:repro python run_memory_linux.py --workers 12 \
  --cache /bench/checkpoints --results /bench/results --image-id "$image_id" \
  --release-archive /release/shardfold-1.2.3-linux-x86_64.tar.gz \
  --checksums /release/SHA256SUMS.txt

mkdir -p reproduction/v123-memory
docker cp shardfold-memory:/bench/results/. reproduction/v123-memory/
docker rm shardfold-memory

docker run --name shardfold-cli --platform linux/amd64 \
  --memory=7g --memory-swap=7g \
  --mount "type=bind,source=$PWD/release,target=/release,readonly" \
  shardfold-bench:repro python run.py --workers 12 \
  --cache /bench/checkpoints --results /bench/results --image-id "$image_id" \
  --release-archive /release/shardfold-1.2.3-linux-x86_64.tar.gz \
  --checksums /release/SHA256SUMS.txt

mkdir -p reproduction/v123-cli
docker cp shardfold-cli:/bench/results/. reproduction/v123-cli/
docker rm shardfold-cli
```

The harness selects one logical CPU per core from the available affinity mask. On a smaller machine, reduce `--workers` and report the resulting affinity. Throughput varies with hardware, scheduling and memory bandwidth.

The kit is available under the MIT License. The ShardFold release and checkpoints retain their upstream terms. [MIT License](LICENSE)
