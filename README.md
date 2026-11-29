# ShardFold benchmarks

Reproduction kit for the [official ShardFold benchmarks](https://shardfold.com/benchmarks). Both harnesses use the public Linux x86-64 v1.2.2 release by default. The three public SafeTensors checkpoints are pinned by revision, size, full-file SHA-256 and tensor dtype inventory in [models.json](models.json).

## Official results

### v1.2.2 in-memory decompression

Median ShardFold RAM-to-RAM decode throughput on an Intel Xeon E5-2680 v4 with a 12-core affinity mask.

| Checkpoint | Decode (GB/s) |
|---|---:|
| SmolLM2-135M BF16 | 6.87 |
| Qwen2.5-0.5B BF16 | 6.22 |
| Qwen3-0.6B FP8 | 5.63 |

**126/126 SHA-256 PASS** across three checkpoints and six decoder routes, with two warm-ups and five timed decodes per combination. The timed interval covers the decoder call. The harness hashes the entire restored file, including its SafeTensors header, after each decode. ShardFold verifies CRC32C while writing to a caller-allocated buffer. zstd and LZ4 also write to preallocated buffers, and ZipNN allocates its output during decode.

[Summary CSV](results/20261128-v122-xeon-linux-mem/in_memory_summary.csv) · [Individual samples](results/20261128-v122-xeon-linux-mem/in_memory_samples.json) · [Environment and component hashes](results/20261128-v122-xeon-linux-mem/environment.json)

### v1.2.2 CLI on disk

Warm-cache file-to-file medians on the same Xeon, with 12 CPU cores exposed to the tools under WSL2. Stored size is a percentage of the original file. Compression and decompression use decimal MB/s.

| Checkpoint | Codec | Stored (%) | Compress (MB/s) | Decompress (MB/s) |
|---|---|---:|---:|---:|
| SmolLM2-135M BF16 | ShardFold v1.2.2 | 66.46 | 873.18 | 491.39 |
| SmolLM2-135M BF16 | ZipNN | 66.68 | 255.65 | 380.99 |
| SmolLM2-135M BF16 | zstd -3 | 78.22 | 666.24 | 563.75 |
| SmolLM2-135M BF16 | zstd -19 | 75.74 | 9.33 | 171.24 |
| SmolLM2-135M BF16 | LZ4 -1 | 99.99 | 1036.47 | 843.35 |
| Qwen2.5-0.5B BF16 | ShardFold v1.2.2 | 66.41 | 812.84 | 393.44 |
| Qwen2.5-0.5B BF16 | ZipNN | 66.62 | 261.08 | 346.67 |
| Qwen2.5-0.5B BF16 | zstd -3 | 77.83 | 772.10 | 588.40 |
| Qwen2.5-0.5B BF16 | zstd -19 | 75.88 | 10.56 | 167.64 |
| Qwen2.5-0.5B BF16 | LZ4 -1 | 99.74 | 1069.07 | 690.67 |
| Qwen3-0.6B FP8 | ShardFold v1.2.2 | 74.25 | 705.21 | 390.00 |
| Qwen3-0.6B FP8 | ZipNN | 80.49 | 252.92 | 284.70 |
| Qwen3-0.6B FP8 | zstd -3 | 80.01 | 836.16 | 552.88 |
| Qwen3-0.6B FP8 | zstd -19 | 78.55 | 10.93 | 199.96 |
| Qwen3-0.6B FP8 | LZ4 -1 | 99.80 | 1010.77 | 194.76 |

**90/90 SHA-256 matches** across three checkpoints, five codecs, one warm-up and five timed repetitions. Timing includes file I/O through output close. Native CLI timing includes subprocess startup. ZipNN imports and setup happen before timing.

[Summary CSV](results/20261128-v122-xeon-wsl2/summary.csv) · [Individual samples](results/20261128-v122-xeon-wsl2/samples.json) · [Environment](results/20261128-v122-xeon-wsl2/environment.json) · [Per-codec logs](results/20261128-v122-xeon-wsl2/)

## Build the reproduction image

Use Docker with Linux x86-64 containers, internet access to Docker Hub, Debian, PyPI, PyTorch, Hugging Face and ShardFold, and at least 10 GiB of free Docker storage. For comparable measurements, expose 12 distinct CPU cores to Docker. For the memory run, give Docker at least 7 GiB RAM and use a cgroup v2 host or VM with swap disabled. Docker Desktop users can run the commands from a POSIX shell, such as WSL with Docker integration enabled.

Run this command from the kit directory.

```sh
docker build --platform linux/amd64 -t shardfold-bench:repro .
```

### Run v1.2.2 in memory

```sh
docker run --name shardfold-memory --platform linux/amd64 \
  --shm-size=4g --memory=7g --memory-swap=7g \
  shardfold-bench:repro python run_memory_linux.py --workers 12 \
  --cache /bench/checkpoints --results /bench/results \
  --image-id "$(docker image inspect shardfold-bench:repro --format '{{.Id}}')"
mkdir -p reproduction/v122
docker cp shardfold-memory:/bench/results/. reproduction/v122/
docker rm shardfold-memory
```

The harness fetches the Linux package and its SHA-256 manifest directly from shardfold.com. It checks the archive against the manifest before extracting or loading any code. The public archive SHA-256 is `bd175fd17bb42cf0ae0e12793c49f1fa6c620da478c8bc264f838f0293692092`. The official run recorded a differently packaged archive with the same CLI, shared library and C header hashes. The harness downloads and verifies the three public checkpoints automatically. This run uses public downloads and requires no GitHub account.

[Public Linux archive](https://shardfold.com/api/releases/shardfold-1.2.2-linux-x86_64.tar.gz) · [Public SHA-256 manifest](https://shardfold.com/api/releases/shardfold-1.2.2-SHA256SUMS.txt)

The harness selects one logical CPU per core in the allowed affinity mask. On a smaller machine, lower `--workers` to the available core count and record it when reporting results. Throughput varies with hardware, scheduling and memory bandwidth.

### Run v1.2.2 CLI on disk

The CLI harness downloads the same v1.2.2 archive and public SHA-256 manifest as the memory harness. It verifies the archive before extraction and checks the executable's version before timing. Checkpoints and temporary outputs live on Docker's filesystem.

```sh
docker run --name shardfold-cli --platform linux/amd64 \
  shardfold-bench:repro python run.py --workers 12 \
  --cache /bench/checkpoints --results /bench/results
mkdir -p reproduction/v122-cli
docker cp shardfold-cli:/bench/results/. reproduction/v122-cli/
docker rm shardfold-cli
```

Add `--models smol` for a shorter run across all five codecs.

The kit is available under the [MIT License](LICENSE). The ShardFold release and model checkpoints retain their upstream terms.
