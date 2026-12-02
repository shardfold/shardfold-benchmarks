# ShardFold benchmarks

Reproduction kit for the ShardFold v1.2.3 benchmarks on an Intel Xeon E5-2680 v4 under Docker/WSL2, with one hardware thread on each of 12 physical cores. The three SafeTensors checkpoints are pinned by revision, byte count, full-file SHA-256 and tensor dtype inventory. [Checkpoint manifest](models.json)

ShardFold v1.2.3 reduced checkpoint size by about 33.6% for BF16 and 25.8% for FP8, with 6.7–7.9 GB/s in-memory decompression and 100% SHA-256 PASS.

## Quick Start (2-Minute Smoke Test)

Start Docker in Linux container mode. Quick mode downloads the 257 MiB SmolLM2-135M checkpoint on the first run and performs one SHA-256-verified decode per codec route. Allow about two minutes with a ready image and a fast connection. Initial image downloads, local builds and slower connections can take longer.

### Linux / macOS (Bash)

```bash
git clone --config core.autocrlf=false https://github.com/shardfold/shardfold-benchmarks.git
cd shardfold-benchmarks
./repro.sh --quick
```

### Windows (PowerShell 5.1+ or 7+)

```powershell
git clone --config core.autocrlf=false https://github.com/shardfold/shardfold-benchmarks.git
cd shardfold-benchmarks
.\repro.ps1 -Quick
```

If Windows blocks script execution, run `powershell -ExecutionPolicy Bypass -File .\repro.ps1 -Quick`.

The wrappers use the `linux/amd64` image tagged `v1.2.3` and build locally if the registry pull fails. Use `--build-local` or `-BuildLocal` to force a local build. Quick mode is the default. Its table and CSV are saved under `reproduction/quick/<run-id>/`. The named Docker volume `shardfold-hf-cache` keeps verified checkpoints between runs. If `HF_TOKEN` is set in your shell environment, the wrappers pass it through to the container.

## In-Memory Decompression (Cold-Start / Model Loading)

During model loading, the inference runtime needs decoded weights in memory before it can use them. This benchmark measures the decoder call with compressed bytes already resident and includes a ShardFold tmpfs input route. Storage reads, GPU transfers and runtime initialization can add to end-to-end cold-start time.

### SmolLM2-135M (BF16)

| Codec / input route | Stored (%) | Median decode (GB/s) | SHA-256 |
| --- | ---: | ---: | --- |
| **ShardFold v1.2.3 (RAM)** | **66.46** | **7.82** | **PASS** |
| **ShardFold v1.2.3 (tmpfs)** | **66.46** | **6.46** | **PASS** |
| ZipNN | 66.68 | 6.44 | PASS |
| zstd -3 | 78.22 | 0.87 | PASS |
| zstd -19 | 75.74 | 0.24 | PASS |
| LZ4 -1 | 99.99 | 2.70 | PASS |

### Qwen2.5-0.5B (BF16)

| Codec / input route | Stored (%) | Median decode (GB/s) | SHA-256 |
| --- | ---: | ---: | --- |
| **ShardFold v1.2.3 (RAM)** | **66.41** | **6.72** | **PASS** |
| **ShardFold v1.2.3 (tmpfs)** | **66.41** | **5.54** | **PASS** |
| ZipNN | 66.62 | 5.73 | PASS |
| zstd -3 | 77.83 | 0.89 | PASS |
| zstd -19 | 75.88 | 0.26 | PASS |
| LZ4 -1 | 99.74 | 2.67 | PASS |

### Qwen3-0.6B (FP8)

| Codec / input route | Stored (%) | Median decode (GB/s) | SHA-256 |
| --- | ---: | ---: | --- |
| **ShardFold v1.2.3 (RAM)** | **74.25** | **7.91** | **PASS** |
| **ShardFold v1.2.3 (tmpfs)** | **74.25** | **6.45** | **PASS** |
| ZipNN | 80.49 | 4.93 | PASS |
| zstd -3 | 80.01 | 0.91 | PASS |
| zstd -19 | 78.55 | 0.33 | PASS |
| LZ4 -1 | 99.80 | 2.64 | PASS |

**126/126 exact SHA-256 matches** across three checkpoints and six decoder routes, with two warm-ups and five timed decodes per combination. The harness hashes the full restored buffer, including the SafeTensors header, after each decode. ShardFold verifies CRC32C while writing to a caller-allocated buffer. zstd and LZ4 also write to preallocated buffers. ZipNN allocates its output during decode.

[Summary CSV](results/20261130-v123-xeon-linux-mem/in_memory_summary.csv) · [Individual samples](results/20261130-v123-xeon-linux-mem/in_memory_samples.json) · [Environment and component hashes](results/20261130-v123-xeon-linux-mem/environment.json) · [Per-codec logs](results/20261130-v123-xeon-linux-mem/)

## v1.2.3 CLI on disk (File-to-File)

Warm-cache file-to-file medians on the same 12-core affinity mask. Stored size is a percentage of the original file. Throughput uses decimal MB/s.

### SmolLM2-135M (BF16)

| Codec | Stored (%) | Median compress (MB/s) | Median decompress (MB/s) |
| --- | ---: | ---: | ---: |
| **ShardFold v1.2.3** | **66.46** | **852.68** | **1133.65** |
| ZipNN | 66.68 | 443.23 | 705.88 |
| zstd -3 | 78.22 | 768.30 | 544.28 |
| zstd -19 | 75.74 | 9.27 | 167.49 |
| LZ4 -1 | 99.99 | 1140.29 | 1089.83 |

### Qwen2.5-0.5B (BF16)

| Codec | Stored (%) | Median compress (MB/s) | Median decompress (MB/s) |
| --- | ---: | ---: | ---: |
| **ShardFold v1.2.3** | **66.41** | **855.90** | **805.50** |
| ZipNN | 66.62 | 301.16 | 338.74 |
| zstd -3 | 77.83 | 898.57 | 572.48 |
| zstd -19 | 75.88 | 10.47 | 175.95 |
| LZ4 -1 | 99.74 | 1086.73 | 311.75 |

### Qwen3-0.6B (FP8)

| Codec | Stored (%) | Median compress (MB/s) | Median decompress (MB/s) |
| --- | ---: | ---: | ---: |
| **ShardFold v1.2.3** | **74.25** | **779.45** | **772.08** |
| ZipNN | 80.49 | 219.21 | 282.00 |
| zstd -3 | 80.01 | 916.75 | 573.32 |
| zstd -19 | 78.55 | 11.82 | 200.39 |
| LZ4 -1 | 99.80 | 1125.13 | 547.56 |

LZ4 -1 stores about 99.8% of the original bytes across these checkpoints, yielding negligible size savings.

**90/90 exact SHA-256 matches** across three checkpoints, five codecs, one warm-up and five timed repetitions. Timing includes file I/O through output close. Native CLI timings include subprocess startup. ZipNN imports and setup occur before timing. The CLI run resumed after an I/O failure when the Windows host ran out of disk space. The final results retain all 70 verified pairs from before the interruption and add the 20 remaining timed pairs in the original order after Docker restarted.

[Summary CSV](results/20261130-v123-xeon-wsl2/summary.csv) · [Individual samples](results/20261130-v123-xeon-wsl2/samples.json) · [Environment and component hashes](results/20261130-v123-xeon-wsl2/environment.json) · [Per-codec logs](results/20261130-v123-xeon-wsl2/)

## Full Official Reproduction (v1.2.3 Audit)

The published run used 12 distinct CPU cores and Linux x86-64. Allow at least 10 GiB of free Docker storage and 7 GiB of RAM for the container. The memory harness requires 4 GiB of free tmpfs at `/dev/shm` and disabled container swap. Full mode downloads about 2.2 GiB of checkpoints across all three models on an empty cache.

### Linux / macOS (Bash)


Reproduce the full in-memory decompression audit.

```bash
./repro.sh --full-memory
```

Reproduce the full file-to-file CLI audit.

```bash
./repro.sh --full-cli
```

### Windows (PowerShell)


Reproduce the full in-memory decompression audit.

```powershell
.\repro.ps1 -FullMemory
```

Reproduce the full file-to-file CLI audit.

```powershell
.\repro.ps1 -FullCli
```

The wrappers download the release assets to `release/` and verify the archive against `SHA256SUMS.txt` and the pinned v1.2.3 archive digest before starting the container. Results are written under `reproduction/full-memory/<run-id>/` or `reproduction/full-cli/<run-id>/`. The wrappers select up to 12 distinct cores for full runs and up to four for quick runs. Use `--workers N` or `-Workers N` to override and report the resulting affinity when comparing throughput.

<details>
<summary>Manual Docker commands (Bash)</summary>

Run these commands from the repository root. Use a fresh output directory for each run. The optional `-e HF_TOKEN` forwards the environment variable by name. The container checks the release archive against the checksum manifest and the pinned digest before prefetching.

Adjust `--workers 12` to fit the distinct CPU cores available on your machine.

```bash
set -e
base=https://shardfold.com/api/releases
mkdir -p release reproduction
out=$(mktemp -d "$PWD/reproduction/manual-memory.XXXXXX")
curl -fL "$base/shardfold-1.2.3-SHA256SUMS.txt" -o release/SHA256SUMS.txt
curl -fL "$base/shardfold-1.2.3-linux-x86_64.tar.gz" -o release/shardfold-1.2.3-linux-x86_64.tar.gz
docker build --load --platform linux/amd64 -t shardfold-bench:repro .
image_id=$(docker image inspect shardfold-bench:repro --format '{{.Id}}')
docker run --rm --init --platform linux/amd64 --memory=7g --memory-swap=7g --shm-size=4g \
  -e HF_TOKEN \
  --mount type=volume,source=shardfold-hf-cache,target=/bench/checkpoints \
  --mount "type=bind,source=$PWD/release,target=/release,readonly" \
  --mount "type=bind,source=$out,target=/bench/results" \
  "$image_id" python repro_container.py full-memory --workers 12 --image-id "$image_id"
```

</details>

<details>
<summary>Manual Docker commands (PowerShell)</summary>

Adjust `--workers 12` to fit the distinct CPU cores available on your machine.

```powershell
$ErrorActionPreference = 'Stop'
$base = 'https://shardfold.com/api/releases'
$release = Join-Path $PWD 'release'
$out = Join-Path $PWD ('reproduction/manual-memory-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $release, $out | Out-Null
Invoke-WebRequest -UseBasicParsing "$base/shardfold-1.2.3-SHA256SUMS.txt" -OutFile (Join-Path $release 'SHA256SUMS.txt')
Invoke-WebRequest -UseBasicParsing "$base/shardfold-1.2.3-linux-x86_64.tar.gz" -OutFile (Join-Path $release 'shardfold-1.2.3-linux-x86_64.tar.gz')
docker build --load --platform linux/amd64 -t shardfold-bench:repro .
if ($LASTEXITCODE -ne 0) { throw 'Docker build failed' }
$imageId = docker image inspect shardfold-bench:repro --format '{{.Id}}'
if ($LASTEXITCODE -ne 0) { throw 'Docker image inspect failed' }
docker run --rm --init --platform linux/amd64 --memory=7g --memory-swap=7g --shm-size=4g `
  -e HF_TOKEN `
  --mount type=volume,source=shardfold-hf-cache,target=/bench/checkpoints `
  --mount "type=bind,source=$release,target=/release,readonly" `
  --mount "type=bind,source=$out,target=/bench/results" `
  $imageId python repro_container.py full-memory --workers 12 --image-id $imageId
if ($LASTEXITCODE -ne 0) { throw 'Reproduction failed' }
```

</details>

For the on-disk CLI audit, replace `full-memory` with `full-cli`. The container prefetches the pinned models and then invokes `run_memory_linux.py` or `run.py` with its full protocol and the verified release.

### Audit Integrity

`run_memory_linux.py`, `run.py`, `models.json`, `benchmark.Dockerfile` and all tracked files in `results/` remain **byte-for-byte identical** in Git to the annotated `v1.2.3-audit-baseline` tag.

The v1.2.3 Linux x86-64 release references commit `2d439782bfe9ab0b415c0ab53deeba987fcd33eb`. Its archive SHA-256 is `44e15e7399eb769b74a1e346718ee533f700f9d4a61eee8a4851af8402d72ad0`. [ShardFold v1.2.3 release](https://github.com/shardfold/shardfold/releases/tag/v1.2.3)

The published environment files record the SHA-256 of the LF-encoded public `models.json`. The original measurement logs used the same manifest with CRLF line endings. The checkpoint revisions, sizes, and SHA-256 digests are identical. The recorded harness hashes refer to the scripts used for the measurements.

<details>
<summary>Verify the audit baseline (Bash)</summary>

The script checks the Git diff and SHA-256 of every tracked audit file. It applies checkout filters to the baseline to account for line endings in existing Windows checkouts.

```bash
git diff --exit-code v1.2.3-audit-baseline -- run_memory_linux.py run.py models.json benchmark.Dockerfile results/
(
  set -euo pipefail
  while IFS= read -r -d '' path; do
    expected=$(git cat-file --filters --path="$path" "v1.2.3-audit-baseline:$path" | sha256sum)
    actual=$(sha256sum < "$path")
    if [ "$actual" != "$expected" ]; then
      printf 'SHA-256 mismatch: %s\n' "$path" >&2
      exit 1
    fi
    printf '%s  %s\n' "${actual%% *}" "$path"
  done < <(git ls-tree -r -z --name-only v1.2.3-audit-baseline -- run_memory_linux.py run.py models.json benchmark.Dockerfile results/)
)
```

</details>

The kit is available under the MIT License. The ShardFold release and checkpoints retain their upstream terms. [MIT License](LICENSE)
