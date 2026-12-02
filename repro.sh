#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo 'Usage: ./repro.sh [--quick | --full-memory | --full-cli] [--workers N] [--build-local]'
}

mode=
build_local=false
workers=()
while (( $# )); do
  case $1 in
    --quick|--full-memory|--full-cli)
      if [[ -n $mode ]]; then usage >&2; exit 2; fi
      mode=${1#--}
      shift
      ;;
    --workers)
      if [[ ! ${2:-} =~ ^[1-9][0-9]*$ ]]; then usage >&2; exit 2; fi
      workers=(--workers "$2")
      shift 2
      ;;
    --build-local) build_local=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done
mode=${mode:-quick}
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
docker info --format '{{.OSType}}/{{.Architecture}}' >/dev/null

archive=shardfold-1.2.3-linux-x86_64.tar.gz
base=https://shardfold.com/api/releases
expected=44e15e7399eb769b74a1e346718ee533f700f9d4a61eee8a4851af8402d72ad0

download() (
  set -e
  local url=$1 target=$2 part
  [[ ! -f $target ]] || return 0
  part=$(mktemp "$target.XXXXXX.part")
  trap 'rm -f -- "$part"' EXIT
  echo "Downloading $(basename -- "$target")"
  curl --fail --location --show-error --progress-bar --retry 3 --connect-timeout 20 --output "$part" "$url"
  mv -f -- "$part" "$target"
)

mkdir -p release
download "$base/shardfold-1.2.3-SHA256SUMS.txt" release/SHA256SUMS.txt
download "$base/$archive" "release/$archive"
if command -v sha256sum >/dev/null; then
  actual=$(sha256sum < "release/$archive")
else
  actual=$(shasum -a 256 < "release/$archive")
fi
actual=${actual%% *}
listed=$(awk -v name="$archive" '$2 == name || $2 == "*" name {print tolower($1)}' release/SHA256SUMS.txt)
if [[ $actual != "$expected" || $listed != "$expected" ]]; then
  echo 'Release SHA-256 mismatch. Check both files in ./release/ before retrying.' >&2
  exit 1
fi
echo "$archive: SHA-256 PASS ($actual)"

image=ghcr.io/shardfold/shardfold-benchmarks:v1.2.3
if "$build_local" || ! docker pull --platform linux/amd64 "$image"; then
  if ! "$build_local"; then echo 'Registry pull failed. Building locally.'; fi
  image=shardfold-bench:repro
  docker build --load --platform linux/amd64 -t "$image" .
fi
image_id=$(docker image inspect "$image" --format '{{.Id}}')

mkdir -p "reproduction/$mode"
run_dir=$(mktemp -d "$PWD/reproduction/$mode/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
resources=(--shm-size=512m)
if [[ $mode != quick ]]; then
  resources=(--memory=7g --memory-swap=7g --shm-size=4g)
fi
token=()
if [[ -n ${HF_TOKEN:-} ]]; then
  export HF_TOKEN
  token=(-e HF_TOKEN)
fi
echo "Results: $run_dir"
# The + form also supports Bash 3.2 on macOS with nounset and empty arrays.
docker run --rm --init --platform linux/amd64 --label org.shardfold.reproduction=true \
  "${resources[@]}" ${token[@]+"${token[@]}"} \
  --mount "type=volume,source=shardfold-hf-cache,target=/bench/checkpoints" \
  --mount "type=bind,source=$PWD/release,target=/release,readonly" \
  --mount "type=bind,source=$run_dir,target=/bench/results" \
  "$image_id" python repro_container.py "$mode" --image-id "$image_id" ${workers[@]+"${workers[@]}"}
