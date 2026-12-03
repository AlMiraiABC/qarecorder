#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: bash %s <pytorch-cuda|onnx|onnx-openvino|onnx-cuda> [--dev]\n' "${0##*/}"
}

if [[ $# -eq 1 && ( "$1" == '--help' || "$1" == '-h' ) ]]; then
    usage
    exit 0
fi

if [[ $# -lt 1 || $# -gt 2 ]]; then
    usage >&2
    exit 2
fi

backend=$1
case "$backend" in
    pytorch-cuda|onnx|onnx-openvino|onnx-cuda) ;;
    *) usage >&2; exit 2 ;;
esac

sync_arguments=(sync --frozen --extra "$backend")
if [[ $# -eq 2 ]]; then
    if [[ "$2" != '--dev' ]]; then
        usage >&2
        exit 2
    fi
    sync_arguments+=(--extra dev)
fi

if ! command -v uv >/dev/null 2>&1; then
    printf 'uv was not found on PATH. Install uv: https://docs.astral.sh/uv/getting-started/installation/\n' >&2
    exit 1
fi

script_directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_directory="$script_directory/../apps/server"
if [[ ! -f "$project_directory/pyproject.toml" ]]; then
    printf 'Project manifest not found in %s\n' "$project_directory" >&2
    exit 1
fi

cd -- "$project_directory"
printf 'Installing server dependencies for backend: %s\n' "$backend"
exec uv "${sync_arguments[@]}"
