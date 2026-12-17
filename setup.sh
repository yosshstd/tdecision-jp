#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=e2dd959dea2a65f86019e6e99ad0c593d58eded1
cuda=${CUDA:-ON}
if [[ "$cuda" == ON ]] && ! command -v nvcc >/dev/null; then
    echo 'CUDA toolkit (nvcc) is required. See README or use CUDA=OFF for CPU builds.' >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    "${PYTHON:-python3}" -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.txt
ll=vendor/llama.cpp
if [[ ! -d "$ll/.git" ]]; then
    git init -q "$ll"
fi
if ! git -C "$ll" rev-parse --verify -q HEAD >/dev/null; then
    git -C "$ll" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$rev"
    git -C "$ll" checkout --detach "$rev"
fi
if [[ "$(git -C "$ll" rev-parse HEAD)" != "$rev" ]]; then
    echo 'vendor/llama.cpp has a different revision, use a fresh checkout' >&2
    exit 1
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA="$cuda" \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-86}"
cmake --build build --target jp --parallel "${JOBS:-2}"
.venv/bin/python -m unittest -v
