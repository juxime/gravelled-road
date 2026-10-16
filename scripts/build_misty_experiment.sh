#!/usr/bin/env bash
set -euo pipefail
experiment_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace_root=$(cd -- "$experiment_root/../.." && pwd)
misty_source="$workspace_root/.deps/misty-source"
misty_venv="$workspace_root/.deps/misty-venv"
misty_commit=5ba2c31e52868ba79e34e3eb2e042e14847ab4a9
if [[ ! -d "$misty_source/.git" ]]; then
    git clone https://github.com/brianhliou/misty.git "$misty_source"
    git -C "$misty_source" checkout --detach "$misty_commit"
fi
[[ $(git -C "$misty_source" rev-parse HEAD) == "$misty_commit" ]] || {
    echo 'Misty source differs from the benchmark pin; use an isolated checkout.' >&2; exit 1;
}
if [[ ! -x "$misty_venv/bin/python" ]]; then python3.12 -m venv "$misty_venv"; fi
"$misty_venv/bin/python" -m pip install -r "$experiment_root/config/misty_requirements.txt"
"$misty_venv/bin/python" -m pip install -e "$misty_source"
# Use the experiment-local toolchain when present, otherwise an existing cargo.
if [[ -x "$workspace_root/.deps/misty-cargo/bin/cargo" ]]; then
    export CARGO_HOME="$workspace_root/.deps/misty-cargo"
    export RUSTUP_HOME="$workspace_root/.deps/misty-rustup"
    export PATH="$CARGO_HOME/bin:$PATH"
fi
command -v cargo >/dev/null || { echo 'Install a Rust toolchain first.' >&2; exit 1; }
export VIRTUAL_ENV="$misty_venv"
cp "$experiment_root/config/misty-cargo.lock" "$misty_source/fow_rust/Cargo.lock"
cd -- "$misty_source/fow_rust"
CARGO_BUILD_JOBS=2 "$misty_venv/bin/maturin" develop --release --locked
cd -- "$experiment_root"
mkdir -p build
gcc -std=c11 -O3 -shared -fPIC -D_POSIX_C_SOURCE=200809L -I. -Isrc \
    scripts/misty_native_bridge.c -lm -lpthread -o build/misty_bridge.so
export NCCL_HOME=${NCCL_HOME:-$workspace_root/.deps/nccl/nvidia/nccl}
export NVCC_ARCH=${NVCC_ARCH:-sm_89}
DARKCHESS_TRAINER_OUT=build/puffer_misty bash scripts/build_darkchess.sh cuda
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch="$NVCC_ARCH" -Xcompiler=-fopenmp \
    -Xcompiler=-Wno-narrowing --diag-suppress=2361 -DPUFFER_HEADLESS -DPUFFER_DARKCHESS \
    '-DENV_HEADER="ocean/darkchess/darkchess.h"' '-DPUFFER_ENV_NAME="darkchess"' \
    -I. -Isrc -I"$NCCL_HOME/include" -I"$CUDA_HOME/include" --fmad=false \
    scripts/benchmark_darkchess_opponent_latency.cu -L"$CUDA_HOME/lib64" -lcublas -lgomp -lm \
    -Xlinker=-rpath -Xlinker="$CUDA_HOME/lib64" -o build/benchmark_opponent_latency
FOW_REQUIRE_RUST=1 "$misty_venv/bin/python" -c 'from fow_chess import rust_health; rust_health.require(strict=True)'
