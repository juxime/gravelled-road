#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p build
mode=${1:-all}
case "$mode" in cpu|cuda|all) ;; *) echo 'Usage: scripts/build_darkchess.sh [cpu|cuda|all]' >&2; exit 2 ;; esac
if [[ "$mode" != cuda ]]; then
    "${CC:-gcc}" -std=c11 -O3 -Wall -Wextra -Wno-unused-function -D_POSIX_C_SOURCE=200809L \
        -DPUFFER_HEADLESS -Isrc -Iocean/darkchess \
        ocean/darkchess/arena.c -lm -o build/darkchess_bot
    # Static, baseline x86-64 executable for the arena's isolated CPU runner.
    # It needs neither CUDA nor pip nor a compiler inside the submission.
    "${CC:-gcc}" -std=c11 -O3 -static -D_POSIX_C_SOURCE=200809L \
        ocean/darkchess/arena.c -lm -o build/darkchess_bot_static
    "${CC:-gcc}" -std=c11 -O3 -DPUFFER_HEADLESS -D_POSIX_C_SOURCE=200809L -fopenmp \
        -I. -Isrc scripts/evaluate_darkchess_league.c -lm -o build/evaluate_darkchess_league
fi
if [[ "$mode" == cpu ]]; then exit 0; fi
cuda_root=${CUDA_HOME:-/usr/local/cuda}
nccl_root=${NCCL_HOME:-}
if [[ -z "$nccl_root" ]]; then
    for candidate in /usr /usr/local/cuda .deps/nccl/nvidia/nccl; do
        if [[ -f "$candidate/include/nccl.h" ]]; then nccl_root=$candidate; break; fi
    done
fi
if [[ -z "$nccl_root" ]]; then
    nccl_root=$(python3 -c 'import nvidia.nccl; print(next(iter(nvidia.nccl.__path__)))' 2>/dev/null || true)
fi
if [[ ! -f "$nccl_root/include/nccl.h" ]]; then
    echo 'Set NCCL_HOME to an NCCL installation (include/nccl.h and lib/libnccl.so.2).' >&2
    echo 'Alternatively: uv pip install --target .deps/nccl nvidia-nccl-cu12' >&2
    exit 1
fi
nccl_lib=$nccl_root/lib
if [[ -d "$nccl_root/lib64" ]]; then nccl_lib=$nccl_root/lib64; fi
if [[ "$nccl_root" == /usr ]]; then nccl_lib=/usr/lib/x86_64-linux-gnu; fi
nccl_lib=$(realpath "$nccl_lib")
cuda_flags=(-std=c++17 -O3 -arch="${NVCC_ARCH:-sm_90}"
    -ccbin="${CXX:-g++}" -Xcompiler=-fopenmp -Xcompiler=-Wno-narrowing --diag-suppress=2361
    -DPUFFER_HEADLESS -DPUFFER_DARKCHESS
    '-DENV_HEADER="ocean/darkchess/darkchess.h"' '-DPUFFER_ENV_NAME="darkchess"'
    -I. -Isrc -I"$nccl_root/include" -I"$cuda_root/include")
link_flags=(-L"$nccl_lib" -l:libnccl.so.2
    -L"$cuda_root/lib64" -L"$cuda_root/lib64/stubs"
    -lcublas -lcusolver -lcurand -lnvidia-ml -lgomp -lpthread -lm
    -Xlinker=-rpath -Xlinker="$nccl_lib"
    -Xlinker=-rpath -Xlinker="$cuda_root/lib64")
"$cuda_root/bin/nvcc" "${cuda_flags[@]}" --fmad=false scripts/evaluate_darkchess_gpu.cu \
    -L"$cuda_root/lib64" -lcublas -lgomp -lm \
    -Xlinker=-rpath -Xlinker="$cuda_root/lib64" -o "${DARKCHESS_EVAL_OUT:-build/evaluate_darkchess_gpu}"
"$cuda_root/bin/nvcc" "${cuda_flags[@]}" -DPUFFERLIB_BUILD_MAIN src/pufferl.cu \
    "${link_flags[@]}" -o "${DARKCHESS_TRAINER_OUT:-build/puffer_darkchess}"
"$cuda_root/bin/nvcc" "${cuda_flags[@]}" tests/test_darkchess_cuda.cu \
    "${link_flags[@]}" -o "${DARKCHESS_CUDA_TEST_OUT:-build/test_darkchess_cuda}"
"$cuda_root/bin/nvcc" "${cuda_flags[@]}" -DPRECISION_FLOAT tests/test_board_reconstruction_cuda.cu \
    "${link_flags[@]}" -o build/test_board_reconstruction_cuda
"$cuda_root/bin/nvcc" "${cuda_flags[@]}" -DPRECISION_FLOAT tests/test_live_branching_cuda.cu \
    "${link_flags[@]}" -o build/test_live_branching_cuda
echo "Built ${DARKCHESS_TRAINER_OUT:-build/puffer_darkchess} (PufferLib CUDA trainer)."
