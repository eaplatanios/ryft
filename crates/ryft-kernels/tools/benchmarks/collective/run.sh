#!/usr/bin/env bash
# Collect two independent process orders and, optionally, one trace per backend.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && "$2" != "--profile" ) ]]; then
    echo "Usage: bash run.sh NEW_DIRECTORY [--profile]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
output=$1
mkdir -- "$output"
cuda=${CUDA_HOME:?Set CUDA_HOME to the CUDA 13 toolkit directory}
nccl=${NCCL_ROOT:?Set NCCL_ROOT to the NCCL directory containing include and lib}
blas=${CUBLAS_ROOT:-$cuda}
compiler=${CXX:-g++}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=8 XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_enable_command_buffer=

"$compiler" --version > "$output/compiler.txt"
timeout 600 "$compiler" -std=c++17 -fPIC -O3 -shared -Wall -Wextra "$here/gather.cpp" -o "$output/libgather.so" \
    -I"$cuda/include" -I"$nccl/include" -I"$blas/include" \
    -L"$nccl/lib" -L"$blas/lib64" -L"$blas/lib" -L"$cuda/lib64" \
    -Wl,-rpath,"$nccl/lib:$blas/lib64:$blas/lib:$cuda/lib64" \
    -l:libnccl.so.2 -l:libcublas.so.13 -l:libcudart.so.13

xla=(python3 "$here/compare.py" xla)
native=(python3 "$here/compare.py" native --library "$output/libgather.so")
timeout 600 "${xla[@]}" "$output/xla.json"
timeout 600 "${native[@]}" "$output/native.json"
timeout 600 "${native[@]}" "$output/native-reverse.json" --reverse
timeout 600 "${xla[@]}" "$output/xla-reverse.json" --reverse

if [[ $# -eq 2 ]]; then
    nsys --version > "$output/nsys.txt"
    profile=(timeout 600 nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite)
    "${profile[@]}" -o "$output/trace-xla" "${xla[@]}" "$output/trace-xla.json" --samples 6 --profile
    "${profile[@]}" -o "$output/trace-native" "${native[@]}" "$output/trace-native.json" --samples 6 --profile
fi
python3 "$here/summarize.py" "$output" "${@:2}" | tee "$output/summary.json"
