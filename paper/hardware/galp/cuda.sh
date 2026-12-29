#!/usr/bin/env bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
b="$HARDWARE_BUILD/galp"
root="$b/src-tree"
test -f "$root/src/alp/prmq_galp.hpp" || bash "$here/build.sh"
cp "$here/prmq_gpu.cuh" "$root/src/flsgpu/prmq_gpu.cuh"
"${NVCC:-nvcc}" --std=c++17 -arch=sm_80 --expt-relaxed-constexpr -O3 -lineinfo -ccbin "${CUDA_CXX:-g++}" -I"$root" -I"$root/src" -I"$here" -c "$here/cuda_decode.cu" -o "$b/codec_cuda.o"
