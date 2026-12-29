#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    echo 'Usage: bash build.sh BUILD_DIR fl|sc|galp|all' >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
export HARDWARE_BUILD=$(cd "$1" && pwd)
b="$HARDWARE_BUILD"
export CXX=${CXX:-clang++} CC=${CC:-clang}
opt=(-std=c++17 -O3 -march=native -fno-strict-aliasing "-I$src")
novec=(-fno-vectorize -fno-slp-vectorize)
case "$2" in
    fl|sc|galp) codecs=("$2");;
    all) codecs=(fl sc galp);;
    *) echo "Unknown codec: $2" >&2; exit 2;;
esac
for codec in "${codecs[@]}"; do
    bash "$src/$codec/build.sh"
    case "$codec" in
        fl)
            flflags=(-std=c++20 -O3 -march=native -fno-strict-aliasing -DFLS_STATIC
                     -DALP_N_VECTORS_PER_ROWGROUP=64 -DNDEBUG "-I$b/fl/up/src/include" "-I$src/operators")
            "$CXX" "${flflags[@]}" "${novec[@]}" -include "$b/fl/novec.hpp" -DPRMQ_FLS=extended_scalar \
                -DNATIVE_NS=prmq_novec -DUSE_SIMD=0 -DDECODER_NAME=p0_scalar_decode \
                -c "$src/operators/fl_kernel.cpp" -o "$b/fl/extended_scalar.o"
            "$CXX" "${flflags[@]}" -DPRMQ_FLS=extended_vector -DNATIVE_NS=scalar -DUSE_SIMD=1 \
                -DDECODER_NAME=p0_vector_decode -c "$src/operators/fl_kernel.cpp" -o "$b/fl/extended_vector.o"
            python3 "$src/operators/integrate.py" "$b/fl/up/src/expression/decoding_operator.cpp" "$b/fl/decoding.cpp"
            "$CXX" "${flflags[@]}" -fPIC -c "$b/fl/decoding.cpp" -o "$b/fl/decoder.o"
            "$CXX" "${flflags[@]}" "${novec[@]}" -c "$src/operators/fl_decode.cpp" -o "$b/fl/decode.o"
            "$CXX" "${opt[@]}" -std=c++20 "${novec[@]}" -c "$src/operators/short.cpp" -o "$b/fl/short.o"
            "$CXX" "${opt[@]}" "${novec[@]}" -c "$src/search.cpp" -o "$b/fl/select.o"
            "$CXX" "${flflags[@]}" -DHARDWARE_TAIL -c "$src/fl/codec.cpp" -o "$b/fl/tail.o"
            for part in full tail; do
                tail=(); if [[ $part == tail ]]; then tail=("$b/fl/tail.o"); fi
                "$CXX" "${opt[@]}" "$src/runner.cpp" -DFL_PATH "$src/operators/dispatch.cpp" \
                    ${tail[@]+"${tail[@]}"} "$b/fl/decoder.o" "$b/fl/decode.o" "$b/fl/short.o" \
                    "$b/fl/extended_scalar.o" "$b/fl/extended_vector.o" "$b/fl/libcodec.a" "$b/fl/select.o" -pthread -ldl -o "$b/fl_$part"
            done;;
        sc)
            "$CXX" "${opt[@]}" "${novec[@]}" -Dprmq_select=selected_search \
                -c "$src/operators/search.cpp" -o "$b/sc/search.o"
            "$CXX" "${opt[@]}" "${novec[@]}" -Dprmq_select=v2_select -Dprmq_trace=previous_trace \
                -Dprmq_scalar_search=previous_scalar_search -c "$src/operators/previous_search.cpp" -o "$b/sc/previous.o"
            "$CC" -O3 -march=native -fno-strict-aliasing -DHARDWARE_TAIL -c "$src/sc/dispatch.c" -o "$b/sc/tail.o"
            for part in full tail; do
                tail=(); if [[ $part == tail ]]; then tail=("$b/sc/tail.o"); fi
                "$CXX" "${opt[@]}" "$src/runner.cpp" "$src/operators/dispatch.cpp" ${tail[@]+"${tail[@]}"} \
                    "$b/sc/libcodec.a" "$b/sc/search.o" "$b/sc/previous.o" -o "$b/sc_$part"
            done;;
        galp)
            cuda=${CUDA_HOME:-/usr/local/cuda}
            export NVCC=${NVCC:-"$cuda/bin/nvcc"}
            bash "$src/galp/cuda.sh"
            "$CXX" "${opt[@]}" "${novec[@]}" -c "$src/search.cpp" -o "$b/galp/select.o"
            "$NVCC" --std=c++17 -arch=sm_80 --expt-relaxed-constexpr -O3 -lineinfo -DHARDWARE_TAIL \
                -ccbin "${CUDA_CXX:-g++}" "-I$b/galp/src-tree" "-I$b/galp/src-tree/src" "-I$src/galp" \
                -c "$src/galp/cuda_decode.cu" -o "$b/galp/tail_cuda.o"
            for part in full tail; do
                wrappers=("$b/galp/codec_cuda.o")
                if [[ $part == tail ]]; then wrappers=("$b/galp/tail0.o" "$b/galp/tail1.o" "$b/galp/tail_cuda.o"); fi
                "$CXX" "${opt[@]}" -DGALP "$src/runner.cpp" "${wrappers[@]}" "$b/galp/libcodec.a" \
                    "$b/galp/select.o" "-L$cuda/lib64" "-Wl,-rpath,$cuda/lib64" -lcudart -o "$b/galp_$part"
            done;;
    esac
done
