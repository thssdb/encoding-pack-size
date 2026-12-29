#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
b="$HARDWARE_BUILD/fl"
mkdir -p "$b"
export TMPDIR="$b"
cxx=${CXX:-clang++}
rev=916286313e0c0a43ee6f990a098b1727b36e1a76
if [[ ! -e "$b/up/CMakeLists.txt" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/cwida/FastLanes.git "$b/up"
  git -C "$b/up" sparse-checkout init --cone
  git -C "$b/up" sparse-checkout set src cmake examples flatbuffers_schemas fls_gen fsst galp
  git -C "$b/up" checkout --detach "$rev"
fi
test "$(git -C "$b/up" rev-parse HEAD)" = "$rev"
if [[ ! -f "$b/stock.a" ]]; then
  cmake -S "$b/up" -B "$b/buildmake" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -Wno-error" -DFLS_ENABLE_INSTALL=OFF
  cmake --build "$b/buildmake" --target FastLanes --parallel 2
  cp "$b/buildmake/src/libFastLanes.a" "$b/stock.a"
fi
cp "$src/hook.hpp" "$b/up/src/include/fls/prmq_hook.hpp"
python3 "$src/patch.py" "$b/up"
inc="$b/up/src/include"
opts=(-std=c++20 -O3 -DNDEBUG -DFLS_STATIC -DALP_N_VECTORS_PER_ROWGROUP=64 "-I$inc" -fno-strict-aliasing)
scalar=(-fno-vectorize -fno-slp-vectorize)
if [[ $(uname -m) == x86_64 ]]; then opts+=(-march=native); fi
# Compile the unmodified generated code a second time in a separate namespace,
# disabling both vectorization passes for the scalar experimental control.
for op in ffor unffor; do
  sed 's/namespace scalar {/namespace prmq_novec {/g' "$b/up/src/alp/src/fastlanes_gen_$op.cpp" >"$b/sc_$op.cpp"
  "$cxx" "${opts[@]}" "${scalar[@]}" -c "$b/sc_$op.cpp" -o "$b/sc_$op.o"
done
sed -e 's/::scalar {/::prmq_novec {/g' -e '/^namespace [^ ]* =/d' -e '/#ifndef /d' -e '/#define /d' -e '/#endif/d' "$inc/fls/ffor.hpp" "$inc/fls/unffor.hpp" > "$b/novec.hpp"
"$cxx" "${opts[@]}" "${scalar[@]}" -include "$b/novec.hpp" -DPRMQ_FLS=prmq_fl_scalar -DNATIVE_NS=prmq_novec -DUSE_SIMD=0 -c "$src/kernel.cpp" -o "$b/ks.o"
"$cxx" "${opts[@]}" -DPRMQ_FLS=prmq_fl_vector -DNATIVE_NS=scalar -DUSE_SIMD=1 -c "$src/kernel.cpp" -o "$b/kv.o"
"$cxx" "${opts[@]}" -c "$src/codec.cpp" -o "$b/bridge.o"
# Header additions only declare methods; none change class layouts.
# Replace the three changed compilation units in the pristine upstream archive.
for path in expression/encoding_operator expression/decoding_operator reader/rowgroup_reader; do
  out=$(basename "$path").cpp.o
  "$cxx" "${opts[@]}" -fPIC -c "$b/up/src/$path.cpp" -o "$b/$out"
done
cp "$b/stock.a" "$b/libcodec.a"
ar rcs "$b/libcodec.a" "$b/encoding_operator.cpp.o" "$b/decoding_operator.cpp.o" "$b/rowgroup_reader.cpp.o"
ar rcs "$b/libcodec.a" "$b/ks.o" "$b/kv.o" "$b/sc_ffor.o" "$b/sc_unffor.o" "$b/bridge.o"
