#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
b="$HARDWARE_BUILD/galp"
mkdir -p "$b"
b=$(cd "$b" && pwd)
sha=a14ccdeff22da89e43c2f9cf56677baf16e6394f
if [[ ! -e "$b/upstream" ]]; then git clone --depth 1 https://github.com/cwida/FastLanesGpu-Damon2025 "$b/upstream"; fi
git -C "$b/upstream" cat-file -e "$sha^{commit}" || git -C "$b/upstream" fetch --depth 1 origin "$sha"
mkdir -p "$b/src-tree"
git -C "$b/upstream" archive "$sha" src | tar -xf - -C "$b/src-tree"
root="$b/src-tree"
python3 "$here/adapt.py" "$root"
cp "$here/prmq_galp.hpp" "$root/src/alp/"
CXX=${CXX:-clang++}
host=(-std=c++17 -O3 -fno-strict-aliasing -ffp-contract=off -DGALP_HOST_ONLY -include "$here/prefix.hpp" -include algorithm -include iterator -include type_traits -include string -include tuple -I"$here")
[[ "$(uname -m)" == arm64 ]] && host+=(-mcpu=native) || host+=(-march=native)
for simd in 0 1; do
    tree="$root"
    flags=("${host[@]}" -DGALP_SIMD="$simd" -DGALP_ENCODE=galp_encode"$simd" -DGALP_DECODE=galp_decode"$simd")
    if [[ "$simd" == 0 ]]; then
        tree="$b/scalar-tree"
        mkdir -p "$tree"
        cp -R "$root/src" "$tree/"
        python3 - "$tree" <<'PY'
import re,sys
from pathlib import Path
for p in (Path(sys.argv[1])/'src').rglob('*'):
    if p.suffix not in ('.hpp','.cu','.cpp','.cuh'): continue
    t=p.read_text()
    t=re.sub(r'(?m)^\s*#pragma clang loop vectorize[^\n]*','',t)
    p.write_text(t)
PY
        if "$CXX" --version | grep -qi clang; then flags+=(-fno-vectorize -fno-slp-vectorize); else flags+=(-fno-tree-vectorize); fi
    fi
    flags+=(-I"$tree/src" -Dalp=galp_alp_"$simd" -Dfls=galp_fls_"$simd" -Dgenerated=galp_gen_"$simd" -Dflsgpu=galp_flsgpu_"$simd" -Dgalp_frame=galp_frame_"$simd")
    for pair in "ffor,src/fls/ffor.cpp" "falp,src/alp/falp.cpp" "bind,src/alp/alp-bindings.cu"; do
        obj=${pair%%,*}; file=${pair#*,}
        "$CXX" "${flags[@]}" -x c++ -c "$tree/$file" -o "$b/$obj$simd.o"
    done
    "$CXX" "${flags[@]}" -c "$here/host.cpp" -o "$b/host$simd.o"
    "$CXX" "${flags[@]}" -DHARDWARE_TAIL -c "$here/host.cpp" -o "$b/tail$simd.o"
done
"$CXX" -std=c++17 -O3 -c "$here/dispatch.cpp" -o "$b/dispatch.o"
ar rcs "$b/libcodec.a" "$b"/{ffor,falp,bind,host}{0,1}.o "$b/dispatch.o"
