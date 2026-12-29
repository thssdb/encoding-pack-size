#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work="$HARDWARE_BUILD/sc"
revision=d5301778fe5045ca8099252de5a6ed8016a287df
mkdir -p "$work"
if [[ ! -d "$work/repo/.git" ]]; then
    git clone --no-checkout https://github.com/fast-pack/simdcomp.git "$work/repo"
    git -C "$work/repo" checkout --detach "$revision"
fi
cd "$work/repo"
[[ "$(git rev-parse HEAD)" == "$revision" ]]
if git apply --unidiff-zero --check "$here/prune-rmq.patch" 2>/dev/null; then
    git apply --unidiff-zero "$here/prune-rmq.patch"
else
    git apply --unidiff-zero --reverse --check "$here/prune-rmq.patch"
fi
cc=${CC:-cc}
if [[ "$(uname -m)" == arm64 || "$(uname -m)" == aarch64 ]]; then arch=-mcpu=native; else arch=-march=native; fi
if "$cc" --version | grep -qi clang; then scalar=(-fno-vectorize -fno-slp-vectorize); else scalar=(-fno-tree-vectorize -fno-tree-slp-vectorize); fi
common=(-std=c11 -O3 "$arch" -fno-strict-aliasing -Iinclude -DSIMDCOMP_EXAMPLE_CODEC)
if [[ "${SC_SANITIZE:-0}" == 1 ]]; then common+=(-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all); fi
sources=(src/simdcomputil.c src/simdbitpacking.c example/example.c)
for file in "${sources[@]}"; do
    "$cc" "${common[@]}" -c "$file" -o "$work/neon_$(basename "$file").o"
done
# Create two independent symbol sets for the two backends in one executable.
if [[ "$(uname -s)" == Darwin ]]; then sym=(nm -gU); drop_prefix=1; else sym=(nm -g --defined-only); drop_prefix=0; fi
"${sym[@]}" "$work"/neon_*.o | awk -v drop_prefix="$drop_prefix" '$2 == "T" {if (drop_prefix) sub(/^_/,"",$3); print "#define " $3 " scalar_" $3}' > "$work/prefix.h"
for file in "${sources[@]}"; do
    "$cc" "${common[@]}" "${scalar[@]}" -DSIMDCOMP_SCALAR_BACKEND -include "$work/prefix.h" \
        -c "$file" -o "$work/scalar_$(basename "$file").o"
done
"$cc" "${common[@]}" -c "$here/dispatch.c" -o "$work/dispatch.o"
ar rcs "$work/libcodec.a" "$work"/{neon_,scalar_}*.o "$work/dispatch.o"
echo "$work/libcodec.a"
