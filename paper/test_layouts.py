"""Check the Figure 16 NeaTS adapter on boundary pages and small known streams."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from common import TABLE, check, inputs
from inputs import EXPECTED
from layouts import neats_parameters

LAYOUTS = ("Fixed", "Prune-Pow2", "Prune-RMQ")
PAGE = 1024


def check_page(binary, path, name, offset, size, cap, shift):
    text = subprocess.check_output(
        [binary, path, name, str(offset), str(size), str(cap), str(shift), "0"], text=True)
    rows = list(csv.DictReader(text.splitlines()))
    where = f"{name} at {offset}"
    check(tuple(r["layout"] for r in rows) == LAYOUTS, f"{where}: missing layout")
    check(len({r["segments"] for r in rows}) == 1, f"{where}: segment counts differ")
    for row in rows:
        check((row["dataset"], row["group"], row["round"]) == (name, "A", "-1")
              and int(row["offset"]) == offset and int(row["values"]) == size
              and int(row["pages"]) == 1, f"{where}: wrong input range or round")
        bits = sum(int(row[k]) for k in ("header_bits", "descriptor_bits", "payload_bits", "pad_bits"))
        check(bits == 8 * int(row["bytes"]) and bits > 0, f"{where}: invalid byte accounting")
    return tuple(int(row["bytes"]) for row in rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory containing the neats binary")
    parser.add_argument("input", type=Path, help="directory containing the ten Table 2 binaries")
    args = parser.parse_args()
    binary = (args.build / "neats").resolve()
    for name, path in inputs(args.input, TABLE):
        n = EXPECTED[name][0]
        check(path.stat().st_size == n * 8, f"{name}: expected the complete sequence")
        cap, shift = neats_parameters(path, EXPECTED[name][1])
        last = (n - 1) // PAGE * PAGE
        for offset in (0, last):
            check_page(binary, path, name, offset, min(PAGE, n - offset), cap, shift)

    # Stream sizes include the page and model headers. The first four fit exactly in one model.
    samples = (
        ([0] * PAGE, (27, 27, 27)),
        (list(range(7)), (27, 27, 27)),
        ([4], (27, 27, 27)),
        ([-2, 1], (27, 27, 27)),
        ([(-1)**i * (i % 7) for i in range(PAGE)], (539, 541, 541)),
        ([0] * 995 + [1, 1, 1, 100, 0, 0, 0, 1], (51, 52, 52)),
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.bin"
        for i, (values, expected) in enumerate(samples):
            path.write_bytes(struct.pack(f"<{len(values)}q", *values))
            name = f"sample{i}"
            sizes = check_page(binary, path, name, 0, len(values), 9, 256 - min(0, min(values)))
            check(sizes == expected, f"{name}: expected {expected} bytes, got {sizes}")
    print(f"Passed all three layouts on {2 * len(TABLE)} boundary pages and {len(samples)} synthetic sequences.")


if __name__ == "__main__":
    main()
