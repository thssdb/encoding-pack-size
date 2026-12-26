"""Check the Figure 15 Sprintz and NeaTS adapters on boundary pages and small known streams."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

from common import TABLE, check, inputs
from inputs import EXPECTED
from layouts import ROUNDS, measure_ranges, neats_parameters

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


def sprintz_sizes(values):
    # Enumerate every pack size directly to obtain byte counts independently of the C++ selector.
    widths = [(values[0] - min(values)).bit_length()]
    for previous, current in zip(values, values[1:]):
        delta = current - previous
        code = 2 * delta if delta >= 0 else -2 * delta - 1
        widths.append(code.bit_length())
    bits = max(widths)
    if not bits:
        return (9, 9, 9), 0
    n = len(values)

    def packed(s):
        cost = 10
        for i in range(0, n, s):
            group = widths[i:i + s]
            cost += bits.bit_length() + len(group) * max(group)
        return 9 + (cost + 7) // 8

    fixed = 9 + (n * bits + 7) // 8
    pow2 = min(packed(1 << i) for i in range(n.bit_length()))
    return (fixed, pow2, min(packed(s) for s in range(1, n + 1))), 1


def check_sprintz_page(binary, path, name, offset, n):
    command = f"{name} {path.name} {offset} {n}\n"
    output = subprocess.check_output([binary, "audit"], text=True, input=command, cwd=path.parent,
                                     stderr=subprocess.PIPE)
    with path.open("rb") as src:
        src.seek(8 * offset)
        values = struct.unpack(f"<{n}q", src.read(8 * n))
    expected, nonzero = sprintz_sizes(values)
    rows = list(csv.DictReader(output.splitlines()))
    check([r["layout"] for r in rows] == ["Original", *LAYOUTS[1:]], f"{name}: missing layout")
    for row, size in zip(rows, expected):
        searches = 0 if row["layout"] == "Original" else nonzero
        check((row["dataset"], row["codec"], row["round"]) == (name, "Sprintz", "-1")
              and int(row["offset"]) == offset and int(row["values"]) == n and int(row["pages"]) == 1
              and int(row["bytes"]) == size and int(row["searches"]) == searches,
              f"{name} at {offset}: inconsistent Sprintz counters for {row['layout']}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory containing the neats and sprintz binaries")
    parser.add_argument("input", type=Path, help="directory containing the ten Table 2 binaries")
    args = parser.parse_args()
    binary = (args.build / "neats").resolve()
    sprintz = (args.build / "sprintz").resolve()
    for name, path in inputs(args.input, TABLE):
        n = EXPECTED[name][0]
        check(path.stat().st_size == n * 8, f"{name}: expected the complete sequence")
        cap, shift = neats_parameters(path, EXPECTED[name][1])
        last = (n - 1) // PAGE * PAGE
        for offset in (0, last):
            count = min(PAGE, n - offset)
            check_page(binary, path, name, offset, count, cap, shift)
            check_sprintz_page(sprintz, path, name, offset, count)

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
        sprintz_samples = ([0] * PAGE, [3], [-1, 2], [1] * 4, [-2**31, 2**31 - 1] * 512,
                          [3, -4, 2, 6, 1, 0, -1, 1], list(range(257)), [1000] * 1023 + [-123])
        for i, values in enumerate(sprintz_samples):
            path.write_bytes(struct.pack(f"<{len(values)}q", *values))
            check_sprintz_page(sprintz, path, f"sample{i}", 0, len(values))

        # Exercise two complete ranges, including a partial final page.
        sizes = [("full", PAGE), ("tail", PAGE + 7)]
        for name, count in sizes:
            (Path(tmp) / (name + ".bin")).write_bytes(struct.pack(f"<{count}q", *range(count)))
        files = {name: Path(tmp) / (name + ".bin") for name, _ in sizes}
        timed = list(measure_ranges(sprintz.parent, files, sizes, {}, [None], ("Sprintz",)))
        check(len(timed) == 2 * 3 * (1 + ROUNDS), "expected checked warmup and 50 rounds per layout")
    print(f"Passed both adapters on {2 * len(TABLE)} boundary pages. Passed {len(samples)} NeaTS "
          f"and {len(sprintz_samples)} Sprintz synthetic sequences and the serial Sprintz timing test.")


if __name__ == "__main__":
    main()
