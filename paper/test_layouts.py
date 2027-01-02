"""Check the Figure 16 Sprintz and NeaTS adapters on boundary pages and small known streams."""
from argparse import ArgumentParser
import csv
import hashlib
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


def sprintz_reference(page, layout):
    """Independently assemble a V3 page and enumerate every allowed residual count."""
    mask = (1 << 64) - 1
    if len(page) == 1:
        return struct.pack(">HHBQ", 3, 0, 0, page[0] & mask)
    codes = [2 * abs(b - a) - int(b > a) for a, b in zip(page, page[1:])]
    n = len(codes)

    def cost(size):
        packs = (codes[i:i+size] for i in range(0, n, size))
        return sum(88 + len(part) * max(part).bit_length() for part in packs)

    if layout == "Original":
        size = 8
    else:
        candidates = range(1, n + 1) if layout == "Prune-RMQ" else [1 << k for k in range(n.bit_length())]
        size = min(candidates, key=cost)
    bits, wire = 16, 3
    for left in range(0, n, size):
        part = codes[left:left+size]
        width = max(part).bit_length()
        wire = (wire << 88) + (len(part) << 72) + (width << 64) + (page[left] & mask)
        bits += 88 + len(part) * width
        for code in part:
            wire = (wire << width) + code
    return (wire << (-bits % 8)).to_bytes((bits + 7) // 8, "big")


def check_sprintz_page(binary, path, name, offset, n):
    command = f"{name} {path.name} {offset} {n}\n"
    output = subprocess.check_output([binary, "audit"], text=True, input=command, cwd=path.parent,
                                     stderr=subprocess.PIPE)
    with path.open("rb") as src:
        src.seek(8 * offset)
        values = struct.unpack(f"<{n}q", src.read(8 * n))
    rows = list(csv.DictReader(output.splitlines()))
    check([r["layout"] for r in rows] == ["Original", *LAYOUTS[1:]], f"{name}: missing layout")
    for row in rows:
        expected = b"".join(sprintz_reference(values[i:i+PAGE], row["layout"]) for i in range(0, n, PAGE))
        check(row["verified_wire_sha256"] == hashlib.sha256(expected).hexdigest(),
              f"{name}: different Sprintz bytes for {row['layout']}")
        pages = (n + PAGE - 1) // PAGE
        searches = 0 if row["layout"] == "Original" else pages - int(n % PAGE == 1)
        check((row["dataset"], row["codec"], row["round"]) == (name, "Sprintz", "-1")
              and int(row["offset"]) == offset and int(row["values"]) == n and int(row["pages"]) == pages
              and int(row["bytes"]) == len(expected) and int(row["searches"]) == searches,
              f"{name} at {offset}: inconsistent Sprintz counters for {row['layout']}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory containing the layout binaries")
    parser.add_argument("input", type=Path, help="directory containing the ten Table 2 binaries")
    parser.add_argument("--sprintz-only", action="store_true", help="Test Sprintz without building NeaTS")
    parser.add_argument("--datasets", nargs="+", choices=TABLE, default=TABLE)
    args = parser.parse_args()
    check(len(set(args.datasets)) == len(args.datasets), "duplicate dataset")
    binary = (args.build / "neats").resolve()
    sprintz = (args.build / "sprintz").resolve()
    for name, path in inputs(args.input, args.datasets):
        n = EXPECTED[name][0]
        check(path.stat().st_size == n * 8, f"{name}: expected the complete sequence")
        cap, shift = neats_parameters(path, EXPECTED[name][1])
        last = (n - 1) // PAGE * PAGE
        for offset in (0, last):
            count = min(PAGE, n - offset)
            if not args.sprintz_only:
                check_page(binary, path, name, offset, count, cap, shift)
                log = subprocess.check_output([binary.parent / "compare", "audit", name, path,
                                               str(offset), str(count)], text=True)
                rows = list(csv.DictReader(log.splitlines()))
                wanted = {(codec, layout) for codec in ("ALP", "LeCo", "TS2Diff")
                          for layout in ("Original", "Prune-Pow2", "Prune-RMQ")}
                check(len(rows) == 9 and {(r["codec"], r["layout"]) for r in rows} == wanted
                      and all(int(r["values"]) == count and int(r["bytes"]) > 0 and r["round"] == "-1"
                              for r in rows), f"{name}: incomplete codec preflight")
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
        for i, (values, expected) in enumerate(() if args.sprintz_only else samples):
            path.write_bytes(struct.pack(f"<{len(values)}q", *values))
            name = f"sample{i}"
            sizes = check_page(binary, path, name, 0, len(values), 9, 256 - min(0, min(values)))
            check(sizes == expected, f"{name}: expected {expected} bytes, got {sizes}")
        sprintz_samples = ([0] * PAGE, [3], [-1, 2], [1] * 4, [-2**31, 2**31 - 1] * 512,
                          [3, -4, 2, 6, 1, 0, -1, 1], list(range(257)), [1000] * 1023 + [-123],
                          list(range(1025)), [9] * 2048 + [1, -1, 0], [5, 6, 5], [-1] * 1023)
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
    print(f"Passed Sprintz on {2 * len(args.datasets)} boundary pages, {len(sprintz_samples)} synthetic "
          "sequences and two timed input ranges.")
    if not args.sprintz_only:
        print(f"Passed ALP, LeCo, TS2Diff and NeaTS on {2 * len(args.datasets)} boundary pages. "
              f"Passed {len(samples)} synthetic NeaTS sequences.")


if __name__ == "__main__":
    main()
