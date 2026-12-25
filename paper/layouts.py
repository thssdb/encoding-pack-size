"""Figure 15: compare scalar residual layouts on complete Table 2 sequences."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from itertools import islice
from pathlib import Path
from statistics import median
import subprocess

import numpy as np

from common import TABLE, check, inputs, means, write
from inputs import EXPECTED

LAYOUTS = ("Original", "Prune-Pow2", "Prune-RMQ")
BASE = ("ALP", "LeCo", "TS2Diff")
TYPES = ("Sprintz", *BASE, "NeaTS")
# Each range holds up to 512 consecutive batches of 32 pages.
CHUNK = 1024 * 32 * 512
COUNTERS = ("values", "bytes", "encode_ns", "decode_ns", "searches")


def neats_parameters(file, expected_hash):
    """Set a single width limit and shift from the entire sequence, including the tail."""
    digest = sha256()
    low, high = 2**31, -(2**31)
    with file.open("rb") as src:
        while data := src.read(8 * 1024 * 1024):
            digest.update(data)
            values = np.frombuffer(data, dtype="<i8")
            low = min(low, int(values.min()))
            high = max(high, int(values.max()))
    check(digest.hexdigest() == expected_hash, f"input mismatch: {file}")
    check(-(2**31) <= low <= high < 2**31, f"invalid integer range: {file}")
    cap = max(2, 1 + (high - low).bit_length())
    return cap, (1 << (cap - 1)) - min(0, low)


def normalize_neats(row, offset, count):
    """Normalize the experiment A stream counters to the common Figure 15 schema."""
    check(row["group"] == "A" and int(row["offset"]) == offset
          and int(row["pages"]) == (count + 1023) // 1024, "wrong NeaTS group or range")
    bits = sum(int(row[k]) for k in ("header_bits", "descriptor_bits", "payload_bits", "pad_bits"))
    check(bits == 8 * int(row["bytes"]), "inconsistent NeaTS byte count")
    check(row["layout"] in ("Fixed", *LAYOUTS[1:]), "unknown NeaTS layout")
    fixed = row["layout"] == "Fixed"
    row.update(codec="NeaTS", layout="Original" if fixed else row["layout"],
               searches=0 if fixed else int(row["nonzero"]))


def ranges(n):
    for offset in range(0, n, CHUNK):
        yield offset, min(CHUNK, n - offset)


def aggregate_dataset(name, n, codecs, batches):
    totals = {(codec, layout, r): dict.fromkeys(COUNTERS, 0)
              for codec in codecs for layout in LAYOUTS for r in range(-1, 5)}
    for offset, count, rows in batches:
        pending = set(totals)
        for row in rows:
            if codecs == ("NeaTS",):
                normalize_neats(row, offset, count)
            elif codecs == ("Sprintz",):
                pages = (count + 1023) // 1024
                check(int(row["offset"]) == offset and int(row["pages"]) == pages
                      and 0 <= int(row["searches"]) <= pages and int(row["bytes"]) >= 9 * pages,
                      f"{name} at {offset}: wrong Sprintz range or page counts")
            key = row["codec"], row["layout"], int(row["round"])
            check(key in pending, f"{name} at {offset}: unexpected or duplicate {key}")
            pending.remove(key)
            check(row["dataset"] == name and int(row["values"]) == count and int(row["bytes"]) > 0,
                  f"{name} at {offset}: invalid counts for {key}")
            if key[2] >= 0:
                check(int(row["encode_ns"]) > 0 and int(row["decode_ns"]) > 0,
                      f"{name} at {offset}: invalid timing for {key}")
            for field in COUNTERS:
                totals[key][field] += int(row[field] or 0)
        check(not pending, f"{name} at {offset}: missing measurements {pending}")

    for (codec, layout, r), t in totals.items():
        warmup = totals[codec, layout, -1]
        check(t["values"] == n and t["bytes"] == warmup["bytes"] and t["searches"] == warmup["searches"],
              f"{name} {codec} {layout}: inconsistent round totals")
        yield dict(dataset=name, codec=codec, layout=layout, round=r, values=n, bytes=t["bytes"],
                   ratio=8 * n / t["bytes"], encode_ns=t["encode_ns"] if r >= 0 else "",
                   decode_ns=t["decode_ns"] if r >= 0 else "", searches=t["searches"])


def measure(binary, name, file, params=None):
    n = EXPECTED[name][0]
    codecs = BASE if params is None else ("NeaTS",)

    def batches():
        for offset, count in ranges(n):
            if params is None:
                command = [binary, "time", name, file, str(offset), str(count)]
            else:
                cap, shift = params
                command = [binary, file, name, str(offset), str(count), str(cap), str(shift), "5"]
            data = subprocess.check_output(command, text=True)
            yield offset, count, csv.DictReader(data.splitlines())
            print(f"{binary.name} {name}: {offset + count}/{n} values", flush=True)

    yield from aggregate_dataset(name, n, codecs, batches())


def sprintz_records(path, sizes):
    """Read consecutive range records produced by one invocation of sprintz time."""
    with path.open(newline="") as src:
        rows = csv.DictReader(src)
        for name, n in sizes:
            batches = ((offset, count, islice(rows, len(LAYOUTS) * 6))
                       for offset, count in ranges(n))
            yield from aggregate_dataset(name, n, ("Sprintz",), batches)
        check(next(rows, None) is None, "unexpected trailing Sprintz records")


def measure_sprintz(binary, folder, sizes, output):
    # Input paths are relative to folder, so its absolute path may contain spaces.
    commands = "".join(f"{name} {name}.bin {offset} {count}\n"
                       for name, n in sizes for offset, count in ranges(n))
    with output.open("x") as dst:
        subprocess.run([binary, "time"], input=commands, text=True,
                       cwd=folder, stdout=dst, check=True)
    return sprintz_records(output, sizes)


def summarize(samples, codecs=TYPES):
    result = []
    for dataset in TABLE:
        for codec in codecs:
            for layout in LAYOUTS:
                group = [r for r in samples if (r["dataset"], r["codec"], r["layout"]) ==
                         (dataset, codec, layout)]
                check(sorted(r["round"] for r in group) == list(range(5)), "missing layout timing")
                n = group[0]["values"]
                result.append(dict(dataset=dataset, codec=codec, method="Fixed" if layout == "Original" else layout,
                                   ratio=group[0]["ratio"],
                                   encode_ns_per_point=median(r["encode_ns"] for r in group) / n,
                                   decode_ns_per_point=median(r["decode_ns"] for r in group) / n))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory containing compare, neats and sprintz")
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    build = args.build.resolve()
    for binary in ("compare", "neats", "sprintz"):
        check((build / binary).is_file(), f"missing executable: {build / binary}")
    files = list(inputs(args.input, TABLE))
    params = {}
    for name, file in files:
        check(file.stat().st_size == EXPECTED[name][0] * 8, f"expected complete sequence for {name}")
        params[name] = neats_parameters(file, EXPECTED[name][1])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "inputs.tsv").open("x") as dst:
        for name, file in files:
            print(name, name + ".bin", sep="\t", file=dst)
    # Run each benchmark consecutively on the complete sequences.
    records = [row for name, file in files for row in measure(build / "compare", name, file)]
    for name, file in files:
        records.extend(measure(build / "neats", name, file, params[name]))
    sizes = [(name, EXPECTED[name][0]) for name, _ in files]
    records.extend(measure_sprintz(build / "sprintz", args.input, sizes, out / "sprintz-ranges.csv"))
    samples = [row for row in records if row["round"] >= 0]
    write(out / "check.csv", [row for row in records if row["round"] < 0])
    write(out / "time.csv", samples)
    rows = summarize(samples)
    write(out / "per_dataset.csv", rows)
    write(out / "means.csv", means(rows, ("codec", "method"),
                                    ("ratio", "encode_ns_per_point", "decode_ns_per_point")))


if __name__ == "__main__":
    main()
