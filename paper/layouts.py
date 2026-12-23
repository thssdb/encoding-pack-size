"""Figure 16: compare scalar residual layouts on complete Table 2 sequences."""
from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import median
import subprocess

from common import TABLE, check, inputs, means, write
from inputs import EXPECTED

LAYOUTS = ("Original", "Prune-Pow2", "Prune-RMQ")
TYPES = ("ALP", "LeCo", "TS2Diff")
# Each process handles up to 512 complete batches, except for the final range.
CHUNK = 1024 * 32 * 512
COUNTERS = ("values", "bytes", "encode_ns", "decode_ns", "searches")


def measure(binary, name, file):
    n = EXPECTED[name][0]
    totals = {(codec, layout, r): dict.fromkeys(COUNTERS, 0)
              for codec in TYPES for layout in LAYOUTS for r in range(-1, 5)}
    for offset in range(0, n, CHUNK):
        count = min(CHUNK, n - offset)
        result = subprocess.run([binary, "time", name, file, str(offset), str(count)],
                                stdout=subprocess.PIPE, text=True, check=True)
        pending = set(totals)
        for row in csv.DictReader(result.stdout.splitlines()):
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
        print(f"{name}: {offset + count}/{n} values", flush=True)

    for (codec, layout, r), t in totals.items():
        warmup = totals[codec, layout, -1]
        check(t["values"] == n and t["bytes"] == warmup["bytes"] and t["searches"] == warmup["searches"],
              f"{name} {codec} {layout}: inconsistent round totals")
        yield dict(dataset=name, codec=codec, layout=layout, round=r, values=n, bytes=t["bytes"],
                   ratio=8 * n / t["bytes"], encode_ns=t["encode_ns"] if r >= 0 else "",
                   decode_ns=t["decode_ns"] if r >= 0 else "", searches=t["searches"])


def summarize(samples):
    result = []
    for dataset in TABLE:
        for codec in TYPES:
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
    parser.add_argument("binary", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    files = list(inputs(args.input, TABLE))
    for name, file in files:
        check(file.stat().st_size == EXPECTED[name][0] * 8, f"expected complete sequence for {name}")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "inputs.tsv").open("x") as dst:
        for name, file in files:
            print(name, name + ".bin", sep="\t", file=dst)
    records = [row for name, file in files for row in measure(args.binary.resolve(), name, file)]
    samples = [row for row in records if row["round"] >= 0]
    write(out / "check.csv", [row for row in records if row["round"] < 0])
    write(out / "time.csv", samples)
    rows = summarize(samples)
    write(out / "per_dataset.csv", rows)
    write(out / "means.csv", means(rows, ("codec", "method"),
                                    ("ratio", "encode_ns_per_point", "decode_ns_per_point")))


if __name__ == "__main__":
    main()
