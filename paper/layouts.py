"""Figure 16: compare scalar residual layouts on matched integer pages."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import subprocess

from common import TABLE, check, inputs, means, read, write

LAYOUTS = ("Original", "Prune-Pow2", "Prune-RMQ")
TYPES = ("ALP", "LeCo", "TS2Diff")


def summarize(samples):
    result = []
    check(len(samples) == len(TABLE) * 9 * 5, "expected 450 measured rows")
    for dataset in TABLE:
        for codec in TYPES:
            for layout in LAYOUTS:
                group = [r for r in samples if (r["dataset"], r["codec"], r["layout"]) ==
                         (dataset, codec, layout)]
                check(sorted(int(r["round"]) for r in group) == list(range(5)), "missing layout timing")
                check(all(int(r["values"]) == 32768 and r["bytes"] == group[0]["bytes"] for r in group),
                      "layout byte count changed")
                result.append(dict(dataset=dataset, codec=codec, method="Fixed" if layout == "Original" else layout,
                                   ratio=8 * 32768 / int(group[0]["bytes"]),
                                   encode_ns_per_point=median(int(r["encode_ns"]) for r in group) / 32768,
                                   decode_ns_per_point=median(int(r["decode_ns"]) for r in group) / 32768))
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    files = list(inputs(args.input, TABLE))
    out.mkdir(parents=True, exist_ok=False)
    with (out / "inputs.tsv").open("x") as dst:
        for name, file in files:
            check(file.stat().st_size >= 32768 * 8, f"need 32 full pages for {name}")
            print(name, name + ".bin", sep="\t", file=dst)
    for phase in ("check", "time"):
        with (out / (phase + ".csv")).open("x") as log:
            subprocess.run([args.binary.resolve(), phase, out / "inputs.tsv"],
                           cwd=args.input, stdout=log, check=True)
    rows = summarize(read(out / "time.csv"))
    write(out / "per_dataset.csv", rows)
    write(out / "means.csv", means(rows, ("codec", "method"),
                                    ("ratio", "encode_ns_per_point", "decode_ns_per_point")))


if __name__ == "__main__":
    main()
