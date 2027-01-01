"""Figure 16: compare scalar residual layouts on complete Table 2 sequences."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean
from concurrent.futures import ThreadPoolExecutor
import subprocess

import numpy as np

from common import TABLE, check, inputs, means, read, timing_stats, write
from inputs import EXPECTED
from suite import cores

ROUNDS = 50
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
    """Normalize the NeaTS stream counters to the common Figure 16 schema."""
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


WIRE_FIELDS = ("header_bits", "payload_bits", "pad_bits", "packs", "oracle_candidates",
               "tied_pages", "zero_delta_pages", "batches")
PUBLISHED = Path(__file__).resolve().parent / "figure15"


def check_sprintz(row, offset, count):
    """Validate the page-aligned V3 counters even when an input ends with a singleton."""
    pages = (count + 1023) // 1024
    searches = 0 if row["layout"] == "Original" else pages - int(count % 1024 == 1)
    check(int(row["offset"]) == offset and int(row["pages"]) == pages
          and int(row["searches"]) == searches and int(row["batches"]) == (pages + 31) // 32,
          "wrong Sprintz page, search or batch count")
    check(int(row["header_bits"]) == pages * 16 + 88 * int(row["packs"])
          and 0 <= int(row["pad_bits"]) <= 7 * pages
          and sum(int(row[k]) for k in ("header_bits", "payload_bits", "pad_bits")) == 8 * int(row["bytes"]),
          "inconsistent Sprintz page headers, padding or payload")


def aggregate_dataset(name, n, codecs, batches, wire=None):
    layout_totals = {h: dict.fromkeys(WIRE_FIELDS, 0) for h in LAYOUTS}
    totals = {(codec, layout, r): dict.fromkeys(COUNTERS, 0)
              for codec in codecs for layout in LAYOUTS for r in range(-1, ROUNDS)}
    for offset, count, rows in batches:
        pending = set(totals)
        for row in rows:
            if codecs == ("NeaTS",):
                normalize_neats(row, offset, count)
            elif codecs == ("Sprintz",):
                check_sprintz(row, offset, count)
                if int(row["round"]) == -1:
                    for field in WIRE_FIELDS:
                        layout_totals[row["layout"]][field] += int(row[field])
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
        if wire is not None and codec == "Sprintz" and r == -1:
            wire.append(dict(dataset=name, method="Fixed" if layout == "Original" else layout,
                             points=n, pages=(n+1023)//1024, bytes=t["bytes"], searches=t["searches"],
                             ratio=8*n/t["bytes"], **layout_totals[layout]))
        yield dict(dataset=name, codec=codec, layout=layout, round=r, values=n, bytes=t["bytes"],
                   ratio=8 * n / t["bytes"], encode_ns=t["encode_ns"] if r >= 0 else "",
                   decode_ns=t["decode_ns"] if r >= 0 else "", searches=t["searches"])


def measure_ranges(build, files, sizes, params, cpus, codecs, wire=None):
    """Run each aligned range on one core and reduce in input order."""
    jobs = [(name, off, count) for name, n in sizes for off, count in ranges(n)]

    def worker(i):
        cpu = cpus[i]
        prefix = [] if cpu is None else ["taskset", "-c", str(cpu)]
        result = {}
        for name, offset, count in jobs[i::len(cpus)]:
            path = files[name]
            line = None
            if codecs == ("Sprintz",):
                cmd = [build / "sprintz", "time"]
                line = f"{name} {path.name} {offset} {count}\n"
            elif codecs == ("NeaTS",):
                cap, shift = params[name]
                cmd = [build / "neats", path, name, str(offset), str(count),
                       str(cap), str(shift), str(ROUNDS)]
            else:
                cmd = [build / "compare", "time", name, path, str(offset), str(count)]
            data = subprocess.check_output(prefix + cmd, input=line, cwd=path.parent, text=True)
            result[name, offset] = list(csv.DictReader(data.splitlines()))
            print(f"{codecs[0]} {name}: [{offset}, {offset + count})", flush=True)
        return result

    by_range = {}
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        for records in pool.map(worker, range(len(cpus))):
            by_range.update(records)
    for name, n in sizes:
        batches = ((off, count, by_range[name, off]) for off, count in ranges(n))
        yield from aggregate_dataset(name, n, codecs, batches, wire)


def summarize(samples, codecs=TYPES, variation=None):
    result = []
    for dataset in TABLE:
        for codec in codecs:
            for layout in LAYOUTS:
                group = [r for r in samples if (r["dataset"], r["codec"], r["layout"]) ==
                         (dataset, codec, layout)]
                check(sorted(r["round"] for r in group) == list(range(ROUNDS)), "missing layout timing")
                n = group[0]["values"]
                method = "Fixed" if layout == "Original" else layout
                if variation is not None:
                    for op in ("encode", "decode"):
                        values = [r[op + "_ns"] / n for r in group]
                        variation.append(dict(dataset=dataset, codec=codec, method=method,
                                              operation=op, **timing_stats(values)))
                result.append(dict(dataset=dataset, codec=codec, method=method,
                                   ratio=group[0]["ratio"],
                                   encode_ns_per_point=mean(r["encode_ns"] for r in group) / n,
                                   decode_ns_per_point=mean(r["decode_ns"] for r in group) / n))
    return result


def with_other_codecs(filename, sprintz):
    """A Sprintz-only run leaves all four other published codec groups unchanged."""
    def key(r):
        return r.get("dataset"), r["codec"], r["method"], r.get("operation")

    fresh = {key(r): r for r in sprintz}
    check(len(fresh) == len(sprintz), "duplicate Sprintz summary")
    rows = read(PUBLISHED / filename)
    check(set(fresh) == {key(r) for r in rows if r["codec"] == "Sprintz"}, "incomplete Sprintz summary")
    return [fresh[key(r)] if r["codec"] == "Sprintz" else r for r in rows]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="directory containing compare, neats and sprintz")
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sprintz-only", action="store_true",
                        help="Measure Sprintz and keep the other four codecs from the published summary")
    args = parser.parse_args()
    cpus = cores(args.workers)
    out = args.out.resolve()
    build = args.build.resolve()
    binaries = ("sprintz",) if args.sprintz_only else ("compare", "neats", "sprintz")
    for binary in binaries:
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
    sizes = [(name, EXPECTED[name][0]) for name, _ in files]
    records, wire = [], []
    groups = (("Sprintz",),) if args.sprintz_only else (BASE, ("NeaTS",), ("Sprintz",))
    for codecs in groups:
        workers = cpus[:8] if codecs == ("Sprintz",) else cpus
        records.extend(measure_ranges(build, dict(files), sizes, params, workers, codecs, wire))
    samples = [row for row in records if row["round"] >= 0]
    write(out / "check.csv", [row for row in records if row["round"] < 0])
    write(out / "time.csv", samples)
    write(out / "wire_layout.csv", wire)
    variation = []
    rows = summarize(samples, ("Sprintz",) if args.sprintz_only else TYPES, variation)
    totals = means(rows, ("codec", "method"), ("ratio", "encode_ns_per_point", "decode_ns_per_point"))
    if args.sprintz_only:
        print("Using published ALP, LeCo, TS2Diff and NeaTS rows from", PUBLISHED, flush=True)
    for name, data in (("variation.csv", variation), ("per_dataset.csv", rows), ("means.csv", totals)):
        write(out / name, with_other_codecs(name, data) if args.sprintz_only else data)


if __name__ == "__main__":
    main()
