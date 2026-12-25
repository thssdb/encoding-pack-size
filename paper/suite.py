"""In-memory experiments: distributions, capacity sweep and search-only ablation."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import struct
import subprocess
import tempfile

from common import TABLE, check, inputs, means, read, write

HERE = Path(__file__).resolve().parent
CAPS = (1024, 128, 256, 512, 2048, 4096, 8192)
SHARD = 4 * 1024 * 1024
NAMES = {"FIXED": "Fixed", "POWERS2_PRUNE": "Prune-Pow2", "ALL": "All", "PRUNE_RMQ": "Prune-RMQ"}
SEARCH = ("ALL", "PRUNE", "RMQ", "PRUNE_RMQ", "POW2", "PRUNE_POW2")
COUNTS = ("evaluated", "prop1", "prop2", "prop3", "prop4", "prop5", "candidates")
METRICS = ("ratio", "encode_ns_per_point", "decode_ns_per_point", "pruned_pct",
           "multiples_pct", "bounds_pct", "monotonicity_pct")


def compile_java(out):
    classes = out / "classes"
    classes.mkdir()
    subprocess.run(["javac", "--release", "11", "-d", classes, *sorted((HERE / "java").glob("*.java"))],
                   check=True)

    def run(name, *args):
        flags = ["-Dpacksize.pow2.cachedWidths=true"] if name == "SearchAblation" else []
        subprocess.run(["java", "-Xms512m", "-Xmx512m", "-XX:+UseSerialGC", "-XX:ActiveProcessorCount=1",
                        *flags, "-cp", classes, "encoding.packsize." + name, *map(str, args)], check=True)
    return run


def parts(path, label):
    # All seven capacities divide SHARD. The tail is never duplicated or dropped.
    if path.stat().st_size <= SHARD * 8:
        yield label, path
        return
    with path.open("rb") as src, tempfile.TemporaryDirectory() as tmp:
        chunk = Path(tmp) / "part.bin"
        index = 0
        while data := src.read(SHARD * 8):
            chunk.write_bytes(data)
            yield f"{label}_{index:04d}", chunk
            index += 1


def prepare(run, out, label, path):
    run("FullColumnPaperBenchmark", path, label, out)
    if label == "UK":
        with path.open("rb") as src:
            src.seek(4 * 1024 * 8)
            page = struct.unpack("<1024q", src.read(8192))
        base = min(page)
        widths = [(x - base).bit_length() for x in page]
        costs = []
        for s in range(1, 1025):
            metadata = ((1024 + s - 1) // s) * max(widths).bit_length()
            value = sum(max(widths[i:i+s]) * min(s, 1024-i) for i in range(0, 1024, s))
            costs.append(dict(s=s, value_bits=value, width_bits=metadata, total_bits=value + metadata))
        write(out / "uk_page5.csv", costs)


def totals(samples, fields):
    # Repetitions measure the same input, not five copies of it.
    result = {}
    for key in fields:
        values = {int(row.get(key, 0)) for row in samples}
        check(len(values) == 1, f"inconsistent {key} across repeats")
        result[key] = values.pop()
    return result


def summarize_sweep(label, cap, transform, n, batches):
    stats = defaultdict(Counter)
    times = defaultdict(float)
    for main, fixed in batches:
        normal = {(m, r) for m in ("CONTROL_CAP", "ALL", "PRUNE_RMQ", "POWERS2", "POWERS2_PRUNE")
                  for r in range(5)}
        check(len(main) == 25 and {(r["method"], int(r["repeat"])) for r in main} == normal,
              "missing or duplicate cohort measurement")
        check(len(fixed) == 5 and {int(r["repeat"]) for r in fixed} == set(range(5))
              and all(int(r["fixed_size"]) == 8 for r in fixed), "expected five Fixed(8) rounds")
        check(all(int(r["capacity"]) == cap and r["transform"] == transform
                  and r["dataset"] == main[0]["dataset"] for r in main + fixed), "wrong run")
        for key in NAMES:
            rows = fixed if key == "FIXED" else [v for v in main if v["method"] == key]
            stats[key].update(totals(rows, ("n", "pages", "compressed_bytes", *COUNTS)))
            for row in rows:
                for op in ("encode", "decode"):
                    times[key, op, int(row["repeat"])] += int(row[op + "_ns"]) / int(row[op + "_batches"])
    check(stats["ALL"]["compressed_bytes"] == stats["PRUNE_RMQ"]["compressed_bytes"], "unequal size")
    # Each method's denominator includes only its own candidates, even on a short last page.
    full, tail = divmod(n, cap)
    expected = {"PRUNE_RMQ": n, "POWERS2_PRUNE": full * cap.bit_length() + tail.bit_length()}
    for key, method in NAMES.items():
        counts = stats[key]
        check(counts["n"] == n and counts["pages"] == (n + cap - 1) // cap, "missing pages")
        check(counts["candidates"] == expected.get(key, 0), "incorrect candidate count")
        check(sum(counts[k] for k in COUNTS[:-1]) == counts["candidates"], "prune accounting")
        if key == "POWERS2_PRUNE":
            check(counts["prop4"] == counts["prop5"] == 0, "unexpected monotonicity pruning")
        unit = 100 / counts["candidates"] if counts["candidates"] else 0
        timing = {}
        for op in ("encode", "decode"):
            ns = [times[key, op, r] for r in range(5)]
            timing[op + "_ns_per_point"] = median(round(x) if len(batches) > 1 else x for x in ns) / n
        yield dict(dataset=label, capacity=cap, transform=transform, method=method,
                   ratio=n * 8 / counts["compressed_bytes"], **timing,
                   pruned_pct=unit * (counts["candidates"] - counts["evaluated"]),
                   multiples_pct=unit * counts["prop1"], bounds_pct=unit * (counts["prop2"] + counts["prop3"]),
                   monotonicity_pct=unit * (counts["prop4"] + counts["prop5"]), **counts)


def sweep(run, out, label, path, caps):
    result = []
    for cap in caps:
        records = []
        for part, file in parts(path, label):
            name = f"{part}_{cap}_BP.csv"
            fixed = out / ("fixed_" + name)
            run("PaperCohortBenchmark", file, file.stat().st_size // 8, part, cap, False, out)
            run("FixedModeBenchmark", file, part, cap, "BP", 8, fixed)
            records.append((read(out / name), read(fixed)))
        result.extend(summarize_sweep(label, cap, "BP", path.stat().st_size // 8, records))
    return result


def summarize_search(label, n, batches):
    elapsed = Counter()
    counts = Counter()
    for rows in batches:
        check(len(rows) == 30 and {(v["method"], int(v["round"])) for v in rows} ==
              {(m, r) for m in SEARCH for r in range(5)}, "incomplete search run")
        counts.update(totals(rows, ("n", "pages", "full_bytes", "pow2_bytes")))
        for v in rows:
            elapsed[v["method"], int(v["round"])] += int(v["ns"]) / int(v["batches"])
    check(counts["n"] == n and counts["pages"] == (n + 1023) // 1024, "missing search pages")
    return dict(dataset=label, **{m: median(elapsed[m, r] / n for r in range(5)) for m in SEARCH})


def savings(row):
    a, b, c, d, p, q = (row[k] for k in SEARCH)
    return dict(row, prune_pct=100*(a-b)/a, additional_rmq_pct=100*(b-d)/a,
                combined_pct=100*(a-d)/a, prune_after_rmq_pct=100*(c-d)/c, pow2_pct=100*(p-q)/p)


def comparisons(averages):
    # Compare means, not the mean of ten percentage changes.
    groups = defaultdict(dict)
    for row in averages:
        groups[row["capacity"], row["transform"]][row["method"]] = row
    result = []
    for (cap, transform), methods in groups.items():
        fast = methods["Prune-RMQ"]
        for name in ("Fixed", "All", "Prune-Pow2"):
            baseline = methods[name]
            result.append(dict(capacity=cap, transform=transform, baseline=name,
                               ratio_gain_pct=100 * (fast["ratio"] / baseline["ratio"] - 1),
                               encode_saving_pct=100 * (1 - fast["encode_ns_per_point"] /
                                                       baseline["encode_ns_per_point"])))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("smoke", "prepare", "sweep", "search"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--capacity", choices=CAPS, type=int)
    parser.add_argument("--datasets", nargs="+", choices=TABLE, default=TABLE)
    args = parser.parse_args()
    check(len(set(args.datasets)) == len(args.datasets), "duplicate dataset")
    check(not args.capacity or args.task == "sweep", "--capacity applies only to sweep")
    out = args.out
    smoke = args.task == "smoke"
    check(smoke or args.input, "--input is required")
    datasets = [] if smoke else list(inputs(args.input, args.datasets))
    out.mkdir(parents=True, exist_ok=False)
    run = compile_java(out)
    if smoke:
        run("MinimumValueWidthTest")
        run("Pow2PruneRMQ")
        path = out / "synthetic.bin"
        with path.open("xb") as f:
            for i in range(2051):
                f.write(struct.pack("<q", -3 if i < 1024 else (i * 31) % 513))
        datasets = [("synthetic", path)]
    performance, search, histogram = [], [], []
    for label, path in datasets:
        raw = out / label
        raw.mkdir()
        if smoke or args.task == "prepare":
            prepare(run, raw, label, path)
            histogram.extend(read(raw / f"histogram_{label}.csv"))
        if smoke or args.task == "sweep":
            caps = (1024,) if smoke else (args.capacity,) if args.capacity else CAPS
            performance.extend(sweep(run, raw, label, path, caps))
        if smoke or args.task == "search":
            batches = []
            for name, file in parts(path, label):
                csv = raw / f"search_{name}.csv"
                run("SearchAblation", file, name, csv)
                batches.append(read(csv))
            search.append(summarize_search(label, path.stat().st_size // 8, batches))
    if histogram:
        write(out / "histogram.csv", histogram)
        pooled = Counter()
        for row in histogram:
            check(row["transform"] == "BP", "expected BP histogram")
            pooled[(int(row["s"]) - 1) // 16] += int(row["pages"])
        write(out / "pooled.csv", [dict(transform="BP", first=16*i+1, last=16*i+16, pages=pooled[i])
                                   for i in range(64)])
    if performance:
        write(out / "per_dataset.csv", performance)
        averages = means(performance, ("capacity", "transform", "method"), METRICS)
        write(out / "means.csv", averages)
        write(out / "prune_rmq_vs_baselines.csv", comparisons(averages))
    if search:
        overall = means(search, (), SEARCH)[0]
        write(out / "search.csv", [savings(row) for row in search + [dict(dataset="Mean", **overall)]])


if __name__ == "__main__":
    main()
