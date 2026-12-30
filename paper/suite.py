"""In-memory BP experiments and search ablations. Run from the repository root."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from math import fsum
import os
from pathlib import Path
import random
from statistics import mean
import struct
import subprocess

from common import TABLE, check, inputs, means, timing_stats, write

HERE = Path(__file__).resolve().parent
BP = HERE / "cpp/bp"
CAPS = (1024, 128, 256, 512, 2048, 4096, 8192)
TW_PAGE = 295630  # One-based page number in the concatenated sequence (Figure 3).
FIXED_SIZES = (2, 4, 8, 16, 32, 64, 128, 256, 512)
FIXED_METRICS = ("compression_ratio", "encode_ns_per_point", "decode_ns_per_point")
SHARD = 4 * 1024 * 1024
ROUNDS = 50
NAMES = {"FIXED": "Fixed", "POWERS2_PRUNE": "Prune-Pow2", "ALL": "All", "PRUNE_RMQ": "Prune-RMQ"}
# Numeric indices follow the method order in bench.cpp.
BP_METHODS = ("Fixed", "All", "Prune-Pow2", "Prune-RMQ")
SEARCH = ("ALL", "PRUNE", "RMQ", "PRUNE_RMQ", "POW2", "PRUNE_POW2")
COUNTS = ("evaluated", "prop1", "prop2", "prop3", "prop4", "prop5")
METRICS = ("ratio", "encode_ns_per_point", "decode_ns_per_point", "pruned_pct",
           "multiples_pct", "bounds_pct", "monotonicity_pct")


def compile_bp(out, size=8):
    binary = out.resolve() / ("bp" if size == 8 else f"bp-{size}")
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-march=native", "-O3",
                    "-fno-omit-frame-pointer", "-Wall", "-Wextra", "-Wpedantic",
                    f"-DBP_FIXED_SIZE={size}", BP / "bench.cpp", "-o", binary], check=True)
    return [binary, BP / "forward.txt"]


def cores(workers):
    check(1 <= workers <= 32, "expected 1 to 32 physical cores")
    if not hasattr(os, "sched_getaffinity"):
        check(workers == 1, "parallel measurements require Linux CPU affinity")
        return [None]
    unique = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        key = tuple((topo / name).read_text().strip() for name in ("physical_package_id", "core_id"))
        unique.setdefault(key, cpu)
    check(len(unique) >= workers, "not enough physical cores in CPU affinity mask")
    return list(unique.values())[:workers]


def prepare_example(out, path):
    with path.open("rb") as src:
        src.seek((TW_PAGE - 1) * 1024 * 8)
        page = struct.unpack("<1024q", src.read(8192))
    base = min(page)
    widths = [(x - base).bit_length() for x in page]
    costs = []
    for s in range(1, 1025):
        metadata = ((1024 + s - 1) // s) * max(widths).bit_length()
        value = sum(max(widths[i:i+s]) * min(s, 1024-i) for i in range(0, 1024, s))
        costs.append(dict(s=s, value_bits=value, width_bits=metadata, total_bits=value + metadata))
    write(out / "example.csv", costs)


def measure(process, variants, seed, smoke, dest):
    rng = random.Random(seed)
    totals = Counter()
    batches = {}

    def run(phase, index, count):
        warmup = 0 if smoke else 200_000_000
        print(phase, index, count, warmup, file=process.stdin, flush=True)
        elapsed = int(process.stdout.readline())
        check(elapsed > 0, "nonpositive duration")
        return elapsed

    # Calibrate outside the measured rounds, separately for every phase and method.
    rng.shuffle(variants)
    for phase, index in variants:
        elapsed = run(phase, index, 0)
        batches[phase, index] = 1 if smoke else min(10000, (25_000_000 + elapsed - 1) // elapsed)
    with dest.open("x", newline="") as raw:
        writer = csv.writer(raw)
        writer.writerow(("round", "phase", "method", "batches", "ns"))
        for r in range(ROUNDS):
            rng.shuffle(variants)
            for phase, index in variants:
                name = (SEARCH if phase == "S" else BP_METHODS)[index]
                count = batches[phase, index]
                elapsed = run(phase, index, count)
                totals[phase, name, r] = elapsed / count
                writer.writerow((r, phase, name, count, elapsed))
    return totals


def partition(command, job, cpu, modes, smoke, out, fixed_size=None):
    label, path, offset, n, cap, seq = job
    prefix = [] if cpu is None else ["taskset", "-c", str(cpu)]
    cmd = prefix + command + [path, str(offset), str(n), str(cap)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True) as p:
        first = p.stdout.readline()
        if not first:
            raise RuntimeError(f"BP worker failed for {label} at offset {offset}, capacity {cap}")
        ties = int(first)
        counts = {}
        for name in BP_METHODS:
            size, *stats = map(int, p.stdout.readline().split())
            check(len(stats) == 6 and size > 0, "missing byte or candidate counts")
            counts[name] = Counter(dict(zip(COUNTS, stats)), compressed_bytes=size)
        hist = Counter()
        for line in p.stdout:
            if line.strip() == "ready":
                break
            size, pages = map(int, line.split())
            hist[size] = pages
        check(sum(hist.values()) == (n+cap-1)//cap, "incomplete page histogram")
        variants = []
        if "sweep" in modes:
            variants += [(op, i) for op in ("E", "D") for i in range(4)]
        if fixed_size is not None:
            indices = (0, 3) if fixed_size == 8 else (0,)
            variants += [(op, i) for op in ("E", "D") for i in indices]
        if "pow2" in modes:
            variants += [(op, 2) for op in ("E", "D")]
        if "search" in modes:
            variants += [("S", i) for i in range(6)]
        times = Counter()
        # Run the optimized restricted search separately with identical settings.
        for special in (False, True):
            subset = [(op, i) for op, i in variants if (i == (5 if op == "S" else 2)) == special]
            if subset:
                suffix = f"fixed-{fixed_size}" if fixed_size else ("pow2" if special else "base")
                dest = out / label / f"{offset}_{cap}_{suffix}.csv"
                times.update(measure(p, subset, 20261225+cap+seq, smoke, dest))
        p.stdin.close()
        check(p.wait() == 0, "C++ worker failed")
    return label, cap, hist, ties, counts, times


def variation_row(label, cap, phase, method, rounds):
    """One sample per complete round, after combining all shards of a dataset."""
    check(len(rounds) == ROUNDS and min(rounds) > 0, "incomplete timing series")
    operation = {"E": "encode", "D": "decode", "S": "search"}[phase]
    return dict(dataset=label, capacity=cap, operation=operation, method=method,
                **timing_stats(rounds))


def fixed_comparison(out, datasets, jobs, cpus, baseline):
    """Figure 12. Vary only the compiled fixed size, keeping 1024-value pages."""
    commands = {s: baseline if s == 8 else compile_bp(out, s) for s in FIXED_SIZES}

    def worker(i, restricted):
        results = []
        for job in jobs[i::len(cpus)]:
            order = list(FIXED_SIZES)
            random.Random(20261225 + job[4] + job[5]).shuffle(order)
            for size in ([None] if restricted else order):
                cmd = baseline if restricted else commands[size]
                modes = {"pow2"} if restricted else set()
                label, _, _, _, counts, times = partition(cmd, job, cpus[i], modes, False, out, size)
                for name in sorted({key[1] for key in times}):
                    method = f"Fixed-{size}" if name == "Fixed" else name
                    durations = [times[phase, name, r] for phase in ("E", "D") for r in range(ROUNDS)]
                    check(min(durations) > 0, "missing fixed comparison round")
                    results.append((label, method, counts[name]["compressed_bytes"], durations))
        return results

    parts = defaultdict(list)
    with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
        for restricted in (False, True):
            futures = [pool.submit(worker, i, restricted) for i in range(len(cpus))]
            for future in futures:
                for label, method, length, durations in future.result():
                    parts[label, method].append((length, durations))

    rows, variation = [], []
    for label, path in datasets:
        n = path.stat().st_size // 8
        methods = [f"Fixed-{s}" for s in FIXED_SIZES] + ["Prune-Pow2", "Prune-RMQ"]
        for method in methods:
            group = parts[label, method]
            check(len(group) == (n + SHARD - 1) // SHARD, "missing input range")
            size = sum(length for length, _ in group)
            rounds = [fsum(t) / n for t in zip(*(times for _, times in group), strict=True)]
            variation.append(variation_row(label, 1024, "E", method, rounds[:ROUNDS]))
            variation.append(variation_row(label, 1024, "D", method, rounds[ROUNDS:]))
            rows.append(dict(dataset=label, method=method, n=n, compressed_bytes=size,
                             compression_ratio=8*n/size, encode_ns_per_point=mean(rounds[:ROUNDS]),
                             decode_ns_per_point=mean(rounds[ROUNDS:])))
    write(out / "per_dataset.csv", rows)
    write(out / "means.csv", means(rows, ("method",), FIXED_METRICS))
    write(out / "variation.csv", variation)


def summarize(label, n, cap, parts, modes, variation=None):
    hist, times = Counter(), Counter()
    counts = defaultdict(Counter)
    ties = 0
    for _, _, pages, tied, stats, duration in parts:
        hist.update(pages)
        ties += tied
        times.update(duration)
        for key, data in stats.items():
            counts[key].update(data)
    check(sum(hist.values()) == (n + cap - 1) // cap, "missing pages")

    def avg(phase, method):
        values = [times[phase, method, r] for r in range(ROUNDS)]
        check(min(values) > 0, "missing round")
        if variation is not None:
            variation.append(variation_row(label, cap, phase, method, [value / n for value in values]))
        return mean(values) / n

    search = None
    if "search" in modes:
        search = dict(dataset=label, **{m: avg("S", m) for m in SEARCH})
    perf = []
    if "sweep" in modes:
        full, tail = divmod(n, cap)
        expected = {"Prune-RMQ": n, "Prune-Pow2": full * cap.bit_length() + tail.bit_length()}
        for name in NAMES.values():
            c = counts[name]
            candidates = expected.get(name, 0)
            check(sum(c[k] for k in COUNTS) == candidates, "prune accounting")
            if name == "Prune-Pow2":
                check(c["prop4"] == c["prop5"] == 0, "unexpected monotonicity pruning")
            unit = 100 / candidates if candidates else 0
            perf.append(dict(dataset=label, capacity=cap, transform="BP", method=name,
                             ratio=n*8/c["compressed_bytes"], encode_ns_per_point=avg("E", name),
                             decode_ns_per_point=avg("D", name), pruned_pct=unit*(candidates-c["evaluated"]),
                             multiples_pct=unit*c["prop1"], bounds_pct=unit*(c["prop2"]+c["prop3"]),
                             monotonicity_pct=unit*(c["prop4"]+c["prop5"]), n=n, pages=sum(hist.values()),
                             candidates=candidates, **c))
    return hist, ties, perf, search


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
    parser.add_argument("task", choices=("smoke", "prepare", "sweep", "fixed", "search"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--capacity", choices=CAPS, type=int)
    parser.add_argument("--datasets", nargs="+", choices=TABLE, default=TABLE)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    check(len(set(args.datasets)) == len(args.datasets), "duplicate dataset")
    check(not args.capacity or args.task == "sweep", "--capacity applies only to sweep")
    out = args.out
    smoke = args.task == "smoke"
    check(smoke or args.input, "--input is required")
    datasets = [] if smoke else list(inputs(args.input, args.datasets))
    cpus = cores(args.workers)
    out.mkdir(parents=True, exist_ok=False)
    command = compile_bp(out)
    if smoke:
        subprocess.run(command, check=True)
        path = out / "synthetic.bin"
        with path.open("xb") as f:
            for i in range(2051):
                f.write(struct.pack("<q", -3 if i < 1024 else (i * 31) % 513))
        datasets = [("synthetic", path)]
    modes = {"prepare", "sweep", "search"} if smoke else {args.task}
    caps = ((args.capacity,) if args.capacity else CAPS) if args.task == "sweep" else (1024,)
    for label, path in datasets:
        (out / label).mkdir()
        if "prepare" in modes and label == "TW":
            prepare_example(out, path)
    performance, search, histogram, ties = [], [], [], []
    variation = []
    for cap in caps:
        jobs = []
        for label, path in datasets:
            n = path.stat().st_size // 8
            for offset in range(0, n, SHARD):
                jobs.append((label, path, offset, min(SHARD, n-offset), cap, len(jobs)+1))
        jobs.sort(key=lambda job: -job[3])
        if args.task == "fixed":
            return fixed_comparison(out, datasets, jobs, cpus, command)

        def worker(i):
            return [partition(command, j, cpus[i], modes, smoke, out) for j in jobs[i::len(cpus)]]

        runs = defaultdict(list)
        with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
            for results in pool.map(worker, range(len(cpus))):
                for part in results:
                    runs[part[0]].append(part)
        for label, path in datasets:
            hist, count, rows, times = summarize(label, path.stat().st_size // 8, cap, runs[label], modes, variation)
            if "prepare" in modes:
                histogram.extend(dict(dataset=label, transform="BP", s=s, pages=hist[s]) for s in sorted(hist))
                ties.append(dict(dataset=label, pages=sum(hist.values()), tied=count))
            performance.extend(rows)
            if times:
                search.append(times)
        print(f"Checked {len(jobs)} partitions at capacity {cap}", flush=True)
    if variation:
        write(out / "variation.csv", variation)
    if histogram:
        write(out / "ties.csv", ties)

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
