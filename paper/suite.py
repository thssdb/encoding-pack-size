"""In-memory BP experiments and search ablations. Run from the repository root."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import csv
from math import fsum
import os
from pathlib import Path
import random
from statistics import mean, median, stdev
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
# These indices match the selector dispatch table in bench.cpp.
SELECTORS = SEARCH + ("NO45", "NO23", "NO1", "POW_NO1", "POW_NO23")
RULES = ("Integer multiples", "Lower bounds", "Monotonicity")
COUNTED_POLICIES = ("None", RULES[2], RULES[1], RULES[0])
QUERY_FIELDS = ("full_rmq", "tail_rmq", "probe_rmq", "direct_endpoints")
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


def measure(variants, seed, smoke, dest):
    """Calibrate each operation, then shuffle all operations within each round."""
    rng = random.Random(seed)
    totals = Counter()
    batches = {}

    def run(proc, phase, index, count):
        warmup = 0 if smoke else 200_000_000
        print(phase, index, count, warmup, file=proc.stdin, flush=True)
        elapsed = int(proc.stdout.readline())
        check(elapsed > 0, "nonpositive duration")
        return elapsed

    rng.shuffle(variants)
    for proc, phase, index, name in variants:
        elapsed = run(proc, phase, index, 0)
        batches[phase, name] = 1 if smoke else min(10000, (25_000_000 + elapsed - 1) // elapsed)
    check(len(batches) == len(variants), "duplicate operation")
    with dest.open("x", newline="") as raw:
        writer = csv.writer(raw)
        writer.writerow(("round", "phase", "method", "batches", "ns"))
        for r in range(ROUNDS):
            rng.shuffle(variants)
            for proc, phase, index, name in variants:
                count = batches[phase, name]
                elapsed = run(proc, phase, index, count)
                totals[phase, name, r] = elapsed / count
                writer.writerow((r, phase, name, count, elapsed))
    return totals


def preflight(proc, n, cap, ablation):
    first = proc.stdout.readline()
    check(first, "BP preflight failed")
    counts, hist, calls = {}, Counter(), []
    for name in BP_METHODS:
        size, *stats = map(int, proc.stdout.readline().split())
        check(len(stats) == 6 and size > 0, "missing byte or candidate counts")
        counts[name] = Counter(dict(zip(COUNTS, stats)), compressed_bytes=size)
    for line in proc.stdout:
        if line.strip() == "ready":
            break
        if line.startswith("queries "):
            calls.append(Counter(dict(zip(QUERY_FIELDS, map(int, line.split()[1:]), strict=True))))
        else:
            size, pages = map(int, line.split())
            hist[size] = pages
    else:
        raise RuntimeError("incomplete BP preflight")
    check(len(calls) == (len(COUNTED_POLICIES) if ablation else 0), "missing query counters")
    check(sum(hist.values()) == (n + cap - 1) // cap, "incomplete page histogram")
    return hist, int(first), counts, calls


def partition(commands, job, cpu, modes, smoke, out):
    label, path, offset, n, cap, seq = job
    prefix = [] if cpu is None else ["taskset", "-c", str(cpu)]
    args = [path, str(offset), str(n), str(cap)]
    profile = "pruning" in modes
    if profile:
        args.append("--ablation")
    with ExitStack() as stack:
        def start(size):
            child = subprocess.Popen(prefix + commands[size] + args, stdout=subprocess.PIPE,
                                     stdin=subprocess.PIPE, text=True)
            return stack.enter_context(child)

        p = start(8)
        hist, ties, counts, calls = preflight(p, n, cap, profile)
        variants = []
        seed = 20261225 + cap + seq
        if modes & {"methods", "sweep"}:
            variants += [(p, op, i, name) for op in ("E", "D") for i, name in enumerate(BP_METHODS)]
        if "fixed" in modes:
            # Each size has a compile-time constant. Only the selected executable
            # receives a timing command, and it finishes before the next starts.
            seed += 1000003
            for size in FIXED_SIZES:
                other, info = p, counts
                if size != 8:
                    other = start(size)
                    h, t, info, _ = preflight(other, n, cap, False)
                    check(h == hist and t == ties, "fixed build changed the optimal sizes")
                key = f"Fixed-{size}"
                counts[key] = info["Fixed"]
                variants += [(other, op, 0, key) for op in ("E", "D")]
            variants += [(p, op, i, BP_METHODS[i]) for op in ("E", "D") for i in (2, 3)]
        if "search" in modes:
            variants += [(p, "S", i, name) for i, name in enumerate(SEARCH)]
            if "sweep" not in modes:
                variants += [(p, "E", i, BP_METHODS[i]) for i in (1, 3)]
        if profile:
            selectors = range(6, len(SELECTORS)) if "search" in modes else (3, 5, 6, 7, 8, 9, 10)
            variants += [(p, "S", i, SELECTORS[i]) for i in selectors]
        times = Counter()
        if variants:
            times = measure(variants, seed, smoke, out / label / f"{offset}_{cap}.csv")
        for child in {p} | {v[0] for v in variants}:
            child.stdin.close()
            check(child.wait() == 0, "C++ worker failed")
    return (label, cap, hist, ties, counts, times), calls


def variation_row(label, cap, phase, method, rounds):
    """One sample per complete round, after combining all shards of a dataset."""
    check(len(rounds) == ROUNDS and min(rounds) > 0, "incomplete timing series")
    operation = {"E": "encode", "D": "decode", "S": "search"}[phase]
    return dict(dataset=label, capacity=cap, operation=operation, method=method,
                **timing_stats(rounds))


def round_times(parts, n, phase, name):
    timings = [part[-1] for part in parts]
    check(all(t[phase, name, r] > 0 for t in timings for r in range(ROUNDS)), "missing round")
    return [fsum(t[phase, name, r] for t in timings) / n for r in range(ROUNDS)]


def fixed_comparison(label, n, parts, variation):
    for method in [f"Fixed-{s}" for s in FIXED_SIZES] + ["Prune-Pow2", "Prune-RMQ"]:
        size = sum(part[4][method]["compressed_bytes"] for part in parts)
        row = dict(dataset=label, method=method, n=n, compressed_bytes=size, compression_ratio=8*n/size)
        for phase in ("E", "D"):
            stats = variation_row(label, 1024, phase, method, round_times(parts, n, phase, method))
            variation.append(stats)
            row[stats["operation"] + "_ns_per_point"] = stats["mean_ns_per_point"]
        yield row


def pruning_results(label, n, parts, calls):
    """Each contrast uses the complete policy as its numerator."""
    pages = (n + 1023) // 1024
    queries = []
    for i, omitted in enumerate(COUNTED_POLICIES):
        sums = sum((c[i] for c in calls), Counter())
        q = sums["full_rmq"] + sums["tail_rmq"] + sums["probe_rmq"]
        queries.append(dict(dataset=label, omitted=omitted, pages=pages,
                            **{k: sums[k] for k in QUERY_FIELDS}, queries=q, queries_per_page=q/pages))
    results = []
    comparisons = (("Prune-RMQ", 3, (8, 7, 6)), ("Prune-Pow2", 5, (9, 10)))
    for algorithm, full_id, disabled in comparisons:
        full = round_times(parts, n, "S", SELECTORS[full_id])
        for rule, index in zip(RULES, disabled):
            off = round_times(parts, n, "S", SELECTORS[index])
            delta = [b - a for a, b in zip(full, off)]
            results.append(dict(algorithm=algorithm, dataset=label, rule=rule,
                                full_ns_per_point=mean(full), without_ns_per_point=mean(off),
                                search_time_saving_pct=100 * (1 - mean(full)/mean(off)),
                                paired_sd_ns_per_point=stdev(delta), wins=sum(d > 0 for d in delta),
                                rounds=ROUNDS))
    return results, queries


def encode_check(groups):
    """Figure 14 checks total encoding and selector cost in independent calls."""
    for (label, method), (search, encode) in groups.items():
        delta = [a - b for a, b in zip(search, encode)]
        yield dict(dataset=label, method=method, determination_ns_per_point=mean(search),
                   compression_ns_per_point=mean(encode), determination_minus_compression=mean(delta),
                   paired_delta_sd=stdev(delta), paired_delta_median=median(delta),
                   rounds_search_higher=sum(x > 0 for x in delta))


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
    if modes & {"methods", "sweep", "pruning"}:
        full, tail = divmod(n, cap)
        expected = {"Prune-RMQ": n, "Prune-Pow2": full * cap.bit_length() + tail.bit_length()}
        for name in NAMES.values():
            c = counts[name]
            candidates = expected.get(name, 0)
            check(sum(c[k] for k in COUNTS) == candidates, "prune accounting")
            if name == "Prune-Pow2":
                check(c["prop4"] == c["prop5"] == 0, "unexpected monotonicity pruning")
            unit = 100 / candidates if candidates else 0
            if modes == {"pruning"}:
                if candidates:
                    perf.append(dict(dataset=label, capacity=cap, transform="BP", method=name,
                                     multiples_pct=unit*c["prop1"], bounds_pct=unit*(c["prop2"]+c["prop3"]),
                                     monotonicity_pct=unit*(c["prop4"]+c["prop5"]),
                                     pruned_pct=unit*(candidates-c["evaluated"])))
                continue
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
    parser.add_argument("task", choices=("smoke", "prepare", "methods", "sweep", "fixed", "search", "pruning"))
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
    commands = {8: compile_bp(out)}
    if args.task == "fixed":
        commands.update({size: compile_bp(out, size) for size in FIXED_SIZES if size != 8})
    if smoke:
        subprocess.run(commands[8], check=True)
        path = out / "synthetic.bin"
        with path.open("xb") as f:
            for i in range(2051):
                f.write(struct.pack("<q", -3 if i < 1024 else (i * 31) % 513))
        datasets = [("synthetic", path)]
    modes = {"prepare", "sweep", "search", "pruning"} if smoke else {args.task}
    caps = ((args.capacity,) if args.capacity else CAPS) if args.task == "sweep" else (1024,)
    for label, path in datasets:
        (out / label).mkdir()
        if "prepare" in modes and label == "TW":
            prepare_example(out, path)
    performance, search, histogram, ties = [], [], [], []
    variation, effects, counters, crosscheck = [], [], [], {}
    for cap in caps:
        jobs = []
        for label, path in datasets:
            n = path.stat().st_size // 8
            for offset in range(0, n, SHARD):
                jobs.append((label, path, offset, min(SHARD, n-offset), cap, len(jobs)+1))
        jobs.sort(key=lambda job: -job[3])

        def worker(i):
            return [partition(commands, j, cpus[i], modes, smoke, out) for j in jobs[i::len(cpus)]]

        runs, calls = defaultdict(list), defaultdict(list)
        with ThreadPoolExecutor(max_workers=len(cpus)) as pool:
            for results in pool.map(worker, range(len(cpus))):
                for part, work in results:
                    runs[part[0]].append(part)
                    calls[part[0]].append(work)
        for label, path in datasets:
            n = path.stat().st_size // 8
            parts = runs[label]
            check(len(parts) == (n + SHARD - 1) // SHARD, "incomplete ranges")
            if "fixed" in modes:
                performance.extend(fixed_comparison(label, n, parts, variation))
                continue
            if "pruning" in modes:
                contrasts, queries = pruning_results(label, n, parts, calls[label])
                effects.extend(contrasts)
                counters.extend(queries)
            if "search" in modes:
                for method, key in (("All", "ALL"), ("Prune-RMQ", "PRUNE_RMQ")):
                    crosscheck[label, method] = (round_times(parts, n, "S", key), round_times(parts, n, "E", method))
            hist, count, rows, times = summarize(label, n, cap, parts, modes, variation)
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
        if "fixed" in modes:
            write(out / "means.csv", means(performance, ("method",), FIXED_METRICS))
        elif "methods" in modes or "sweep" in modes:
            averages = means(performance, ("transform", "capacity", "method"), METRICS[:4])
            write(out / "means.csv", averages)
            write(out / "prune_rmq_vs_baselines.csv", comparisons(averages))
    if effects:
        write(out / "ablation.csv", effects)
        write(out / "queries.csv", counters)
    if search:
        for method in ("All", "Prune-RMQ"):
            paired = [crosscheck[label, method] for label, _ in datasets]
            crosscheck["Mean", method] = [[mean(samples) for samples in zip(*group)] for group in zip(*paired)]
        write(out / "encode_check.csv", list(encode_check(crosscheck)))
        overall = means(search, (), SEARCH)[0]
        write(out / "search.csv", [savings(row) for row in search + [dict(dataset="Mean", **overall)]])


if __name__ == "__main__":
    main()
