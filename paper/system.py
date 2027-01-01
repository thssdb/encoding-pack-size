"""Figure 18: separate synchronous writes and one-pass direct reads on Linux."""
from argparse import ArgumentParser
from pathlib import Path
from itertools import permutations
from random import Random
from statistics import mean, median, stdev
import hashlib
import os
import re
import subprocess
import sys

from common import TABLE, check, inputs, means, read, timing_stats, write
from inputs import EXPECTED

BASELINE = ("PackSize8", "OptimalPackSize")
POW2 = "PrunePow2"
MODES = {"PackSize8": "Fixed", POW2: "Prune-Pow2", "OptimalPackSize": "Prune-RMQ"}
PUBLISHED = Path(__file__).resolve().parent / "figure17"
METRICS = {"encode": "Write Encode", "write_io": "Write IO", "write": "Write Time",
           "read_io": "Read IO", "decode": "Read Decode", "read": "Read Time"}
TEST = "SprintzPackSize8VsOptimal."
ROUNDS = 50
BLOCK = 4096
JOINT_WRITES = ("MA", "MT")


def write_order():
    """Eight shuffled blocks of six permutations and two cyclic orders."""
    rng = Random(20270101)
    block, result = list(permutations(MODES)), []
    for _ in range(8):
        rng.shuffle(block)
        result.extend(block)
    fixed, pow2, rmq = MODES
    return result + [(fixed, pow2, rmq), (pow2, rmq, fixed)]


def request_count(size):
    return (size + BLOCK - 1) // BLOCK


def stream_samples(writes, reads, name, n, mode):
    a, b = [[r for r in batch if r["Dataset"] == name + ".bin" and r["Mode"] == mode]
            for batch in (writes, reads)]
    check(len(a) == len(b) == ROUNDS, "expected 50 samples per method and phase")
    size = int(a[0]["TsFile Size (bytes)"])
    check(0 < size < 2**32, "stream exceeds the 32-bit length field")
    check(all(int(r["Points"]) == n and int(r["TsFile Size (bytes)"]) == size
              and int(r["Read Passes"]) == 1 for r in a + b), "stream or pass count changed")
    for r in a + b:
        for phase_name, cpu in (("Write", "Encode"), ("Read", "Decode")):
            check(int(r[phase_name + " Time (ns)"]) == int(r[phase_name + " IO (ns)"]) +
                  int(r[f"{phase_name} {cpu} (ns)"]), "inconsistent phase times")
    check(all(int(r["Write Sync (ns)"]) > 0 and int(r["Write Syscall (ns)"]) > 0 for r in a),
          f"Missing synchronized write for {name}/{MODES[mode]}")
    # The final pread requests a full block but returns only the logical tail.
    check(all(int(r["Storage Read (bytes)"]) == request_count(size)*BLOCK
              and int(r["Write Time (ns)"]) == 0 for r in b), f"Direct I/O accounting: {name}/{mode}")
    return size, a, b


def summarize(writes, reads, counts, variation=None, streams=None, modes=tuple(MODES)):
    """Average each operation independently over all 50 rounds of each sequence."""
    check(len(writes) == len(reads) == ROUNDS * len(modes) * len(counts), "unexpected sample count")
    result = []
    for name, n in counts.items():
        for mode in modes:
            method = MODES[mode]
            size, written, replayed = stream_samples(writes, reads, name, n, mode)
            ratio = 8*n/size
            if streams is not None:
                streams.append(dict(dataset=name, method=method, points=n, encoded_bytes=size,
                                    requests_per_pass=request_count(size), compression_ratio=ratio))
            stats = {}
            for key, event in METRICS.items():
                samples = written if event.startswith("Write") else replayed
                times = [int(r[event + " (ns)"]) for r in samples]
                check(min(times) > 0, f"Missing {event} time for {name}/{mode}")
                stats[key + "_ns_per_point"] = mean(times) / n
                if variation is not None:
                    variation.append(dict(dataset=name, method=method, operation=key,
                                          **timing_stats([t/n for t in times])))
            result.append(dict(dataset=name, method=method, ratio=ratio, **stats))
    return result


def table_counts(folder, labels=None):
    counts = {}
    for name, path in inputs(folder, TABLE if labels is None else labels):
        n, digest = EXPECTED[name]
        check(path.stat().st_size == 8 * n, f"Expected the full Table 2 sequence: {path}")
        with path.open("rb") as stream:
            hasher = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                hasher.update(chunk)
            check(hasher.hexdigest() == digest, f"Input mismatch: {path}")
        counts[name] = n
    return counts


def read_measurements(work, label, points, direct, pow2_only=False, joint=False):
    text = (work / "run.log").read_text()
    check(f"dataset={label}.bin points={points} repeat=1 io_block_bytes={BLOCK}" in text,
          f"Incorrect input or block size for {label}")
    order = re.findall(r"\[measure\] (\w+) dataset=(\w+)\.bin iter=(\d+)", text)
    if joint:
        check(not direct and not pow2_only, "invalid joint write configuration")
        modes = tuple(MODES)
        expected = [(mode, label, str(i)) for i, triplet in enumerate(write_order()) for mode in triplet]
    else:
        modes = (POW2,) if pow2_only else BASELINE
        expected = [(mode, label, str(i)) for i in range(ROUNDS)
                    for mode in (modes if i < ROUNDS // 2 else modes[::-1])]
    check(order == expected, f"Wrong mode, order or round count for {label}: {modes}")
    if direct:
        check(f"[read-only] prepare_untimed=1 read_passes=1 io_block_bytes={BLOCK}" in text,
              f"Missing direct-read preparation check for {label}")
        for marker in ("[cache] eviction=PASS resident_pages=0 ", "[direct-cache] resident_pages_after=0 ",
                       "[storage-read]"):
            check(text.count(marker) == ROUNDS * len(modes), f"Missing direct I/O checks for {label}: {marker}")
    else:
        check(text.count("[selector] exhaustive_match=PASS page_values=1024") == (2 if joint else 1),
              "missing exhaustive check")
    check("[  PASSED  ] 1 test." in text and "[  FAILED  ]" not in text, f"Failed checks for {label}")
    raw = read(work / "raw_samples.csv")
    ordered = read(work / "checkpoint.csv")
    check(len(raw) == len(ordered) and [r["Mode"] for r in ordered] == [m for m, _, _ in expected],
          f"Checkpoint order for {label}")
    for mode in modes:
        check([r for r in raw if r["Mode"] == mode] == [r for r in ordered if r["Mode"] == mode],
              f"Checkpoint mismatch for {label}/{mode}")
    if direct:
        logged = re.findall(r"\[storage-read\] mode=(\w+) file_bytes=(\d+) read_bytes=(\d+) passes=1", text)
        check(logged == [(r["Mode"], r["TsFile Size (bytes)"], r["Storage Read (bytes)"]) for r in ordered],
              f"Storage byte log mismatch for {label}")
    return ordered


def environment(folder, direct, pow2_only=False, joint=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TSFILE_", "GTEST_"))}
    env.update(TSFILE_BENCHMARK_DATA_DIR=str(folder.resolve()), TSFILE_BENCHMARK_DATA_REPEAT="1",
               TSFILE_BENCHMARK_POW2_ONLY=str(int(pow2_only)),
               TSFILE_BENCHMARK_WARMUP="0", TSFILE_BENCHMARK_MEASURE_REPEATS=str(ROUNDS // 2),
               TSFILE_BENCHMARK_COLD_IO="1", TSFILE_WRITE_O_SYNC="1",
               TSFILE_WRITE_FSYNC_CHUNK_KB="0", TSFILE_WRITE_FSYNC_CHUNK_BYTES=str(BLOCK),
               TSFILE_READ_THRASH_MB="256", TSFILE_READ_IO_MATCH_WRITE_PCT="0",
               TSFILE_READ_IO_MATCH_MAX_PASSES="1", TSFILE_SPRINTZ_ENCODE_SIMD="0",
               TSFILE_SPRINTZ_DECODE_SIMD="1", TSFILE_BENCHMARK_FIXED_PACK_SIZE="8",
               TSFILE_BENCHMARK_MAX_PACK_SIZE="1024", TSFILE_BENCHMARK_PAGE_VALUES="1024")
    for key in ("READ_EVICT_FILE_CACHE", "BENCHMARK_READ_ONLY", "READ_DIRECT_IO"):
        env["TSFILE_" + key] = str(int(direct))
    if joint:
        check(not direct and not pow2_only, "joint order applies only to three-method writes")
        env["TSFILE_BENCHMARK_WRITE_ORDER"] = "".join(
            str(tuple(MODES).index(mode)) for triplet in write_order() for mode in triplet)
    return env


def phase(binary, folder, out, cpu, direct, counts, pow2_only=False, joint=False):
    out.mkdir()
    env = environment(folder, direct, pow2_only, joint)
    command = ["nice", "-n", "10", "taskset", "-c", str(cpu), binary.resolve()]
    tests = "PageByte.*"
    if direct:
        tests += ":" + TEST + "FileCacheEvictionAndAccounting:" + TEST + "DirectReadAlignedAndTail"
    subprocess.run(command + ["--gtest_filter=" + tests], check=True, env=env, cwd=out)
    samples = []
    for label, points in counts.items():
        print(out.name, label, flush=True)
        work = out / label
        work.mkdir()
        env.update(TSFILE_DATASET_NAMES=label + ".bin", TSFILE_BENCHMARK_OUTPUT_DIR=str(work.resolve()))
        log = work / "run.log"
        with log.open("x") as stream:
            subprocess.run(command + ["--gtest_filter=" + TEST + "CsvBenchmarkFairOrder"], env=env,
                           cwd=work, stdout=stream, stderr=subprocess.STDOUT, check=True)
        samples.extend(read_measurements(work, label, points, direct, pow2_only, joint))
    write(out / "samples.csv", samples)
    return samples


def add_published_baselines(filename, measured):
    """Keep the released Fixed and Prune-RMQ rows when only Prune-Pow2 was timed."""
    baseline = [r for r in read(PUBLISHED / filename) if r["method"] in {MODES[m] for m in BASELINE}]
    check(all(r["method"] == MODES[POW2] for r in measured), "expected only Prune-Pow2 samples")
    datasets = ("",) if filename == "means.csv" else TABLE
    operations = tuple(METRICS) if filename == "variation.csv" else ("",)
    expected = [(ds, method, op) for ds in datasets for method in MODES.values() for op in operations]
    rows = baseline + measured
    keyed = {(r.get("dataset", ""), r["method"], r.get("operation", "")): r for r in rows}
    check(len(rows) == len(keyed) and set(keyed) == set(expected), f"Incomplete or duplicate rows: {filename}")
    return [keyed[k] for k in expected]


def paired_writes(writes, counts):
    """Use only methods measured in the same rounds. Positive differences are savings."""
    pairs = []
    for name, n in counts.items():
        dataset = [r for r in writes if r["Dataset"] == name + ".bin"]
        options = [BASELINE]
        if name in JOINT_WRITES:
            options += [(BASELINE[0], POW2), (POW2, BASELINE[1])]
        for left, right in options:
            a, b = [[int(r["Write Time (ns)"]) / n for r in dataset if r["Mode"] == m] for m in (left, right)]
            check(len(a) == len(b) == ROUNDS, f"missing paired writes: {name}")
            delta = [x - y for x, y in zip(a, b)]
            pairs.append(dict(dataset=name, baseline=MODES[left], method=MODES[right],
                              saving_ns_per_point_mean=mean(delta), saving_ns_per_point_median=median(delta),
                              saving_ns_per_point_sd=stdev(delta), wins=sum(x > 0 for x in delta), rounds=ROUNDS))
    return pairs


def report_joint_only(out, writes, counts):
    """Update only the six joint write means and their component statistics."""
    check(tuple(counts) == JOINT_WRITES and len(writes) == 3 * ROUNDS * len(counts), "incomplete joint run")
    rows = read(PUBLISHED / "per_sequence.csv")
    variation = read(PUBLISHED / "variation.csv")
    streams = read(PUBLISHED / "stream-sizes.csv")
    sizes = {(r["dataset"], r["method"]): int(r["encoded_bytes"]) for r in streams}
    stats = {(r["dataset"], r["method"], r["operation"]): r for r in variation}
    for row in rows:
        name, method = row["dataset"], row["method"]
        if name not in counts:
            continue
        batch = [r for r in writes if r["Dataset"] == name + ".bin" and MODES[r["Mode"]] == method]
        check(len(batch) == ROUNDS, f"missing joint writes: {name}/{method}")
        check(all(int(r["TsFile Size (bytes)"]) == sizes[name, method] and int(r["Points"]) == counts[name]
                  and int(r["Write Time (ns)"]) == int(r["Write Encode (ns)"]) + int(r["Write IO (ns)"])
                  and int(r["Write Sync (ns)"]) > 0 and int(r["Write Syscall (ns)"]) > 0
                  for r in batch), f"inconsistent joint write: {name}/{method}")
        for key in ("encode", "write_io", "write"):
            values = [int(r[METRICS[key] + " (ns)"]) / counts[name] for r in batch]
            check(min(values) > 0, f"invalid timing: {name}/{method}/{key}")
            stats[name, method, key].update(timing_stats(values))
            row[key + "_ns_per_point"] = mean(values)
    pairs = [r for r in read(PUBLISHED / "paired-writes.csv") if r["dataset"] not in counts]
    pairs.extend(paired_writes(writes, counts))
    pairs.sort(key=lambda r: TABLE.index(r["dataset"]))
    metrics = ["ratio", *(k + "_ns_per_point" for k in METRICS)]
    numeric = [{**r, **{k: float(r[k]) for k in metrics}} for r in rows]
    for filename, data in (("stream-sizes.csv", streams), ("variation.csv", variation),
                           ("per_sequence.csv", rows), ("means.csv", means(numeric, ("method",), metrics)),
                           ("paired-writes.csv", pairs)):
        write(out / filename, data)


def report(out, writes, reads, counts, pow2_only=False):
    variation, streams = [], []
    modes = (POW2,) if pow2_only else tuple(MODES)
    rows = summarize(writes, reads, counts, variation, streams, modes)
    if not pow2_only:
        write(out / "paired-writes.csv", paired_writes(writes, counts))
    totals = means(rows, ("method",), ["ratio", *(k + "_ns_per_point" for k in METRICS)])
    for filename, data in (("stream-sizes.csv", streams), ("variation.csv", variation),
                           ("per_sequence.csv", rows), ("means.csv", totals)):
        if pow2_only:
            data = add_published_baselines(filename, data)
        write(out / filename, data)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", type=int, required=True, help="CPU for writes and, by default, reads")
    parser.add_argument("--read-cpu", type=int, help="Optional CPU for the separate read phase")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--paired-writes-only", action="store_true",
                        help="Time all three writes on MA and MT, keeping the other published results")
    subset.add_argument("--pow2-only", action="store_true",
                        help="Time only Prune-Pow2 and reuse the published Fixed and Prune-RMQ rows")
    args = parser.parse_args()
    check(sys.platform == "linux" and sys.byteorder == "little", "Linux little-endian host required")
    read_cpu = args.cpu if args.read_cpu is None else args.read_cpu
    check({args.cpu, read_cpu} <= os.sched_getaffinity(0), "CPU outside allowed set")
    counts = table_counts(args.input, JOINT_WRITES if args.paired_writes_only else None)
    check(max(counts.values()) < 2**31 - 1, "sequence exceeds the benchmark range")
    args.out.mkdir(parents=True, exist_ok=False)
    joint = {k: n for k, n in counts.items() if k in JOINT_WRITES}
    if args.paired_writes_only:
        print("Keeping published reads and the other eight sequences from", PUBLISHED, flush=True)
        writes = phase(args.binary, args.input, args.out / "joint-write", args.cpu, False, joint, joint=True)
        report_joint_only(args.out, writes, joint)
        return
    writes, reads = [], []
    independent = counts if args.pow2_only else {k: n for k, n in counts.items() if k not in joint}
    if not args.pow2_only:
        if independent:
            writes.extend(phase(args.binary, args.input, args.out / "write", args.cpu, False, independent))
        reads.extend(phase(args.binary, args.input, args.out / "read", read_cpu, True, counts))
    else:
        print("Using published Fixed and Prune-RMQ rows from", PUBLISHED, flush=True)
    pow2 = args.out / "pow2"
    pow2.mkdir()
    if independent:
        writes.extend(phase(args.binary, args.input, pow2 / "write", args.cpu, False, independent, pow2_only=True))
    reads.extend(phase(args.binary, args.input, pow2 / "read", read_cpu, True, counts, pow2_only=True))
    if joint and not args.pow2_only:
        writes.extend(phase(args.binary, args.input, args.out / "joint-write", args.cpu, False, joint, joint=True))
    report(args.out, writes, reads, counts, args.pow2_only)


if __name__ == "__main__":
    main()
