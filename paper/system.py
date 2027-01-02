"""Figure 18: separate synchronous writes and one-pass direct reads on Linux."""
from argparse import ArgumentParser
from pathlib import Path
from itertools import combinations, permutations
from random import Random
from statistics import mean, median, stdev
import hashlib
import os
import re
import subprocess
import sys

from common import TABLE, check, inputs, means, read, timing_stats, write
from inputs import EXPECTED

MODES = {"PackSize8": "Fixed", "PrunePow2": "Prune-Pow2", "OptimalPackSize": "Prune-RMQ"}
METRICS = {"encode": "Write Encode", "write_io": "Write IO", "write": "Write Time",
           "read_io": "Read IO", "decode": "Read Decode", "read": "Read Time"}
TEST = "SprintzPackSize8VsOptimal."
ROUNDS = 50
BLOCK = 4096


def method_order():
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


def summarize(writes, reads, counts, variation=None, streams=None):
    """Average each operation independently over all 50 rounds of each sequence."""
    check(len(writes) == len(reads) == ROUNDS * len(MODES) * len(counts), "unexpected sample count")
    result = []
    for name, n in counts.items():
        for mode in MODES:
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


def read_measurements(work, label, points, direct):
    text = (work / "run.log").read_text()
    check(f"dataset={label}.bin points={points} repeat=1 io_block_bytes={BLOCK}" in text,
          f"Incorrect input or block size for {label}")
    order = re.findall(r"\[measure\] (\w+) dataset=(\w+)\.bin iter=(\d+) pos=(\d+)", text)
    expected = [(mode, label, str(r), str(pos)) for r, triplet in enumerate(method_order())
                for pos, mode in enumerate(triplet)]
    check(order == expected and text.count("[measure]") == len(expected),
          f"Wrong mode, order or round count for {label}")
    if direct:
        check(f"[read-only] prepare_untimed=1 read_passes=1 io_block_bytes={BLOCK}" in text,
              f"Missing direct-read preparation check for {label}")
        for marker in ("[cache] eviction=PASS resident_pages=0 ", "[direct-cache] resident_pages_after=0 ",
                       "[storage-read]"):
            check(text.count(marker) == ROUNDS * len(MODES), f"Missing direct I/O checks for {label}: {marker}")
    else:
        check(text.count("[selector] exhaustive_match=PASS page_values=1024") == 2,
              "missing exhaustive check")
    check("[  PASSED  ] 1 test." in text and "[  FAILED  ]" not in text, f"Failed checks for {label}")
    raw = read(work / "raw_samples.csv")
    ordered = read(work / "checkpoint.csv")
    check(raw == ordered and [r["Mode"] for r in ordered] == [e[0] for e in expected],
          f"Checkpoint mismatch for {label}")
    if direct:
        logged = re.findall(r"\[storage-read\] mode=(\w+) file_bytes=(\d+) read_bytes=(\d+) passes=1", text)
        check(logged == [(r["Mode"], r["TsFile Size (bytes)"], r["Storage Read (bytes)"]) for r in ordered],
              f"Storage byte log mismatch for {label}")
    return ordered


def environment(folder, direct):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TSFILE_", "GTEST_"))}
    env.update(TSFILE_BENCHMARK_DATA_DIR=str(folder.resolve()), TSFILE_BENCHMARK_DATA_REPEAT="1",
               TSFILE_BENCHMARK_WARMUP="0", TSFILE_BENCHMARK_MEASURE_REPEATS=str(ROUNDS),
               TSFILE_BENCHMARK_COLD_IO="1", TSFILE_WRITE_O_SYNC="1",
               TSFILE_WRITE_FSYNC_CHUNK_KB="0", TSFILE_WRITE_FSYNC_CHUNK_BYTES=str(BLOCK),
               TSFILE_READ_THRASH_MB="256", TSFILE_READ_IO_MATCH_WRITE_PCT="0",
               TSFILE_READ_IO_MATCH_MAX_PASSES="1", TSFILE_SPRINTZ_ENCODE_SIMD="0",
               TSFILE_SPRINTZ_DECODE_SIMD="1", TSFILE_BENCHMARK_FIXED_PACK_SIZE="8",
               TSFILE_BENCHMARK_MAX_PACK_SIZE="1024", TSFILE_BENCHMARK_PAGE_VALUES="1024")
    for key in ("READ_EVICT_FILE_CACHE", "BENCHMARK_READ_ONLY", "READ_DIRECT_IO"):
        env["TSFILE_" + key] = str(int(direct))
    env["TSFILE_BENCHMARK_METHOD_ORDER"] = "".join(
        str(tuple(MODES).index(mode)) for triplet in method_order() for mode in triplet)
    return env


def phase(binary, folder, out, cpu, direct, counts):
    out.mkdir()
    env = environment(folder, direct)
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
        samples.extend(read_measurements(work, label, points, direct))
    write(out / "samples.csv", samples)
    return samples


def paired_writes(writes, counts):
    """Use only methods measured in the same rounds. Positive differences are savings."""
    pairs = []
    for name, n in counts.items():
        dataset = [r for r in writes if r["Dataset"] == name + ".bin"]
        check([r["Mode"] for r in dataset] == [m for group in method_order() for m in group],
              f"Invalid rotation for {name}")
        for left, right in combinations(MODES, 2):
            a, b = [[int(r["Write Time (ns)"]) / n for r in dataset if r["Mode"] == m] for m in (left, right)]
            check(len(a) == len(b) == ROUNDS, f"missing paired writes: {name}")
            delta = [x - y for x, y in zip(a, b)]
            pairs.append(dict(dataset=name, baseline=MODES[left], method=MODES[right],
                              saving_ns_per_point_mean=mean(delta), saving_ns_per_point_median=median(delta),
                              saving_ns_per_point_sd=stdev(delta), wins=sum(x > 0 for x in delta), rounds=ROUNDS))
    return pairs


def report(out, writes, reads, counts):
    variation, streams = [], []
    rows = summarize(writes, reads, counts, variation, streams)
    write(out / "paired-writes.csv", paired_writes(writes, counts))
    totals = means(rows, ("method",), ["ratio", *(k + "_ns_per_point" for k in METRICS)])
    for filename, data in (("stream-sizes.csv", streams), ("variation.csv", variation),
                           ("per_sequence.csv", rows), ("means.csv", totals)):
        write(out / filename, data)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", type=int, help="Optional Linux affinity for the benchmark")
    args = parser.parse_args()
    check(sys.platform == "linux" and sys.byteorder == "little", "Linux little-endian host required")
    allowed = os.sched_getaffinity(0)
    cpu = min(allowed) if args.cpu is None else args.cpu
    check(cpu in allowed, "CPU outside allowed set")
    counts = table_counts(args.input)
    check(max(counts.values()) < 2**31 - 1, "sequence exceeds the benchmark range")
    args.out.mkdir(parents=True, exist_ok=False)
    writes = phase(args.binary, args.input, args.out / "write", cpu, False, counts)
    reads = phase(args.binary, args.input, args.out / "read", cpu, True, counts)
    report(args.out, writes, reads, counts)


if __name__ == "__main__":
    main()
