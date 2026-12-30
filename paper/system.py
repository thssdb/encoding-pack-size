"""Figure 18: separate synchronous writes and one-pass direct reads on Linux."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
import hashlib
import os
import re
import subprocess
import sys

from common import TABLE, check, inputs, means, read, timing_stats, write
from inputs import EXPECTED

MODES = {"PackSize8": "Fixed", "OptimalPackSize": "Prune-RMQ"}
METRICS = {"encode": "Write Encode", "write_io": "Write IO", "write": "Write Time",
           "read_io": "Read IO", "decode": "Read Decode", "read": "Read Time"}
TEST = "SprintzPackSize8VsOptimal."
TW_STREAMS = ("TW1", "TW2")


def split_tw(path, out, digest):
    """Split before duplication. Each range and each copy ends on a full page."""
    size = path.stat().st_size
    check(size > 0 and size % (2 * 1024 * 8) == 0, "Expected an even number of TW pages")
    out.mkdir()
    decoded = hashlib.sha256()
    with path.open("rb") as src:
        for name in TW_STREAMS:
            with (out / (name + ".bin")).open("xb") as dst:
                remaining = size // 2
                while remaining:
                    block = src.read(min(8 << 20, remaining))
                    check(block, "Truncated TW range")
                    decoded.update(block)
                    dst.write(block)
                    remaining -= len(block)
        check(not src.read(1) and decoded.hexdigest() == digest, "TW input changed during split")


def stream_samples(writes, reads, name, n, mode):
    a, b = [[r for r in batch if r["Dataset"] == name + ".bin" and r["Mode"] == mode]
            for batch in (writes, reads)]
    check(len(a) == len(b) == 50, "expected 50 samples per method and phase")
    size = int(a[0]["TsFile Size (bytes)"])
    check(0 < size < 2**32, "stream exceeds the 32-bit length field")
    check(all(int(r["Points"]) == n and int(r["TsFile Size (bytes)"]) == size
              and int(r["Read Passes"]) == 1 for r in a + b), "stream or pass count changed")
    for r in a + b:
        for phase_name, cpu in (("Write", "Encode"), ("Read", "Decode")):
            check(int(r[phase_name + " Time (ns)"]) == int(r[phase_name + " IO (ns)"]) +
                  int(r[f"{phase_name} {cpu} (ns)"]), "inconsistent phase times")
    # Direct reads round up each file independently, before the ranges are combined.
    check(all(int(r["Storage Read (bytes)"]) == (size+511)//512*512
              and int(r["Write Time (ns)"]) == 0 for r in b), "direct I/O accounting")
    return size, a, b


def summarize(writes, reads, counts, variation=None):
    """Sum both TW ranges within each round. Each dataset contributes one mean."""
    check(len(writes) == len(reads) == 100 * len(counts), "unexpected sample count")
    groups = {key: (key,) for key in counts if key not in TW_STREAMS}
    if any(key in counts for key in TW_STREAMS):
        check(all(key in counts for key in TW_STREAMS) and "TW" not in groups and
              counts["TW1"] == counts["TW2"], "Expected two equal TW ranges")
        groups["TW"] = TW_STREAMS
    result = []
    for name, parts in groups.items():
        n = sum(counts[key] for key in parts)
        for mode, method in MODES.items():
            files = [stream_samples(writes, reads, key, counts[key], mode) for key in parts]
            size = sum(item[0] for item in files)
            stats = {}
            for key, event in METRICS.items():
                phase = 1 if event.startswith("Write") else 2
                values = [sum(int(part[phase][i][event + " (ns)"]) for part in files) / n
                          for i in range(50)]
                stats[key + "_ns_per_point"] = mean(values)
                if variation is not None:
                    variation.append(dict(dataset=name, method=method, operation=key, **timing_stats(values)))
            result.append(dict(dataset=name, method=method, ratio=8*n/size, **stats))
    return result


def table_counts(folder):
    counts = {}
    for name, path in inputs(folder, TABLE):
        n, digest = EXPECTED[name]
        check(path.stat().st_size == 8 * n, f"Expected the full Table 2 sequence: {path}")
        with path.open("rb") as stream:
            check(hashlib.file_digest(stream, "sha256").hexdigest() == digest, f"Input mismatch: {path}")
        counts[name] = 2 * n
    return counts


def read_measurements(work, label, points, direct):
    text = (work / "run.log").read_text()
    check(f"dataset={label}.bin points={points} repeat=2 io_block_bytes=512" in text,
          f"Incorrect input or block size for {label}")
    order = re.findall(r"\[measure\] (\w+) dataset=(\w+)\.bin iter=(\d+)", text)
    pair = tuple(MODES)
    expected = [(mode, label, str(i)) for i in range(50)
                for mode in (pair if i < 25 else pair[::-1])]
    check(order == expected, f"Expected 25 rounds in each order for {label}")
    if direct:
        check("[read-only] prepare_untimed=1 read_passes=1 io_block_bytes=512" in text,
              f"Missing direct-read preparation check for {label}")
        for marker in ("[cache] eviction=PASS resident_pages=0 ", "[direct-cache] resident_pages_after=0 ",
                       "[storage-read]"):
            check(text.count(marker) == 100, f"Missing direct I/O checks for {label}: {marker}")
    else:
        check("[selector] exhaustive_match=PASS page_values=1024" in text, "missing exhaustive check")
    return read(work / "raw_samples.csv")


def phase(binary, folder, out, cpu, direct, counts, tw_folder):
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TSFILE_", "GTEST_"))}
    env.update(TSFILE_BENCHMARK_DATA_DIR=str(folder.resolve()), TSFILE_BENCHMARK_DATA_REPEAT="2",
               TSFILE_BENCHMARK_WARMUP="0", TSFILE_BENCHMARK_MEASURE_REPEATS="25",
               TSFILE_BENCHMARK_COLD_IO="1", TSFILE_WRITE_O_SYNC="1",
               TSFILE_WRITE_FSYNC_CHUNK_KB="0", TSFILE_WRITE_FSYNC_CHUNK_BYTES="512",
               TSFILE_READ_THRASH_MB="256", TSFILE_READ_IO_MATCH_WRITE_PCT="0",
               TSFILE_READ_IO_MATCH_MAX_PASSES="1", TSFILE_SPRINTZ_ENCODE_SIMD="0",
               TSFILE_SPRINTZ_DECODE_SIMD="1", TSFILE_BENCHMARK_FIXED_PACK_SIZE="8",
               TSFILE_BENCHMARK_MAX_PACK_SIZE="1024", TSFILE_BENCHMARK_PAGE_VALUES="1024")
    for key in ("READ_EVICT_FILE_CACHE", "BENCHMARK_READ_ONLY", "READ_DIRECT_IO"):
        env["TSFILE_" + key] = str(int(direct))
    command = ["nice", "-n", "10", "taskset", "-c", str(cpu), binary.resolve()]
    tests = "SprintzOptimalPackSizeTest.*:SprintzOptInt64CodecTest.*"
    if direct:
        tests += ":" + TEST + "FileCacheEvictionAndAccounting:" + TEST + "DirectReadAlignedAndTail"
    subprocess.run(command + ["--gtest_filter=" + tests], check=True, env=env, cwd=out)
    samples = []
    for label, points in counts.items():
        print(out.name, label, flush=True)
        work = out / label
        work.mkdir()
        source = tw_folder if label in TW_STREAMS else folder
        env.update(TSFILE_BENCHMARK_DATA_DIR=str(source.resolve()), TSFILE_DATASET_NAMES=label + ".bin",
                   TSFILE_BENCHMARK_OUTPUT_DIR=str(work.resolve()))
        log = work / "run.log"
        with log.open("x") as stream:
            subprocess.run(command + ["--gtest_filter=" + TEST + "CsvBenchmarkFairOrder"], env=env,
                           cwd=work, stdout=stream, stderr=subprocess.STDOUT, check=True)
        samples.extend(read_measurements(work, label, points, direct))
    write(out / "samples.csv", samples)
    return samples


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", type=int, required=True, help="CPU for writes and, by default, reads")
    parser.add_argument("--read-cpu", type=int, help="Optional CPU for the separate read phase")
    args = parser.parse_args()
    check(sys.platform == "linux" and sys.byteorder == "little", "Linux little-endian host required")
    read_cpu = args.cpu if args.read_cpu is None else args.read_cpu
    check({args.cpu, read_cpu} <= os.sched_getaffinity(0), "CPU outside allowed set")
    counts = table_counts(args.input)
    # The Fixed stream for two full copies of TW exceeds 2**32 - 1 bytes.
    total_tw = counts.pop("TW")
    counts.update({key: total_tw // 2 for key in TW_STREAMS})
    check(max(counts.values()) < 2**31 - 1, "duplicated column exceeds benchmark range")
    args.out.mkdir(parents=True, exist_ok=False)
    tw_folder = args.out / "tw-parts"
    split_tw(args.input / "TW.bin", tw_folder, EXPECTED["TW"][1])
    writes = phase(args.binary, args.input, args.out / "write", args.cpu, False, counts, tw_folder)
    reads = phase(args.binary, args.input, args.out / "read", read_cpu, True, counts, tw_folder)
    variation = []
    rows = summarize(writes, reads, counts, variation)
    write(args.out / "variation.csv", variation)
    write(args.out / "per_sequence.csv", rows)
    write(args.out / "means.csv", means(rows, ("method",), ["ratio", *(k+"_ns_per_point" for k in METRICS)]))


if __name__ == "__main__":
    main()
