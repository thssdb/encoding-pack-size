"""Reduce the six Figure 17 timing logs to sequence means and figure inputs."""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import TABLE, check, timing_stats, write
from inputs import EXPECTED

CODECS = {"fl": "FastLanes", "sc": "SIMDComp", "galp": "G-ALP"}
POLICIES = ("Fixed", "Prune-RMQ")
BACKENDS = ("Scalar", "SIMD")
TIMES = ("encode_ns", "search_ns", "host_decode_ns", "cuda_decode_ns")
METRICS = ("ratio", "cpu_compression_total_ns", "search_replay_ns", "compression_excluding_search_ns",
           "cpu_decompression_ns", "galp_cuda_decode_incl_transfers_ns")
GROUP = 32768


def read_part(folder, codec, part, sizes, rounds):
    path = folder / f"{codec}-{part}" / "totals.csv"
    seen, lengths = {}, {}
    with path.open(newline="") as src:
        for row in csv.DictReader(src):
            ds = row["dataset"]
            check(ds in sizes and (row["codec"], row["part"]) == (codec, part), f"Invalid input in {path}")
            a, v, r = (int(row[k]) for k in ("adaptive", "simd", "round"))
            key = ds, a, v, r
            check(a in (0, 1) and v in (0, 1) and 0 <= r < rounds and key not in seen, f"Invalid {key}")
            n = sizes[ds]
            points = n - n % GROUP if part == "full" else n % GROUP
            check(int(row["points"]) == points and int(row["groups"]) == (points + GROUP-1) // GROUP,
                  f"Incomplete coverage for {key}")
            size = int(row["bytes"])
            check(size > 0 and lengths.setdefault((ds, a), size) == size, f"Inconsistent bytes for {key}")
            enc, search, dec, gpu = (int(row[k]) for k in TIMES)
            check(enc > 0 and dec > 0 and gpu >= 0 and search >= 0 and
                  (gpu > 0) == (codec == "galp") and (search > 0) == bool(a), f"Invalid timing for {key}")
            seen[key] = size, enc, search, dec, gpu
    check(len(seen) == 4 * rounds * len(sizes), f"Incomplete measurements in {path}")
    return seen


def averages(rows):
    return {name: mean(row[name] for row in rows) if rows[0][name] != "" else "" for name in METRICS}


def summarize(folder, sizes, rounds=50, variation=None):
    datasets, overall = [], []
    for code, codec in CODECS.items():
        full, tail = [read_part(folder, code, part, sizes, rounds) for part in ("full", "tail")]
        for a, v in product(range(2), repeat=2):
            tag = dict(codec=codec, policy=POLICIES[a], backend=BACKENDS[v])
            group = []
            for ds, n in sizes.items():
                samples = []
                for r in range(rounds):
                    k = ds, a, v, r
                    size, enc, search, dec, gpu = map(sum, zip(full[k], tail[k]))
                    samples.append(dict(zip(METRICS, (8*n/size, enc/n, search/n, (enc-search)/n,
                                                      dec/n, gpu/n if code == "galp" else ""))))
                if variation is not None:
                    for metric in METRICS[1:]:
                        if samples[0][metric] != "":
                            values = [row[metric] for row in samples]
                            variation.append(dict(dataset=ds, **tag, operation=metric.removesuffix("_ns"),
                                                  **timing_stats(values)))
                group.append(dict(**tag, dataset=ds, **averages(samples), points=n, compressed_bytes=size))
            datasets.extend(group)
            overall.append(dict(**tag, **averages(group)))
    return datasets, overall


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, required=True, help="Output directory of run.py")
    cli.add_argument("--out", type=Path, required=True, help="New directory for per_dataset.csv and timings.csv")
    args = cli.parse_args()
    variation = []
    per, overall = summarize(args.raw, {ds: EXPECTED[ds][0] for ds in TABLE}, variation=variation)
    args.out.mkdir(parents=True)
    write(args.out / "variation.csv", sorted(variation, key=lambda row: row["dataset"]))
    write(args.out / "per_dataset.csv", per)
    write(args.out / "timings.csv", overall)
    print(f"Wrote {len(per)} per-sequence and {len(overall)} overall rows")


if __name__ == "__main__":
    main()
