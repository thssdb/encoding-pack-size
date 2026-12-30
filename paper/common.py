"""Shared I/O for the paper benchmarks. Measurements are generated locally."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, stdev

TABLE = ("AB", "CS", "CV", "FS", "MA", "MS", "MT", "ON", "RF", "TW")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inputs(folder, labels):
    for label in labels:
        path = folder / (label + ".bin")
        size = path.stat().st_size
        check(size > 0 and size % 8 == 0, f"empty or truncated int64 input: {path}")
        yield label, path.resolve()


def read(path):
    with Path(path).open(newline="") as src:
        return list(csv.DictReader(src))


def write(path, rows):
    with path.open("x", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def timing_stats(values):
    """Summarize the complete rounds for one operation on one dataset, in ns/point."""
    return dict(rounds=len(values), mean_ns_per_point=mean(values), sd_ns_per_point=stdev(values))


def means(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [dict(zip(keys, group), **{k: mean(row[k] for row in records) for k in metrics})
            for group, records in groups.items()]
