"""Verify Table 2 CSV inputs and optionally materialize the benchmark's int64 files."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.csv as csv

from common import TABLE, check

# (point count, SHA-256 of the original little-endian signed 64-bit sequence)
EXPECTED = {
    "UK": (126476, "5aca060674df24ec7be0f0cedebb625ae6da3192398cd425d2db4e482953ffda"),
    "ON": (1623543, "0ca8c01d2fe888a074cf7b9719789bb3a9b25f0c0bc141d3150f72d9ff7a72b4"),
    "NY": (1000550578, "066eb392a353a609c684b39d485a6ab64f8e9eae219c50e3300622ccd6ddec87"),
    "EP": (100000, "d487c13d14fde8b755fadda299f72ae954bfc29632555e7a3310ed4e657b4c35"),
    "MT": (48204, "37837b1024cd695b36a722caf80a556a4498464b018eb1df148b421505d0da4a"),
    "CV": (581012, "e7aa2cb6f5925d3685ac976c66caff74ed313cf56bdd73aecf940b87c24234a8"),
    "QQ": (1802050, "4d6816baf71dd8e9b07bcbd635932b2f97c75d8cef05801827f09ec7060b37ed"),
    "CS": (100000, "b445767dc4333060251015af8a6b0458a751e41723c935798ee0fe8ec559449d"),
    "RF": (103079, "471f04ad67d63873a2b303d6adb5eb9dc4194d48b76d18f361e815575ea88043"),
    "FS": (180131, "a29e0bf966ce47a8bf7c2655884f0f63ff87b7893d59473e6670ff219486874b"),
}


def sources(folder, label):
    if label != "NY":
        return [folder / (label + ".csv")]
    parts = [
        folder / "NY" / f"{year}-{month:02}.csv.gz"
        for year in range(2010, 2016)
        for month in range(1, 13)
    ]
    check(
        sorted((folder / "NY").glob("*.csv.gz")) == parts, "Expected 72 NY shards, 2010-01 to 2015-12"
    )
    return parts


def verify(files, expected, dst=None):
    digest = hashlib.sha256()
    n = 0
    for path in files:
        with csv.open_csv(
            str(path),
            read_options=csv.ReadOptions(column_names=["value"]),
            parse_options=csv.ParseOptions(ignore_empty_lines=False),
            convert_options=csv.ConvertOptions(column_types={"value": pa.int64()}),
        ) as reader:
            for batch in reader:
                values = batch.column(0)
                check(not values.null_count, f"Missing integer in {path}")
                raw = values.to_numpy().astype("<i8", copy=False)
                n += len(raw)
                digest.update(raw)
                if dst is not None:
                    dst.write(raw)
    check(
        (n, digest.hexdigest()) == expected, f"Input mismatch: {n} points, SHA-256 {digest.hexdigest()}"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("TestData"))
    cli.add_argument("--datasets", nargs="+", choices=TABLE, default=TABLE)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-only", action="store_true")
    action.add_argument("--out", type=Path, help="New directory for the verified .bin files")
    args = cli.parse_args()
    check(len(set(args.datasets)) == len(args.datasets), "Duplicate dataset")
    if args.out:
        args.out.mkdir(parents=True)
    for label in args.datasets:
        files = sources(args.source, label)
        if args.out:
            with TemporaryDirectory(dir=args.out) as temp:
                path = Path(temp) / (label + ".bin")
                with path.open("xb") as dst:
                    verify(files, EXPECTED[label], dst)
                path.rename(args.out / path.name)
        else:
            verify(files, EXPECTED[label])
        print(label, *EXPECTED[label], "OK", flush=True)


if __name__ == "__main__":
    main()
