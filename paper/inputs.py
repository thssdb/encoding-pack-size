"""Verify Table 2 inputs and optionally materialize the benchmark's int64 files."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv

from common import TABLE, check

# (point count, SHA-256 of the original little-endian signed 64-bit sequence)
EXPECTED = {
    "AB": (465536755, "878623eb25af27427954458bd576a94dc502fb005de3cfc1b7794c5aec041309"),
    "CS": (100000, "b445767dc4333060251015af8a6b0458a751e41723c935798ee0fe8ec559449d"),
    "CV": (581012, "e7aa2cb6f5925d3685ac976c66caff74ed313cf56bdd73aecf940b87c24234a8"),
    "FS": (180131, "a29e0bf966ce47a8bf7c2655884f0f63ff87b7893d59473e6670ff219486874b"),
    "MT": (48204, "37837b1024cd695b36a722caf80a556a4498464b018eb1df148b421505d0da4a"),
    "NY": (1000550578, "066eb392a353a609c684b39d485a6ab64f8e9eae219c50e3300622ccd6ddec87"),
    "ON": (1623543, "0ca8c01d2fe888a074cf7b9719789bb3a9b25f0c0bc141d3150f72d9ff7a72b4"),
    "QQ": (1802050, "4d6816baf71dd8e9b07bcbd635932b2f97c75d8cef05801827f09ec7060b37ed"),
    "RF": (103079, "471f04ad67d63873a2b303d6adb5eb9dc4194d48b76d18f361e815575ea88043"),
    "UK": (126476, "5aca060674df24ec7be0f0cedebb625ae6da3192398cd425d2db4e482953ffda"),
}


# Alibaba Block Traces, January 2020, disk 206 (CacheMon oracleGeneral format).
AB_URL = (
    "https://s3.amazonaws.com/cache-datasets/cache_dataset_oracleGeneral/"
    "2020_alibabaBlock/alibabaBlock_206.oracleGeneral.zst"
)
AB_ARCHIVE_SHA256 = "60de6a58a53178dc5306825b324310c78919e6e958cbc615fa6fa8e96ec405a8"
# Padding-free 24-byte records. The request size is an unsigned integer in bytes.
AB_RECORD = np.dtype([("timestamp", "<u4"), ("object_id", "<u8"),
                      ("request_size", "<u4"), ("next_access", "<i8")])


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


def verify_ab(source, expected_archive, expected_values, dst=None):
    """Verify the compressed trace and its complete request-size column in one pass."""
    archive_digest = hashlib.sha256()
    value_digest = hashlib.sha256()
    count = 0

    def hash_compressed(chunk):
        archive_digest.update(chunk)
        return chunk

    with (pa.input_stream(source, compression=None) as raw,
          pa.TransformInputStream(raw, hash_compressed) as hashed,
          pa.CompressedInputStream(hashed, "zstd") as records):
        while block := records.read(AB_RECORD.itemsize * 131072):
            check(len(block) % AB_RECORD.itemsize == 0, "Incomplete AB record")
            sizes = np.frombuffer(block, dtype=AB_RECORD)["request_size"].astype("<i8")
            value_digest.update(sizes)
            count += len(sizes)
            if dst is not None:
                dst.write(sizes)
    check(archive_digest.hexdigest() == expected_archive, "AB trace archive SHA-256 mismatch")
    check((count, value_digest.hexdigest()) == expected_values,
          f"AB input mismatch: {count} points, SHA-256 {value_digest.hexdigest()}")


def verify_dataset(label, folder, trace, dst=None):
    if label == "AB":
        source = trace.open("rb") if trace is not None else urlopen(AB_URL, timeout=120)
        with source:
            verify_ab(source, AB_ARCHIVE_SHA256, EXPECTED[label], dst)
    else:
        verify(sources(folder, label), EXPECTED[label], dst)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("TestData"))
    cli.add_argument("--datasets", nargs="+", choices=TABLE, default=TABLE)
    cli.add_argument("--ab-trace", type=Path, metavar="TRACE.zst",
                     help="Read the Alibaba disk 206 trace locally (default: stream it from CacheMon)")
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-only", action="store_true")
    action.add_argument("--out", type=Path, help="New directory for the verified .bin files")
    args = cli.parse_args()
    check(len(set(args.datasets)) == len(args.datasets), "Duplicate dataset")
    if args.out:
        args.out.mkdir(parents=True)
    for label in args.datasets:
        if args.out:
            with TemporaryDirectory(dir=args.out) as temp:
                path = Path(temp) / (label + ".bin")
                with path.open("xb") as dst:
                    verify_dataset(label, args.source, args.ab_trace, dst)
                path.rename(args.out / path.name)
        else:
            verify_dataset(label, args.source, args.ab_trace)
        print(label, *EXPECTED[label], "OK", flush=True)


if __name__ == "__main__":
    main()
