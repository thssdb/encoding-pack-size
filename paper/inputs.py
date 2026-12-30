"""Verify Table 2 inputs and optionally materialize the benchmark's int64 files."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv

from common import TABLE, check, write

# (point count, SHA-256 of the original little-endian signed 64-bit sequence)
EXPECTED = {
    "AB": (465536755, "878623eb25af27427954458bd576a94dc502fb005de3cfc1b7794c5aec041309"),
    "CS": (100000, "b445767dc4333060251015af8a6b0458a751e41723c935798ee0fe8ec559449d"),
    "CV": (581012, "e7aa2cb6f5925d3685ac976c66caff74ed313cf56bdd73aecf940b87c24234a8"),
    "FS": (180131, "a29e0bf966ce47a8bf7c2655884f0f63ff87b7893d59473e6670ff219486874b"),
    "MA": (650000, "29a4b443d57788456b3f7e3e91bfd47f5b24a953e25a7d9084c148a7276fdb8d"),
    "MS": (230400, "110698fd480491193f31da3ea38e51364a6735618afb347b0a9d227eed5039dd"),
    "MT": (48204, "37837b1024cd695b36a722caf80a556a4498464b018eb1df148b421505d0da4a"),
    "ON": (1623543, "0ca8c01d2fe888a074cf7b9719789bb3a9b25f0c0bc141d3150f72d9ff7a72b4"),
    "RF": (103079, "471f04ad67d63873a2b303d6adb5eb9dc4194d48b76d18f361e815575ea88043"),
    "TW": (1006426112, "27187f69d381e698b96e4b0d8f3b12837644ac448a851d9aaadf0b8011b6e69e"),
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


# PhysioNet version 1.0.0, second channel of two-channel WFDB format 212.
# Each row gives the database, record name and SHA-256 of the .dat file.
ECG = {
    "MA": ("mitdb", "113", "f5509b71dabaaa11c53f687ee17aab0071bce3d471e2ab77c71a6434f5b7aacf"),
    "MS": ("svdb", "803", "610bd1fb13c65e1b7b53f8a5004020d3e8aaaca9786fe538da3fa3161ab6a63d"),
}
TW_URL = "https://s3.amazonaws.com/cache-datasets/cache_dataset_oracleGeneral/2020_twitter/"
# Cluster order is significant. Published rows, full archive digest, retained int64 digest.
TW_PARTS = {
    28: (547922220, "29270e9bbb440d004eb8f88d64bee4af7cf9d26fc03967790bb7601b515ebb62",
         "789437fcfef75cc7fd38aecd58ace01ee40eaad36c99e92c1a0edaf182e4380d"),
    30: (239772077, "bd1d2ed5e158d2861769ae7ac8d9553ad68031a9d5c8f4070349a694daa76045",
         "18ff6ccfdf31dd88c687a9d9515c3f0bd3b551058cbce914e2ed1f1974860bc4"),
    44: (548789525, "bbbf4bb0682e7a6b229141787532734c03638ade29f5ef4669e06e714242041e",
         "8df4137fe583524a4f74292c55f1bd38f0b0b0d225ee516c664792291627547a"),
    46: (676371275, "7d6c1e5759aba0ffc67e87eee457f6fa8f097b8e58072b653f52f6869a5ea99a",
         "988512ecd6df4d97c272b6cbd6b9d086083f6f8a848f1050bc19d2a887685710"),
}


def verify_ecg(label, folder, dst):
    database, record, digest = ECG[label]
    name = record + ".dat"
    url = f"https://physionet.org/files/{database}/1.0.0/{name}"
    with (urlopen(url, timeout=120) if folder is None else (folder / name).open("rb")) as src:
        data = src.read(3 * EXPECTED[label][0] + 1)
    check(hashlib.sha256(data).hexdigest() == digest, f"{label} ECG file SHA-256 mismatch")
    # Two 12-bit samples share three bytes. Keep the signed ADC code without scaling.
    frames = np.frombuffer(data, dtype="u1").reshape(-1, 3)
    values = frames[:, 2].astype("<i8") | ((frames[:, 1].astype("<i8") >> 4) << 8)
    values[values >= 2048] -= 4096
    check((len(values), hashlib.sha256(values).hexdigest()) == EXPECTED[label],
          f"{label} ECG channel mismatch")
    if dst is not None:
        dst.write(values)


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


def verify_trace(source, label, archive_sha, rows, expected, dst, combined=None):
    """Read all oracleGeneral records, retaining only the requested prefix."""
    archive_digest = hashlib.sha256()
    value_digest = hashlib.sha256()
    count = 0
    keep, column_sha = expected
    check(0 < keep <= rows, f"Invalid {label} prefix")

    def hash_compressed(chunk):
        archive_digest.update(chunk)
        return chunk

    with (pa.input_stream(source, compression=None) as raw,
          pa.TransformInputStream(raw, hash_compressed) as hashed,
          pa.CompressedInputStream(hashed, "zstd") as records):
        while block := records.read(AB_RECORD.itemsize * 131072):
            check(len(block) % AB_RECORD.itemsize == 0, f"Incomplete {label} record")
            data = np.frombuffer(block, dtype=AB_RECORD)
            if count < keep:
                sizes = data["request_size"][:keep-count].astype("<i8")
                value_digest.update(sizes)
                if combined is not None:
                    combined.update(sizes)
                if dst is not None:
                    dst.write(sizes)
            count += len(data)
    check(archive_digest.hexdigest() == archive_sha, f"{label} trace archive SHA-256 mismatch")
    check(count == rows and value_digest.hexdigest() == column_sha,
          f"{label} input mismatch: {count} records, SHA-256 {value_digest.hexdigest()}")


def verify_ab(source, expected_archive, expected_values, dst=None):
    verify_trace(source, "AB", expected_archive, expected_values[0], expected_values, dst)


def verify_tw(folder, dst):
    digest = hashlib.sha256()
    total = 0
    for cluster, (rows, archive_sha, column_sha) in TW_PARTS.items():
        keep = (rows // 2 // 1024) * 1024
        name = f"cluster{cluster}.oracleGeneral.sample10.zst"
        with (urlopen(TW_URL + name, timeout=120) if folder is None else (folder / name).open("rb")) as src:
            verify_trace(src, f"TW cluster {cluster}", archive_sha, rows, (keep, column_sha), dst, digest)
        total += keep
    check((total, digest.hexdigest()) == EXPECTED["TW"], "TW input mismatch after concatenation")


def verify_dataset(label, folder, trace, dst=None, *, ecg_dir=None, tw_dir=None):
    if label == "AB":
        with (trace.open("rb") if trace is not None else urlopen(AB_URL, timeout=120)) as source:
            verify_ab(source, AB_ARCHIVE_SHA256, EXPECTED[label], dst)
    elif label in ECG:
        verify_ecg(label, ecg_dir, dst)
    elif label == "TW":
        verify_tw(tw_dir, dst)
    else:
        verify([folder / (label + ".csv")], EXPECTED[label], dst)


def describe(label, path):
    """Summarize bit widths of offsets from each page minimum, including a partial tail."""
    counts = np.zeros(65, dtype=np.int64)
    with path.open("rb") as stream:
        while (values := np.fromfile(stream, dtype="<i8", count=1024 * 1024)).size:
            whole = values.size // 1024 * 1024
            for pages in (values[:whole].reshape(-1, 1024), values[whole:][None, :]):
                if pages.size:
                    offsets = pages - pages.min(axis=1, keepdims=True)
                    # The Table 2 offsets are small enough for exact binary64 conversion.
                    check(offsets.min() >= 0 and offsets.max() < 2**53, f"Invalid offset in {label}")
                    widths = np.frexp(offsets)[1]
                    counts += np.bincount(widths.ravel(), minlength=65)
    n, digest = EXPECTED[label]
    check(counts.sum() == n, f"Unexpected Table 2 count for {label}")
    average = sum(i * int(c) for i, c in enumerate(counts)) / n
    variance = sum((i - average)**2 * int(c) for i, c in enumerate(counts)) / n
    return dict(dataset=label, points=n, pages=(n+1023)//1024, max_width=int(counts.nonzero()[0][-1]),
                sd_width=f"{variance**0.5:.2f}", sha256=digest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("TestData"))
    cli.add_argument("--datasets", nargs="+", choices=TABLE, default=TABLE)
    cli.add_argument("--ab-trace", type=Path, metavar="TRACE.zst",
                     help="Read the Alibaba disk 206 trace locally (default: stream it from CacheMon)")
    cli.add_argument("--ecg-dir", type=Path, help="Local PhysioNet files 113.dat and 803.dat")
    cli.add_argument("--tw-dir", type=Path, help="Local CacheMon cluster*.oracleGeneral.sample10.zst files")
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-only", action="store_true")
    action.add_argument("--out", type=Path, help="New directory for the verified .bin files")
    args = cli.parse_args()
    check(len(set(args.datasets)) == len(args.datasets), "Duplicate dataset")
    if args.out:
        args.out.mkdir(parents=True)
    summary = []
    options = dict(ecg_dir=args.ecg_dir, tw_dir=args.tw_dir)
    for label in args.datasets:
        if args.out:
            with TemporaryDirectory(dir=args.out) as temp:
                path = Path(temp) / (label + ".bin")
                with path.open("xb") as dst:
                    verify_dataset(label, args.source, args.ab_trace, dst, **options)
                summary.append(describe(label, path))
                path.rename(args.out / path.name)
        else:
            verify_dataset(label, args.source, args.ab_trace, **options)
        print(label, *EXPECTED[label], "OK", flush=True)
    if args.out:
        write(args.out / "table2.csv", summary)


if __name__ == "__main__":
    main()
