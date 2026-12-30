"""Table 2 input tests for signed ECG signals and unsigned trace fields."""

import hashlib
import io
import struct
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa

import inputs
from common import read


def compress(data):
    return pa.compress(data, codec="zstd", asbytes=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class AlibabaInputTests(unittest.TestCase):
    def setUp(self):
        self.raw = b"".join([
            struct.pack("<IQIq", 1, 43, 4096, 7),
            struct.pack("<IQIq", 2, 31, 2**32 - 1, -1),
            struct.pack("<IQIq", 2, 43, 4096, -1),
        ])
        self.column = struct.pack("<qqq", 4096, 2**32 - 1, 4096)
        self.archive = compress(self.raw)
        self.expected = (3, digest(self.column))

    def test_streamed_source_keeps_order_duplicates_and_unsigned_lengths(self):
        output = io.BytesIO()
        with patch.object(inputs, "urlopen", return_value=io.BytesIO(self.archive)) as request, \
             patch.object(inputs, "AB_ARCHIVE_SHA256", digest(self.archive)), \
             patch.dict(inputs.EXPECTED, AB=self.expected):
            inputs.verify_dataset("AB", None, None, output)
        request.assert_called_once_with(inputs.AB_URL, timeout=120)
        self.assertEqual(output.getvalue(), self.column)

    def test_rejects_incomplete_record(self):
        archive = compress(self.raw[:-1])
        with self.assertRaisesRegex(ValueError, "Incomplete AB record"):
            inputs.verify_ab(io.BytesIO(archive), digest(archive), self.expected)

    def test_rejects_changed_archive_with_same_request_sizes(self):
        archive = compress(bytes([3]) + self.raw[1:])
        with self.assertRaisesRegex(ValueError, "archive SHA-256 mismatch"):
            inputs.verify_ab(io.BytesIO(archive), digest(self.archive), self.expected)

    def test_rejects_wrong_sequence(self):
        with self.assertRaisesRegex(ValueError, "AB input mismatch"):
            inputs.verify_ab(io.BytesIO(self.archive), digest(self.archive), (4, digest(self.column)))


class ManifestTests(unittest.TestCase):
    def test_column_signatures_and_tw_order(self):
        rows = read(Path(__file__).with_name("table2.csv"))
        self.assertEqual([r["dataset"] for r in rows], list(inputs.TABLE))
        self.assertEqual({r["dataset"]: (int(r["points"]), r["sha256"]) for r in rows},
                         inputs.EXPECTED)
        self.assertEqual(list(inputs.TW_PARTS), [28, 30, 44, 46])
        sizes = [n // 2048 * 1024 for n, _, _ in inputs.TW_PARTS.values()]
        self.assertEqual(sizes, [273960960, 119885824, 274394112, 338185216])
        self.assertEqual(sum(sizes), inputs.EXPECTED["TW"][0])

    def test_widths_include_zero_offsets_and_restart_at_tail(self):
        # The last singleton is a new page. Its only offset must be zero.
        raw = struct.pack("<1025q", *([-2, 1] * 512), 9000)
        with TemporaryDirectory() as temp, patch.dict(inputs.EXPECTED, example=(1025, digest(raw))):
            path = Path(temp) / "example.bin"
            path.write_bytes(raw)
            row = inputs.describe("example", path)
            self.assertEqual((row["pages"], row["max_width"], row["sd_width"]), (2, 2, "1.00"))


class ChannelTests(unittest.TestCase):
    def test_second_channel_signed_format_212(self):
        # The low nibble of the middle byte belongs to the other channel.
        raw = bytes([1, 15, 2, 3, 0xFF, 245, 200, 0x80, 0, 4, 0x70, 255])
        column = struct.pack("<4q", 2, -11, -2048, 2047)
        with TemporaryDirectory() as root, patch.dict(inputs.EXPECTED, MS=(4, digest(column))), \
                patch.dict(inputs.ECG, MS=("svdb", "803", digest(raw))):
            path = Path(root) / "803.dat"
            path.write_bytes(raw)
            dst = io.BytesIO()
            inputs.verify_dataset("MS", None, None, dst, ecg_dir=path.parent)
            self.assertEqual(dst.getvalue(), column)
            path.write_bytes(raw[:-1])
            with self.assertRaisesRegex(ValueError, "ECG"):
                inputs.verify_dataset("MS", None, None, ecg_dir=path.parent)

    def test_twitter_first_half_then_page_alignment_per_cluster(self):
        # 4,095 and 4,098 records retain one and two pages, respectively.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            columns, parts = [], {}
            for k, n in [(28, 4095), (30, 4098)]:
                sizes = [2**32 - 1 - k - j for j in range(n)]
                raw = b"".join(struct.pack("<IQIq", j, 7, v, -1) for j, v in enumerate(sizes))
                zst = compress(raw)
                (root / f"cluster{k}.oracleGeneral.sample10.zst").write_bytes(zst)
                keep = sizes[:1024 if k == 28 else 2048]
                column = struct.pack(f"<{len(keep)}q", *keep)
                columns.append(column)
                parts[k] = (n, digest(zst), digest(column))
            expected = b"".join(columns)
            with patch.dict(inputs.EXPECTED, TW=(3072, digest(expected))), \
                    patch.object(inputs, "TW_PARTS", parts):
                dst = io.BytesIO()
                inputs.verify_dataset("TW", None, None, dst, tw_dir=root)
                self.assertEqual(dst.getvalue(), expected)
                with patch.object(inputs, "TW_PARTS", dict(reversed(parts.items()))):
                    with self.assertRaisesRegex(ValueError, "TW input mismatch"):
                        inputs.verify_dataset("TW", None, None, tw_dir=root)
                (root / "cluster30.oracleGeneral.sample10.zst").write_bytes(compress(raw[:-24]))
                with self.assertRaises(ValueError):
                    inputs.verify_dataset("TW", None, None, tw_dir=root)


if __name__ == "__main__":
    unittest.main()
