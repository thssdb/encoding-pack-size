"""Table 2 input tests for the Alibaba Block Traces request-size column."""

import hashlib
import io
import struct
import unittest
from unittest.mock import patch

import pyarrow as pa

import inputs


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


if __name__ == "__main__":
    unittest.main()
