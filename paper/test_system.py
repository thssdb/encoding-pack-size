"""Check the single-copy Figure 18 protocol with synthetic samples."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from common import write
import system


class SystemTests(unittest.TestCase):
    def test_single_copy_tw_and_environment(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            content = b"\0" * (1024 * 8)
            (p / "TW.bin").write_bytes(content)
            signature = (1024, hashlib.sha256(content).hexdigest())
            with patch.object(system, "TABLE", ("TW",)), patch.dict(system.EXPECTED, TW=signature):
                self.assertEqual(system.table_counts(p), {"TW": 1024})
            for direct in (True, False):
                env = system.environment(p, direct)
                self.assertEqual(env["TSFILE_BENCHMARK_DATA_REPEAT"], "1")
                self.assertEqual(env["TSFILE_WRITE_FSYNC_CHUNK_BYTES"], "4096")
                self.assertEqual(env["TSFILE_BENCHMARK_MEASURE_REPEATS"], "25")
                self.assertEqual(env["TSFILE_BENCHMARK_WARMUP"], "0")
                self.assertEqual(env["TSFILE_WRITE_O_SYNC"], "1")
                self.assertEqual(env["TSFILE_READ_IO_MATCH_MAX_PASSES"], "1")
                for name in ("BENCHMARK_READ_ONLY", "READ_DIRECT_IO", "READ_EVICT_FILE_CACHE"):
                    self.assertEqual(env["TSFILE_" + name], str(int(direct)))

    def setUp(self):
        self.counts = {"TW": 1025}
        self.writes, self.reads = [], []
        for i in range(50):
            modes = list(system.MODES)
            for mode in (modes if i < 25 else modes[::-1]):
                size = 4097 if mode == "PackSize8" else 4096
                row = {"Dataset": "TW.bin", "Mode": mode, "Points": 1025,
                       "TsFile Size (bytes)": size, "Read Passes": 1,
                       "Read Time (ns)": 12, "Read Decode (ns)": 5, "Read IO (ns)": 7}
                self.writes.append({**row, "Write Time (ns)": i+11, "Write Encode (ns)": i+1,
                                    "Write IO (ns)": 10, "Write Syscall (ns)": 8, "Write Sync (ns)": 2})
                self.reads.append({**row, "Write Time (ns)": 0, "Write Encode (ns)": 0,
                                   "Write IO (ns)": 0, "Storage Read (bytes)": 8192 if size > 4096 else 4096})

    def test_logical_lengths_and_phase_means(self):
        variation, streams = [], []
        rows = system.summarize(self.writes, self.reads, self.counts, variation, streams)
        self.assertEqual([r["method"] for r in rows], ["Fixed", "Prune-RMQ"])
        self.assertEqual([r["requests_per_pass"] for r in streams], [2, 1])
        for row, size in zip(rows, (4097, 4096)):
            self.assertEqual(row["ratio"], 8*1025/size)
            self.assertAlmostEqual(row["write_ns_per_point"], 35.5/1025)
            self.assertAlmostEqual(row["read_ns_per_point"], 12/1025)
        self.assertEqual(len(variation), 12)
        self.assertTrue(all(r["rounds"] == 50 for r in variation))
        self.assertTrue(all(r["sd_ns_per_point"] > 0 for r in variation if r["operation"] == "write"))

    def test_reject_partial_input_or_legacy_counters(self):
        with self.assertRaises(ValueError):
            system.summarize(self.writes[:-1], self.reads, self.counts)
        for field, bad in [("Storage Read (bytes)", 4608), ("Points", 2050), ("Read Passes", 2),
                           ("Read Time (ns)", 13), ("TsFile Size (bytes)", 4098)]:
            rows = [{**self.reads[0], field: bad}, *self.reads[1:]]
            with self.subTest(field=field), self.assertRaises(ValueError):
                system.summarize(self.writes, rows, self.counts)

    def test_order_and_checkpoints(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "checkpoint.csv", self.writes)
            write(root / "raw_samples.csv", sorted(self.writes, key=lambda r: r["Mode"]))
            lines = ["[benchmark] dataset=TW.bin points=1025 repeat=1 io_block_bytes=4096",
                     "[selector] exhaustive_match=PASS page_values=1024"]
            lines += [f"[measure] {r['Mode']} dataset=TW.bin iter={j//2}" for j, r in enumerate(self.writes)]
            lines.append("[  PASSED  ] 1 test.")
            log = root / "run.log"
            text = "\n".join(lines)
            log.write_text(text)
            self.assertEqual(len(system.read_measurements(root, "TW", 1025, False)), 100)
            for marker, replacement in (("iter=25", "iter=26"), ("repeat=1", "repeat=2"), ("4096", "512")):
                log.write_text(text.replace(marker, replacement))
                with self.assertRaises(ValueError):
                    system.read_measurements(root, "TW", 1025, False)
            log.write_text(text)
            checkpoint = root / "checkpoint.csv"
            checkpoint.write_text(checkpoint.read_text().replace("PackSize8", "OptimalPackSize", 1))
            with self.assertRaises(ValueError):
                system.read_measurements(root, "TW", 1025, False)


if __name__ == "__main__":
    unittest.main()
