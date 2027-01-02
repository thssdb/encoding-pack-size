"""Check the single-copy Figure 18 protocol with synthetic samples."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from common import read, write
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
                self.assertEqual(len(env["TSFILE_BENCHMARK_METHOD_ORDER"]), 150)
                self.assertEqual(env["TSFILE_BENCHMARK_DATA_REPEAT"], "1")
                self.assertEqual(env["TSFILE_WRITE_FSYNC_CHUNK_BYTES"], "4096")
                self.assertEqual(env["TSFILE_BENCHMARK_MEASURE_REPEATS"], "50")
                self.assertEqual(env["TSFILE_BENCHMARK_WARMUP"], "0")
                self.assertEqual(env["TSFILE_WRITE_O_SYNC"], "1")
                self.assertEqual(env["TSFILE_READ_IO_MATCH_MAX_PASSES"], "1")
                for name in ("BENCHMARK_READ_ONLY", "READ_DIRECT_IO", "READ_EVICT_FILE_CACHE"):
                    self.assertEqual(env["TSFILE_" + name], str(int(direct)))

    def setUp(self):
        self.counts = {"TW": 1025}
        self.writes, self.reads = [], []
        for i, group in enumerate(system.method_order()):
            for mode in group:
                size = {"PackSize8": 4097, "PrunePow2": 4096, "OptimalPackSize": 4095}[mode]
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
        self.assertEqual([r["method"] for r in rows], ["Fixed", "Prune-Pow2", "Prune-RMQ"])
        self.assertEqual([r["requests_per_pass"] for r in streams], [2, 1, 1])
        for row, size in zip(rows, (4097, 4096, 4095)):
            self.assertEqual(row["ratio"], 8*1025/size)
            self.assertAlmostEqual(row["write_ns_per_point"], 35.5/1025)
            self.assertAlmostEqual(row["read_ns_per_point"], 12/1025)
        self.assertEqual(len(variation), 18)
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

    def test_method_order(self):
        order = system.method_order()
        self.assertEqual(len(order), 50)
        self.assertEqual(order, system.method_order())
        for group in order:
            self.assertCountEqual(group, system.MODES)
        for i in range(0, 48, 6):
            self.assertEqual(len(set(order[i:i+6])), 6)
        for pos in range(3):
            self.assertEqual(sorted([g[pos] for g in order].count(m) for m in system.MODES), [16, 17, 17])
        for direct in (False, True):
            sequence = system.environment(Path.cwd(), direct)["TSFILE_BENCHMARK_METHOD_ORDER"]
            self.assertEqual([tuple(system.MODES)[int(x)] for x in sequence],
                             [m for group in order for m in group])

    def test_complete_rounds(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for direct, batch in ((False, self.writes), (True, self.reads)):
                folder = root / str(direct)
                folder.mkdir()
                write(folder / "raw_samples.csv", batch)
                write(folder / "checkpoint.csv", batch)
                lines = ["dataset=TW.bin points=1025 repeat=1 io_block_bytes=4096"]
                if direct:
                    lines.append("[read-only] prepare_untimed=1 read_passes=1 io_block_bytes=4096")
                else:
                    lines += ["[selector] exhaustive_match=PASS page_values=1024"] * 2
                for i, r in enumerate(batch):
                    lines.append(f"[measure] {r['Mode']} dataset=TW.bin iter={i//3} pos={i%3}")
                    if direct:
                        lines += ["[cache] eviction=PASS resident_pages=0 ",
                                  "[direct-cache] resident_pages_after=0 ",
                                  f"[storage-read] mode={r['Mode']} file_bytes={r['TsFile Size (bytes)']} "
                                  f"read_bytes={r['Storage Read (bytes)']} passes=1"]
                lines.append("[  PASSED  ] 1 test.")
                log = folder / "run.log"
                good = "\n".join(lines)
                log.write_text(good)
                self.assertEqual(len(system.read_measurements(folder, "TW", 1025, direct)), 150)
                for key in ("pos=2", "4096", "resident_pages_after=0" if direct else "exhaustive_match=PASS"):
                    log.write_text(good.replace(key, "invalid", 1))
                    with self.assertRaises(ValueError):
                        system.read_measurements(folder, "TW", 1025, direct)
                log.write_text(good)
                point = folder / "checkpoint.csv"
                point.write_text(point.read_text().replace("1025", "1024", 1))
                with self.assertRaises(ValueError):
                    system.read_measurements(folder, "TW", 1025, direct)

    def test_pairing_and_report(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            system.report(root, self.writes, self.reads, self.counts)
            self.assertEqual(len(read(root / "per_sequence.csv")), 3)
            self.assertEqual(len(read(root / "variation.csv")), 18)
            self.assertEqual(len(read(root / "paired-writes.csv")), 3)
            for rows in (self.writes[:-1], self.writes[::-1]):
                with self.assertRaises(ValueError):
                    system.paired_writes(rows, self.counts)

    def test_both_phases_measure_all_methods(self):
        with TemporaryDirectory() as tmp:
            argv = ["system.py", "test-binary", "inputs", str(Path(tmp) / "out")]
            with patch.object(system.sys, "argv", argv), patch.object(system.sys, "platform", "linux"), \
                    patch.object(system.os, "sched_getaffinity", return_value={3}, create=True), \
                    patch.object(system, "table_counts", return_value=self.counts), \
                    patch.object(system, "phase", side_effect=[self.writes, self.reads]) as phase:
                system.main()
            self.assertEqual([(c.args[4], c.args[5]) for c in phase.call_args_list],
                             [(False, self.counts), (True, self.counts)])
            self.assertEqual(len(read(Path(tmp) / "out/means.csv")), 3)


if __name__ == "__main__":
    unittest.main()
