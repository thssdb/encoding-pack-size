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
                self.assertEqual(env["TSFILE_BENCHMARK_POW2_ONLY"], "0")
                self.assertEqual(system.environment(p, direct, True)["TSFILE_BENCHMARK_POW2_ONLY"], "1")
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
            pair = system.BASELINE if i < 25 else system.BASELINE[::-1]
            for mode in (*pair, system.POW2):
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

    def test_pow2_only_report(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            writes, reads = [[dict(row, Dataset=ds + ".bin") for ds in system.TABLE
                              for row in batch if row["Mode"] == system.POW2]
                             for batch in (self.writes, self.reads)]
            counts = dict.fromkeys(system.TABLE, 1025)
            system.report(out, writes, reads, counts, pow2_only=True)
            for name in ("means.csv", "per_sequence.csv", "stream-sizes.csv", "variation.csv"):
                rows = read(out / name)
                baseline = [r for r in read(system.PUBLISHED / name) if r["method"] != "Prune-Pow2"]
                self.assertEqual([r for r in rows if r["method"] != "Prune-Pow2"], baseline)
                fresh = [r for r in rows if r["method"] == "Prune-Pow2"]
                self.assertEqual(len(fresh)*2, len(baseline))
                for bad in (fresh[:-1], fresh + fresh[:1]):
                    with self.assertRaises(ValueError):
                        system.add_published_baselines(name, bad)
            averages = read(out / "means.csv")
            self.assertEqual([r["method"] for r in averages], list(system.MODES.values()))
            self.assertAlmostEqual(float(averages[1]["ratio"]), 8*1025/4096)

    def test_driver_phases(self):
        for only in (False, True):
            with self.subTest(pow2_only=only), TemporaryDirectory() as tmp:
                out = Path(tmp) / "new-run"
                argv = ["system.py", "test-binary", "inputs", str(out), "--cpu", "3", "--read-cpu", "4"]
                if only:
                    argv.append("--pow2-only")
                expected = [] if only else [("write", 3, False, False), ("read", 4, True, False)]
                expected.extend([("pow2/write", 3, False, True), ("pow2/read", 4, True, True)])
                order = []

                def phase(binary, folder, work, cpu, direct, counts, pow2_only=False):
                    order.append((work.relative_to(out).as_posix(), cpu, direct, pow2_only))
                    batch = self.reads if direct else self.writes
                    return [r for r in batch if (r["Mode"] == system.POW2) == pow2_only]

                with patch.object(system.sys, "argv", argv), patch.object(system.sys, "platform", "linux"), \
                        patch.object(system.os, "sched_getaffinity", return_value={3, 4}, create=True), \
                        patch.object(system, "table_counts", return_value=self.counts), \
                        patch.object(system, "phase", phase), patch.object(system, "report") as report:
                    system.main()
                self.assertEqual(order, expected)
                report.assert_called_once()
                _, writes, reads, counts, used_baselines = report.call_args.args
                self.assertEqual(used_baselines, only)
                self.assertEqual(counts, self.counts)
                for batch in (writes, reads):
                    self.assertEqual(len(batch), 50 if only else 150)
                    self.assertEqual({r["Mode"] for r in batch}, {system.POW2} if only else set(system.MODES))

    def test_order_and_checkpoints(self):
        for pow2 in (False, True):
            with self.subTest(pow2=pow2):
                self.check_order(pow2)

    def check_order(self, pow2):
        writes = [r for r in self.writes if (r["Mode"] == system.POW2) == pow2]
        group = 1 if pow2 else 2
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root / "checkpoint.csv", writes)
            write(root / "raw_samples.csv", sorted(writes, key=lambda r: r["Mode"]))
            lines = ["[benchmark] dataset=TW.bin points=1025 repeat=1 io_block_bytes=4096",
                     "[selector] exhaustive_match=PASS page_values=1024"]
            lines += [f"[measure] {r['Mode']} dataset=TW.bin iter={j//group}" for j, r in enumerate(writes)]
            lines.append("[  PASSED  ] 1 test.")
            log = root / "run.log"
            text = "\n".join(lines)
            log.write_text(text)
            self.assertEqual(len(system.read_measurements(root, "TW", 1025, False, pow2)), 50 * group)
            with self.assertRaises(ValueError):
                system.read_measurements(root, "TW", 1025, False, not pow2)
            for marker, replacement in (("iter=25", "iter=26"), ("repeat=1", "repeat=2"), ("4096", "512")):
                log.write_text(text.replace(marker, replacement))
                with self.assertRaises(ValueError):
                    system.read_measurements(root, "TW", 1025, False, pow2)
            log.write_text(text)
            checkpoint = root / "checkpoint.csv"
            checkpoint.write_text(checkpoint.read_text().replace(writes[0]["Mode"], "OptimalPackSize", 1))
            with self.assertRaises(ValueError):
                system.read_measurements(root, "TW", 1025, False, pow2)


if __name__ == "__main__":
    unittest.main()
