"""Check Figure 18 stream boundaries, block accounting and per-round pairing."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import system


class SystemTests(unittest.TestCase):
    def test_tw_equal_whole_pages(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = bytes(range(256)) * 32 + b"X" * 8192
            path = folder / "TW.bin"
            path.write_bytes(data)
            system.split_tw(path, folder / "parts", hashlib.sha256(data).hexdigest())
            self.assertEqual((folder / "parts/TW1.bin").read_bytes(), data[:8192])
            self.assertEqual((folder / "parts/TW2.bin").read_bytes(), data[8192:])
            path.write_bytes(data[:8192])
            with self.assertRaises(ValueError):
                system.split_tw(path, folder / "odd", hashlib.sha256(data[:8192]).hexdigest())

    def setUp(self):
        self.writes, self.reads = [], []
        self.counts = {"TW1": 2048, "TW2": 2048}
        for part, size in (("TW1", 513), ("TW2", 256)):
            for mode in system.MODES:
                for i in range(50):
                    # Opposing trends cancel only when times are paired before computing the SD.
                    cpu = i+1 if part == "TW1" else 50-i
                    row = {"Dataset": part+".bin", "Mode": mode, "Points": 2048,
                           "TsFile Size (bytes)": size, "Read Passes": 1,
                           "Read Time (ns)": cpu+20, "Read Decode (ns)": cpu, "Read IO (ns)": 20}
                    self.writes.append({**row, "Write Time (ns)": cpu+10, "Write Encode (ns)": cpu,
                                        "Write IO (ns)": 10})
                    self.reads.append({**row, "Write Time (ns)": 0, "Write Encode (ns)": 0,
                                       "Write IO (ns)": 0, "Storage Read (bytes)": (size+511)//512*512})

    def test_tw_counts_once(self):
        variation = []
        out = system.summarize(self.writes, self.reads, self.counts, variation)
        self.assertEqual([r["dataset"] for r in out], ["TW", "TW"])
        for r in out:
            self.assertEqual(r["ratio"], 8*4096/769)
            self.assertEqual(r["write_ns_per_point"], 71/4096)
            self.assertEqual(r["read_ns_per_point"], 91/4096)
        self.assertEqual(len(variation), 12)
        self.assertTrue(all(r["rounds"] == 50 and r["sd_ns_per_point"] == 0 for r in variation))

    def test_incomplete_phase_and_per_file_alignment(self):
        with self.assertRaises(ValueError):
            system.summarize(self.writes, self.reads[:-1], self.counts)
        self.reads[0]["Storage Read (bytes)"] = 512
        with self.assertRaises(ValueError):
            system.summarize(self.writes, self.reads, self.counts)


if __name__ == "__main__":
    unittest.main()
