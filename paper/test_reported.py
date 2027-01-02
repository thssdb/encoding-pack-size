"""Cross-check the reported CSVs without downloading inputs or running benchmarks."""

import math
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
import unittest

from common import TABLE, read


ROOT = Path(__file__).resolve().parent
CAPACITIES = tuple(map(str, (128, 256, 512, 1024, 2048, 4096, 8192)))
ADAPTIVE = ("Prune-Pow2", "Prune-RMQ")
METHODS = ("Fixed", "All", *ADAPTIVE)
FIXED = tuple(f"Fixed-{s}" for s in (2, 4, 8, 16, 32, 64, 128, 256, 512)) + ADAPTIVE
SEARCH = ("ALL", "PRUNE", "RMQ", "PRUNE_RMQ", "POW2", "PRUNE_POW2")


class ReportedTests(unittest.TestCase):
    def close(self, actual, expected, context):
        self.assertTrue(math.isclose(float(actual), expected, rel_tol=1e-10, abs_tol=1e-12),
                        f"{context}: {actual} != {expected}")

    def grid(self, path, fields, *axes):
        rows = read(ROOT / path)
        data = {tuple(row[field] for field in fields): row for row in rows}
        self.assertEqual(len(data), len(rows), f"Duplicate keys: {path}")
        self.assertEqual(set(data), set(product(*axes)), path)
        if "dataset" in fields:
            labels = [r["dataset"] for r in rows if r["dataset"] != "Mean"]
            self.assertEqual(labels, sorted(labels), path)
        return data

    def mean_table(self, folder, fields, axes, detail="per_dataset", summary="means"):
        data = self.grid(f"{folder}/{detail}.csv", ("dataset", *fields), TABLE, *axes)
        totals = self.grid(f"{folder}/{summary}.csv", fields, *axes)
        for key, row in totals.items():
            for metric in row.keys() - set(fields):
                values = [data[(dataset, *key)][metric] for dataset in TABLE]
                if not row[metric]:
                    self.assertEqual(set(values), {""}, (key, metric))
                else:
                    self.close(row[metric], mean(map(float, values)), (folder, key, metric))
        return data

    def test_prime_predecessors(self):
        table = list(map(int, (ROOT / "cpp/bp/forward.txt").read_text().splitlines()))
        self.assertEqual((len(table), table[:3]), (8193, [0, 0, 1]))
        # Independent trial division checks all composite entries and all zero primes.
        for s in range(3, len(table)):
            parent = next((s // d for d in range(2, math.isqrt(s)+1) if s % d == 0), 0)
            self.assertEqual(table[s], parent, s)

    def test_tw_example(self):
        data = read(ROOT / "distributions/example.csv")
        self.assertEqual([int(r["s"]) for r in data], list(range(1, 1025)))
        totals = [int(r["total_bits"]) for r in data]
        for s, row in enumerate(data, 1):
            self.assertEqual(int(row["width_bits"]), 4 * math.ceil(1024 / s))
            self.assertEqual(int(row["value_bits"]) + int(row["width_bits"]), totals[s-1])
        self.assertEqual((min(totals), totals[2], totals.count(min(totals))), (6024, 6024, 1))

    def test_pages_ties_and_distributions(self):
        self.assertEqual(TABLE, tuple("AB CS CV FS MA MS MT ON RF TW".split()))
        hist = read(ROOT / "distributions/histogram.csv")
        self.assertEqual([r["dataset"] for r in hist], sorted(r["dataset"] for r in hist))
        self.assertEqual(len({(r["dataset"], r["s"]) for r in hist}), len(hist))
        by_dataset, bins = Counter(), Counter()
        for r in hist:
            s, pages = int(r["s"]), int(r["pages"])
            self.assertEqual(r["transform"], "BP")
            self.assertIn(s, range(1, 1025))
            self.assertGreater(pages, 0)
            by_dataset[r["dataset"]] += pages
            bins[1 + (s - 1) // 16 * 16] += pages
        self.assertEqual(set(by_dataset), set(TABLE))
        ties = self.grid("distributions/ties.csv", ("dataset",), TABLE)
        sweep = self.grid("sweep/per_dataset.csv", ("dataset", "capacity", "method"), TABLE, CAPACITIES, METHODS)
        for (ds,), row in ties.items():
            self.assertEqual(int(row["pages"]), by_dataset[ds])
            self.assertEqual(int(sweep[ds, "1024", "All"]["pages"]), by_dataset[ds])
            self.assertTrue(0 <= int(row["tied"]) <= by_dataset[ds])
        self.assertEqual((sum(by_dataset.values()), sum(int(r["tied"]) for r in ties.values())),
                         (1_440_901, 97_701))
        pooled = self.grid("distributions/pooled.csv", ("first",), map(str, range(1, 1025, 16)))
        for (first,), row in pooled.items():
            self.assertEqual((row["transform"], int(row["last"]), int(row["pages"])),
                             ("BP", int(first) + 15, bins[int(first)]))

    def test_page_sweep_and_fixed_sizes(self):
        sweep = self.mean_table("sweep", ("transform", "capacity", "method"), (("BP",), CAPACITIES, METHODS))
        fixed = self.mean_table("fixed", ("method",), (FIXED,))
        points = {ds: int(fixed[ds, "Fixed-8"]["n"]) for ds in TABLE}
        self.assertEqual(sum(points.values()), 1_475_479_236)
        manifest = self.grid("table2.csv", ("dataset",), TABLE)
        for (ds,), r in manifest.items():
            self.assertEqual(int(r["points"]), points[ds])
            self.assertEqual(int(r["pages"]), math.ceil(points[ds] / 1024))
            self.assertTrue(0 <= float(r["sd_width"]) <= int(r["max_width"]))
            self.assertRegex(r["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(sum(int(r["pages"]) for r in sweep.values() if r["method"] == "All"),
                         22_874_278)
        pruning = self.grid("figure14/per_dataset.csv", ("dataset", "method"), TABLE, ADAPTIVE)
        for (ds, _, cap, method), row in sweep.items():
            n, size = points[ds], int(cap)
            full, tail = divmod(n, size)
            self.assertEqual((int(row["n"]), int(row["pages"])), (n, full + bool(tail)))
            self.close(row["ratio"], 8 * n / int(row["compressed_bytes"]), (ds, cap, method))
            if method == "Prune-RMQ":
                self.assertEqual(row["compressed_bytes"], sweep[ds, "BP", cap, "All"]["compressed_bytes"])
            candidates = {"Prune-RMQ": n, "Prune-Pow2": full * size.bit_length() + tail.bit_length()}.get(method, 0)
            counts = [int(row[f"prop{i}"]) for i in range(1, 6)]
            self.assertEqual(int(row["candidates"]), candidates)
            self.assertEqual(int(row["evaluated"]) + sum(counts), candidates)
            self.assertGreaterEqual(min(*counts, int(row["evaluated"])), 0)
            if method == "Prune-Pow2":
                self.assertEqual(sum(counts[3:]), 0)
            parts = {"multiples_pct": counts[0], "bounds_pct": sum(counts[1:3]),
                     "monotonicity_pct": sum(counts[3:]), "pruned_pct": sum(counts)}
            for metric, count in parts.items():
                self.close(row[metric], 100 * count / candidates if candidates else 0, (ds, cap, method, metric))
                if cap == "1024" and method in ADAPTIVE:
                    reported = pruning[ds, method]
                    self.assertEqual((reported["capacity"], reported["transform"]), (cap, "BP"))
                    self.close(reported[metric], float(row[metric]), (ds, method, metric))
        for (ds, method), row in fixed.items():
            size = int(row["compressed_bytes"])
            self.assertGreater(size, 0)
            self.assertEqual(int(row["n"]), points[ds])
            self.close(row["compression_ratio"], 8 * points[ds] / size, (ds, method))
            if method == "Fixed-8" or method in ADAPTIVE:
                other = "Fixed" if method == "Fixed-8" else method
                self.assertEqual(size, int(sweep[ds, "BP", "1024", other]["compressed_bytes"]))

    def test_methods(self):
        data = self.mean_table("methods", ("transform", "capacity", "method"), (("BP",), ("1024",), METHODS))
        sweep = self.grid("sweep/per_dataset.csv", ("dataset", "capacity", "method"), TABLE, CAPACITIES, METHODS)
        for (ds, _, cap, method), row in data.items():
            ref = sweep[ds, cap, method]
            for col in row.keys() - {"encode_ns_per_point", "decode_ns_per_point"}:
                self.assertEqual(row[col], ref[col], (ds, method, col))

    def test_ablation_and_queries(self):
        rules = ("Integer multiples", "Lower bounds", "Monotonicity")
        queries = self.grid("figure14/queries.csv", ("dataset", "omitted"), TABLE, ("None", *rules))
        points = {r["dataset"]: int(r["points"]) for r in read(ROOT / "table2.csv")}
        for (d, omitted), row in queries.items():
            q = sum(int(row[k]) for k in ("full_rmq", "tail_rmq", "probe_rmq"))
            pages = math.ceil(points[d]/1024)
            self.assertEqual(int(row["pages"]), pages)
            self.assertEqual(q, int(row["queries"]))
            self.close(row["queries_per_page"], q/pages, (d, omitted))
            for key in ("direct_endpoints", "probe_rmq"):
                self.assertTrue(0 <= int(row[key]) <= pages)
                if omitted == "Monotonicity":
                    self.assertEqual(int(row[key]), 0)
        expected = {(d, m, rule) for d in TABLE for m in ADAPTIVE
                    for rule in (rules if m == "Prune-RMQ" else rules[:2])}
        full_times = {}
        for row in read(ROOT / "figure14/ablation.csv"):
            key = row["dataset"], row["algorithm"], row["rule"]
            self.assertIn(key, expected)
            expected.remove(key)
            full, off = map(float, (row["full_ns_per_point"], row["without_ns_per_point"]))
            self.assertTrue(min(full, off) > 0)
            self.assertEqual(full_times.setdefault(key[:2], full), full)
            self.close(row["search_time_saving_pct"], 100 * (1-full/off), key)
            self.assertEqual(int(row["rounds"]), 50)
            self.assertTrue(0 <= int(row["wins"]) <= 50)
            self.assertGreaterEqual(float(row["paired_sd_ns_per_point"]), 0)
        self.assertFalse(expected)

    def test_figure14_encoding_check(self):
        check = self.grid("search/encode_check.csv", ("dataset", "method"), (*TABLE, "Mean"), ("All", "Prune-RMQ"))
        search = self.grid("search/search.csv", ("dataset",), (*TABLE, "Mean"))
        for (ds, method), row in check.items():
            column = "ALL" if method == "All" else "PRUNE_RMQ"
            a, b = float(row["determination_ns_per_point"]), float(row["compression_ns_per_point"])
            self.close(a, float(search[ds,][column]), (ds, column))
            self.close(row["determination_minus_compression"], a-b, (ds, column))
            self.assertTrue(0 <= int(row["rounds_search_higher"]) <= 50)

    def test_figure12_against_best_fixed_size(self):
        rows = self.grid("fixed/per_dataset.csv", ("dataset", "method"), TABLE, FIXED)
        expected = dict(AB=2, CS=2, CV=16, FS=8, MA=64, MS=64, MT=4, ON=2, RF=8, TW=4)
        for ds in TABLE:
            sizes = {m: int(rows[ds, m]["compressed_bytes"]) for m in FIXED}
            best = min(FIXED[:-2], key=sizes.get)
            self.assertEqual(best, f"Fixed-{expected[ds]}")
            for method in ADAPTIVE:
                self.assertLess(sizes[method], sizes[best], (ds, method, best))

    def test_search_savings(self):
        data = self.grid("search/search.csv", ("dataset",), (*TABLE, "Mean"))
        for name in SEARCH:
            self.close(data["Mean",][name], mean(float(data[ds,][name]) for ds in TABLE), name)
        for (ds,), row in data.items():
            all_time, prune, rmq, both, pow2, reduced = [float(row[k]) for k in SEARCH]
            fractions = {"prune_pct": (all_time - prune) / all_time, "additional_rmq_pct": (prune - both) / all_time,
                         "combined_pct": (all_time - both) / all_time, "pow2_pct": (pow2 - reduced) / pow2,
                         "prune_after_rmq_pct": (rmq - both) / rmq}
            for metric, fraction in fractions.items():
                self.close(row[metric], 100 * fraction, (ds, metric))

    def test_layout_hardware_and_system(self):
        self.mean_table("figure15", ("codec", "method"),
                        (("ALP", "LeCo", "NeaTS", "Sprintz", "TS2Diff"), ("Fixed", *ADAPTIVE)))
        hardware = self.mean_table("figure16", ("codec", "policy", "backend"),
                                   (("FastLanes", "G-ALP", "SIMDComp"), ("Fixed", "Prune-RMQ"), ("Scalar", "SIMD")),
                                   summary="timings")
        fixed = self.grid("fixed/per_dataset.csv", ("dataset", "method"), TABLE, FIXED)
        for (ds, codec, policy, _), row in hardware.items():
            self.assertEqual(int(row["points"]), int(fixed[ds, "Fixed-8"]["n"]))
            self.close(row["ratio"], 8 * int(row["points"]) / int(row["compressed_bytes"]), (ds, codec, policy))
            self.assertEqual(bool(row["galp_cuda_decode_incl_transfers_ns"]), codec == "G-ALP")
            if policy == "Fixed":
                self.assertEqual(float(row["search_replay_ns"]), 0)
            self.close(row["cpu_compression_total_ns"],
                       float(row["search_replay_ns"]) + float(row["compression_excluding_search_ns"]), (ds, codec, policy))
        tsfile = self.mean_table("figure17", ("method",), (("Fixed", *ADAPTIVE),), detail="per_sequence")
        for key, row in tsfile.items():
            for total, operation in (("read", "decode"), ("write", "encode")):
                self.close(row[f"{total}_ns_per_point"], float(row[f"{operation}_ns_per_point"])
                           + float(row[f"{total}_io_ns_per_point"]), (key, total))

    def test_sprintz_matches_across_figures(self):
        methods = ("Fixed", *ADAPTIVE)
        wire = self.grid("figure15/wire_layout.csv", ("dataset", "method"), TABLE, methods)
        system = self.grid("figure17/stream-sizes.csv", ("dataset", "method"), TABLE, methods)
        layouts = {(r["dataset"], r["method"]): r for r in read(ROOT / "figure15/per_dataset.csv")
                   if r["codec"] == "Sprintz"}
        for key, row in wire.items():
            full, tail = divmod(int(row["points"]), 1024)
            pages = full + int(tail > 0)
            self.assertEqual(int(row["pages"]), pages)
            self.assertEqual(row["points"], system[key]["points"])
            self.assertEqual(row["bytes"], system[key]["encoded_bytes"])
            self.assertEqual(int(row["header_bits"]), 16 * pages + 88 * int(row["packs"]))
            self.assertEqual(sum(int(row[k]) for k in ("header_bits", "payload_bits", "pad_bits")),
                             8 * int(row["bytes"]))
            self.assertLessEqual(int(row["pad_bits"]), 7 * pages)
            if key[1] == "Fixed":
                self.assertEqual(int(row["packs"]), full * 128 + (max(1, (tail + 6) // 8) if tail else 0))
            self.assertEqual(int(row["searches"]), 0 if key[1] == "Fixed" else pages - (tail == 1))
            self.close(layouts[key]["ratio"], float(system[key]["compression_ratio"]), key)
            self.close(row["ratio"], float(layouts[key]["ratio"]), key)

    def test_paired_write_differences(self):
        data = self.grid("figure17/per_sequence.csv", ("dataset", "method"), TABLE, ("Fixed", *ADAPTIVE))
        expected = {(ds, "Fixed", "Prune-Pow2") for ds in ("MA", "MT")}
        for pair in read(ROOT / "figure17/paired-writes.csv"):
            ds, a, b = pair["dataset"], pair["baseline"], pair["method"]
            self.assertIn((ds, a, b), expected)
            expected.remove((ds, a, b))
            diff = float(data[ds, a]["write_ns_per_point"]) - float(data[ds, b]["write_ns_per_point"])
            self.close(pair["saving_ns_per_point_mean"], diff, (ds, a, b))
            self.assertEqual(int(pair["rounds"]), 50)
            self.assertTrue(0 <= int(pair["wins"]) <= 50)
            self.assertGreaterEqual(float(pair["saving_ns_per_point_sd"]), 0)
        self.assertFalse(expected)

    def test_figure18_single_copy_streams(self):
        methods = ("Fixed", *ADAPTIVE)
        data = self.grid("figure17/per_sequence.csv", ("dataset", "method"), TABLE, methods)
        sizes = self.grid("figure17/stream-sizes.csv", ("dataset", "method"), TABLE, methods)
        points = {row["dataset"]: int(row["points"]) for row in read(ROOT / "table2.csv")}
        for (ds, method), row in sizes.items():
            n, size = int(row["points"]), int(row["encoded_bytes"])
            self.assertEqual(n, points[ds])
            self.assertEqual(int(row["requests_per_pass"]), (size + 4095) // 4096)
            self.close(row["compression_ratio"], 8 * n / size, (ds, method))
            self.close(data[ds, method]["ratio"], 8 * n / size, (ds, method))
        for ds in TABLE:
            fixed, pow2, rmq = (int(sizes[ds, method]["encoded_bytes"]) for method in methods)
            self.assertGreaterEqual(fixed, pow2)
            self.assertGreaterEqual(pow2, rmq)
        for method, slower in (("Prune-Pow2", {"ON"}), ("Prune-RMQ", {"AB"})):
            self.assertEqual({ds for ds in TABLE if float(data[ds, method]["write_ns_per_point"])
                              > float(data[ds, "Fixed"]["write_ns_per_point"])}, slower)
            for ds in TABLE:
                self.assertLess(float(data[ds, method]["read_ns_per_point"]),
                                float(data[ds, "Fixed"]["read_ns_per_point"]))

    def test_integration_variation(self):
        for group, keys, n in (("figure15", ("dataset", "codec", "method"), 300),
                               ("figure16", ("dataset", "codec", "policy", "backend"), 520),
                               ("figure17", ("dataset", "method"), 180)):
            hardware = group == "figure16"
            filename = "per_sequence.csv" if group == "figure17" else "per_dataset.csv"
            suffix = "_ns" if hardware else "_ns_per_point"
            expected = {}
            for row in read(ROOT / group / filename):
                for metric, value in row.items():
                    if metric.endswith(suffix) and value != "":
                        key = tuple(row[k] for k in keys) + (metric.removesuffix(suffix),)
                        expected[key] = float(value)
            self.assertEqual(len(expected), n)
            for row in read(ROOT / group / "variation.csv"):
                key = tuple(row[k] for k in keys) + (row["operation"],)
                self.assertEqual(int(row["rounds"]), 50)
                sd = float(row["sd_ns_per_point"])
                self.assertTrue(math.isfinite(sd) and sd >= 0, key)
                self.close(row["mean_ns_per_point"], expected.pop(key), key)
            self.assertFalse(expected)

    def test_round_variation(self):
        for group, capacities, methods in (("sweep", CAPACITIES, METHODS), ("methods", ("1024",), METHODS),
                                           ("fixed", ("1024",), FIXED),
                                           ("search", ("1024",), SEARCH)):
            ops = ("search",) if group == "search" else ("encode", "decode")
            variation = self.grid(f"{group}/variation.csv", ("dataset", "capacity", "operation", "method"),
                                  TABLE, capacities, ops, methods)
            if group == "search":
                search = self.grid("search/search.csv", ("dataset",), (*TABLE, "Mean"))
            else:
                detail = {(r["dataset"], r.get("capacity", "1024"), r["method"]): r
                          for r in read(ROOT / group / "per_dataset.csv")}
            for (ds, cap, op, method), row in variation.items():
                expected = search[ds,][method] if op == "search" else detail[ds, cap, method][f"{op}_ns_per_point"]
                self.assertEqual(int(row["rounds"]), 50)
                sd = float(row["sd_ns_per_point"])
                self.assertTrue(math.isfinite(sd) and sd >= 0, (group, ds, cap, op, method))
                self.close(row["mean_ns_per_point"], float(expected), (group, ds, cap, op, method))


if __name__ == "__main__":
    unittest.main()
