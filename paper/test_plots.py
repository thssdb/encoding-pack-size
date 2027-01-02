"""Small end-to-end tests for the input and drawing entry points."""

import shutil
from collections import Counter
import hashlib
import io
from itertools import product
from pathlib import Path
from statistics import mean
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from pptx import Presentation

import charts
from common import TABLE, read, write
import drawing
import inputs
import system
from plot import FIGURES, FOLDERS
from suite import CAPS, FIXED_METRICS, FIXED_SIZES, NAMES, SEARCH, savings, summarize


class InputTests(unittest.TestCase):
    def test_csv_order_and_integrity(self):
        self.assertEqual(tuple(inputs.EXPECTED), TABLE)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            path.write_text("12\n-5\n12\n")
            expected = struct.pack("<3q", 12, -5, 12)
            signature = (3, hashlib.sha256(expected).hexdigest())
            output = io.BytesIO()
            inputs.verify([path], signature, output)
            self.assertEqual(output.getvalue(), expected)
            path.write_text("12\n12\n-5\n")
            with self.assertRaises(ValueError):
                inputs.verify([path], signature)


def fixtures(root, transforms=("BP",)):
    for sub in FOLDERS.values():
        (root / sub).mkdir()
    for name in ("timings.csv", "per_dataset.csv"):
        shutil.copyfile(Path(__file__).parent / "figure16" / name, root / "simd" / name)
    shutil.copyfile(Path(__file__).parent / "fixed/means.csv", root / "fixed/means.csv")
    dist = root / "distributions"
    write(
        dist / "example.csv",
        [
            dict(s=s, value_bits=1024, width_bits=(1023 + s) // s, total_bits=1024 + (1023 + s) // s)
            for s in range(1, 1025)
        ],
    )
    write(
        dist / "histogram.csv",
        [dict(dataset=k, transform=t, s=64, pages=2) for k, t in product(TABLE, transforms)],
    )
    write(
        dist / "pooled.csv",
        [
            dict(transform=t, first=i, last=i + 15, pages=20 if i == 49 else 0)
            for t, i in product(transforms, range(1, 1025, 16))
        ],
    )

    def metrics(c, t, m, dataset_index=0):
        i = list(NAMES.values()).index(m)
        return dict(
            capacity=c,
            transform=t,
            method=m,
            ratio=3 + i + dataset_index,
            encode_ns_per_point=10 ** (i + 1),
            decode_ns_per_point=2 + i,
            pruned_pct=30 if m == "Prune-Pow2" else 60,
            multiples_pct=10,
            bounds_pct=20,
            monotonicity_pct=0 if m == "Prune-Pow2" else 30,
        )

    write(
        root / "sweep/per_dataset.csv",
        [
            dict(dataset=k, **metrics(1024, t, m, TABLE.index(k)))
            for k, t, m in product(TABLE, transforms, NAMES.values())
        ],
    )
    for name in ("methods", "pruning"):
        shutil.copyfile(root / "sweep/per_dataset.csv", root / name / "per_dataset.csv")
    write(root / "pruning/ablation.csv", [
        dict(algorithm=m, dataset=k, rule=rule, search_time_saving_pct=v)
        for k, m in product(TABLE, ("Prune-RMQ", "Prune-Pow2"))
        for rule, v in zip(charts.RULE_NAMES, (4, 12, 7) if m == "Prune-RMQ" else (15, -3))])
    write(
        root / "sweep/means.csv",
        [metrics(c, t, m) for c, t, m in product(CAPS, transforms, NAMES.values())],
    )
    write(
        root / "search/search.csv",
        [
            savings(dict(dataset=k, ALL=100, PRUNE=40, RMQ=25, PRUNE_RMQ=15, POW2=10, PRUNE_POW2=11))
            for k in TABLE
        ],
    )
    write(
        root / "layout-run/means.csv",
        [
            dict(codec=c, method=m, ratio=5, encode_ns_per_point=1000 if c == "NeaTS" else 20)
            for c, m in product(("Sprintz", "ALP", "LeCo", "TS2Diff", "NeaTS"),
                                ("Fixed", "Prune-Pow2", "Prune-RMQ"))
        ],
    )
    write(
        root / "system-run/means.csv",
        [
            dict(
                method=m,
                ratio=5,
                encode_ns_per_point=15,
                write_io_ns_per_point=25,
                write_ns_per_point=40,
                decode_ns_per_point=10,
                read_io_ns_per_point=50,
                read_ns_per_point=60,
            )
            for m in ("Fixed", "Prune-Pow2", "Prune-RMQ")
        ],
    )


class TimingTests(unittest.TestCase):
    def test_figure18_complete_inputs(self):
        with TemporaryDirectory() as tmp, patch.object(system, "TABLE", ("MS",)):
            folder = Path(tmp)
            (folder / "MS.bin").write_bytes(bytes(8))
            with self.assertRaisesRegex(ValueError, "full Table 2 sequence"):
                system.table_counts(folder)
            (folder / "MS.bin").write_bytes(bytes(8 * inputs.EXPECTED["MS"][0]))
            with self.assertRaisesRegex(ValueError, "Input mismatch"):
                system.table_counts(folder)
        self.assertEqual(system.MODES, {"PackSize8": "Fixed", "PrunePow2": "Prune-Pow2",
                                        "OptimalPackSize": "Prune-RMQ"})

    def test_figure18_table2_means_and_labels(self):
        folder = Path(__file__).parent / "figure17"
        rows = read(folder / "per_sequence.csv")
        totals = read(folder / "means.csv")
        self.assertEqual([r["method"] for r in totals], ["Fixed", "Prune-Pow2", "Prune-RMQ"])
        self.assertEqual(len(rows), 3 * len(TABLE))
        shapes = charts.system(folder).slides[0].shapes
        labels = [s.text for s in shapes if s.has_text_frame]
        for text in ("Fixed", "(s = 8)", "Pow2", "RMQ"):
            self.assertEqual(labels.count(text), 3)
        self.assertEqual(labels.count("Prune-"), 6)
        for total in totals:
            group = [r for r in rows if r["method"] == total["method"]]
            self.assertCountEqual([r["dataset"] for r in group], TABLE)
            for metric, value in total.items():
                if metric != "method":
                    self.assertAlmostEqual(float(value), mean(float(r[metric]) for r in group))
            for key in ("ratio", "write_ns_per_point", "read_ns_per_point"):
                self.assertIn(format(float(total[key]), ".3f" if key == "ratio" else ".2f"), labels)

    def test_figure18_timing_segments(self):
        folder = Path(__file__).parent / "figure17"
        shapes = charts.system(folder).slides[0].shapes
        data = read(folder / "means.csv")
        names = {r["method"] + " ratio" for r in data}
        ratios = sorted((s for s in shapes if s.name in names), key=lambda s: s.left.pt)
        self.assertEqual(len(ratios), 3)
        for bar, row in zip(ratios, data):
            self.assertEqual(bar.name, row["method"] + " ratio")
            self.assertAlmostEqual(bar.height.pt / drawing.SCALE, float(row["ratio"]) * 61 / 8, places=4)
        for op, cpu, limit in (("write", "encode", 160), ("read", "decode", 60)):
            for name, metric in [(op, cpu), (op + "_io", op + "_io")]:
                bars = sorted((s for s in shapes if s.name.endswith(" " + name + "_ns_per_point")),
                              key=lambda s: s.left.pt)
                self.assertEqual(len(bars), 3)
                for bar, row in zip(bars, data):
                    self.assertEqual(bar.name, row["method"] + " " + name + "_ns_per_point")
                    height = float(row[metric + "_ns_per_point"]) * 61 / limit
                    self.assertAlmostEqual(bar.height.pt / drawing.SCALE, height, places=4)

    def test_figure17_equal_dataset_weights(self):
        folder = Path(__file__).parent / "figure16"
        rows = read(folder / "per_dataset.csv")
        totals = read(folder / "timings.csv")
        keys = ("codec", "policy", "backend")
        self.assertEqual(len(rows), 12 * len(TABLE))
        self.assertEqual(len(totals), 12)
        for row in rows:
            points = inputs.EXPECTED[row["dataset"]][0]
            self.assertEqual(int(row["points"]), points)
            self.assertAlmostEqual(float(row["ratio"]), 8 * points / int(row["compressed_bytes"]))
        for total in totals:
            group = [r for r in rows if all(r[k] == total[k] for k in keys)]
            self.assertCountEqual([r["dataset"] for r in group], TABLE)
            for metric, value in total.items():
                if metric in keys:
                    continue
                if metric == "galp_cuda_decode_incl_transfers_ns" and total["codec"] != "G-ALP":
                    self.assertEqual(value, "")
                    self.assertTrue(all(r[metric] == "" for r in group))
                else:
                    self.assertAlmostEqual(float(value), mean(float(r[metric]) for r in group))

    def test_search_uses_all_50_rounds(self):
        # The slow last round distinguishes a mean from a median.
        times = Counter({("S", name, r): 100 if r == 49 else 50
                         for name in SEARCH for r in range(50)})
        parts = [("MS", 1024, Counter({8: 1}), 0, {}, times)]
        row = summarize("MS", 10, 1024, parts, {"search"})[3]
        self.assertAlmostEqual(row["ALL"], 5.1)
        del times["S", "ALL", 49]
        with self.assertRaises(ValueError):
            summarize("MS", 10, 1024, parts, {"search"})


class PlotTests(unittest.TestCase):
    def test_fixed_pack_size_results(self):
        folder = Path(__file__).parent / "fixed"
        methods = [f"Fixed-{s}" for s in FIXED_SIZES] + ["Prune-Pow2", "Prune-RMQ"]
        rows = charts.indexed(read(folder / "per_dataset.csv"), ("dataset", "method"), TABLE, methods)
        baseline = {(r["dataset"], r["method"]): r for r in read(folder.parent / "sweep/per_dataset.csv")
                    if r["capacity"] == "1024" and r["transform"] == "BP"}
        for (dataset, method), row in rows.items():
            n = inputs.EXPECTED[dataset][0]
            self.assertEqual(int(row["n"]), n)
            self.assertAlmostEqual(float(row["compression_ratio"]), 8*n/int(row["compressed_bytes"]))
            other = "Fixed" if method == "Fixed-8" else method
            if other in NAMES.values():
                self.assertEqual(row["compressed_bytes"], baseline[dataset, other]["compressed_bytes"])
        totals = charts.indexed(read(folder / "means.csv"), ("method",), methods)
        for method in methods:
            for metric in FIXED_METRICS:
                expected = mean(float(rows[d, method][metric]) for d in TABLE)
                self.assertAlmostEqual(float(totals[method,][metric]), expected)

    def test_figure12_geometry(self):
        folder = Path(__file__).parent / "fixed"
        shapes = charts.fixed_sizes(folder).slides[0].shapes
        for metric, ceiling in zip(FIXED_METRICS, (10, 20, 3)):
            for row in read(folder / "means.csv"):
                tag = f"{row['method']} {metric}"
                items = [shape for shape in shapes if shape.name == tag]
                height = 51 * float(row[metric]) / ceiling
                if row["method"].startswith("Fixed-"):
                    self.assertEqual(len(items), 1)
                    self.assertAlmostEqual(items[0].height.pt / drawing.SCALE, height, places=4)
                else:
                    self.assertGreater(len(items), 1)
                    for item in items:
                        self.assertAlmostEqual(item.top.pt / drawing.SCALE, 74 - height, places=4)

    def test_figure2_uses_pooled_percentages(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            counts = {1: 6, 17: 2}
            write(folder / "pooled.csv", [
                dict(transform="BP", first=i, last=i + 15, pages=counts.get(i, 0))
                for i in range(1, 1025, 16)
            ])
            shapes = charts.frequency(folder).slides[0].shapes
            self.assertIn("Frequency (%)", [s.name for s in shapes])
            bars = {s.name: s.height for s in shapes if s.name.startswith("BP ")}
            self.assertEqual(set(bars), {"BP 1-16: 75.0%", "BP 17-32: 25.0%"})
            self.assertGreater(bars["BP 1-16: 75.0%"], bars["BP 17-32: 25.0%"])

    def test_published_distributions(self):
        folder = Path(__file__).parent / "distributions"
        pooled = Counter()
        by_dataset = {name: Counter() for name in TABLE}
        for row in charts.bp_rows(folder, "histogram.csv"):
            size, pages = int(row["s"]), int(row["pages"])
            pooled[1 + 16 * ((size - 1) // 16)] += pages
            by_dataset[row["dataset"]][size] += pages
        for row in charts.bp_rows(folder, "pooled.csv"):
            self.assertEqual(int(row["pages"]), pooled[int(row["first"])])
        shapes = charts.histogram(folder).slides[0].shapes
        names = [shape.name for shape in shapes]
        titles = [name for name in names if name.startswith("(")]
        self.assertEqual(titles, [f"({chr(97+i)}) {name}" for i, name in enumerate(sorted(TABLE))])
        inset_heights = {shape.name: shape.height.pt / drawing.SCALE for shape in shapes}
        for dataset, counts in by_dataset.items():
            total = sum(counts.values())
            limit = {"MA": 1, "MS": 4}.get(dataset, 100)
            height = 6.25 if dataset == "MA" else 19.2
            for size, pages in counts.items():
                if size <= 32 and pages:
                    pct = 100 * pages / total
                    tag = f"{dataset} BP s={size}: {pct:g}%"
                    self.assertAlmostEqual(inset_heights[tag], height * pct / limit, places=4)
            expected = {f"{dataset} BP s={size}: {100 * pages / total:g}%"
                        for size, pages in counts.items() if pages and size <= 32}
            self.assertEqual({name for name in names if name.startswith(f"{dataset} BP s=")}, expected)

    def test_all_figures(self):
        self.assertEqual(list(FIGURES), [2, 3, *range(10, 19)])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures(root)
            for number, (stem, group, draw) in FIGURES.items():
                with self.subTest(number=number):
                    deck = draw(root / FOLDERS[group])
                    path = root / (stem + ".pptx")
                    drawing.save(deck, path)
                    slides = Presentation(path).slides
                    self.assertEqual(len(slides), 1)
                    elements = slides[0].shapes[0].shapes
                    if number == 17:
                        legend = elements[0].shapes
                        labels = [s.text for s in legend if s.has_text_frame]
                        self.assertIn("Determination time", labels)
                        self.assertFalse(any("replay" in label.lower() for label in labels))
                        self.assertEqual(len(elements), 4)
                    else:
                        self.assertGreater(len(elements), 20)
                    if number == 14:
                        self.assertEqual(deck.slide_width, drawing.pt(248))
                        self.assertEqual(deck.slide_height, drawing.pt(97))
                        self.assertIn("Determination time saved (%)", [s.name for s in elements])
                        self.assertTrue(any("pow2_pct: -10." in s.name for s in elements))
                    if number == 16:
                        bars = [s.name for s in elements if s.name.startswith("NeaTS, ")]
                        self.assertEqual(len(bars), 9)
                        self.assertEqual(sum(name.endswith(" upper") for name in bars), 3)
                        self.assertEqual(sum(name.endswith(" lower") for name in bars), 3)
                    if number == 15:
                        self.assertEqual(deck.slide_width, drawing.pt(250))
                        self.assertEqual(deck.slide_height, drawing.pt(181))
                        self.assertIn("Determination time saved (%)", [s.name for s in elements])
                        for method in ("Prune-Pow2", "Prune-RMQ"):
                            tags = [s.name for s in elements if s.name.startswith((method + " ", f"BP ({method}) "))]
                            self.assertEqual(len(tags), 2 * (2 if method == "Prune-Pow2" else 3) * len(TABLE))
                            self.assertEqual(any("Monotonicity" in tag for tag in tags), method == "Prune-RMQ")
                    if number == 11:
                        names = {s.name for s in elements}
                        self.assertIn("(d) Ratio vs. time", names)
                        self.assertIn("Fixed | ratio=7.5 | encode_ns_per_point=10.0", names)
                        self.assertEqual(sum(" | ratio=" in name for name in names), 4)

    def test_older_summaries_with_both_transforms(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures(root, transforms=("BP", "Sprintz"))
            for number in (2, 10, 11, 13, 15):
                with self.subTest(number=number):
                    _, group, draw = FIGURES[number]
                    deck = draw(root / FOLDERS[group])
                    self.assertFalse(any("Sprintz" in s.name for s in deck.slides[0].shapes))

    def test_reported_figure15(self):
        folder = Path(__file__).resolve().parent / "figure14"
        deck = charts.pruning(folder)
        bars = {s.name: s for s in deck.slides[0].shapes if s.name.startswith("BP (")}
        for row in read(folder / "per_dataset.csv"):
            for group, key in (("Integer multiples", "multiples_pct"), ("Lower bounds", "bounds_pct"),
                               ("Monotonicity", "monotonicity_pct")):
                value = float(row[key])
                tag = f"BP ({row['method']}) {row['dataset']} {group}: {value:.9f}%"
                if value == 0:
                    self.assertNotIn(tag, bars)
                else:
                    self.assertAlmostEqual(bars.pop(tag).height.pt / drawing.SCALE, 45 * value / 100,
                                           places=4)
        self.assertFalse(bars)

    def test_ablation_colors_and_values(self):
        folder = Path(__file__).resolve().parent / "figure14"
        slides = charts.pruning(folder).slides
        shapes = {s.name: s for s in slides[0].shapes}
        self.assertTrue(set(charts.COLORS).isdisjoint(charts.RULE_COLORS))
        self.assertEqual(len(set(charts.RULE_COLORS)), 3)
        for row in read(folder / "ablation.csv"):
            method, rule, ds = row["algorithm"], row["rule"], row["dataset"]
            val = float(row["search_time_saving_pct"])
            self.assertFalse(method == "Prune-Pow2" and rule == "Monotonicity")
            if val:
                bar = shapes[f"{method} {ds} {rule} {val:.9f}%"]
                expected = charts.RULE_COLORS[charts.RULE_NAMES.index(rule)]
                self.assertEqual(str(bar.fill.fore_color.rgb), expected[1:].upper())
                if val < 0:
                    self.assertGreater(bar.top.pt / drawing.SCALE, 104)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            shutil.copyfile(folder / "per_dataset.csv", path / "per_dataset.csv")
            write(path / "ablation.csv", read(folder / "ablation.csv")[:-1])
            with self.assertRaisesRegex(ValueError, "Missing per-dataset"):
                charts.pruning(path)

    def test_colors_match_across_figures(self):
        folder = Path(__file__).resolve().parent
        bp = charts.comparison(folder / "methods").slides[0].shapes
        system = charts.system(folder / "figure17").slides[0].shapes
        self.assertIn("BP (Fixed)", {s.text for s in bp if s.has_text_frame})
        self.assertIn("BP (All)", {s.text for s in bp if s.has_text_frame})
        for method in ("Fixed", "Prune-Pow2", "Prune-RMQ"):
            ref = [s for s in bp if s.name.startswith(f"BP ({method}) AB ratio:")]
            bars = [s for s in system if s.name.startswith(method + " ")]
            self.assertEqual((len(ref), len(bars)), (1, 5))
            self.assertEqual({s.fill.fore_color.rgb for s in bars}, {ref[0].fill.fore_color.rgb})

    def test_reported_figure16(self):
        folder = Path(__file__).resolve().parent / "figure15"
        deck = charts.layouts_figure(folder)
        labels = {s.text for s in deck.slides[0].shapes if s.has_text_frame}
        self.assertTrue({"Sprintz", "ALP", "LeCo", "TS2Diff", "NeaTS"} <= labels)
        self.assertTrue({"0", "6000", "7500", "9000"} <= labels)

    def test_layout_axis_covers_new_timings(self):
        times = np.array([[20., 22., 24.], [40., 48., 51.], [8., 16., 32.], [813., 822., 829.]])
        step, low, high_start, high_end = charts.layout_time_break(times)
        self.assertLessEqual(times[:-1].max(), low)
        self.assertLessEqual(high_start, times[-1].min())
        self.assertGreaterEqual(high_end, times[-1].max())
        self.assertEqual(high_end - high_start, 2 * step)
        times[-1] = [45., 50., 60.]
        self.assertIsNone(charts.layout_time_break(times))

    def test_layout_requires_all_five_algorithms(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures(root)
            rows = read(root / FOLDERS["layouts"] / "means.csv")
            write(root / "means.csv", [row for row in rows if row["codec"] != "NeaTS"])
            with self.assertRaisesRegex(ValueError, "NeaTS"):
                charts.layouts_figure(root)

    def test_missing_and_duplicate_rows(self):
        row = dict(dataset="MS")
        for rows in ([], [row, row]):
            with self.assertRaises(ValueError):
                charts.indexed(rows, ("dataset",), ["MS"])


if __name__ == "__main__":
    unittest.main()
