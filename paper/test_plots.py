"""Small end-to-end tests for the input and drawing entry points."""

import gzip
import hashlib
import io
from itertools import product
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from pptx import Presentation

import charts
from common import TABLE, read, write
import drawing
import inputs
from plot import FIGURES, FOLDERS
from suite import CAPS, NAMES, savings


class InputTests(unittest.TestCase):
    def test_shard_order_and_integrity(self):
        self.assertEqual(tuple(inputs.EXPECTED), TABLE)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "NY"
            folder.mkdir()
            with self.assertRaises(ValueError):
                inputs.sources(root, "NY")
            for i in reversed(range(72)):
                name = f"{2010+i//12}-{1+i%12:02}.csv.gz"
                with gzip.open(folder / name, "wt") as stream:
                    stream.write(f"{i-1}\n")
            ordered = inputs.sources(root, "NY")
            expected = struct.pack("<72q", *range(-1, 71))
            signature = (72, hashlib.sha256(expected).hexdigest())
            output = io.BytesIO()
            inputs.verify(ordered, signature, output)
            self.assertEqual(output.getvalue(), expected)
            with self.assertRaises(ValueError):
                inputs.verify(ordered[::-1], signature)


def fixtures(root):
    for sub in FOLDERS.values():
        (root / sub).mkdir()
    dist = root / "distributions"
    (dist / "UK").mkdir()
    write(
        dist / "UK/uk_page5.csv",
        [
            dict(s=s, value_bits=1024, width_bits=(1023 + s) // s, total_bits=1024 + (1023 + s) // s)
            for s in range(1, 1025)
        ],
    )
    transforms = ("BP", "Sprintz")
    write(
        dist / "histogram.csv",
        [dict(dataset=k, transform=t, s=3, pages=2) for k, t in product(TABLE, transforms)],
    )
    write(
        dist / "pooled.csv",
        [
            dict(transform=t, first=i, last=i + 15, pages=20 if i == 1 else 0)
            for t, i in product(transforms, range(1, 1025, 16))
        ],
    )

    def metrics(c, t, m):
        i = list(NAMES.values()).index(m)
        return dict(
            capacity=c,
            transform=t,
            method=m,
            ratio=3 + i,
            encode_ns_per_point=10 ** (i + 1),
            decode_ns_per_point=2 + i,
            pruned_pct=60,
            multiples_pct=10,
            bounds_pct=20,
            monotonicity_pct=30,
        )

    write(
        root / "sweep/per_dataset.csv",
        [
            dict(dataset=k, **metrics(1024, t, m))
            for k, t, m in product(TABLE, transforms, NAMES.values())
        ],
    )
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
            for c, m in product(("ALP", "LeCo", "TS2Diff", "NeaTS"),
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
            for m in ("Fixed", "Prune-RMQ")
        ],
    )


class PlotTests(unittest.TestCase):
    def test_all_figures(self):
        self.assertEqual(list(FIGURES), [2, 3, *range(10, 18)])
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
                    self.assertGreater(len(elements), 20)
                    if number == 14:
                        self.assertTrue(any("pow2_pct: -10." in s.name for s in elements))
                    if number == 16:
                        bars = [s.name for s in elements if s.name.startswith("NeaTS, ")]
                        self.assertEqual(len(bars), 9)
                        self.assertEqual(sum(name.endswith(" upper") for name in bars), 3)
                        self.assertEqual(sum(name.endswith(" lower") for name in bars), 3)
                    if number == 15:
                        self.assertTrue(any("Monotonicity" in s.name for s in elements))

    def test_reported_figure16(self):
        folder = Path(__file__).resolve().parent / "figure16"
        deck = charts.layouts_figure(folder)
        labels = {s.text for s in deck.slides[0].shapes if s.has_text_frame}
        self.assertTrue({"ALP", "LeCo", "TS2Diff", "NeaTS"} <= labels)
        self.assertTrue({"0", "120", "7180", "7210", "7240"} <= labels)

    def test_layout_axis_covers_new_timings(self):
        times = np.array([[20., 22., 24.], [40., 48., 51.], [8., 16., 32.], [813., 822., 829.]])
        step, low, high_start, high_end = charts.layout_time_break(times)
        self.assertLessEqual(times[:-1].max(), low)
        self.assertLessEqual(high_start, times[-1].min())
        self.assertGreaterEqual(high_end, times[-1].max())
        self.assertEqual(high_end - high_start, 2 * step)
        times[-1] = [45., 50., 60.]
        self.assertIsNone(charts.layout_time_break(times))

    def test_layout_requires_all_four_algorithms(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixtures(root)
            rows = read(root / FOLDERS["layouts"] / "means.csv")
            write(root / "means.csv", [row for row in rows if row["codec"] != "NeaTS"])
            with self.assertRaisesRegex(ValueError, "NeaTS"):
                charts.layouts_figure(root)

    def test_missing_and_duplicate_rows(self):
        row = dict(dataset="UK")
        for rows in ([], [row, row]):
            with self.assertRaises(ValueError):
                charts.indexed(rows, ("dataset",), ["UK"])


if __name__ == "__main__":
    unittest.main()
