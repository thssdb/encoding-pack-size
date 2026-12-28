"""Figure 17. Draw scalar, SIMD and SIMT measurements as editable shapes."""

import math
from statistics import mean

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE

import drawing as art
from common import TABLE, check, read

INK = art.INK
codecs = ("FastLanes", "SIMDComp", "G-ALP")
policies = ("Fixed", "Prune-RMQ")
backends = ("Scalar", "SIMD")
fixed, prune, search = "2474A8", "C44E52", "F4C663"


def group(shapes, members, name):
    for shape in members:
        for effect in shape._element.xpath(".//p:style/a:effectRef"):
            effect.set("idx", "0")
    obj = shapes.add_group_shape(members)
    obj.name = name
    return obj


def label(x, y, text, width, size=8.7, **options):
    art.label(x, y, width, text, **options)
    for run in art.shapes[-1].text_frame.paragraphs[0].runs:
        run.font.size = art.pt(size)


def rectangle(x, y, width, height, color, hatch, name):
    left = x - width / 2
    bar = art.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, art.pt(left), art.pt(y), art.pt(width), art.pt(height)
    )
    bar.name = name
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor.from_string(color)
    art.stroke(bar, INK, 0.42)
    if hatch:
        for i in range(1, math.ceil((width + height) / 4.2)):
            intercept = i * 4.2
            start, end = max(0, intercept - height), min(width, intercept)
            if end - start > 0.2:
                art.line(
                    left + start,
                    y + intercept - start,
                    left + end,
                    y + intercept - end,
                    INK,
                    0.25,
                )


def txt(x, y, s, w=36, size=9.0, **kwargs):
    label(x, y, s, w, size, **kwargs)


def rect(x, y, w, h, color, hat, name):
    start = len(art.shapes)
    rectangle(x, y, w, h, color, hat, name)
    bar = art.shapes[start]
    art.stroke(bar, INK, min(0.42, h * 0.40))
    if len(art.shapes) > start + 1:
        group(art.shapes, list(art.shapes)[start:], name)


def legend(width):
    entries = [
        (fixed, False, "Fixed", 25),
        (prune, False, "Prune-RMQ", 52),
        None,
        ("FFFFFF", False, "Scalar / 1 lane per warp", 94),
        ("FFFFFF", True, "SIMD / 32 lanes per warp", 102),
    ]
    entries += [None, (search, False, "Determination time", 82)]
    x = (width - sum(13 if e is None else e[-1] + 31 for e in entries) + 13) / 2
    for e in entries:
        if e is None:
            art.line(x - 1, 1.5, x - 1, 12.5, "A2A2A2", 0.46)
            x += 13
        else:
            color, hat, text, tw = e
            rect(x + 7, 3.4, 14, 7.1, color, hat, text)
            txt(x + 18 + tw / 2, 6.6, text, tw + 3, 9.6)
            x += tw + 31


def subfigure(left, right, letter, kind, data):
    top, bottom = 39, 146
    w = right - left
    heading, scale, ticks, upper = {
        "ratio": ("Mean compression ratio", float, [0, 2, 4, 6, 8], 8),
        "enc": ("CPU compression time (log scale)", math.log10, [0.1, 1, 10, 100], 100),
        "dec": ("Decompression time (log scale)", math.log10, [0.1, 1, 10], 30),
    }[kind]
    txt((left + right) / 2, 21.2, f"({letter}) " + heading, w + 12, 10)

    def y(n):
        return bottom - (bottom - top) * (scale(n) - scale(ticks[0])) / (
            scale(upper) - scale(ticks[0])
        )

    tx = left - (17.5 if kind == "ratio" else 23.8)
    txt(
        tx,
        (top + bottom) / 2,
        "compression ratio" if kind == "ratio" else "Time (ns/point)",
        100,
        9.2,
        angle=270,
    )
    art.line(left, top, left, bottom)
    art.line(left, bottom, right, bottom)
    for val in ticks:
        art.line(left - 2, y(val), left, y(val))
        txt(left - 11.3, y(val) - 0.34, f"{val:g}", 15.7, 8.8, right=True)
    if kind != "ratio":
        for decade in (0.1, 1, 10):
            for minor in (2, 5):
                value = decade * minor
                if value < upper:
                    art.line(left - 1.28, y(value), left, y(value), INK, 0.32)

    def bar(x, barwidth, c, p, s):
        r = data[c, p, s]
        gpu = kind == "dec" and c == "G-ALP"
        key = {
            "ratio": "ratio",
            "dec": (
                "galp_cuda_decode_incl_transfers_ns" if gpu else "cpu_decompression_ns"
            ),
            "enc": "cpu_compression_total_ns",
        }[kind]
        total = float(r[key])
        other = float(r["compression_excluding_search_ns"]) if kind == "enc" else total
        color = (fixed, prune)[p]
        slanted = s == 1 and kind in ("enc", "dec")
        mode = (
            ("A100 " + ("1 lane/warp", "32 lanes/warp")[s])
            if gpu
            else ("CPU " + backends[s] if kind != "ratio" else "")
        )
        name = f"{c} {policies[p]} {mode}"
        # Apply log10 to cumulative times, never to the determination time alone.
        check(ticks[0] < other <= total < upper, f"Out of range: {name}")
        tag = "other compression (estimate)" if kind == "enc" and p == 1 else key
        rect(
            x,
            y(other),
            barwidth,
            bottom - y(other),
            color,
            slanted,
            f"{name} {tag} {other}",
        )
        if kind == "enc" and p == 1:
            sec = float(r["search_replay_ns"])
            check(
                sec > 0 and math.isclose(total, sec + other), "Inconsistent determination time"
            )
            rect(
                x,
                y(total),
                barwidth,
                y(other) - y(total),
                search,
                slanted,
                f"{name} determination time {sec}",
            )
        decimals = 3 if kind == "ratio" else 1 if kind == "enc" and total >= 10 else 2
        txt(x, y(total) - 5.45, format(total, f".{decimals}f"), 24, 8.35)

    for i, c in enumerate(codecs):
        center = left + (i + 0.5) * w / 3
        label = c
        if kind == "dec":
            label += " (GPU)" if c == "G-ALP" else " (CPU)"
        txt(center, bottom + 8, label, w / 3 + 1, 9.3)
        for p in (0, 1):
            if kind == "ratio":
                bar(center + (p - 0.5) * w / 7.1, w / 9.6, c, p, 1)
            else:
                unit = w / 13.52
                for s in (0, 1):
                    bar(
                        center + unit * ((p - 0.5) * 2.19 + s - 0.5),
                        unit * 0.80,
                        c,
                        p,
                        s,
                    )


def mean_ratios(folder):
    """Count 64 bits per original value and give each sequence equal weight."""
    groups = {}
    for row in read(folder / "per_dataset.csv"):
        key = (row["codec"], row["policy"], row["backend"])
        dataset = row["dataset"]
        ratios = groups.setdefault(key, {})
        check(dataset in TABLE and dataset not in ratios, f"Unexpected dataset {key} {dataset}")
        points, size = int(row["points"]), int(row["compressed_bytes"])
        check(points > 0 and size > 0, f"Invalid size for {key} {dataset}")
        ratios[dataset] = 8 * points / size
        check(math.isclose(ratios[dataset], float(row["ratio"]), rel_tol=1e-12),
              f"Inconsistent compression ratio for {key} {dataset}")
    check(len(groups) == 12 and all(len(g) == len(TABLE) for g in groups.values()),
          "Expected ten datasets for each of the 12 SIMD configurations")
    return {key: mean(g.values()) for key, g in groups.items()}


def build(folder):
    ratios = mean_ratios(folder)
    data = {}
    for r in read(folder / "timings.csv"):
        key = (r["codec"], policies.index(r["policy"]), backends.index(r["backend"]))
        check(key[0] in codecs and key not in data, f"Unexpected SIMD record {key}")
        ratio = ratios[r["codec"], r["policy"], r["backend"]]
        check(math.isclose(ratio, float(r["ratio"]), rel_tol=1e-12),
              f"Inconsistent mean compression ratio for {key}")
        r["ratio"] = ratio
        data[key] = r
    check(len(data) == 12, "Expected 12 SIMD measurements")
    kinds = ["ratio", "enc", "dec"]
    widths = {"ratio": 149, "enc": 232, "dec": 249}
    gaps = {"ratio": 24, "enc": 36, "dec": 36}
    width = sum(widths[k] + gaps[k] for k in kinds) + 3
    deck = Presentation()
    deck.slide_width, deck.slide_height = art.pt(width), art.pt(161)
    shapes = art.shapes = deck.slides.add_slide(deck.slide_layouts[6]).shapes
    legend(width)
    group(shapes, list(shapes), "Legend")
    right = 0
    for k, letter in zip(kinds, "abc"):
        start = len(shapes)
        left = right + gaps[k]
        right = left + widths[k]
        subfigure(left, right, letter, k, data)
        group(shapes, list(shapes)[start:], letter + " " + k)
    deck.core_properties.title = (
        "Compression and decompression with fixed pack sizes and Prune-RMQ"
    )
    deck.core_properties.comments = (
        "Ten equally weighted datasets. Original size is 64 bits per value. "
        "Red in (b) estimates total compression time minus determination time measured by replay. "
        "G-ALP decode includes both transfers on the A100 with one or 32 active lanes per warp."
    )
    return deck
