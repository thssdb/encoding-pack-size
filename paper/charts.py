"""Draw the paper's experimental figures from the benchmark summaries."""

from itertools import product
from statistics import mean
from math import ceil, floor, isclose, isfinite, log, log10

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN

import drawing as art
from drawing import new, line, pt
from common import TABLE, check, read
from suite import CAPS, NAMES, FIXED_METRICS, FIXED_SIZES, RULES as RULE_NAMES

FONT, TICK = 8.05, 7.5
METHODS = tuple(NAMES.values())
COLORS = ("#1f77b4", "#7f7f7f", "#ff7f0e", "#d62728")
# Figure 15 represents pruning mechanisms, not individual codecs or search methods.
RULE_COLORS = ("#15966A", "#8861B5", "#E0C23A")


def bp_rows(folder, filename):
    return [row for row in read(folder / filename) if row["transform"] == "BP"]


def indexed(rows, fields, *axes):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        check(key not in result, f"Duplicate row: {key}")
        result[key] = row
    expected = set(product(*axes))
    check(
        result.keys() == expected,
        f"Missing or unexpected keys for {fields}: {expected ^ result.keys()}",
    )
    return result


def number(row, name):
    value = float(row[name])
    check(isfinite(value), f"Invalid {name}: {value}")
    return value


def spacing(span, count=4):
    target = span / count
    unit = 10 ** floor(log10(target))
    return next(n * unit for n in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if n * unit >= target)


def label(x, y, text, color=art.INK, size=8.85, angle=0, w=105, right=False):
    art.label(x, y, w, text, angle=angle, right=right)
    for run in art.shapes[-1].text_frame.paragraphs[0].runs:
        run.font.size = pt(size)
        run.font.color.rgb = RGBColor.from_string(color)


def bar(x, top, w, h, color, index, name):
    shape = art.shapes.add_shape(MSO_SHAPE.RECTANGLE, art.pt(x), art.pt(top), art.pt(w), art.pt(h))
    shape.name = name
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(color[1:])
    art.stroke(shape, "20272B", 0.12 if w < 3 else 0.32)
    # Clip the diagonals to the rectangle, including the two partial end strokes.
    for k in range(1, ceil((h + w) / 4)):
        d = k * 4
        a, b = max(0, d - h), min(w, d)
        if b - a < 0.2:
            continue
        xa, xb = (a, b) if index == 1 else (w - a, w - b)
        art.line(x + xa, top + d - a, x + xb, top + d - b, "20272B", 0.17 if w < 3 else 0.27)
    return shape


def panel_title(x, y, title):
    label(x, y, title, size=FONT, w=120)


def frame(left, top, width, height):
    for x in [left, left + width]:
        line(x, top, x, top + height, weight=0.32)
    for y in [top, top + height]:
        line(left, y, left + width, y, weight=0.32)


def y_axis(left, top, height, ticks, y, title):
    label(left - 20.4, top + height / 2, title, size=FONT, angle=270, w=110)
    for v in ticks:
        line(left - 1.4, y(v), left, y(v), weight=0.35)
        label(left - 9.2, y(v), f"{v:g}", size=TICK, w=13, right=True)


def rect(x, y, w, h, color, name, hatch=None):
    if h <= 0:
        return
    if hatch is not None:
        bar(x, y, w, h, color, hatch, name)
        return
    shape = art.shapes.add_shape(MSO_SHAPE.RECTANGLE, art.pt(x), art.pt(y), art.pt(w), art.pt(h))
    shape.name = name
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(color[1:])
    art.stroke(shape, "20272B", 0.17)


def exponent(x, y, base, power, size=TICK):
    label(x, y, str(base), size=size, w=20)
    run = art.shapes[-1].text_frame.paragraphs[0].add_run()
    run.text = str(power).replace("-", "\u2212")
    run.font.name = "Times New Roman"
    run.font.color.rgb = RGBColor.from_string(art.INK)
    run.font.size = art.pt(size)
    run._r.get_or_add_rPr().set("baseline", "30000")


def marker(cx, cy, color, index, name):
    kind = [MSO_SHAPE.OVAL, MSO_SHAPE.ISOSCELES_TRIANGLE, MSO_SHAPE.DIAMOND, MSO_SHAPE.STAR_5_POINT][
        index
    ]
    r = 2.85 if index == 3 else 2.15
    obj = art.shapes.add_shape(kind, art.pt(cx - r), art.pt(cy - r), art.pt(2 * r), art.pt(2 * r))
    obj.name = name
    obj.fill.solid()
    obj.fill.fore_color.rgb = RGBColor.from_string(color[1:])
    obj.line.fill.background()


def method_legend(points=False):
    positions = (16.75, 63.75, 128, 168.25) if points else (24, 72.1, 137.3, 179.3)
    for k, (x, method) in enumerate(zip(positions, METHODS)):
        name = f"BP ({method})"
        bar(x, 3.3, 6.6, 4.4, COLORS[k], k % 2, name)
        if points:
            marker(x + 10.625, 5.5, COLORS[k], k, name)
        left = x + (15 if points else 7.9)
        label(left + 24.5, 5.5, name, size=6.3, w=49)
        art.shapes[-1].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT


def dataset_tick(x, bottom, text):
    line(x, bottom, x, bottom + 1.2, weight=0.3)
    label(x - 0.5, bottom + 9, text, size=7.25, w=17, angle=305)


def log_axis(left, top, h, y, ylabel, low, high):
    label(left - 20.4, top + h / 2, ylabel, size=FONT, angle=270, w=110)
    for p in range(ceil(log10(low)), floor(log10(high)) + 1):
        pos = y(10**p)
        line(left - 1.5, pos, left, pos, weight=0.35)
        label(left - 9.2, pos, f"{10**p:g}", size=TICK, w=13, right=True)
    for tick in (2, 5, 20, 50, 200):
        if low < tick < high:
            line(left - 0.94, y(tick), left, y(tick), weight=0.3)


def frequency(folder):
    bins = tuple(range(1, 1025, 16))
    data = indexed(bp_rows(folder, "pooled.csv"), ("first",), map(str, bins))
    rows = [data[str(i),] for i in bins]
    counts = [int(r["pages"]) for r in rows]
    total = sum(counts)
    check(all(int(r["last"]) == first + 15 for first, r in zip(bins, rows)), "Unexpected pooled bin")
    check(min(counts) >= 0 and total > 0, "Invalid page counts")
    frequencies = [100.0 * n / total for n in counts]
    deck = new(239, 82.25)
    left, width, top, bottom = 36, 194, 5.25, 57.75
    # Keep the paper scale while allowing smaller nonzero bins on larger inputs.
    smallest = min(v for v in frequencies if v > 0)
    low = 5e-5 if smallest > 5e-5 else smallest / 2
    high = 140

    def x(s):
        return left + (s + 12) * width / 1072

    def y(pct):
        return bottom - (bottom - top) * log(pct / low) / log(high / low)

    art.label(7.0, (top + bottom) / 2, 67, "Frequency (%)", angle=270)
    art.label(left + width / 2, bottom + 18, 90, "Pack size *s*")
    for tick in (0, 256, 512, 768, 1024):
        line(x(tick), bottom, x(tick), bottom + 1.5, weight=0.3)
        art.label(x(tick), bottom + 6, 19, str(tick))
    for power in range(floor(log10(low)), 3):
        for k in range(1, 10):
            pos = y(k * 10**power)
            if top <= pos <= bottom:
                line(left - (1.5 if k == 1 else 0.7), pos, left, pos, weight=0.25)
        if power % 2 == 0 and 10**power >= low:
            exponent(left - 11, y(10**power), 10, power, art.FONT)
    w = 16 * 0.85 * width / 1072
    for start, freq in zip(bins, frequencies):
        if not freq:
            continue
        x0, y0 = x(start + 7.5) - w / 2, y(freq)
        rect(x0, y0, w, bottom - y0, COLORS[0], f"BP {start}-{start+15}: {freq}%")
        art.stroke(art.shapes[-1], "333333", 0.09)
        for i in range(int((bottom - y0) / 3)):
            y1 = y0 + 0.3 + i * 3
            line(x0, y1, x0 + w, min(bottom, y1 + w / 2.22), "333333", 0.14)
    frame(left, top, width, bottom - top)
    return deck


def cost_panel(left, right, rows, ticks, title, show_y, step):
    top, bottom = 28, 99
    start, end = rows[0]["s"], rows[-1]["s"]

    def x(s):
        return left + 2 + (right - left - 4) * log(s / start) / log(end / start)

    def y(bits):
        return bottom - 2 - bits * (bottom - top - 5) / (3.15 * step)

    art.label((left + right) / 2, 20, 98, title)
    line(left, top, left, bottom)
    line(left, bottom, right, bottom)
    for bits in range(0, 3 * step + 1, step):
        line(left - 2, y(bits), left, y(bits))
        if show_y:
            art.label(left - 15.5, y(bits), 24, str(bits), right=True)
    for s in ticks:
        line(x(s), bottom, x(s), bottom + 2)
        art.label(x(s), 106, 21, str(s))
    art.label((left + right) / 2, 118, 98, "Pack size *s* (log scale)")
    for key, (_, symbol, color, dash, weight) in art.SERIES.items():
        points = [(pt(x(row["s"])), pt(y(row[key]))) for row in rows]
        path = art.shapes.build_freeform(*points[0])
        path.add_line_segments(points[1:], close=False)
        curve = path.convert_to_shape()
        curve.name = f"{title} {symbol}"
        curve.fill.background()
        art.stroke(curve, color, weight, dash)


def cost(folder):
    costs = [
        dict(
            s=int(r["s"]),
            value=int(r["value_bits"]),
            metadata=int(r["width_bits"]),
            total=int(r["total_bits"]),
        )
        for r in read(folder / "example.csv")
    ]
    check([r["s"] for r in costs] == list(range(1, 1025)), "Expected all pack sizes on the example page")
    check(all(r["total"] == r["value"] + r["metadata"] for r in costs), "Inconsistent storage costs")
    step = 500 * max(1, (max(r["total"] for r in costs) + 1499) // 1500)
    multiples = [costs[3 * 2**i - 1] for i in range(9)]
    deck = new(240, 126)
    for start, width, style in zip((22, 83, 148), (38, 42, 55), art.SERIES.values()):
        name, symbol, color, dash, weight = style
        line(start, 6.8, start + 13, 6.8, color, weight, dash)
        art.label(start + 15 + width / 2, 6.3, width, f"{name} *{symbol}*")
    art.label(5.5, 63.5, 82, "Storage cost (bits)", angle=270)
    cost_panel(38.5, 130, costs, (1, 10, 100, 1000), "(a) All pack sizes", True, step)
    cost_panel(
        141.5,
        232,
        multiples,
        (3, 12, 48, 192, 768),
        "(b) Pack sizes *s* = 3\u2009\u00b7\u20092*\u03b2*",
        False,
        step,
    )
    return deck


def histogram(folder):
    counts = {key: {} for key in TABLE}
    for row in bp_rows(folder, "histogram.csv"):
        key, s, n = row["dataset"], int(row["s"]), int(row["pages"])
        check(key in counts and 1 <= s <= 1024 and n >= 0 and s not in counts[key],
              f"Invalid bin {key} {s}")
        counts[key][s] = n
    frequencies = {}
    for key, buckets in counts.items():
        total = sum(buckets.values())
        check(total > 0, f"Missing pages for {key}")
        frequencies[key] = {s: 100 * n / total for s, n in buckets.items() if n}
    baseline = 0.4 * min(min(freq.values()) for freq in frequencies.values())
    deck = new(248, 416.5)
    art.shapes.turbo_add_enabled = True
    width, h = 90, 48
    for k, title in enumerate(TABLE):
        left, top = 27 + 124 * (k % 2), 14.5 + 83 * (k // 2)
        bottom = top + h

        def x(v):
            return left + (v + 12) * width / 1072

        def y(pct):
            return bottom - h * log10(pct / baseline) / log10(140 / baseline)

        panel_title(left + width / 2, top - 7, f"({chr(97+k)}) {title}")
        label(left - 21, top + h / 2, "Frequency (%)", angle=270, size=7.9, w=66)
        label(left + width / 2, bottom + 16, "Pack size *s*", size=FONT, w=56)
        for tick in (0, 256, 512, 768, 1024):
            line(x(tick), bottom, x(tick), bottom + 1.4, weight=0.3)
            label(x(tick), bottom + 6, str(tick), size=7.1, w=19)
        for p in (-4, -2, 0, 2):
            pos = y(10**p)
            if pos > bottom:
                continue
            line(left - 1.3, pos, left, pos, weight=0.3)
            if p < 0:
                exponent(left - 9.3, pos, 10, p, 7.05)
            else:
                label(left - 9.3, pos, str(10**p), size=7.1, w=13, right=True)
        il, it, iw, ih = left + 0.27 * width, top + 0.05 * h, 0.58 * width, 0.40 * h
        # Position the zoomed range only in the unused part of each histogram.
        if title in ("AB", "TW"):
            il -= 5.75
        if title in ("MS", "FS"):
            il -= 3.4
        if title == "CV":
            il, iw = left + .482 * width, .45 * width
        if title == "MA":
            il, it, iw, ih = left + .29 * width, top + 2.15, .57 * width, 6.25
        limit = {"MA": 1, "MS": 4}.get(title, 100)
        color = COLORS[0]
        values = frequencies[title]
        for start in range(1, 1025, 16):
            end = start + 15
            pct = sum(values.get(s, 0) for s in range(start, end + 1))
            if not pct:
                continue
            center = (start + end) / 2
            rect(
                x(center - 16 * 0.9 * 0.37) + 0.31 / art.SCALE,
                y(pct),
                16 * 0.9 * 0.612 * width / 1072,
                bottom - y(pct),
                color,
                f"{title} BP {start}-{end}: {pct:g}%",
            )
            art.stroke(art.shapes[-1], "333333", 0.07)
        for s, pct in values.items():
            if s <= 32:
                check(0 < pct <= limit, 'Unexpected inset height')
                bh = pct / limit * ih
                rect(
                    il + iw * (s - 0.84) / 32.2 + 0.30 / art.SCALE,
                    it + ih - bh,
                    iw * 0.792 / 32.2,
                    bh,
                    color,
                    f"{title} BP s={s}: {pct:g}%",
                )
                art.shapes[-1].line.fill.background()
        frame(left, top, width, h)
        frame(il, it, iw, ih)
        for v in (1, 8, 16, 32):
            xx = il + iw * (v - 0.4) / 32.2
            line(xx, it + ih, xx, it + ih + 1, weight=0.25)
            label(xx, it + ih + 4.6, str(v), size=6.6, w=9)
        for v in (0, limit):
            yy = it + ih * (1 - v / limit)
            line(il - 1, yy, il, yy, weight=0.25)
            label(il - 7.3, yy, str(v), w=11, right=True, size=6 if title == "MA" else 6.6)
    return deck


def fixed_results(folder):
    methods = [f"Fixed-{s}" for s in FIXED_SIZES] + ["Prune-Pow2", "Prune-RMQ"]
    rows = indexed(read(folder / "means.csv"), ("method",), methods)
    return methods, [[number(rows[method,], metric) for method in methods] for metric in FIXED_METRICS]


def fixed_scale(index, values):
    check(min(values) > 0, f"Expected positive {FIXED_METRICS[index]}")
    step = (2, 5, 0.5)[index]
    high = (10, 20, 3 if max(values) > 2.45 else 2.5)[index]
    if max(values) >= high:
        step = spacing(max(values))
        high = (floor(max(values) / step) + 1) * step
    return high, step


def fixed_sizes(folder):
    """Editable fixed-size comparison and per-page references at capacity 1024."""
    methods, series = fixed_results(folder)
    deck = new(249, 97.5)
    colors = ("727272", "D62728")

    def dashed(x, y, width, index, tag):
        # Offset the dashes to keep both methods visible when their means coincide.
        for k in range(ceil(width / 5.8)):
            start = 5.8*k + 2.9*index
            if start < width:
                line(x + start, y, x + min(width, start + 2.25), y, colors[index], 0.9)
                art.shapes[-1].name = tag

    bar(18, 3.2, 17, 5.2, COLORS[0], 0, "Fixed legend")
    label(53, 5.6, "BP (Fixed)", size=7.3, w=36)
    for i, x in enumerate((76, 158)):
        dashed(x, 5.8, 17, i, methods[-2+i] + " legend")
        label(x + 46, 5.6, f"BP ({methods[-2+i]})", size=7.3, w=59)

    titles = ("(a) Compression ratio", "(b) Compression time", "(c) Decompression time")
    for i, (left, key) in enumerate(zip((20, 101, 182), FIXED_METRICS)):
        values = series[i]
        high, step = fixed_scale(i, values)
        label(left + 30, 16, titles[i], size=7.15, w=80)
        frame(left, 23, 60, 51)
        label(left - 15.7, 48.5, "Time (ns/point)" if i else "compression ratio", size=7, angle=270, w=60)
        for tick in range(round(high / step) + 1):
            y = 74 - 51*tick*step/high
            line(left - 1.3, y, left, y, weight=0.34)
            label(left - 7.8, y, f"{tick*step:g}", size=6.75, w=10, right=True)
        for j, size in enumerate(FIXED_SIZES):
            pitch = 60 / (len(FIXED_SIZES) + .2)
            x = left + (j + .6) * pitch
            height = 51*values[j]/high
            bar(x - pitch * .335, 74 - height, pitch * .67, height, COLORS[0], 0, f"Fixed-{size} {key}")
            line(x, 74, x, 75.3, weight=0.34)
            label(x, 81, str(size), size=6.4, angle=290, w=13)
        label(left + 30, 91.5, "Pack size *s*", size=7.2, w=53)
        for j, method in enumerate(methods[-2:]):
            dashed(left, 74 - 51*values[-2+j]/high, 60, j, f"{method} {key}")
    return deck


def sweep_rows(folder, by_capacity=False, methods=METHODS):
    if by_capacity:
        rows = bp_rows(folder, "means.csv")
        keys = tuple(str(c) for c in sorted(CAPS))
        field = "capacity"
    else:
        rows = [r for r in bp_rows(folder, "per_dataset.csv") if int(r["capacity"]) == 1024]
        keys = TABLE
        field = "dataset"
    return indexed([r for r in rows if r["method"] in methods], (field, "method"), keys, methods)


def comparison(folder, sweep=False):
    data = sweep_rows(folder, sweep)
    keys = {str(2**p): p for p in range(7, 14)} if sweep else {k: k for k in TABLE}
    deck = new(248, 186.75 if sweep else 203)
    art.shapes.turbo_add_enabled = True
    method_legend(points=not sweep)
    axes = [
        ("ratio", "Compression ratio", "compression ratio", [0, 5, 10] if sweep else [0, 10, 20, 30]),
        ("encode_ns_per_point", "Compression time", "Time (ns/point)", [2, 3, 4] if sweep else [2, 3]),
        (
            "decode_ns_per_point",
            "Decompression time",
            "Time (ns/point)",
            [0, 10, 20] if sweep else [0, 20, 40],
        ),
    ]
    if sweep:
        axes.append(("pruned_pct", "Pruning rate", "Pruning rate (%)", [0, 50, 100]))
    w, h = 94, 48 if sweep else 54
    dx = w / (len(keys) + 0.3)
    for i, (metric, subtitle, ylabel, ticks) in enumerate(axes):
        top = (25.25 if sweep else 26) + (i // 2) * (86 if sweep else 94)
        left = 26 + (i % 2) * 123
        bottom = top + h
        values = [number(row, metric) for row in data.values()]
        check(min(values) >= 0 and (i == 3 or min(values) > 0), f"Invalid {metric}")
        low, high = (
            (min(1, 0.75 * min(values)), max(250 if sweep else 200, max(values) * 1.15))
            if i == 1
            else (0, 100 if i == 3 else max(values) * 1.12)
        )
        # Keep the paper scale for Figure 13(a) and expand for new measurements.
        if sweep and i == 0 and 5 <= min(values) and max(values) <= 7.5:
            low, high = 5.0, 7.5
            ticks = [5, 5.5, 6, 6.5, 7, 7.5]
        if i == 2:
            high = max(2.5 if sweep else 4.0, 1.05 * max(values))
            ticks = [0, 1, 2] if sweep else [0, 1, 2, 3, 4]
            if sweep and high >= 3:
                ticks = list(range(0, floor(high) + 1))
            if not sweep and high > 4.2:
                high = 2 * ceil(high / 2)
                ticks = list(range(0, high + 1, 2))
        if i in (0, 2) and not 0.55 * high <= max(ticks) <= high:
            step = spacing(high)
            ticks = [j * step for j in range(floor(high / step) + 1)]

        def y(v):
            if i == 1:
                return bottom - h * log10(v / low) / log10(high / low)
            return bottom - h * (v - low) / (high - low)

        check(low <= min(values) and max(values) <= high, "Invalid axis range")
        panel_title(left + w / 2, top - 7.5, f"({chr(97+i)}) {subtitle}")
        if i == 1:
            log_axis(left, top, h, y, ylabel, low, high)
        else:
            y_axis(left, top, h, ticks, y, ylabel)
        for t, (key, name) in enumerate(keys.items()):
            center = left + (0.65 + t) * dx
            if sweep:
                line(center, bottom, center, bottom + 1.2, weight=0.3)
                exponent(center, bottom + 6.8, 2, name)
            else:
                dataset_tick(center, bottom, name)
            for k in [3] if i == 3 else range(4):
                v = number(data[key, METHODS[k]], metric)
                width = dx * (0.55 if i == 3 else 0.18)
                x = center - width / 2 + (0 if i == 3 else (k - 1.5) * 0.20 * dx)
                bar(
                    x,
                    y(v),
                    width,
                    bottom - y(v),
                    COLORS[k],
                    k % 2,
                    f"BP ({METHODS[k]}) {key} {metric}: {v}",
                )
        frame(left, top, w, h)
        label(
            left + w / 2,
            bottom + (17 if sweep else 22),
            "Page size *n*" if sweep else "Dataset",
            size=FONT,
        )
    if not sweep:
        tradeoff_panel(data, left=149, top=120, w=w, h=h)
    return deck


def tradeoff_panel(data, left, top, w, h):
    # First compute each method's unweighted means over the ten series.
    def averages(metric):
        return [mean(number(data[key, method], metric) for key in TABLE) for method in METHODS]

    ratios, times = averages("ratio"), averages("encode_ns_per_point")
    margin = max(0.03, 0.16 * (max(ratios) - min(ratios)))
    start, end = min(ratios) - margin, max(ratios) + margin
    low, high = min(1, .75 * min(times)), max(200, 1.35 * max(times))
    bottom = top + h

    def x(v):
        return left + w * (v - start) / (end - start)

    def y(v):
        return bottom - h * log10(v / low) / log10(high / low)

    panel_title(left + w / 2, top - 7.5, "(d) Ratio vs. time")
    log_axis(left, top, h, y, "Time (ns/point)", low, high)
    step = spacing(end - start)
    for i in range(ceil(start / step), floor(end / step) + 1):
        tick = i * step
        line(x(tick), bottom, x(tick), bottom + 1.2, weight=0.3)
        label(x(tick), bottom + 6.5, f"{tick:.2f}", size=TICK, w=18)
    for k, (method, ratio, time) in enumerate(zip(METHODS, ratios, times)):
        marker(x(ratio), y(time), COLORS[k], k, f"{method} | ratio={ratio} | encode_ns_per_point={time}")
    label(left + w / 2, bottom + 22, "Compression ratio", size=FONT)
    frame(left, top, w, h)


def search(folder):
    source = indexed(
        [r for r in read(folder / "search.csv") if r["dataset"] != "Mean"], ("dataset",), TABLE
    )
    columns = ("prune_pct", "additional_rmq_pct", "combined_pct", "pow2_pct")
    rows = [dict(dataset=key, **{col: number(source[key,], col) for col in columns}) for key in TABLE]
    for r in rows:
        check(
            isclose(r["combined_pct"], r["prune_pct"] + r["additional_rmq_pct"], abs_tol=1e-7),
            "Inconsistent search savings",
        )
    PRUNE, RMQ = COLORS[0], COLORS[2]
    deck = new(248, 97)
    for i, (x, name, color) in enumerate([(76, "Pruning", PRUNE), (132, "RMQ", RMQ)]):
        bar(x, 3, 14, 6.3, color, i, name)
        label(x + 32, 6, name, w=33, size=8.05)
    minimum = min(0, min(r[k] for r in rows for k in ("prune_pct", "combined_pct", "pow2_pct")))
    unit = max(20, 20 * ceil((100 - minimum) / 160))
    low = unit * floor(minimum / unit)
    top, bottom, span = 25, 69, 98

    def y(v):
        return bottom - (bottom - top) * (v - low) / (100 - low)

    for j, (left, title) in enumerate([(26, "(a) BP (Prune-RMQ)"), (146, "(b) BP (Prune-Pow2)")]):
        label(left + span / 2, 16.5, title, w=108, size=8.05)
        if j == 0:
            label(5.2, 48, "Determination time saved (%)", angle=270, w=92, size=7.3)
        for v in range(low, 101, unit):
            line(left - 1.5, y(v), left, y(v), weight=0.4)
            label(left - 9, y(v), str(v).replace("-", "\u2212"), w=12, right=True, size=7.5)
        for idx, r in enumerate(rows):
            cx = left + span * (idx + 0.5) / len(rows)
            tick_x = cx - 0.5 if j == 1 and idx == len(rows) - 1 else cx
            label(tick_x, bottom + 9.5, r["dataset"], angle=305, size=7.5, w=19)
            if j == 1:
                bars = [("pow2_pct", cx, 0, 7.8, PRUNE, 0)]
            else:
                bars = [
                    ("prune_pct", cx, 0, 7.8, PRUNE, 0),
                    ("additional_rmq_pct", cx, r["prune_pct"], 7.8, RMQ, 1),
                ]
            for key, x, start, w, color, hatch in bars:
                v = r[key]
                check(low <= start + v <= 100.000001, "Invalid search saving")
                if v != 0:
                    bar(
                        x - w / 2,
                        min(y(start), y(start + v)),
                        w,
                        abs(y(start) - y(start + v)),
                        color,
                        hatch,
                        f'{r["dataset"]} {key}: {v:.6f}%',
                    )
            line(cx, bottom, cx, bottom + 1.5, weight=0.34)
        line(left, top, left, bottom)
        line(left, y(0), left + span, y(0))
        if low < 0:
            line(left, bottom, left + span, bottom, weight=0.4)
        label(left + span / 2, 90.5, "Dataset", w=58, size=8.05)
    return deck


def pruning(folder):
    """Stack exclusive candidate attributions. Compare leave-one-group-out times side by side."""
    methods = ("Prune-RMQ", "Prune-Pow2")
    rows = sweep_rows(folder, methods=methods)
    records = read(folder / "ablation.csv")
    fields = ("multiples_pct", "bounds_pct", "monotonicity_pct")
    expected = {(m, d, g) for m in methods for d in TABLE
                for g in RULE_NAMES[:3 if m == methods[0] else 2]}
    savings = {}
    for r in records:
        k = r["algorithm"], r["dataset"], r["rule"]
        check(k in expected and k not in savings, f"Unknown or duplicate ablation: {k}")
        savings[k] = number(r, "search_time_saving_pct")
        check(savings[k] <= 100, f"Invalid time saving: {k}")
    check(set(savings) == expected, "Missing per-dataset ablation")
    deck = new(250, 181)
    art.shapes.turbo_add_enabled = True
    for k, (x, rule) in enumerate(zip((17, 99, 171), RULE_NAMES)):
        bar(x, 3, 11.5, 6, RULE_COLORS[k], k % 2, rule)
        label(x + 44.2, 6, rule, size=8, w=60)
        art.shapes[-1].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
    span = 98
    for col, (left, method) in enumerate(zip((26.5, 148), methods)):
        rules = RULE_NAMES[:3 if col == 0 else 2]
        for row, (top, bottom) in enumerate(((25, 70), (104, 153))):
            tag = chr(97 + col + 2 * row)
            label(left + span / 2, top - 8, f"({tag}) BP ({method})", w=112, size=8.2)
            if not col:
                title = "Determination time saved (%)" if row else "Pruning rate (%)"
                label(5.2, (top + bottom) / 2, title, angle=270, w=100 if row else 79, size=7.3 if row else 7.85)
            low, high, step = 0, 100, 20
            if row:
                vals = [v for (m, _, _), v in savings.items() if m == method]
                lower, upper = min(min(vals), 0), max(max(vals), 0)
                step = spacing(upper - lower, count=5) if upper > lower else 1
                low, high = step * floor(lower / step), step * ceil(upper / step)
                if high == 0:
                    high = step

            def y(v):
                return bottom - (bottom - top) * (v - low) / (high - low)

            for j in range(round((high - low) / step) + 1):
                v = low + step * j
                line(left - 1.55, y(v), left, y(v), weight=.4)
                label(left - 8.7, y(v), f"{v:g}".replace("-", "−"), w=12, right=True, size=7.2)
            for ix, d in enumerate(TABLE):
                cx = left + span * (ix + .5) / len(TABLE)
                label(cx - (.55 if col and ix == len(TABLE) - 1 else 0), bottom + 9, d,
                      angle=305, size=7.23, w=18)
                line(cx, bottom, cx, bottom + 1.35, weight=.33)
                datum = rows[d, method]
                if not row and col:
                    check(number(datum, fields[2]) == 0, "No two-pack rule for Prune-Pow2")
                total = 0
                for k, rule in enumerate(rules):
                    if row:
                        value = savings[method, d, rule]
                        pitch = 8.22 / len(rules)
                        mid = cx + (k - (len(rules) - 1) / 2) * pitch
                        width = pitch - .38
                        y0, y1 = y(0), y(value)
                        name = f"{method} {d} {rule} {value:.9f}%"
                    else:
                        value = number(datum, fields[k])
                        check(value >= 0, "Negative pruning rate")
                        mid, width = cx, 7.7
                        y0, y1 = y(total), y(total + value)
                        total += value
                        name = f"BP ({method}) {d} {rule}: {value:.9f}%"
                    if value:
                        height = abs(y1 - y0)
                        shape = bar(mid - width / 2, min(y0, y1), width, height,
                                    RULE_COLORS[k], k % 2, name)
                        if height < (.45 if row else .6):
                            shape.line.fill.background()
                if not row:
                    check(total <= 100.000001 and isclose(total, number(datum, "pruned_pct"), abs_tol=1e-7),
                          f"Inconsistent pruning rates for {method}, {d}")
            line(left, top, left, bottom)
            line(left, bottom, left + span, bottom)
            if low < 0:
                line(left, y(0), left + span, y(0), weight=.47)
            if row:
                label(left + span / 2, 174.5, "Dataset", w=62, size=8)
    return deck


def interrupted_bar(x, y, width, height, color, index, name, upper):
    # A sloping end on each side of the gap marks the interruption in the bar.
    slant = .925
    corners = (
        [(0, 0), (width, 0), (width, height - slant), (0, height + slant)]
        if upper else [(0, slant), (width, -slant), (width, height), (0, height)]
    )
    points = [(pt(x + u), pt(y + v)) for u, v in corners]
    path = art.shapes.build_freeform(*points[0])
    path.add_line_segments(points[1:], close=True)
    shape = path.convert_to_shape()
    shape.name = name
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(color[1:])
    art.stroke(shape, "20272B", .28)
    # Intersect each diagonal hatch with the four edges, including the sloping end.
    sign = 1 if index == 1 else -1
    for k in range(-1, ceil((height + width + 2) / 4)):
        offset = k * 4 - (width if sign == -1 else 0)
        hits = []
        for (u, v), (a, b) in zip(corners, corners[1:] + corners[:1]):
            first, last = sign * u + v - offset, sign * a + b - offset
            if first * last <= 0 and first != last:
                t = first / (first - last)
                hits.append((u + t * (a - u), v + t * (b - v)))
        if hits:
            (u, v), (a, b) = min(hits), max(hits)
            if a - u > .18:
                line(x + u, y + v, x + a, y + b, "20272B", .25)


def layout_time_break(times):
    # Reserve four equal intervals for the other algorithms and two for NeaTS.
    # Both parts of the broken axis keep the same ns/point scale.
    slow = times[-1]
    step = spacing(max(times[:-1].max() / 4, slow.max() - slow.min()), count=1)
    unit = 10 ** floor(log10(step))
    center = floor(((slow.min() + slow.max()) / 2) / unit) * unit
    if slow.max() > center + step:
        center += unit
    lower_max, upper_min, upper_max = 4 * step, center - step, center + step
    if upper_min > lower_max + 2 * step and upper_min <= slow.min() <= slow.max() <= upper_max:
        return step, lower_max, upper_min, upper_max
    # A wide spread in the NeaTS timings can require separate tick spacing.
    step = spacing(times[:-1].max(), count=4)
    lower_max = 4 * step
    if slow.min() > 4 * lower_max and slow.max() > slow.min():
        interval = spacing((slow.max() - slow.min()) / 1.5, count=1)
        upper_min = interval * floor(slow.min() / interval)
        upper_max = upper_min + 2 * interval
        if upper_min > lower_max + 2 * step and upper_max >= slow.max():
            return step, lower_max, upper_min, upper_max
    return None


def layout_panel(left, title, ylabel, codecs, layouts, colors, values, axis_break=None):
    top, bottom, span = 27.8, 91.0, 106.5
    timed = ylabel == "Time (ns/point)"
    if axis_break:
        step, lower_max, upper_min, upper_max = axis_break
        scale = (bottom - top - 10.1) / (6 * step)
        lower_top, upper_base = bottom - lower_max * scale, top + 2 * step * scale
        upper_step = (upper_max - upper_min) / 2
        if not isclose(upper_step, step):
            lower_top, upper_base = bottom - 33.0, top + 20.0
            scale = (bottom - lower_top) / lower_max
        upper_scale = (upper_base - top) / (upper_max - upper_min)
        ticks = [i * step for i in range(5)] + [upper_min, upper_min + upper_step, upper_max]

        def y(value):
            if value <= lower_max:
                return bottom - value * scale
            return top + (upper_max - value) * upper_scale
    else:
        step = spacing(values.max(), count=4) if timed else max(2, spacing(values.max(), count=6))
        high = step * max(ceil(values.max() / step), 1 if timed else 6)
        ticks = [i * step for i in range(round(high / step) + 1)]

        def y(value):
            return bottom - (bottom - top) * value / high

    label(left + span / 2, 17.5, title, size=8.3, w=116)
    label(left - (24.1 if timed else 16.3), (top + bottom) / 2, ylabel, size=8.15, angle=270, w=89)
    for tick in ticks:
        line(left - 1.55, y(tick), left, y(tick), weight=.42)
        label(left - 13.25, y(tick), f"{tick:g}", size=7.52, w=21, right=True)
    width = 5.4
    for group, codec in enumerate(codecs):
        center = left + (group + .5) * span / len(codecs)
        label_offset = {"TS2Diff": -.55, "NeaTS": 1.1}.get(codec, 0)
        label(center + label_offset, bottom + 6.65, codec, size=6.75, w=29)
        for j, value in enumerate(values[group]):
            x = center + (width + .7) * (j - 1) - width / 2
            name = f"{codec}, {layouts[j]}, {ylabel}: {value:.9f}"
            if axis_break and value > lower_max:
                interrupted_bar(x, lower_top - 2.8, width, bottom - lower_top + 2.8,
                                colors[j], j, name + " lower", upper=False)
                interrupted_bar(x, y(value), width, upper_base + 2.8 - y(value),
                                colors[j], j, name + " upper", upper=True)
            else:
                bar(x, y(value), width, bottom - y(value), colors[j], j, name)
    line(left, bottom, left + span, bottom)
    if axis_break:
        mid = (lower_top + upper_base) / 2
        line(left, top, left, mid - 1.65)
        line(left, mid + 1.65, left, bottom)
        for cy in (mid - 1.65, mid + 1.65):
            line(left - 2.1, cy + 1.05, left + 2.1, cy - 1.05, weight=.66)
    else:
        line(left, top, left, bottom)


def layouts_figure(folder):
    codecs = ("Sprintz", "ALP", "LeCo", "TS2Diff", "NeaTS")
    layouts = ("Fixed", "Prune-Pow2", "Prune-RMQ")
    colors = ("#2474a8", "#6d7681", "#b73936")
    data = indexed(read(folder / "means.csv"), ("codec", "method"), codecs, layouts)
    ratios, times = [
        np.array([[number(data[c, m], metric) for m in layouts] for c in codecs])
        for metric in ("ratio", "encode_ns_per_point")
    ]
    check(min(ratios.min(), times.min()) > 0, "Non-positive layout metric")
    deck = Presentation()
    deck.slide_width, deck.slide_height = pt(269), pt(103)
    art.shapes = deck.slides.add_slide(deck.slide_layouts[6]).shapes
    for j, (x, length) in enumerate([(41, 21), (92, 42), (163, 46)]):
        bar(x, 3, 12, 6.2, colors[j], j, layouts[j])
        label(x + 14 + length / 2, 6, layouts[j], size=8.3, w=length)
    layout_panel(22, "(a) Compression ratio", "compression ratio", codecs, layouts, colors, ratios)
    layout_panel(159.7, "(b) Compression time", "Time (ns/point)", codecs, layouts, colors, times,
                 layout_time_break(times))
    return deck


def system(folder):
    methods = ("Fixed", "Prune-Pow2", "Prune-RMQ")
    data = indexed(read(folder / "means.csv"), ("method",), methods)
    fields = (
        "ratio",
        "encode_ns_per_point",
        "decode_ns_per_point",
        "write_ns_per_point",
        "read_ns_per_point",
        "write_io_ns_per_point",
        "read_io_ns_per_point",
    )
    rows = [{k: number(data[m,], k) for k in fields} for m in methods]
    for row in rows:
        check(min(row.values()) >= 0 and row["ratio"] > 0, "Invalid system metric")
        for op, cpu in (("write", "encode"), ("read", "decode")):
            check(
                isclose(
                    row[op + "_ns_per_point"],
                    row[op + "_io_ns_per_point"] + row[cpu + "_ns_per_point"],
                    abs_tol=1e-6,
                ),
                "Inconsistent CPU and I/O times",
            )
    deck = new(277, 108)
    for j, text in enumerate(["CPU time", "I/O time"]):
        x = 82 + j * 61
        rect(x, 3, 14, 6, "#FFFFFF", text, 1 if j else None)
        label(x + 32, 6, text, size=FONT, w=34)
    top, h, width = 25, 61, 65
    bottom = top + h
    for j, title in enumerate(["Compression ratio", "Write time", "Read time"]):
        left = 25 + 92 * j
        panel_title(left + width / 2, 17, f"({chr(97+j)}) {title}")
        total, io = [
            ("ratio", None),
            ("write_ns_per_point", "write_io_ns_per_point"),
            ("read_ns_per_point", "read_io_ns_per_point"),
        ][j]
        # Scale the write and read axes independently across the three methods.
        headroom = 1.15 * max(row[total] for row in rows)
        step = 2 if j == 0 else spacing(headroom)
        ticks = [i * step for i in range(max(4, ceil(headroom / step)) + 1)]
        limit = ticks[-1]

        def y(v):
            return bottom - h * v / limit

        y_axis(left, top, h, ticks, y, "Time (ns/point)" if j else "compression ratio")
        for k, row in enumerate(rows):
            center = left + width * ((k + 0.5) / 3)
            color = COLORS[METHODS.index(methods[k])]
            boundary = y(row[io]) if j else bottom
            if j:
                rect(center - 7.6, boundary, 15.2, bottom - boundary, color, f"{methods[k]} {io}", 1)
            rect(center - 7.6, y(row[total]), 15.2, boundary - y(row[total]), color, f"{methods[k]} {total}")
            value = format(row[total], ".2f" if j else ".3f")
            label(center, y(row[total]) - 4.4, value, size=7.05, w=21.5)
            label(center, bottom + 6.5, "Prune-" if k else "Fixed", size=7.05, w=21.5)
            label(center, bottom + 14.5, ("(*s* = 8)", "Pow2", "RMQ")[k], size=7.05, w=21.5)
        frame(left, top, width, h)
    return deck
