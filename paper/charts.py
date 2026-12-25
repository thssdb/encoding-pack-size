"""Draw the paper's experimental figures from the benchmark summaries."""

from itertools import product
from math import ceil, floor, isclose, isfinite, log, log10

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN

import drawing as art
from drawing import new, line, pt
from common import TABLE, check, read
from suite import CAPS, NAMES

FONT, TICK = 8.05, 7.5
TRANSFORMS = ("BP", "Sprintz")
METHODS = tuple(NAMES.values())
COLORS = {
    "BP": ("#1f77b4", "#7f7f7f", "#ff7f0e", "#d62728"),
    "Sprintz": ("#9467bd", "#505050", "#8c564b", "#e377c2"),
}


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


def marker(cx, cy, color, index):
    kind = [MSO_SHAPE.OVAL, MSO_SHAPE.ISOSCELES_TRIANGLE, MSO_SHAPE.DIAMOND, MSO_SHAPE.STAR_5_POINT][
        index
    ]
    r = 2.85 if index == 3 else 2.15
    obj = art.shapes.add_shape(kind, art.pt(cx - r), art.pt(cy - r), art.pt(2 * r), art.pt(2 * r))
    obj.fill.solid()
    obj.fill.fore_color.rgb = RGBColor.from_string(color[1:])
    obj.line.fill.background()


def method_legend(points=False):
    for j, tr in enumerate(TRANSFORMS):
        y = 5.5 + j * 9
        for k, x in enumerate((24, 72.1, 137.3, 179.3)):
            name = tr + f" ({METHODS[k]})"
            color = COLORS[tr][k]
            if points:
                marker(x + 3.3, y, color, k)
            else:
                bar(x, y - 2.2, 6.6, 4.4, color, k % 2, name)
            label(x + 7.9 + 29, y, name, size=6.3, w=58)
            art.shapes[-1].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT


def dataset_tick(x, bottom, text):
    line(x, bottom, x, bottom + 1.2, weight=0.3)
    label(x - 0.5, bottom + 9, text, size=7.25, w=17, angle=305)


def log_axis(left, top, h, y, ylabel, low, high):
    label(left - 20.4, top + h / 2, ylabel, size=FONT, angle=270, w=110)
    for p in range(ceil(log10(low)), floor(log10(high)) + 1):
        pos = y(10**p)
        line(left - 1.5, pos, left, pos, weight=0.35)
        exponent(left - 9, pos, 10, p)


def frequency(folder):
    bins = tuple(range(1, 1025, 16))
    data = indexed(read(folder / "pooled.csv"), ("transform", "first"), TRANSFORMS, map(str, bins))
    deck = new(240, 92)
    top, bottom = 15, 67.5
    art.label(5.5, (top + bottom) / 2, 60, "Frequency", angle=270)
    totals = []
    for j, tr in enumerate(TRANSFORMS):
        rows = [data[tr, str(i)] for i in bins]
        centers = [s + 7.5 for s in bins]
        frequencies = [int(r["pages"]) for r in rows]
        check(all(int(r["last"]) == s + 15 for r, s in zip(rows, bins)), "Unexpected pooled bin")
        totals.append(sum(frequencies))
        check(min(frequencies) >= 0 and totals[j] > 0, "Invalid page counts")
        left = 26 + 109.75 * j
        width = 90

        def x(s):
            return left + (s + 12) * width / 1072

        def y(n):
            return bottom - (bottom - top) * log(n / 0.8) / log(totals[j] * 1.1 / 0.8)

        art.label(left + width / 2, 6, 114, f"({chr(97+j)}) Optimal pack sizes ({tr})")
        art.label(left + width / 2, bottom + 18, 90, "Pack size *s*")
        for tick in (0, 256, 512, 768, 1024):
            art.line(x(tick), bottom, x(tick), bottom + 1.5, weight=0.3)
            art.label(x(tick), bottom + 6, 19, str(tick))
        max_power = int(log10(totals[j] * 1.1))
        for power in range(max_power + 1):
            for k in range(1, 10):
                pos = y(k * 10**power)
                if pos >= top:
                    art.line(left - (1.5 if k == 1 else 0.7), pos, left, pos, weight=0.25)
            if j == 0 and (max_power <= 4 or power % 2 == 0):
                art.label(left - 9, y(10**power), 15, "10")
                para = art.shapes[-1].text_frame.paragraphs[0]
                exponent = para.add_run()
                exponent.text = str(power)
                exponent.font.name = "Times New Roman"
                exponent.font.size = art.pt(art.FONT)
                exponent.font.color.rgb = RGBColor.from_string(art.INK)
                exponent._r.get_or_add_rPr().set("baseline", "30000")
        for center, freq in zip(centers, frequencies):
            if not freq:
                continue
            w = 16 * 0.85 * width / 1072
            x0, y0 = x(center) - w / 2, y(freq)
            bar = art.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, art.pt(x0), art.pt(y0), art.pt(w), art.pt(bottom - y0)
            )
            bar.name = f"{tr} {center-7.5:g}-{center+7.5:g}: {freq}"
            bar.fill.solid()
            bar.fill.fore_color.rgb = RGBColor.from_string(COLORS[tr][0][1:])
            art.stroke(bar, "333333", 0.09)
            # Keep both hatch directions as vector strokes in the EPS export.
            for i in range(int((bottom - y0) / 3)):
                y1 = y0 + 0.3 + i * 3
                art.line(x0 + w * j, y1, x0 + w * (1 - j), y1 + w, "333333", 0.14)
        for edge in (left, left + width):
            art.line(edge, top, edge, bottom, weight=0.28)
        for edge in (top, bottom):
            art.line(left, edge, left + width, edge, weight=0.28)
    check(totals[0] == totals[1], "BP and Sprintz page counts differ")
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
        for r in read(folder / "UK/uk_page5.csv")
    ]
    check([r["s"] for r in costs] == list(range(1, 1025)), "Expected all pack sizes on UK page 5")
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
    counts = {(key, tr): {} for key in TABLE for tr in TRANSFORMS}
    for row in read(folder / "histogram.csv"):
        key = (row["dataset"], row["transform"])
        s, n = int(row["s"]), int(row["pages"])
        check(
            key in counts and 1 <= s <= 1024 and n >= 0 and s not in counts[key],
            f"Invalid bin {key} {s}",
        )
        counts[key][s] = n
    for key in TABLE:
        sizes = {sum(counts[key, tr].values()) for tr in TRANSFORMS}
        check(len(sizes) == 1 and min(sizes) > 0, f"Missing or inconsistent pages for {key}")
    frequencies = {}
    for key, buckets in counts.items():
        total = sum(buckets.values())
        frequencies[key] = {s: 100 * n / total for s, n in buckets.items() if n}
    baseline = 0.4 * min(min(freq.values()) for freq in frequencies.values())
    deck = new(248, 428)
    art.shapes.turbo_add_enabled = True
    for j, tr in enumerate(TRANSFORMS):
        x = 86 + 40 * j
        bar(x, 3, 13, 6, COLORS[tr][0], j, tr)
        label(x + (22 if j == 0 else 27), 6, tr, size=FONT, w=30)
    width, h = 90, 48
    for k, title in enumerate(TABLE):
        left, top = 27 + 124 * (k % 2), 26 + 83 * (k // 2)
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
        for j, tr in enumerate(TRANSFORMS):
            color = COLORS[tr][0]
            values = frequencies[title, tr]
            for start in range(1, 1025, 16):
                end = start + 15
                pct = sum(values.get(s, 0) for s in range(start, end + 1))
                if not pct:
                    continue
                center = (start + end) / 2 + (j - 0.5) * 16 * 0.9 * 0.40
                rect(
                    x(center - 16 * 0.9 * 0.17),
                    y(pct),
                    16 * 0.9 * 0.34 * width / 1072,
                    bottom - y(pct),
                    color,
                    f"{title} {tr} {start}-{end}: {pct:g}%",
                )
                art.stroke(art.shapes[-1], "333333", 0.07)
            for s, pct in values.items():
                if s <= 32:
                    bh = pct / 100 * ih
                    rect(
                        il + iw * (s + (j - 1) * 0.44 - 0.4) / 32.2,
                        it + ih - bh,
                        iw * 0.44 / 32.2,
                        bh,
                        color,
                        f"{title} {tr} s={s}: {pct:g}%",
                    )
                    art.shapes[-1].line.fill.background()
        frame(left, top, width, h)
        frame(il, it, iw, ih)
        for v in (1, 8, 16, 32):
            xx = il + iw * (v - 0.4) / 32.2
            line(xx, it + ih, xx, it + ih + 1, weight=0.25)
            label(xx, it + ih + 4.6, str(v), size=6.6, w=9)
        for v in (0, 100):
            yy = it + ih * (1 - v / 100)
            line(il - 1, yy, il, yy, weight=0.25)
            label(il - 7.3, yy, str(v), w=11, right=True, size=6.6)
    return deck


def sweep_rows(folder, by_capacity=False):
    if by_capacity:
        rows = read(folder / "means.csv")
        keys = tuple(str(c) for c in sorted(CAPS))
        return indexed(rows, ("capacity", "transform", "method"), keys, TRANSFORMS, METHODS)
    rows = [r for r in read(folder / "per_dataset.csv") if int(r["capacity"]) == 1024]
    return indexed(rows, ("dataset", "transform", "method"), TABLE, TRANSFORMS, METHODS)


def comparison(folder, sweep=False):
    data = sweep_rows(folder, sweep)
    keys = {str(2**p): p for p in range(7, 14)} if sweep else {k: k for k in TABLE}
    deck = new(248, 367 if sweep else 307)
    art.shapes.turbo_add_enabled = True
    method_legend()
    axes = [
        ("ratio", "compression ratio", "Compression ratio", [0, 5, 10] if sweep else [0, 10, 20, 30]),
        ("encode_ns_per_point", "compression time", "Time (ns/point)", [2, 3, 4] if sweep else [2, 3]),
        (
            "decode_ns_per_point",
            "decompression time",
            "Time (ns/point)",
            [0, 10, 20] if sweep else [0, 20, 40],
        ),
    ]
    if sweep:
        axes.append(("pruned_pct", "pruning rate", "Pruning rate (%)", [0, 50, 100]))
    w, h = 94, 48 if sweep else 54
    dx = w / (len(keys) + 0.3)
    for i, (metric, subtitle, ylabel, ticks) in enumerate(axes):
        top = 34 + i * (86 if sweep else 94)
        bottom = top + h
        values = [number(row, metric) for row in data.values()]
        check(min(values) >= 0 and (i == 3 or min(values) > 0), f"Invalid {metric}")
        low, high = (
            (0.75 * min(values), 1.35 * max(values))
            if i == 1
            else (0, 100 if i == 3 else max(values) * 1.12)
        )
        if i in (0, 2) and not 0.55 * high <= max(ticks) <= high:
            step = spacing(high)
            ticks = [j * step for j in range(floor(high / step) + 1)]

        def y(v):
            if i == 1:
                return bottom - h * log10(v / low) / log10(high / low)
            return bottom - h * v / high

        for j, tr in enumerate(TRANSFORMS):
            left = 26 + 123 * j
            panel_title(left + w / 2, top - 7.5, f"({chr(97+2*i+j)}) {tr}: {subtitle}")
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
                    v = number(data[key, tr, METHODS[k]], metric)
                    width = dx * (0.55 if i == 3 else 0.18)
                    x = center - width / 2 + (0 if i == 3 else (k - 1.5) * 0.20 * dx)
                    bar(
                        x,
                        y(v),
                        width,
                        bottom - y(v),
                        COLORS[tr][k],
                        k % 2,
                        f"{tr} ({METHODS[k]}) {key} {metric}: {v}",
                    )
            frame(left, top, w, h)
            label(
                left + w / 2,
                bottom + (17 if sweep else 22),
                "Page size *n*" if sweep else "Dataset",
                size=FONT,
            )
    return deck


def tradeoff(folder):
    rows = [r for r in read(folder / "means.csv") if int(r["capacity"]) == 1024]
    indexed(rows, ("transform", "method"), TRANSFORMS, METHODS)
    deck = new(248, 141)
    method_legend(points=True)
    times = [number(r, "encode_ns_per_point") for r in rows]
    check(min(times) > 0, "Non-positive encode time")
    low, high = min(times) * 0.75, max(times) * 1.3
    top, h, w = 37, 79, 92
    bottom = top + h

    def y(v):
        return bottom - h * log10(v / low) / log10(high / low)

    for j, tr in enumerate(TRANSFORMS):
        left = 26 + 123 * j
        series = [r for r in rows if r["transform"] == tr]
        xs = [number(r, "ratio") for r in series]
        margin = max(0.03, 0.12 * (max(xs) - min(xs)))

        def x(v):
            return left + w * (v - min(xs) + margin) / (max(xs) - min(xs) + 2 * margin)

        panel_title(left + w / 2, top - 7.5, f"({chr(97+j)}) {tr}")
        log_axis(left, top, h, y, "Compression time (ns/point)", low, high)
        start, end = min(xs) - margin, max(xs) + margin
        step = spacing(end - start)
        for i in range(ceil(start / step), floor(end / step) + 1):
            tick = i * step
            line(x(tick), bottom, x(tick), bottom + 1.2, weight=0.3)
            label(x(tick), bottom + 6.5, f"{tick:.4g}", size=TICK, w=18)
        for r, v in zip(series, xs):
            k = METHODS.index(r["method"])
            marker(x(v), y(number(r, "encode_ns_per_point")), COLORS[tr][k], k)
        label(left + w / 2, bottom + 17, "compression ratio", size=FONT)
        frame(left, top, w, h)
    return deck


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
    PRUNE, RMQ = COLORS["BP"][0], COLORS["BP"][2]
    deck = new(248, 128)
    for i, (x, name, color) in enumerate([(76, "Pruning", PRUNE), (132, "RMQ", RMQ)]):
        bar(x, 3, 14, 6.3, color, i, name)
        label(x + 32, 6, name, w=33, size=8.05)
    minimum = min(0, min(r[k] for r in rows for k in ("prune_pct", "combined_pct", "pow2_pct")))
    unit = max(20, 20 * ceil((100 - minimum) / 160))
    low = unit * floor(minimum / unit)
    top, bottom, span = 28, 94, 98

    def y(v):
        return bottom - (bottom - top) * (v - low) / (100 - low)

    for j, (left, title) in enumerate([(26, "(a) BP (Prune-RMQ)"), (146, "(b) BP (Prune-Pow2)")]):
        label(left + span / 2, 18.6, title, w=108, size=8.05)
        if j == 0:
            label(5.2, (top + bottom) / 2, "Search time saved (%)", angle=270, w=108, size=8.05)
        for v in range(low, 101, unit):
            line(left - 1.5, y(v), left, y(v), weight=0.4)
            label(left - 9, y(v), str(v).replace("-", "\u2212"), w=12, right=True, size=7.5)
        for idx, r in enumerate(rows):
            cx = left + span * (idx + 0.5) / len(rows)
            label(cx, bottom + 10, r["dataset"], angle=305, size=7.5, w=19)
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
        label(left + span / 2, 120, "Dataset", w=58, size=8.05)
    return deck


def pruning(folder):
    rows = sweep_rows(folder)
    keys = {k: k for k in TABLE}
    deck = new(248, 118)
    groups = ["Integer multiples", "Lower bounds", "Monotonicity"]
    colors = [COLORS["BP"][i] for i in (0, 2, 3)]
    for k, (x, group) in enumerate(zip([21, 100, 171], groups)):
        bar(x, 3, 12, 6, colors[k], k % 2, group)
        label(x + 45, 6, group, size=FONT, w=60)
        art.shapes[-1].text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT
    top, h, w = 26, 62, 94
    bottom, dx = top + h, w / 10.78

    def y(v):
        return bottom - h * v / 100

    for j, tr in enumerate(TRANSFORMS):
        left = 26 + 123 * j
        panel_title(left + w / 2, top - 7.5, f"({chr(97+j)}) {tr}")
        y_axis(left, top, h, [0, 25, 50, 75, 100], y, "Pruning rate (%)")
        for i, (key, name) in enumerate(keys.items()):
            center = left + (0.89 + i) * dx
            dataset_tick(center, bottom, name)
            row = rows[key, tr, "Prune-RMQ"]
            total = 0
            for k, group in enumerate(groups):
                v = number(row, ("multiples_pct", "bounds_pct", "monotonicity_pct")[k])
                check(v >= 0, "Negative pruning rate")
                total += v
                rect(
                    center - 0.4 * dx,
                    y(total),
                    0.8 * dx,
                    h * v / 100,
                    colors[k],
                    f"{tr} {name} {group}: {v}",
                    k % 2,
                )
            check(
                total <= 100.000001 and isclose(total, number(row, "pruned_pct"), abs_tol=1e-7),
                "Inconsistent pruning rates",
            )
        frame(left, top, w, h)
        label(left + w / 2, bottom + 22, "Dataset", size=FONT)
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
    return None


def layout_panel(left, title, ylabel, codecs, layouts, colors, values, axis_break=None):
    top, bottom, span = 27.8, 91.0, 101.4
    timed = ylabel == "Time (ns/point)"
    if axis_break:
        step, lower_max, upper_min, upper_max = axis_break
        scale = (bottom - top - 10.1) / (6 * step)
        lower_top, upper_base = bottom - lower_max * scale, top + 2 * step * scale
        ticks = [i * step for i in range(5)] + [upper_min, upper_min + step, upper_max]

        def y(value):
            return bottom - value * scale if value <= lower_max else top + (upper_max - value) * scale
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
    width = 6.25
    for group, codec in enumerate(codecs):
        center = left + (group + .5) * span / len(codecs)
        label(center, bottom + 6.65, codec, size=7.45, w=26)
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
    codecs = ("ALP", "LeCo", "TS2Diff", "NeaTS")
    layouts = ("Fixed", "Prune-Pow2", "Prune-RMQ")
    colors = ("#2474a8", "#6d7681", "#b73936")
    data = indexed(read(folder / "means.csv"), ("codec", "method"), codecs, layouts)
    ratios, times = [
        np.array([[number(data[c, m], metric) for m in layouts] for c in codecs])
        for metric in ("ratio", "encode_ns_per_point")
    ]
    check(min(ratios.min(), times.min()) > 0, "Non-positive layout metric")
    deck = Presentation()
    deck.slide_width, deck.slide_height = pt(261), pt(103)
    art.shapes = deck.slides.add_slide(deck.slide_layouts[6]).shapes
    for j, (x, length) in enumerate([(38, 21), (89, 42), (160, 46)]):
        bar(x, 3, 12, 6.2, colors[j], j, layouts[j])
        label(x + 14 + length / 2, 6, layouts[j], size=8.3, w=length)
    layout_panel(22, "(a) Mean compression ratio", "Compression ratio", codecs, layouts, colors, ratios)
    layout_panel(155.2, "(b) Mean compression time", "Time (ns/point)", codecs, layouts, colors, times,
                 layout_time_break(times))
    return deck


def system(folder):
    methods = ("Fixed", "Prune-RMQ")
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
    deck = new(261, 103)
    for j, text in enumerate(["CPU time", "I/O time"]):
        x = 74 + j * 61
        rect(x, 3, 14, 6, "#FFFFFF", text, 1 if j else None)
        label(x + 32, 6, text, size=FONT, w=34)
    top, h, width = 25, 55, 58
    bottom = top + h
    for j, title in enumerate(["Compression ratio", "Write time", "Read time"]):
        left = 26 + 84 * j
        panel_title(left + width / 2, 17, f"({chr(97+j)}) {title}")
        total, io = [
            ("ratio", None),
            ("write_ns_per_point", "write_io_ns_per_point"),
            ("read_ns_per_point", "read_io_ns_per_point"),
        ][j]
        limit = 1.05 * max(r["write_ns_per_point" if j else total] for r in rows)
        ticks = [0, 25, 50, 75] if j else [0, 20, 40, 60]
        if j:
            limit = max(limit, 1.05 * max(r["read_ns_per_point"] for r in rows))
        check(limit > 0, "Non-positive axis range")
        if not 0.55 * limit <= max(ticks) <= limit:
            step = spacing(limit)
            ticks = [i * step for i in range(floor(limit / step) + 1)]

        def y(v):
            return bottom - h * v / limit

        y_axis(left, top, h, ticks, y, "Time (ns/point)" if j else "Compression ratio")
        for k, row in enumerate(rows):
            center = left + width * (0.197 if k == 0 else 0.803)
            color = ["#2ca02c", "#17becf"][k]
            boundary = y(row[io]) if j else bottom
            if j:
                rect(center - 8.7, boundary, 17.4, bottom - boundary, color, io, 1)
            rect(center - 8.7, y(row[total]), 17.4, boundary - y(row[total]), color, total)
            label(center, bottom + 6.5, "Sprintz", size=7.05, w=38)
            label(center, bottom + 15, "(Prune-RMQ)" if k else "(Fixed)", size=7.05, w=42)
        frame(left, top, width, h)
    return deck
