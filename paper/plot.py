"""Render experimental figures from benchmark outputs. Run from the repository root."""

import argparse
from functools import partial
from math import ceil
import re
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import charts
import simd
import drawing
from common import check


FOLDERS = dict(
    prepare="distributions", sweep="sweep", fixed="fixed", search="search",
    layouts="layout-run", simd="simd", system="system-run"
)
PUBLISHED = dict(prepare="distributions", sweep="sweep", fixed="fixed", search="search",
                 layouts="figure15", simd="figure16", system="figure17")
FIGURES = {
    2: ("optimal_pack_size_distribution", "prepare", charts.frequency),
    3: ("pack_cost_panels", "prepare", charts.cost),
    10: ("optimal_pack_size_per_dataset", "prepare", charts.histogram),
    11: ("pack_methods", "sweep", charts.comparison),
    12: ("bp_fixed_pack_sizes", "fixed", charts.fixed_sizes),
    13: ("bp_vary_page_size", "sweep", partial(charts.comparison, sweep=True)),
    14: ("bp_search_stacked", "search", charts.search),
    15: ("pruning_rate", "sweep", charts.pruning),
    16: ("codec_layout", "layouts", charts.layouts_figure),
    17: ("simd_gpu", "simd", simd.build),
    18: ("system_compare", "system", charts.system),
}


EPS_PADDING = {
    "optimal_pack_size_distribution": (5, 5), "optimal_pack_size_per_dataset": (0, 2),
    "pack_methods": (3, 1), "bp_vary_page_size": (3, 1), "codec_layout": (1, 1),
    "system_compare": (3, 3),
}


def pad_eps(eps, dx, dy):
    def widen(match):
        left, bottom, right, top = map(float, match.groups()[1:])
        box = (left - dx, bottom - dy, right + dx, top + dy)
        return match[1] + b" ".join(f"{value:g}".encode() for value in box)

    data, count = re.subn(rb"^(%%(?:HiRes)?BoundingBox: )([-0-9.]+) ([-0-9.]+) ([-0-9.]+) ([-0-9.]+)",
                          widen, eps.read_bytes(), count=2, flags=re.M)
    check(count == 2, f"Missing EPS bounding boxes: {eps}")
    eps.write_bytes(data)


def export_fixed(folder, path):
    """Render Figure 12 at the paper's one-column print size."""
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import LineCollection
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    methods, series = charts.fixed_results(folder)
    settings = {
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 7.2, "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "svg.hashsalt": "pack-size-single-50", "hatch.linewidth": .25,
        "axes.linewidth": .35, "axes.edgecolor": "#181818", "axes.unicode_minus": False,
        "lines.scale_dashes": False,
    }
    with mpl.rc_context(settings):
        width, height = 244, 107
        fig = Figure(figsize=(width / 72, height / 72), dpi=288)
        canvas = FigureCanvasAgg(fig)
        bar_style = dict(facecolor="#1f77b4", edgecolor="#19242a", linewidth=.27)
        references = [dict(color=color, ls=(offset, (2.25, 3.55)), lw=.9, dash_capstyle="butt")
                      for color, offset in (("#727272", 0), ("#d62728", 2.9))]
        handles = [Patch(**bar_style, hatch=chr(92) * 7, label="BP (Fixed)")]
        for method, style in zip(methods[-2:], references):
            handles.append(Line2D([], [], label=f"BP ({method})", **style))
        legend = fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(.51, .992),
                            frameon=False, fontsize=7.3, columnspacing=1.1, handlelength=2.39,
                            handletextpad=.38, borderaxespad=.1, borderpad=.08)
        titles = ("(a) Compression ratio", "(b) Compression time", "(c) Decompression time")
        for i, (left, values, title) in enumerate(zip((19, 98, 179), series, titles)):
            ax = fig.add_axes([left / width, 24 / height, 60 / width, 56 / height])
            high, step = charts.fixed_scale(i, values)
            ax.set_xlim(-.60, 6.60)
            ax.set_ylim(0, high)
            ticks = [k * step for k in range(round(high / step) + 1)]
            ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
            ax.set_title(title, pad=4.7, fontsize=7.15)
            ax.set_ylabel("Time (ns/point)" if i else "compression ratio", labelpad=1.2, fontsize=7.1)
            ax.set_xticks(range(7), list(map(str, charts.FIXED_SIZES)), rotation=57, ha="center")
            ax.set_xlabel("Pack size $s$", labelpad=.5, fontsize=7.2)
            ax.tick_params(axis="both", labelsize=6.75, length=1.35, width=.34, pad=1.28)
            bars = ax.bar(range(7), values[:7], width=.67, **bar_style, zorder=2)

            # Clip diagonal strokes to each bar to avoid hatch tiling seams in print.
            segments = []
            spacing = 3.45 * fig.dpi / 72
            for bar in bars:
                box = bar.get_bbox().transformed(ax.transData)
                intercept = ceil((box.x0 + box.y0) / spacing) * spacing
                while intercept < box.x1 + box.y1:
                    low = max(box.x0, intercept - box.y1)
                    upper = min(box.x1, intercept - box.y0)
                    if upper > low:
                        stroke = [(low, intercept - low), (upper, intercept - upper)]
                        segments.append(ax.transData.inverted().transform(stroke))
                    intercept += spacing
            ax.add_collection(LineCollection(segments, colors=bar_style["edgecolor"], linewidths=.25,
                                             zorder=2.4), autolim=False)
            for value, style in zip(values[-2:], references):
                ax.axhline(value, **style, zorder=3)
        canvas.draw()
        renderer = canvas.get_renderer()
        for ax in fig.axes:
            for label in (ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(),
                          *ax.get_yticklabels(), legend):
                box = label.get_window_extent(renderer)
                check(0 <= box.x0 < box.x1 <= fig.bbox.x1 and 0 <= box.y0 < box.y1 <= fig.bbox.y1,
                      f"Label outside Figure 12: {label}")
            check(ax.title.get_window_extent(renderer).y1 < legend.get_window_extent(renderer).y0,
                  f"Legend overlaps {ax.title.get_text()}")
        for extension in (".eps", ".pdf", ".svg", ".png"):
            fig.savefig(path.with_suffix(extension), dpi=420)


def export(out, decks):
    import pymupdf

    with TemporaryDirectory() as temp:
        scratch = Path(temp).resolve()
        profile = (scratch / "profile").as_uri()
        subprocess.run(
            [
                "soffice",
                "-env:UserInstallation=" + profile,
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(out),
                *map(str, decks),
            ],
            check=True,
        )
        for deck in decks:
            pdf = deck.with_suffix(".pdf")
            ps = scratch / (deck.stem + ".ps")
            proof = scratch / (deck.stem + ".pdf")
            options = [] if deck.stem == FIGURES[10][0] else ["-dLanguageLevel=3"]
            subprocess.run(["pdf2ps", *options, pdf, ps], check=True)
            subprocess.run(["ps2eps", "-l", "-f", ps.name], cwd=scratch, check=True)
            eps = ps.with_suffix(".eps")
            if deck.stem in EPS_PADDING:
                pad_eps(eps, *EPS_PADDING[deck.stem])
            subprocess.run(["epstopdf", eps, "--outfile=" + str(proof)], check=True)
            for file in [pdf, proof]:
                with pymupdf.open(file) as doc:
                    check(len(doc) == 1, f"Expected a single page: {file}")
                    page = doc[0]
                    check(
                        not page.get_images() and len(page.get_drawings()) > 20,
                        f"Vector check failed: {file}",
                    )
                    if file == pdf:
                        for word in page.get_text("words"):
                            check(
                                page.rect.contains(pymupdf.Rect(word[:4])),
                                f"Label outside {file}: {word[4]}",
                            )
                    else:
                        page.get_pixmap(dpi=105).save(deck.with_suffix(".png"))
            deck.with_suffix(".eps").write_bytes(eps.read_bytes())
            print("Verified:", deck.stem, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", type=int, help="Default: " + " ".join(map(str, FIGURES)))
    parser.add_argument("--root", type=Path, default=Path("target"))
    parser.add_argument("--out", type=Path, default=Path("target/figures"), help="New output directory")
    parser.add_argument("--pptx-only", action="store_true")
    for name, folder in FOLDERS.items():
        parser.add_argument("--" + name, type=Path, help="Override ROOT/" + folder)
    args = parser.parse_args()
    numbers = args.figures or list(FIGURES)
    if len(set(numbers)) != len(numbers) or not set(numbers) <= FIGURES.keys():
        parser.error("Choose distinct numbers from " + str(list(FIGURES)))
    out = args.out.resolve()
    out.mkdir(parents=True)
    decks = []
    for number in numbers:
        stem, group, draw = FIGURES[number]
        src = getattr(args, group) or args.root / FOLDERS[group]
        if not src.exists() and not getattr(args, group):
            src = Path(__file__).resolve().parent / PUBLISHED[group]
        print(f"Fig. {number}: {src} -> {stem}", flush=True)
        deck = draw(src)
        path = out / (stem + ".pptx")
        drawing.save(deck, path)
        if number == 12 and not args.pptx_only:
            export_fixed(src, path)
        else:
            decks.append(path)
    if decks and not args.pptx_only:
        export(out, decks)


if __name__ == "__main__":
    main()
