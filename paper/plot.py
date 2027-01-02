"""Render experimental figures from benchmark outputs. Run from the repository root."""

import argparse
from functools import partial
import re
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import charts
import simd
import drawing
from common import check


FOLDERS = dict(
    prepare="distributions", methods="methods", sweep="sweep", fixed="fixed", search="search", pruning="pruning",
    layouts="layout-run", simd="simd", system="system-run"
)
PUBLISHED = dict(prepare="distributions", methods="methods", sweep="sweep", fixed="fixed", search="search", pruning="figure14",
                 layouts="figure15", simd="figure16", system="figure17")
FIGURES = {
    2: ("optimal_pack_size_distribution", "prepare", charts.frequency),
    3: ("pack_cost_panels", "prepare", charts.cost),
    10: ("optimal_pack_size_per_dataset", "prepare", charts.histogram),
    11: ("pack_methods", "methods", charts.comparison),
    12: ("bp_fixed_pack_sizes", "fixed", charts.fixed_sizes),
    13: ("bp_vary_page_size", "sweep", partial(charts.comparison, sweep=True)),
    14: ("bp_search_stacked", "search", charts.search),
    15: ("pruning_rate", "pruning", charts.pruning),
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
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--root", type=Path, help="Read fresh experiment outputs under this directory")
    inputs.add_argument("--reported", action="store_true", help="Only use the bundled tables")
    parser.add_argument("--out", type=Path, default=Path("target/figures"), help="New output directory")
    parser.add_argument("--pptx-only", action="store_true")
    for name, folder in FOLDERS.items():
        parser.add_argument("--" + name, type=Path, help="Override ROOT/" + folder)
    args = parser.parse_args()
    numbers = args.figures or list(FIGURES)
    if len(set(numbers)) != len(numbers) or not set(numbers) <= FIGURES.keys():
        parser.error("Choose distinct numbers from " + str(list(FIGURES)))
    if args.reported and any(getattr(args, k) for k in FOLDERS):
        parser.error("--reported cannot be combined with custom inputs")
    sources = {}
    for number in numbers:
        group = FIGURES[number][1]
        src = getattr(args, group) or (args.root or Path("target")) / FOLDERS[group]
        if args.reported or (args.root is None and not src.exists() and not getattr(args, group)):
            src = Path(__file__).resolve().parent / PUBLISHED[group]
        if not src.is_dir():
            parser.error(f"Missing {group} inputs at {src}")
        sources[group] = src
    out = args.out.resolve()
    out.mkdir(parents=True)
    decks = []
    for number in numbers:
        stem, group, draw = FIGURES[number]
        src = sources[group]
        print(f"Fig. {number}: {src} -> {stem}", flush=True)
        deck = draw(src)
        path = out / (stem + ".pptx")
        drawing.save(deck, path)
        decks.append(path)
    if decks and not args.pptx_only:
        export(out, decks)


if __name__ == "__main__":
    main()
