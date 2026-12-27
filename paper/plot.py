"""Render experimental figures from benchmark outputs. Run from the repository root."""

import argparse
from functools import partial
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
            subprocess.run(["pdf2ps", "-dLanguageLevel=3", pdf, ps], check=True)
            subprocess.run(["ps2eps", "-l", "-f", ps.name], cwd=scratch, check=True)
            eps = ps.with_suffix(".eps")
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
        if group in ("simd", "fixed") and not src.exists() and not getattr(args, group):
            src = Path(__file__).resolve().parent / ("figure16" if group == "simd" else "fixed")
        print(f"Fig. {number}: {src} -> {stem}", flush=True)
        deck = draw(src)
        path = out / (stem + ".pptx")
        drawing.save(deck, path)
        decks.append(path)
    if not args.pptx_only:
        export(out, decks)


if __name__ == "__main__":
    main()
