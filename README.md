# On Optimizing Pack Size for Bit-Packing

This repository contains the [Table 2 integer sequences](TestData/), the
[experiments and reproduction guide](paper/README.md), and the
[plotting entry point](paper/plot.py) for Figures 2, 3 and 10–17.
The BP and Sprintz comparisons use Fixed (`s = 8`), Prune-Pow2, All and Prune-RMQ.
Each search selects one pack size per page.

## Quick start

From the repository root, use Python 3.11 and JDK 11 or newer. The following
commands run the synthetic checks and reproduce Figure 3 from the UK series.
No external presentation software is needed for the editable PowerPoint file.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B paper/suite.py smoke target/paper-smoke
python3 -B paper/inputs.py --datasets UK --out target/uk
python3 -B paper/suite.py prepare target/uk-run --input target/uk --datasets UK
python3 -B paper/plot.py 3 --prepare target/uk-run --out target/uk-figure --pptx-only
```

Open `target/uk-figure/pack_cost_panels.pptx`. Use a fresh output directory
for each command when repeating a run.

## Data and figures

- [TestData/](TestData/) contains exactly ten sequences (1,005,215,073 points).
  Nine are headerless CSV files. [NY](TestData/NY/) is one sequence in
  72 chronological monthly CSV.gz files. Each row contains one integer.
- `python3 -B paper/inputs.py --check-only` verifies counts and SHA-256
  without storing decoded data. Use `--out target/table2` instead to produce
  all ten benchmark inputs (8,041,720,584 bytes). See the [source table](paper/README.md#input-contract).
- [Run the benchmarks](paper/README.md#in-memory-experiments), then
  [render the figures](paper/README.md#plotting) from the generated summaries.
- [Figure 16](paper/README.md#figure-16) compares Fixed, Prune-Pow2 and
  Prune-RMQ within ALP, LeCo, TS2Diff and NeaTS on all ten complete sequences.
  ALP uses double-precision values with `e = f = 0`. NeaTS experiment A uses
  offset residuals and runs one range at a time in a single process.
  To redraw the figure from the [12 reported means](paper/figure16/means.csv)
  without benchmarking, run
  `python3 -B paper/plot.py 16 --layouts paper/figure16 --out target/figure16-reference --pptx-only`.
- Figure 17 uses a [separate TsFile workload](paper/README.md#figure-17)
  supplied by the user. Raw timings and rendered figures are generated locally.
