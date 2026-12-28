# On Optimizing Pack Size for Bit-Packing

This repository contains the [Table 2 integer sequences](TestData/), the
[experiments and reproduction guide](paper/README.md), and the
[plotting entry point](paper/plot.py) for Figures 2, 3 and 10–18.
The main BP experiments compare Fixed (`s = 8`), Prune-Pow2, All and Prune-RMQ.
Figure 11(d) plots mean compression time against mean compression ratio.
Figure 12 varies the fixed pack size from 8 to 512 on 1024-value pages.
Figure 16 compares three layouts within each of five compression algorithms.
We measure compression and decompression 50 times each. We average each
operation separately and give each dataset equal weight.

## Quick start

From the repository root, use Python 3.11 and a C++20 compiler. The following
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
- [Figure 12](paper/README.md#figure-12) compares seven fixed sizes with
  Prune-Pow2 and Prune-RMQ. The [per-dataset results](paper/fixed/per_dataset.csv)
  and [nine means](paper/fixed/means.csv) cover the same ten full sequences as Figure 11.
- [Figure 15](paper/figure14/per_dataset.csv) breaks down the pruning rates
  of Prune-RMQ and Prune-Pow2 by rule. Each method uses its own candidate count.
- [Figure 16](paper/README.md#figure-16) compares Fixed, Prune-Pow2 and
  Prune-RMQ within Sprintz, ALP, LeCo, TS2Diff and NeaTS on all ten complete
  sequences. Fixed uses one width per coding unit. ALP uses double-precision
  values with `e = f = 0`. NeaTS uses offset-coded residuals.
- [Figure 17](paper/README.md#figure-17) compares scalar, SIMD and SIMT
  implementations on all ten complete sequences. Subfigure (a) counts
  64 bits per original value. The renderer computes each sequence's ratio
  from its [point count and compressed size](paper/figure16/per_dataset.csv)
  and averages the ten ratios with equal weight.
- [Figure 18](paper/README.md#figure-18) compares Fixed (`s = 8`) and
  Prune-RMQ for Sprintz in TsFile on all ten complete Table 2 sequences.
  We measure writes and reads separately for 50 rounds each. The release
  includes [per-sequence results](paper/figure17/per_sequence.csv) and
  [overall means](paper/figure17/means.csv).

Redraw Figures 11–18 from the reported data without running the benchmarks.
The figure numbers follow the paper. Existing data directories retain their
original names to preserve published links.

```sh
python3 -B paper/plot.py 11 12 13 14 15 16 17 18 --fixed paper/fixed --sweep paper/sweep --search paper/search --layouts paper/figure15 --simd paper/figure16 --system paper/figure17 --out target/reported --pptx-only
```

For a new measurement, follow the [reproduction guide](paper/README.md).
Absolute times depend on hardware, compiler and load.
