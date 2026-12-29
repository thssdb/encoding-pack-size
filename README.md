# On Optimizing Pack Size for Bit-Packing

This repository provides [ten Table 2 integer sequences](paper/README.md#input-contract), the
[experiments and reproduction guide](paper/README.md), and the
[plotting entry point](paper/plot.py) for Figures 2, 3 and 10–18.
The main BP experiments compare Fixed (`s = 8`), Prune-Pow2, All and Prune-RMQ.
Figure 11(d) plots mean compression time against mean compression ratio.
Figure 12 varies the fixed pack size from 8 to 512 on 1024-value pages.
Figure 16 compares three layouts within each of five compression algorithms.
We measure compression and decompression 50 times each. We average each
operation separately and give each dataset equal weight.

## Reproduce this revision

The [experiment snapshot](https://github.com/thssdb/encoding-pack-size/tree/9c77bd87489ae3e09b0ef609fbbe38c81efb6023) pins
the programs, tests and summaries for the ten datasets including AB.
The default branch is `main`. To use this exact snapshot in a new checkout, run

```sh
git clone --branch main https://github.com/thssdb/encoding-pack-size.git
cd encoding-pack-size
git checkout --detach 9c77bd87489ae3e09b0ef609fbbe38c81efb6023
git rev-parse HEAD
```

## Quick start

Use Python 3.11 and a C++20 compiler. From the repository root, the following
commands check the published tables and reproduce Figure 3 from the UK series.
No external presentation software is needed for the editable PowerPoint file.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -B paper/test_reported.py
python3 -B paper/suite.py smoke target/paper-smoke
python3 -B paper/inputs.py --datasets UK --out target/uk
python3 -B paper/suite.py prepare target/uk-run --input target/uk --datasets UK
python3 -B paper/plot.py 3 --prepare target/uk-run --out target/uk-figure --pptx-only
```

Open `target/uk-figure/pack_cost_panels.pptx`. Use a fresh output directory
for each command when repeating a run.

## Data and figures

The active datasets are **AB, CS, CV, FS, MT, NY, ON, QQ, RF and UK**.
They contain 1,470,651,828 integers (11,765,214,624 bytes as int64).
The [input guide](paper/README.md#input-contract) lists the source field and
point count for each dataset.

- [TestData/](TestData/) supplies nine of the ten inputs. AB comes from
  the public Alibaba Block Traces. [The loader](paper/inputs.py) streams
  the request sizes from disk 206 and verifies both the download and the
  decoded column. Use `--ab-trace /path/to/alibabaBlock_206.oracleGeneral.zst`
  with a local archive for offline use.
- `python3 -B paper/inputs.py --out target/table2` builds all ten inputs
  and verifies their point counts and SHA-256 digests. Replace
  `--out target/table2` with `--check-only` to skip the binary output.
- [Correctness and timing variation](paper/README.md#correctness-and-timing-variation)
  covers the exhaustive comparisons, lossless checks, tied optima and sample
  standard deviations over 50 rounds. The [table tests](paper/test_reported.py)
  verify per-dataset ratios, byte counts, timing means and coverage.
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
  implementations on all ten complete sequences. The [hardware guide](paper/hardware/README.md)
  includes build and run commands for FastLanes, SIMDComp and G-ALP. Subfigure (a) counts
  64 bits per original value. The renderer computes each sequence's ratio
  from its [point count and compressed size](paper/figure16/per_dataset.csv)
  and averages the ten ratios with equal weight.
- [Figure 18](paper/README.md#figure-18) compares Fixed (`s = 8`) and
  Prune-RMQ for Sprintz in TsFile on all ten complete Table 2 sequences.
  We measure writes and reads separately for 50 rounds each. The release
  includes [per-sequence results](paper/figure17/per_sequence.csv) and
  [overall means](paper/figure17/means.csv).

## Redraw all eleven figures

Use the bundled summaries for Figures 2, 3 and 10–18. This works offline
without downloading the AB trace, building the codecs or running benchmarks.
The figure numbers follow the paper. Existing data directories retain their
original names to preserve published links.

```sh
python3 -B paper/plot.py --prepare paper/distributions --sweep paper/sweep --fixed paper/fixed --search paper/search --layouts paper/figure15 --simd paper/figure16 --system paper/figure17 --out target/reported --pptx-only
```

For a new measurement, follow the [reproduction guide](paper/README.md).
Absolute times depend on hardware, compiler and load.
