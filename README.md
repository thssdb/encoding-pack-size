# On Optimizing Pack Size for Bit-Packing

This repository contains the experiments and plotting code for Figures 2, 3
and 10–18. The [ten sequences in Table 2](paper/table2.csv) are AB, CS, CV,
FS, MA, MS, MT, ON, RF and TW. Together they contain 1,475,479,236 integers.
We use 50 timed rounds per operation and give each dataset equal weight.

## Reproduce this revision

The [experiment snapshot](https://github.com/thssdb/encoding-pack-size/tree/db84d1baef19423e0e6a6c253154ae634d5539f7) pins the code, tests and figure inputs for this revision.

The [C++ selector](paper/cpp/bp/search.hpp) implements Algorithm 2.
It checks the prefix maximum at the first unvisited two-pack size and
uses at most one extra range maximum query to test the remaining interval.
The [reproduction guide](paper/README.md) maps each figure to its code,
input files and validation checks.

```sh
git clone --branch main https://github.com/thssdb/encoding-pack-size.git
cd encoding-pack-size
git checkout --detach db84d1baef19423e0e6a6c253154ae634d5539f7
git rev-parse HEAD
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

Use Python 3.11. Running the BP benchmarks also requires a C++20 compiler.
Use a fresh output directory each time.

## Redraw the eleven figures offline

These commands use only the bundled tables. They require no trace downloads,
benchmark runs or presentation software.

```sh
python3 -B paper/test_reported.py
python3 -B paper/test_inputs.py
python3 -B paper/test_system.py
python3 -B paper/test_plots.py
python3 -B paper/plot.py --reported --out target/reported --pptx-only
```

Open the editable slides in `target/reported`. For example,
`pack_cost_panels.pptx` shows the costs on page 295,630 of TW.
For PDF, EPS and PNG output, install the [export tools](paper/README.md#plotting)
and omit `--pptx-only`.

## Check the implementation

```sh
python3 -B paper/suite.py smoke target/paper-smoke
target/paper-smoke/bp --print-forward | cmp - paper/cpp/bp/forward.txt
python3 -B paper/inputs.py --datasets CS CV --out target/example-inputs
python3 -B paper/suite.py prepare target/example-run --input target/example-inputs --datasets CS CV
```

The smoke test compares the search algorithms with exhaustive enumeration
and checks lossless decoding. The [predecessor table](paper/cpp/bp/forward.txt)
is built by visiting primes in ascending order. The first prime that reaches
a composite size sets its predecessor. For example, `forward[12] = 6`.

## Rerun the experiments

[The reproduction guide](paper/README.md) gives the input checks, commands,
software revisions and timing protocol. [The input loader](paper/inputs.py)
reads six local CSV files and retrieves the Alibaba, PhysioNet and Twitter
traces. It also accepts [local archives](paper/README.md#input-contract).
The decoded int64 files occupy 11,803,833,888 bytes.

| Figures | Experiment | Published data |
| --- | --- | --- |
| 2, 3, 10 | Optimal sizes and TW page costs | [Distributions and example](paper/distributions/) |
| 11 | Fixed, Prune-Pow2, All and Prune-RMQ on 1,024-value pages | [Results](paper/methods/per_dataset.csv), [means](paper/methods/means.csv) |
| 12 | Nine fixed powers of two from 2 through 512 and two per-page searches | [Means](paper/fixed/means.csv) |
| 13 | BP at seven page capacities | [Results](paper/sweep/per_dataset.csv), [means](paper/sweep/means.csv) |
| 14 | Determination time for six search methods | [Time and savings](paper/search/search.csv) |
| 15 | Candidates pruned and determination time saved by each rule group | [Rates](paper/figure14/per_dataset.csv), [ablation](paper/figure14/ablation.csv), [RMQ calls](paper/figure14/queries.csv) |
| 16 | [Sprintz, ALP, LeCo, TS2Diff and NeaTS](paper/README.md#figure-16) | [Layouts](paper/figure15/means.csv), [Sprintz bytes](paper/figure15/wire_layout.csv) |
| 17 | FastLanes, SIMDComp and G-ALP | [Hardware guide](paper/hardware/README.md), [timings](paper/figure16/timings.csv) |
| 18 | [Sprintz in TsFile](paper/README.md#figure-18) with Fixed, Prune-Pow2 and Prune-RMQ | [Per-sequence results](paper/figure17/per_sequence.csv), [means](paper/figure17/means.csv) |

### Figures 14 and 15. How much work does pruning save?

Prune-RMQ reduces mean determination time by 84.28% relative to exhaustive
search. Figure 15 compares the full search with each rule group removed
in turn. With the other rules enabled, the two-pack rules reduce the mean
number of RMQs per page from 4,296.58 to 4,162.56 and mean determination
time from 17.37 to 16.73 ns/point. The
[ablation guide](paper/README.md#figure-15) explains the denominators.

### Figure 16. Packing within five compression algorithms

![Compression ratio and in-memory compression time](paper/figure15/codec_layout.png)

Figures 16 and 18 use the [same Sprintz page codec](paper/cpp/sprintz_page/page_codec.h).
Fixed packs eight residuals at a time. The two searches determine one pack
size per page. The encoded lengths match for all 30 sequence and layout
combinations. Figure 16 times in-memory compression. Figure 18 measures
writes and reads, including disk I/O.

### Figure 18. Sprintz in TsFile

![Compression ratio, write time and read time for three Sprintz layouts](paper/figure17/system_compare.png)

Each method processes one copy of each sequence and pads only the end of
each page to a byte boundary. We measure 50 synchronous writes and 50
direct reads per method and sequence with 4 KiB requests at queue depth one.

Prune-Pow2 has the lowest mean write time (76.15 ns/point), down 27.41%
from Fixed (`s = 8`). Prune-RMQ has the highest mean compression ratio
(6.220) and the lowest mean read time (23.21 ns/point). Its mean write
time is 92.24 ns/point, 12.07% below Fixed. The
[Figure 18 guide](paper/README.md#figure-18) covers the stream format,
I/O protocol and lossless checks.

The figure numbers follow the paper. The original data directory names
preserve existing links. [Correctness and timing variation](paper/README.md#correctness-and-timing-variation)
reports the checks, tied optima and sample standard deviations. Absolute
times depend on the host, compiler and load.
