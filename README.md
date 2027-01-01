# On Optimizing Pack Size for Bit-Packing

This repository contains the experiments and plotting code for Figures 2, 3
and 10–18. The [ten sequences in Table 2](paper/table2.csv) are AB, CS, CV,
FS, MA, MS, MT, ON, RF and TW. Together they contain 1,475,479,236 integers.
We use 50 timed rounds per operation and give each dataset equal weight.

## Reproduce this revision

The [verified experiment snapshot](https://github.com/thssdb/encoding-pack-size/tree/fb090b1c51b3fcc8679645bd95ba2e8b30728a24)
pins the programs, tests and summaries for all ten datasets. To reproduce
that revision in a new checkout, run the following commands.

```sh
git clone --branch main https://github.com/thssdb/encoding-pack-size.git
cd encoding-pack-size
git checkout --detach fb090b1c51b3fcc8679645bd95ba2e8b30728a24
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
python3 -B paper/plot.py --prepare paper/distributions --sweep paper/sweep --fixed paper/fixed --search paper/search --layouts paper/figure15 --simd paper/figure16 --system paper/figure17 --out target/reported --pptx-only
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
| 11, 13 | Fixed, Prune-Pow2, All and Prune-RMQ across seven page capacities | [Per-dataset results](paper/sweep/per_dataset.csv) |
| 12 | Nine fixed powers of two from 2 through 512 and two per-page searches | [Means](paper/fixed/means.csv) |
| 14, 15 | Determination time and pruning by rule | [Time](paper/search/search.csv), [rates](paper/figure14/per_dataset.csv) |
| 16 | [Sprintz, ALP, LeCo, TS2Diff and NeaTS](paper/README.md#figure-16) | [Layouts](paper/figure15/means.csv), [Sprintz bytes](paper/figure15/wire_layout.csv) |
| 17 | FastLanes, SIMDComp and G-ALP | [Hardware guide](paper/hardware/README.md), [timings](paper/figure16/timings.csv) |
| 18 | [Sprintz in TsFile](paper/README.md#figure-18) with Fixed, Prune-Pow2 and Prune-RMQ | [Per-sequence results](paper/figure17/per_sequence.csv), [means](paper/figure17/means.csv) |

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
(6.220) and the lowest mean read time (23.27 ns/point). Its mean write
time is 102.91 ns/point, 1.91% below Fixed. See the
[paired differences](paper/figure17/paired-writes.csv) and the
[reproduction guide](paper/README.md#figure-18) for timing variation and
the method order used for each sequence.

The figure numbers follow the paper. The original data directory names
preserve existing links. [Correctness and timing variation](paper/README.md#correctness-and-timing-variation)
reports the checks, tied optima and sample standard deviations. Absolute
times depend on the host, compiler and load.
