# Pack-size experiments

Run from the repository root with a fresh output directory for each command.
The benchmarks produce measurement tables. The plotting scripts read those
tables and produce editable PowerPoint figures, PDF, EPS and PNG files.

## Reproduce the reported figures

Install the Python requirements, then run these commands from the repository
root. They use the bundled summaries and need no benchmark input files.

```sh
python3 -B paper/test_reported.py
python3 -B paper/test_inputs.py
python3 -B paper/test_system.py
python3 -B paper/test_plots.py
python3 -B paper/plot.py --prepare paper/distributions --sweep paper/sweep --fixed paper/fixed --search paper/search --layouts paper/figure15 --simd paper/figure16 --system paper/figure17 --out target/reported --pptx-only
```

The first test checks coverage, compressed sizes, per-dataset comparisons,
timing summaries and the means used for plotting. It can run with the Python
standard library alone. For print-ready export, see [Plotting](#plotting).

## Quick check

Use Python 3.11 and a C++20 compiler on a little-endian host. Set `CXX`
to select the compiler. The default is `c++`. The BP smoke test needs
only the Python standard library and the compiler.

```sh
python3 -B paper/suite.py smoke target/paper-smoke
```

The smoke test generates a constant page, a varying page and a short tail.
It checks zero-width values, lossless encoding and exhaustive search, then
runs the BP sweep and the six search variants. Its timings are for testing only.

| Figure | Command or file | Quantity |
| --- | --- | --- |
| 2 | prepare: [pooled.csv](distributions/pooled.csv) | Relative frequency (%) of optimal BP pack sizes in bins of 16 consecutive sizes |
| 3 | prepare: [TW page 295,630](distributions/example.csv) | Value, width and total bits. For subfigure (b), use sizes 3 times a power of two |
| 10 | prepare: [histogram.csv](distributions/histogram.csv) | Optimal BP sizes by dataset. Missing sizes have zero count |
| 11 | sweep: [per_dataset.csv](sweep/per_dataset.csv) | BP ratio, compression time and decompression time at capacity 1024. Subfigure (d) plots the ten-dataset means for each method |
| 12 | fixed: [per_dataset.csv](fixed/per_dataset.csv), [means.csv](fixed/means.csv) | Nine fixed powers of two and two per-page methods at capacity 1024 |
| 13 | sweep: [means.csv](sweep/means.csv) | BP at seven page capacities, including the Prune-RMQ pruning rate |
| 14 | search: [search.csv](search/search.csv) | BP determination time saved for all sizes and for powers of two |
| 15 | sweep: [per_dataset.csv](sweep/per_dataset.csv) | Pruning rates by rule for Prune-RMQ and Prune-Pow2 at capacity 1024 |
| 16 | layouts: [per_dataset.csv](figure15/per_dataset.csv), [means.csv](figure15/means.csv) | Fixed and two searches within Sprintz, ALP, LeCo, TS2Diff and NeaTS |
| 17 | simd: [per_dataset.csv](figure16/per_dataset.csv), [timings.csv](figure16/timings.csv) | FastLanes, SIMDComp and G-ALP on all ten complete sequences |
| 18 | system: [per_sequence.csv](figure17/per_sequence.csv), [means.csv](figure17/means.csv) | [Sprintz with Fixed, Prune-Pow2 and Prune-RMQ](figure17/system_compare.png), 4 KiB synchronous writes and direct reads |

Figure numbers follow the current paper. The data directories for the
pruning breakdown, layouts, SIMD and TsFile retain their original names
(`figure14` through `figure17`) to keep earlier links working.

## Input contract

[Table 2](table2.csv) records the point count, number of 1,024-value pages,
maximum and population standard deviation of the bit widths, and the SHA-256
digest of each decoded column. The width of an offset is its bit length
after subtracting the page minimum. Zero has width zero.

Install the packages with `python3 -m pip install -r requirements.txt`.
Run the [input loader](inputs.py) once from the repository root.

```sh
python3 -B paper/inputs.py --out target/table2
```

The command writes one little-endian signed int64 file per dataset and
a `table2.csv` summary. The ten binaries occupy 11,803,833,888 bytes
(10.99 GiB). Use `--check-only` in place of `--out target/table2` to
check counts and digests without saving binaries. Use `--datasets CS CV`
for a short offline check. All experiments use the same ten sequences.
Each last partial page retains its actual length.

| Table 2 file | Source and field | Points |
| --- | --- | ---: |
| AB.bin | [Alibaba Block Traces](https://github.com/alibaba/block-traces), January 2020, disk 206, request size in bytes | 465536755 |
| CS.bin | [CS-Sensors](https://github.com/thssdb/REGER/tree/main/iotdb_datasets_lists), value | 100000 |
| CV.bin | [Covertype](https://archive.ics.uci.edu/dataset/31/covertype), Vertical_Distance_To_Hydrology | 581012 |
| FS.bin | [FANYP-Sensors](https://github.com/thssdb/REGER/tree/main/iotdb_datasets_lists), value | 180131 |
| MA.bin | [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/), record 113, V1 | 650000 |
| MS.bin | [MIT-BIH Supraventricular Arrhythmia Database](https://physionet.org/content/svdb/1.0.0/), record 803, ECG2 | 230400 |
| MT.bin | [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B), clouds_all | 48204 |
| ON.bin | [OONI historical measurements](https://huggingface.co/datasets/THULab/ooni_censorship_historical), ok_count | 1623543 |
| RF.bin | [REG-Forecasting v2](https://huggingface.co/datasets/THULab/reg_forecasting_v2), power generation | 103079 |
| TW.bin | [Twitter Twemcache traces](https://github.com/cacheMon/cache_dataset), `sample10` object sizes in bytes | 1006426112 |

[The TestData directory](../TestData/) provides CS, CV, FS, MT, ON and RF.
The loader reads only the six named CSVs. It streams
[AB](https://s3.amazonaws.com/cache-datasets/cache_dataset_oracleGeneral/2020_alibabaBlock/alibabaBlock_206.oracleGeneral.zst)
and the four TW archives in CacheMon's oracleGeneral format. Both use
the unsigned 32-bit size field at byte offset 12 in each 24-byte record.
AB uses every request in file order.

For MA and MS the loader reads the second signal from
[113.dat](https://physionet.org/files/mitdb/1.0.0/113.dat) and
[803.dat](https://physionet.org/files/svdb/1.0.0/803.dat), respectively.
It decodes the signed 12-bit digital samples in WFDB format 212. It preserves
the original ADC values without subtracting a baseline or applying a gain.

### TW partition boundaries

For each cluster with `N` records, retain its first
`floor(N / 2048) * 1024` records. This keeps only complete 1,024-value pages
in that cluster's first half. Concatenate the four prefixes in the order
below, keeping the original order within each file. The loader checks
the SHA-256 of each full archive, each retained column and the combined input.

| Cluster | Source records | Retained records | 1,024-value pages |
| ---: | ---: | ---: | ---: |
| [28](https://s3.amazonaws.com/cache-datasets/cache_dataset_oracleGeneral/2020_twitter/cluster28.oracleGeneral.sample10.zst) | 547922220 | 273960960 | 267540 |
| [30](https://s3.amazonaws.com/cache-datasets/cache_dataset_oracleGeneral/2020_twitter/cluster30.oracleGeneral.sample10.zst) | 239772077 | 119885824 | 117076 |
| [44](https://s3.amazonaws.com/cache-datasets/cache_dataset_oracleGeneral/2020_twitter/cluster44.oracleGeneral.sample10.zst) | 548789525 | 274394112 | 267963 |
| [46](https://s3.amazonaws.com/cache-datasets/cache_dataset_oracleGeneral/2020_twitter/cluster46.oracleGeneral.sample10.zst) | 676371275 | 338185216 | 330259 |
| **Total** | **2012855097** | **1006426112** | **982838** |

Figure 3 uses page 295,630 (one-based) of this sequence. Its first value
has zero-based index `295629 * 1024`. The `prepare` command computes
the value and width costs for all 1,024 sizes in `example.csv`.
The minimum is 6,024 bits at `s = 3`.

### Offline input preparation

Place the two PhysioNet files in one directory and the four
`cluster{ID}.oracleGeneral.sample10.zst` files in another. Keep the
published filenames. Each local option replaces only its corresponding
download. For example, with all archives already available, run

```sh
python3 -B paper/inputs.py --out target/table2-offline \
  --ab-trace /path/to/alibabaBlock_206.oracleGeneral.zst \
  --ecg-dir /path/to/ecg --tw-dir /path/to/twitter
```

## In-memory experiments

```sh
python3 -B paper/suite.py prepare target/distributions --input target/table2
python3 -B paper/suite.py sweep target/sweep --input target/table2
python3 -B paper/suite.py fixed target/fixed --input target/table2
python3 -B paper/suite.py search target/search --input target/table2
```

For a short run add `--datasets MS` and, for the sweep, `--capacity 1024`.
By default the sweep runs BP at 128, 256, 512, 1024, 2048,
4096 and 8192 values per page. For parallel runs on Linux, add
`--workers 32` to the four commands above. The default is one worker.
Each worker processes a disjoint range and times one method at a time.
On Linux the launcher chooses distinct physical cores within the allowed
CPU set and pins workers with `taskset`. The published runs used up to 32
workers. The launcher times Prune-Pow2 separately under the same settings.

* [The C++20 runner](cpp/bp/bench.cpp) loads the same
  [predecessor table](cpp/bp/forward.txt) for every run. Entry `s` is on
  line `s + 1`. Before timing, the runner checks every entry against
  [the prime sieve](cpp/bp/search.hpp). It initializes the entries to zero
  and visits primes `p` in ascending order. For each multiple `s` from
  `2p` through 8192, it sets `forward[s] = s / p` only if the entry is
  still zero. This gives each composite its largest proper divisor.
  For instance, 2 reaches 12 before 3, hence `forward[12] = 6`.
  After the sieve, the runner sets `forward[2] = 1`. All other prime
  entries remain zero. The table covers indices 0 through 8192. After
  the smoke test, reproduce and verify the 8,193 entries with
  `target/paper-smoke/bp --print-forward | cmp - paper/cpp/bp/forward.txt`.
* [BP](cpp/bp/codec.hpp) subtracts the page minimum. All four methods
  pack the same offsets, each of which fits in 63 bits. Fixed defaults to
  `s = 8`. [Prune-RMQ](cpp/bp/search.hpp) starts at the page length and
  retains the first minimum it visits. Prune-Pow2 scans powers of two
  without building a sparse table. It chooses the smallest tied power.
* The wire format includes the page minimum, length, selected size, transform
  flag, width-field size, widths and payload. At capacity 1024, every
  method stores `s - 1` in 10 bits of the common 91-bit page header.
  A zero-width pack has no payload.
  Only the end of the page is padded to a byte. The sweep checks all page costs
  against exhaustive search over the appropriate candidate set, verifies byte
  counts and decodes every page. For Figure 15, each skipped candidate counts
  only toward the first rule that eliminates it. Divide each rule's count by
  the total candidates for that dataset and method. A page of length `n`
  contributes `n` candidates to Prune-RMQ and `floor(log2(n)) + 1` to
  Prune-Pow2, including the last partial page.
* Each method and phase receives at least three warmup passes and
  200 ms of warmup. Calibration chooses a batch count for each timer.
  The smoke test skips the 200 ms minimum. We time compression and
  decompression 50 times each, excluding warmup and calibration.
  Divide the raw nanoseconds by the batch count. For each round, sum the
  times of all page-aligned ranges (up to 4,194,304 values each), then
  divide by the dataset point count. Take the arithmetic mean over the
  50 rounds. The final mean gives each dataset equal weight.
* The ratio uses total original bytes divided by total compressed bytes.
  Figure 11(d) plots the dataset means. The file
  `prune_rmq_vs_baselines.csv` uses ratios of means. A negative time saving
  indicates a slowdown.
* Figure 14 measures pack size determination time on shifted BP values.
  It includes width computation and index construction when needed. Both power-of-two
  variants cache widths. The stacked contributions are
  `(All - Prune) / All` and `(Prune - Prune-RMQ) / All`. The restricted
  comparison uses the unpruned power-of-two search as its denominator.

## Correctness and timing variation

The [BP runner](cpp/bp/bench.cpp) checks every page before timing and stops
at the first failure. The following counts cover the complete ten-sequence
BP run. The 1024 row is a subset of the seven-capacity sweep.

| Page capacity | Pages checked | Prune-RMQ cost mismatches vs. All | Prune-Pow2 mismatches vs. exhaustive powers of two | Failed round trips across the four methods |
| --- | ---: | ---: | ---: | ---: |
| 1024 | 1,440,901 | 0 | 0 | 0 |
| 128–8192, seven powers of two | 22,874,278 | 0 | 0 | 0 |

The full search compares minimum bit costs. Multiple pack sizes attain the
minimum on [97,701 pages](distributions/ties.csv) at capacity 1024 (6.78%).
The histogram records the first optimum encountered by Prune-RMQ, starting
at the page length. Equal costs can yield different pack sizes.
To repeat the checks at 1024, run `prepare`. The full `sweep` checks all
capacities and reports page counts in [per_dataset.csv](sweep/per_dataset.csv).
The smoke test includes 1,800 random pages (MT19937-64 seed 12252026), all
4,096 two-value patterns of length 12, constant pages of lengths 1–1024,
a tied optimum and short final packs. The [standalone test](#standalone-c-selector-test)
also checks byte-padded packs.

Each timed experiment produces a `variation.csv` file with the following coverage.

| Figures | Measurements | Dataset and operation combinations |
| --- | --- | ---: |
| 11, 13 | [BP page-size sweep](sweep/variation.csv) | 560 |
| 12 | [Nine fixed sizes and both searches](fixed/variation.csv) | 220 |
| 14 | [Six determination methods](search/variation.csv) | 60 |
| 16 | [Five codecs and three layouts](figure15/variation.csv) | 300 |
| 17 | [CPU compression, search replay, remaining compression, CPU decoding and G-ALP CUDA decoding](figure16/variation.csv) | 520 |
| 18 | [TsFile writes, reads and their components](figure17/variation.csv) | 180 |

Each row contains the arithmetic mean and sample standard deviation (divisor
49) of 50 complete round times in ns/point for one dataset, capacity,
operation and method. Figure 17(c) uses the G-ALP CUDA time including transfers.
The table also includes its CPU decoding time for reference. For Fixed,
search replay takes zero time by definition. We calculate the sample
deviation of each derived metric from its 50 round values.

The plots give each dataset equal weight. The BP timing harness seeds its method shuffle
with `20261225 + capacity + range_index`, using one-based range indices.
The range order and CPU assignment can change with the worker count.

For Figure 14, mean determination time falls from 15.31 ns/point with RMQ
alone to 13.93 ns/point with Prune-RMQ, a 9.05% saving. For example, on CS
the means are 15.275 and 14.291 ns/point. The sample standard deviations
are 0.291 and 0.085 ns/point, respectively.

## Plotting

Figure 2 uses the BP counts in `pooled.csv`. The renderer divides each bin
by the total count across all datasets and multiplies by 100. Empty bins
have zero frequency and are omitted on the logarithmic axis. Figure 10
shows a separate histogram for each dataset. The insets show individual
sizes 1–32 on linear frequency axes. The upper limit is 1% for MA, 4% for
MS and 100% for the other datasets. Figure 13(a) starts at a ratio of 5
for the reported data.

[plot.py](plot.py) takes figure numbers in manuscript order and reads only
the summaries listed above. It does not fetch measurements or rerun benchmarks.
For example, after running the four in-memory experiments on all ten inputs:

```sh
python3 -B paper/plot.py 2 3 10 11 12 13 14 15 --out target/in-memory-figures
```

After the C++ runs below, render Figures 16–18, or omit the numbers to
render all eleven figures. Supply the same system output directory used for the
TsFile run.

```sh
python3 -B paper/plot.py 16 17 18 --simd target/hardware-summary --system /path/to/new-nvme-output --out target/cpp-figures
python3 -B paper/plot.py --simd target/hardware-summary --system /path/to/new-nvme-output --out target/all-figures
```

The default `--root target` contains `distributions`, `sweep`, `fixed`, `search`,
`layout-run`, `simd` and `system-run`. Override individual directories with
`--prepare`, `--sweep`, `--fixed`, `--search`, `--layouts`, `--simd` and `--system`.
If a default group directory is absent, the renderer reads the corresponding
bundled summaries and prints the chosen path. An explicit group path must exist.
Use the [explicit paths above](#reproduce-the-reported-figures) to draw only the published results.
Use the full seven-capacity sweep for Figure 13. A subset run produces
means over the supplied datasets only.

- `--pptx-only` needs just the Python packages. Each slide is a group of
  editable vector shapes. A quick check of the input and plotting tests is
  `python3 -B paper/test_plots.py`.
- Full export also requires LibreOffice (`soffice`), Ghostscript (`pdf2ps`),
  `ps2eps` and `epstopdf` on PATH. Install Times New Roman for matching text
  metrics. The renderer checks the PDF and the EPS round-trip for vector
  content and saves a PNG of the EPS proof. Conversion uses a temporary
  LibreOffice profile. All eleven figures follow the same export path.
- One example without real data, after the smoke test above:
  `python3 -B paper/plot.py 2 --prepare target/paper-smoke --out target/synthetic-figure --pptx-only`.
  This exercises the plot pipeline, not the paper distribution.

### Figure 12

[The nine fixed sizes](fixed/means.csv) are 2, 4, 8, 16, 32, 64, 128, 256 and 512.
Every page holds at most 1024 values. Bars show fixed sizes. The two dashed
lines show Prune-Pow2 and Prune-RMQ, which choose a size per page.
Redraw the figure from the reported results with the following command.

```sh
python3 -B paper/plot.py 12 --fixed paper/fixed --out target/figure12
```

The `fixed` task compiles the same C++20 encoder once per fixed size.
For each input range it shuffles these builds and runs them sequentially.
The size-8 build also measures Prune-RMQ. Prune-Pow2 runs in a separate
pass with the same page capacity and warmup policy. Both searches retain
their original candidate sets, including 1024 for full pages.

[The 110 dataset and method pairs](fixed/per_dataset.csv) cover all ten
sequences, including partial pages. We use 64 bits per input value and count
headers, widths and byte padding in the compressed size. Compression and
decompression each run for 50 timed rounds. The reported results give
each dataset equal weight. Figure 12 uses an independent run. Fixed at 8,
Prune-Pow2 and Prune-RMQ produce the same byte counts as in Figure 11 on
every dataset. Their timings can differ between runs. Other workloads were
active on sibling hardware threads at the start of the AB fixed-size run.

Among these nine sizes, 4 gives the highest mean ratio (6.700).
Prune-Pow2 reaches 7.167 and Prune-RMQ reaches 7.187. The best fixed size
is 2 on AB, CS and ON, 4 on MT and TW, 8 on FS and RF, 16 on CV, and 64 on
MA and MS. Each adaptive method stores fewer bytes than the best of the
nine fixed sizes on every dataset. The [regression test](test_reported.py)
checks the integer byte counts for each sequence.

### Figure 15

The [20 reported bars](figure14/per_dataset.csv) contain percentages for
both methods across the ten datasets. Recreate the chart directly with

```sh
python3 -B paper/plot.py 15 --sweep paper/figure14 --out target/figure15-reference --pptx-only
```

| Candidate set | Integer multiples | Lower bounds | Monotonicity | Total pruned |
| --- | ---: | ---: | ---: | ---: |
| Prune-RMQ | 26.98% | 32.59% | 14.83% | 74.41% |
| Prune-Pow2 | 36.24% | 13.07% | — | 49.31% |

Each entry averages the ten dataset percentages with equal weight.
The three groups correspond to Proposition 1, Propositions 2–3 and
Propositions 4–5. Prune-Pow2 uses only the first two groups. Every larger
power of two is a multiple of the current candidate. Proposition 1 can
eliminate all remaining sizes at once.

## C++ comparisons

Use GCC with GNU C++17 and libstdc++ for layouts. The Sprintz adapter also
requires OpenSSL development headers and libcrypto for byte checks outside
the timer. The shared TsFile build requires Linux,
CMake, a C++ toolchain, GoogleTest 1.12.1 and a filesystem supporting
4 KiB direct reads for the I/O experiment. We used GCC 11.4 for the reported measurements.
The build helper exports pinned Git objects to a **new** directory,
applies the patches there and verifies the adapted source hashes. It never
checks out a branch in the supplied repositories. Full clones or local
repositories containing the specified objects are needed.

#### Shared TsFile build for Figures 16 and 18

Build this tree once before running either Sprintz benchmark. With CMake 4,
set `CMAKE_POLICY_VERSION_MINIMUM=3.5` in the build environment. To use
a local GoogleTest release, add `--gtest-zip /path/to/googletest-release-1.12.1.zip`
to the build command. Keep the resulting `target/system` directory in place.
The in-memory adapter links against its shared library.

```sh
git init -q target/apache
git -C target/apache fetch --depth=1 https://github.com/apache/tsfile.git 0157b8a4dc7ada165106d231e9170d629ad80853
python3 -B paper/cpp/build.py system target/apache target/system
```

### Figure 16

Figure 16 compares three bit-packing layouts within each of five compression
algorithms. To redraw it from the [reported means](figure15/means.csv), use
the Python packages in `requirements.txt` and run the following command from
the repository root. Omit `--pptx-only` for PDF, EPS and PNG export with the
[plotting tools](#plotting).

```sh
python3 -B paper/plot.py 16 --layouts paper/figure15 --out target/figure16-reference --pptx-only
```

#### Sprintz residual packing

The [Sprintz adapter](cpp/sprintz.cpp) calls the same V3 page encoder and
decoder as [Figure 18](#encoding-and-byte-accounting). Each page contains
up to 1,024 values. Fixed uses `s = 8` residuals per pack. Both searches
choose one size per page. The last pack may be shorter. A single page-end
padding step follows the entire sequence of pack headers and payloads.

| Layout | Compression ratio | Compression (ns/point) | Decompression (ns/point) | Ratio gain over Fixed |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 3.2703 | 9.61 | 13.57 | — |
| Prune-Pow2 | 6.1142 | 12.29 | 6.84 | 86.96% |
| Prune-RMQ | 6.2205 | 42.15 | 7.07 | 90.21% |

[Figure 16](figure15/codec_layout.png) measures compression in memory,
including the residual transform, pack size determination and packing.
Input reads, hashing and byte checks are outside the timer. Percentages
compare the unrounded means across the ten sequences.
[Page and pack counters](figure15/wire_layout.csv) report the header,
payload and padding bits for each layout. The offline tests compare all
30 encoded lengths with the [Figure 18 streams](figure17/stream-sizes.csv).

To measure only Sprintz, first complete the [shared build](#shared-tsfile-build-for-figures-16-and-18)
and prepare the [Table 2 input files](#input-contract). The following
commands reuse the published summaries of the other four codecs. The
new check and time files contain only Sprintz measurements.

```sh
python3 -B paper/cpp/build.py sprintz target/system target/sprintz
python3 -B paper/test_layouts.py target/sprintz target/table2 --sprintz-only
python3 -B paper/layouts.py target/sprintz target/table2 target/sprintz-run --sprintz-only --workers 8
python3 -B paper/plot.py 16 --layouts target/sprintz-run --out target/sprintz-chart --pptx-only
```

The independent byte check enumerates candidate sizes, builds the expected
bitstream and verifies the SHA-256 digest. It covers the first and last
page of each input, positive and negative differences, constant pages,
short tails and pages containing a single value.

#### NeaTS with offset-coded residuals

The benchmark covered all 1,475,479,236 integers in the ten Table 2
sequences. It processed 1,440,901 pages per layout.
The table reports unweighted means across the ten datasets.

| Layout | Compression ratio | Compression time (ns/point) | Ratio gain over Fixed |
| --- | ---: | ---: | ---: |
| Fixed | 6.3812 | 6773.06 | — |
| Prune-Pow2 | 6.5016 | 6781.82 | 1.89% |
| Prune-RMQ | 6.5296 | 6797.56 | 2.33% |

Prune-RMQ improved the ratio on seven datasets. The ratio decreased on
CS, MA and MS. The reported time axis uses the same scale
on both sides of the break. The plotter adjusts the break to new timings
and uses a continuous axis if the groups overlap.

#### Rerun the benchmark

Complete the [shared build](#shared-tsfile-build-for-figures-16-and-18).
Prepare all ten files with the [Table 2 commands](#input-contract).
Use a fresh build and output directory. The adapter tests
check all three layouts on the first and last pages of each dataset.
They also cover twelve synthetic Sprintz inputs and six NeaTS inputs.

```sh
git clone https://github.com/cwida/ALP.git target/ALP
git clone https://gitfront.io/r/Leco2023/Hk2zGFeQUSVw/Learn-to-Compress.git target/LeCo
git clone https://github.com/and-gue/NeaTS.git target/NeaTS
python3 -B paper/cpp/build.py layouts target/ALP target/LeCo target/NeaTS target/layouts --system target/system
python3 -B paper/test_layouts.py target/layouts target/table2
python3 -B paper/layouts.py target/layouts target/table2 target/layout-run --workers 32
python3 -B paper/plot.py 16 --layouts target/layout-run --out target/figure16
```

[build.py](cpp/build.py) pins ALP to `31ca0ed11c93c99d3f5b5c30e01a3e1c3832d3ce`,
LeCo to `56dfc9015afe4d42e8e4ac3b8d67fd38d55700be` and
[NeaTS to `2d804ff492e45222e841dc1a50904476fa64f4a0`](https://github.com/and-gue/NeaTS/tree/2d804ff492e45222e841dc1a50904476fa64f4a0).
The LeCo patch prevents duplicate residual writes and fixes node cleanup.
The helper extracts NeaTS model fitting and partitioning, adapts the syntax
for C++17 and checks the resulting header against the measured version.
[compare.cpp](cpp/compare.cpp) implements the TS2Diff transform.

#### Layouts and timing

The comparison changes the packing layout within each algorithm while
keeping its transform and unit boundaries fixed. Sprintz uses the page
stream described above. The other four algorithms share a
[scalar packing kernel](cpp/packing.hpp). For those four, Fixed
(`Original` in the raw CSVs) uses one width per ALP vector, LeCo model
segment, TS2Diff delta block or NeaTS model segment. Each search on a
nonzero-width unit stores `s - 1` in ten bits and a width per pack.
Prune-Pow2 considers powers of two up to the unit length. Prune-RMQ
considers all sizes from one to the unit length.

- ALP represents the integers as double-precision values and sets `e = f = 0`
  without sampling. It repeats the last value only in its internal vector
  buffer. The benchmark verifies both eight-bit fields and checks that ALP
  produces no exceptions.
- [NeaTS](cpp/neats.cpp) fits models independently on each page. For a
  sequence with minimum `lo` and maximum `hi`, the width limit is
  `cap = 1 + bit_length(hi - lo)`. The input shift is
  `2^(cap - 1) - min(0, lo)`. All three layouts preserve segment boundaries,
  coefficients and signed residuals. For a segment of width `b > 0`, each
  residual is stored with an offset of `2^(b - 1)`. Zero-width segments
  have no residual payload. This sequential format omits the random-access
  index. Compressed sizes include headers, model parameters, pack metadata
  and padding.

The driver checks sequence lengths and hashes. It runs `compare` for ALP,
LeCo and TS2Diff, followed by `neats` and `sprintz`.
Each pass processes 96 contiguous ranges across the ten datasets, with
up to 16,777,216 values per range. The full command uses 32 physical cores for the
four other codecs and caps Sprintz at eight workers. Omit `--workers 32`
for a serial run. Each batch holds up to
32 pages of 1,024 values. Final partial pages retain their actual lengths.

Each batch has one checked warmup and 50 timed rounds with rotating
layout order. Warmup checks the transformed values and compares each
search with exhaustive enumeration over its own candidates. Every round
verifies lossless decoding. Encoding time includes preprocessing, model
fitting and segmentation where applicable, pack size determination and
serialization. File I/O, exhaustive enumeration and comparison with the
original integers are outside the timer.

A full run produces 150 warmup summaries in `check.csv` and 7,500 measurements in
`time.csv`. For each dataset and layout, compression ratio is
`8 * n / total_compressed_bytes`. Sum all ranges for each round before
taking the arithmetic mean of the 50 times and dividing by the point count `n`.
The driver saves 150 rows in `per_dataset.csv`. Each of the 15 rows in
`means.csv` averages one algorithm and layout over the ten datasets with
equal weight. Compare the ratio and encoding time columns with the
[figure data](figure15/means.csv). Timings depend on the system and load.

### Figure 17

For subfigure (a), the [renderer](simd.py) counts 64 bits per original value.
It computes `8 * points / compressed_bytes` for each sequence in the
[per-dataset table](figure16/per_dataset.csv) and averages the ten ratios
with equal weight. It checks the ratios against both CSV files.
Subfigures (b) and (c) use the [mean times](figure16/timings.csv) for the
12 configurations. [The hardware guide](hardware/README.md) provides pinned source
revisions, CPU and CUDA build commands, the 50-round driver and the reducer.
Its `target/hardware-summary` directory can be passed to `--simd` after a run.

```sh
python3 -B paper/test_plots.py
python3 -B paper/plot.py 17 --simd paper/figure16 --out target/figure17
```

Each of the 50 rounds processes every sequence once. Each CPU measurement
uses one core. The implementations process 32-bit inputs (FP32 for G-ALP).
We zero-pad the last page of each sequence to 1,024 values as needed.
`compressed_bytes` and processing time include this padding. We exclude
padding from `points` when computing the original size and time per point.

Fixed uses 128 values per pack for SIMDComp and 1,024 for FastLanes and
G-ALP. Prune-RMQ determines a pack size for each page. In subfigure (b),
the yellow segment estimates determination time from a separate replay
(`search_replay_ns`). Red shows the remaining compression time
(`compression_excluding_search_ns`). All times are in ns/point.
Subfigure (c) uses CPU decoding for FastLanes and SIMDComp. G-ALP decoding
uses one or 32 active lanes per warp and includes transfers both ways
between the host and an NVIDIA A100.

### Figure 18

[Figure 18](figure17/system_compare.png) compares Sprintz with Fixed (`s = 8`), Prune-Pow2 and Prune-RMQ. Each method
processes **one copy** of each complete [Table 2 sequence](table2.csv),
including TW as one input of 1,006,426,112 integers. The ten inputs total
1,475,479,236 integers. We measure the Sprintz streams separately from
TsFile container processing.

#### Redraw from the published results

```sh
python3 -B paper/test_reported.py
python3 -B paper/test_system.py
python3 -B paper/test_plots.py
python3 -B paper/plot.py 18 --system paper/figure17 --out target/figure18 --pptx-only
```

Omit `--pptx-only` to export PDF, EPS and PNG with the [plotting tools](#plotting).
The [chart](charts.py) reads [means.csv](figure17/means.csv). The two time
axes scale independently. Diagonal hatching shows I/O time, solid fill
shows CPU time and the numbers above the bars give the totals.

| Method | Ratio | Encode | Write I/O | Write | Read I/O | Decode | Read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 3.270 | 9.42 | 95.48 | 104.90 | 24.43 | 15.15 | 39.58 |
| Prune-Pow2 | 6.114 | 14.65 | 61.50 | 76.15 | 14.80 | 10.09 | 24.90 |
| Prune-RMQ | 6.220 | 39.95 | 62.96 | 102.91 | 14.54 | 8.73 | 23.27 |

All times are in ns/point. Percentages use the unrounded means with
equal weight for each sequence. Independently rounded components may
differ from their displayed total by 0.01 ns/point.

- Prune-Pow2 raises the mean ratio by 86.96% and reduces mean write and
  read times by 27.41% and 37.10% relative to Fixed. Only ON takes longer
  to write.
- Prune-RMQ raises the mean ratio by 90.21% and reduces mean write and
  read times by 1.91% and 41.21%. Writes take longer on FS, MA and MT.
- Both searches reduce read time on every sequence. Prune-Pow2 has the
  lowest mean write time. Prune-RMQ has the highest mean ratio and the
  lowest mean read time.

#### Encoding and byte accounting

The [page codec](cpp/sprintz_page/page_codec.h) resets the delta predictor
on each page of up to 1,024 values. A positive first difference `d` maps to
`2*d - 1`. A nonpositive difference maps to `-2*d`. Thus `+1` maps to 1
and `-1` maps to 2. Fixed packs eight residuals at a time.
The [pack size search](cpp/page_pack_search.h) minimizes bit cost before
page-end padding. For `r` residuals, Prune-RMQ searches sizes 1 through
`r`. Prune-Pow2 searches only powers of two up to `r` and omits the RMQ
table. On a full page, `r = 1023` and the largest power of two is 512.
Both searches choose the smallest minimizer in their respective candidate
sets. Before timing writes, the driver checks the selected sizes and
encoded length against exhaustive search over the same set.

The experimental V3 stream starts each page with the two bytes `00 03`.
Each pack contains a 16-bit residual count, an 8-bit width, a 64-bit
predecessor and exactly `count * width` payload bits. The
[bit writer](cpp/sprintz_page/page_bits.h) appends the next header
immediately after the preceding payload, even within a byte. **Only the end
of the page is padded to a byte boundary.** A page uses
`2 + ceil(sum(88 + count * width) / 8)` bytes. A singleton uses a zero
count and width and stores its value in the predecessor field.
[PageByte tests](cpp/sprintz_page/page_tests.inc) check the wire bytes,
page tails, invalid markers, padding and lossless reconstruction.

Compression ratio is `8 * points / encoded_bytes`. The two-byte page
markers and page-end padding count towards `encoded_bytes`. A final
partial 4 KiB read counts as one device request. Its unused bytes do
not increase the encoded length.

#### Run the Linux experiment

Complete the [shared build](#shared-tsfile-build-for-figures-16-and-18)
and prepare `target/table2` using the [input instructions](#input-contract).
The runner checks the lengths and hashes. Use a fresh output directory on
an NVMe volume with direct I/O support. Allow space for the encoded streams,
temporary files and cache checks. Synchronous writes can take several hours.
Choose available CPUs on the test machine. We used CPU 51 for writes and
CPU 48 for reads. Omitting `--read-cpu` uses the write CPU for both phases.

```sh
python3 -B paper/system.py target/system/cpp/build/test/lib/TsFile_Test target/table2 /path/to/new-nvme-output --cpu 51 --read-cpu 48
python3 -B paper/plot.py 18 --system /path/to/new-nvme-output --out target/figure18-new --pptx-only
```

The [driver](system.py) uses **4 KiB requests at queue depth one**.
Each method runs 50 times per sequence per phase, with no warmup.
The default command measures all 1,500 writes and 1,500 independent reads.
Each phase finishes before the next starts.

- On MA and MT, all three methods write once per round. The first 48
  rounds use eight shuffled blocks of the six permutations (seed 20270101).
  Two cyclic orders complete the schedule. Each method appears in each
  position 16 or 17 times.
- For the other eight write sequences and for all reads, Fixed and
  Prune-RMQ each run first in 25 rounds. Prune-Pow2 runs in a separate
  pass. The driver checks the order of every round against `checkpoint.csv`
  and verifies the mode-specific observations in `raw_samples.csv`.

The [paired write summary](figure17/paired-writes.csv) contains 14
comparisons. Each difference is baseline time minus method time in the
same round. A positive value indicates a saving. The file reports the
mean, median, sample standard deviation and number of wins. Only MA and
MT have three-way write pairs. System load may vary between passes.
All 50 observations per method are retained.

Two optional commands support narrower checks. Choose one and use a new
output directory. `--paired-writes-only` measures the 300 writes for MA
and MT and keeps all reads and the other eight sequences from the bundled
tables. `--pow2-only` measures the restricted method alone for all ten
sequences and reuses Fixed and Prune-RMQ. The latter is a standalone
timing check and cannot estimate paired differences with Prune-Pow2.

```sh
python3 -B paper/system.py target/system/cpp/build/test/lib/TsFile_Test target/table2 /path/to/new-paired-output --cpu 51 --paired-writes-only
python3 -B paper/system.py target/system/cpp/build/test/lib/TsFile_Test target/table2 /path/to/new-pow2-output --cpu 51 --read-cpu 48 --pow2-only
```

#### Timing and validation

- Writes use `O_SYNC`, per-request `fsync` and a final synchronization.
  Write time is encoding plus write I/O. Each write includes a separate
  read-back check outside the reported write time.
- The read phase prepares each stream once outside the timer. Each trial
  reads it once via sequential `O_DIRECT` and verifies lossless decoding.
  Before the timer, the benchmark scans an unrelated 256 MiB file and evicts
  the target from the OS page cache. It checks zero resident pages before
  and after each read. The process storage counter must match
  `4096 * ceil(encoded_bytes / 4096)`. All 1,500 direct reads in the reported
  run matched. SSD caches remain uncontrolled. Read time is direct I/O plus
  decoding.

The summary averages all 50 samples per operation and sequence, then
averages the ten sequence means. The published directory retains its
historical name `figure17`. It contains [30 per-sequence rows](figure17/per_sequence.csv),
[30 stream sizes and request counts](figure17/stream-sizes.csv),
[180 timing summaries with sample standard deviations](figure17/variation.csv)
and [three method means](figure17/means.csv).

### Standalone C++ selector test

```sh
mkdir -p target
c++ -std=c++17 -O3 paper/cpp/test_search.cpp -o target/test-search
target/test-search
```

This compares the full and power-of-two selectors with independent exhaustive
costs on both bit-contiguous and byte-padded packs, including tied optima.
