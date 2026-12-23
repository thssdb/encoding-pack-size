# Pack-size experiments

Run from the repository root with a fresh output directory for each command.
The benchmarks produce measurement tables. The plotting scripts read those
tables and produce editable PowerPoint figures, PDF, EPS and PNG files.

## Quick check

Use Python 3.11 (standard library only) and JDK 11 or newer. Maven and the
older benchmark JAR are not required.

```sh
python3 -B paper/suite.py smoke target/paper-smoke
```

The smoke test generates a constant page, a varying page and a short tail.
It checks zero-width values, lossless encoding and exhaustive search, then
runs both transforms and the six search variants. Its timings are not paper results.

| Figure | Command or file | Quantity |
| --- | --- | --- |
| 2 | prepare: `pooled.csv` | Pooled page counts in bins of 16 pack sizes |
| 3 | prepare: `UK/uk_page5.csv` | Value, width and total bits. For panel (b), use sizes 3 times a power of two |
| 10 | prepare: `histogram.csv` | Counts by dataset, transform and optimal size. Missing sizes have zero count |
| 11 | sweep: `per_dataset.csv` | Compression ratio, encode and decode ns/point at capacity 1024 |
| 12 | sweep: `means.csv` | Seven capacities, including pruning rates |
| 13 | sweep: `means.csv`, `prune_rmq_vs_baselines.csv` | Ratio vs. compression time and changes relative to each baseline at 1024 |
| 14 | search: `search.csv` | BP search-only times, incremental and total savings |
| 15 | sweep: `per_dataset.csv` | Prune-RMQ at 1024: integer multiples, lower bounds and monotonicity |
| 16 | layouts: `per_dataset.csv`, `means.csv` | Fixed vs. two searches within ALP, LeCo and TS2Diff |
| 17 | system: `per_sequence.csv`, `means.csv` | TsFile Sprintz stream sizes and separate CPU and I/O times |

## Input contract

Install the Python packages with `python3 -m pip install -r requirements.txt`.
[The ten Table 2 sequences](../TestData/) are univariate, headerless and in
experimental order. NY is split by month (2010-01 through 2015-12 inclusive).
Concatenate in filename order without resetting page boundaries at month
boundaries. The other nine inputs each use one CSV. No timestamps, indexes,
padding or replicated observations are needed.

```sh
python3 -B paper/inputs.py --check-only
python3 -B paper/inputs.py --out target/table2
```

Each command streams the CSVs, checks point counts and hashes the recovered
little-endian signed int64 values against [the input manifest](inputs.py).
The first needs no permanent binary files. The second writes the same bytes
into a new directory (about 7.49 GiB total). Use `--datasets UK ON` for a subset.
Figure 16 uses all ten sequences in full, including each final partial page.
Refer to each source for its attribution and usage terms.

| Table 2 file | Source / field | Points |
| --- | --- | ---: |
| UK.bin | [UK Electricity Generation Mix](https://huggingface.co/datasets/THULab/uk_electricity_generation_mix_2019_2026), storage | 126476 |
| ON.bin | [OONI historical measurements](https://huggingface.co/datasets/THULab/ooni_censorship_historical), ok_count | 1623543 |
| NY.bin | [NYC yellow taxi](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), passenger_count, January 2010 through December 2015 | 1000550578 |
| EP.bin | [EPM-Education](https://doi.org/10.24432/C5NP5K), epm_0 value | 100000 |
| MT.bin | [Metro Interstate Traffic Volume](https://doi.org/10.24432/C5X60B), clouds_all | 48204 |
| CV.bin | [Covertype](https://archive.ics.uci.edu/dataset/31/covertype), Vertical_Distance_To_Hydrology | 581012 |
| QQ.bin | [QQQ minute data](https://huggingface.co/datasets/THULab/timeseries-1m-QQQ-10y), volume | 1802050 |
| CS.bin | [CS-Sensors](https://github.com/thssdb/REGER/tree/main/iotdb_datasets_lists), value | 100000 |
| RF.bin | [REG-Forecasting v2](https://huggingface.co/datasets/THULab/reg_forecasting_v2), generation value | 103079 |
| FS.bin | [FANYP-Sensors](https://github.com/thssdb/REGER/tree/main/iotdb_datasets_lists), value | 180131 |

## In-memory experiments

```sh
python3 -B paper/suite.py prepare target/distributions --input target/table2
python3 -B paper/suite.py sweep target/sweep --input target/table2
python3 -B paper/suite.py search target/search --input target/table2
```

For a short run add `--datasets UK` and, for the sweep, `--capacity 1024`.
By default the sweep runs both BP and Sprintz at 128, 256, 512, 1024, 2048,
4096 and 8192 values per page. The launcher is sequential. For controlled
Linux timings, prefix each command with `nice -n 10 taskset -c CPU` using an
idle physical core. The original measurements ran independent workers on
separate cores. Do not compare absolute timings across hosts as if they
were paired observations.

* BP subtracts the page minimum. Sprintz additionally differences adjacent
  shifted values and ZigZag encodes the deltas, leaving the first value unchanged.
  This is a residual transform, not the entire upstream Sprintz implementation.
  The shifted values and ZigZag codes must fit in a nonnegative Java long.
* [SelectedPageSuite.java](java/SelectedPageSuite.java) implements the full
  candidate search and sparse table. Prune-RMQ keeps the first optimum
  encountered, initially the page length. [Pow2PruneRMQ.java](java/Pow2PruneRMQ.java)
  implements the restricted search. The reported Prune-Pow2 uses the direct
  evaluator without RMQ and chooses the smallest tied power of two.
* The wire format includes the page minimum, length, selected size, transform
  flag, width-field size, widths and payload. A zero-width pack has no payload.
  Only the end of the page is padded to a byte. The sweep checks all page costs
  against exhaustive search over the appropriate candidate set, verifies byte
  counts and decodes every page. Each skipped candidate is charged once.
* [PaperCohortBenchmark.java](java/PaperCohortBenchmark.java) retains two
  timing controls: unpruned powers of two and fixed min(1024, capacity).
  Neither is reported as Fixed. [FixedModeBenchmark.java](java/FixedModeBenchmark.java)
  measures **s = 8** separately for every dataset, capacity and transform.
* Timings use five rounds after warming each method and phase for at least
  three passes and 200 ms. Raw times are divided by batch counts. Large inputs
  are split into page-aligned parts of 4,194,304 values. Sum times per round
  across parts before taking the dataset median. Sum bytes before computing
  original bytes / compressed bytes. The final means give each dataset equal
  weight. The comparison table uses ratios of these means. A negative time
  saving indicates a slowdown.
* [SearchAblation.java](java/SearchAblation.java) starts from shifted BP values
  and times width computation, index construction and selection, not packing.
  Both power-of-two variants cache widths. The stacked contributions are
  (All - Prune) / All and (Prune - Prune-RMQ) / All. The restricted comparison
  uses the unpruned power-of-two search as its denominator.

## Plotting

[plot.py](plot.py) takes figure numbers in manuscript order and reads only
the summaries listed above. It does not fetch measurements or rerun benchmarks.
For example, after running the three in-memory experiments on all ten inputs:

```sh
python3 -B paper/plot.py 2 3 10 11 12 13 14 15 --out target/in-memory-figures
```

After the C++ runs below, render Figures 16 and 17, or omit the numbers to
render all ten figures. Supply the same system output directory used for the
TsFile run.

```sh
python3 -B paper/plot.py 16 17 --system /path/to/new-nvme-output --out target/cpp-figures
python3 -B paper/plot.py --system /path/to/new-nvme-output --out target/all-figures
```

The default `--root target` contains `distributions`, `sweep`, `search`,
`layout-run` and `system-run`. Override individual directories with
`--prepare`, `--sweep`, `--search`, `--layouts` and `--system`.
Use the full seven-capacity sweep for Figure 12. A subset run produces
subset means, not paper-wide means.

- `--pptx-only` needs just the Python packages. Each slide is a group of
  editable vector shapes. A quick check of the input and plotting tests is
  `python3 -B paper/test_plots.py`.
- Full export also requires LibreOffice (`soffice`), Ghostscript (`pdf2ps`),
  `ps2eps` and `epstopdf` on PATH. Install Times New Roman for matching text
  metrics. The renderer checks the PDF and the EPS round-trip for vector
  content and saves a PNG of the EPS proof. Conversion uses a temporary
  LibreOffice profile.
- One example without real data, after the smoke test above:
  `python3 -B paper/plot.py 2 --prepare target/paper-smoke --out target/synthetic-figure --pptx-only`.
  This exercises the plot pipeline, not the paper distribution.

## C++ comparisons

Use a C++17 compiler for layouts. The system benchmark requires Linux,
CMake 3.x, a C++ toolchain, GoogleTest 1.12.1 and a filesystem supporting
512-byte direct reads. The original builds used GCC 11.4. The build helper
exports pinned Git objects to a **new** directory, applies the patches there
and verifies the adapted source hashes. It never checks out a branch in the
supplied repositories. Full clones or local repositories containing the
specified objects are needed.

### Figure 16

Prepare all ten inputs with the [Table 2 commands](#input-contract) above.
Run the following commands from the repository root.

```sh
git clone https://github.com/cwida/ALP.git target/ALP
git clone https://gitfront.io/r/Leco2023/Hk2zGFeQUSVw/Learn-to-Compress.git target/LeCo
python3 -B paper/cpp/build.py layouts target/ALP target/LeCo target/layouts
python3 -B paper/layouts.py target/layouts/compare target/table2 target/layout-run
python3 -B paper/plot.py 16 --layouts target/layout-run --out target/figure16
```

ALP uses `31ca0ed11c93c99d3f5b5c30e01a3e1c3832d3ce`.
LeCo uses `56dfc9015afe4d42e8e4ac3b8d67fd38d55700be`.
The LeCo patch prevents duplicate residual writes and fixes node cleanup.
[compare.cpp](cpp/compare.cpp) implements the TS2Diff transform.

All three codecs process the complete sequences from all ten datasets
(1,005,215,073 integers across 981,660 pages). Each page holds up to 1,024
values. The benchmark processes consecutive batches of up to 32 pages.
Each final partial page contributes only its actual values.

The inputs fit in int32. ALP represents them exactly as doubles and uses
`e = f = 0` without sampling. It repeats the last value only in its internal
vector buffer. Each page header retains the two eight-bit parameter fields.
The benchmark checks both fields and verifies that ALP produces no exceptions.

All layouts share a scalar packing kernel to isolate the effect of the
layout within each codec. Fixed (`Original` in the raw CSVs) uses one width
per ALP vector, LeCo model segment or TS2Diff delta block. Both searches
add a ten-bit pack size and per-pack widths to each nonzero-width unit.
The benchmark checks transformed values, compares both searches with
exhaustive search over their respective candidates and verifies every decode.

Each batch has one checked warmup and five timed rounds. The driver sums
the batches into 90 rows in `check.csv` and 450 rows in `time.csv`.
For a dataset with `n` values, the ratio is `8 * n / total_compressed_bytes`.
Sum the batch times for each round before taking the median of the five
totals. Divide by `n` to obtain ns/point. The ten datasets in `per_dataset.csv`
have equal weight in `means.csv`. Timings can vary across runs.

The plot command reads `means.csv` and writes `codec_layout` in editable
PowerPoint, PDF, EPS and PNG formats.

### Figure 17

Supply **a separate directory** with the following complete sequences.
The counts below precede the two-copy expansion inside the benchmark.

| File | Source / field | Points |
| --- | --- | ---: |
| ADC.bin | Adult, Capital_Loss | 48842 |
| AQ4.bin | Air-Quality, NMHC(GT) | 9357 |
| BM9.bin | Bird-migration, tag-local-identifier | 89867 |
| NYC0.bin | NYC Yellow Taxi Trip, VendorID | 47248845 |
| RAT0.bin | rating, userId | 20000263 |
| RE120.bin | RealEstate1, column_20 | 19531359 |
| TEL44.bin | Telco, column_44 | 2913060 |
| TEL45.bin | Telco, column_45 | 2913060 |
| TRN1.bin | TrainsUK2, column_1 | 31123550 |
| WIN12.bin | Wins, column_12 | 556067 |
| WIN14.bin | Wins, column_14 | 556067 |
| YL28.bin | YaleLanguages, column_28 | 5762082 |

```sh
git init -q target/apache
git -C target/apache fetch --depth=1 https://github.com/apache/tsfile.git 0157b8a4dc7ada165106d231e9170d629ad80853
python3 -B paper/cpp/build.py system target/apache target/system
python3 -B paper/system.py target/system/cpp/build/test/lib/TsFile_Test /path/to/system-inputs /path/to/new-nvme-output --cpu 2
```

Replace 2 with an available physical CPU. The run performs substantial
synchronous I/O on the output volume. Use a dedicated scratch filesystem
with enough free space for the streams and 256 MiB cache-displacement files.
The program builds against Apache TsFile at
`0157b8a4dc7ada165106d231e9170d629ad80853`. Fetch this commit explicitly:
the current research branch can have a different history. To use a local GoogleTest archive,
pass `--gtest-zip /path/to/googletest-release-1.12.1.zip` to the build command.
Otherwise CMake obtains the test dependency. The TsFile patch adapts the
encoder, decoder and tests. The builder removes upstream fallback directories.
Use the Python runner, not the upstream test defaults.

The measurement covers Sprintz streams, not a full TsFile container.
Both variants reset every 1024 inputs, with at most 1023 residuals.
Fixed uses **s = 1024**. Prune-RMQ selects one size per page with 88 bits
per pack, byte-rounded payloads and a two-byte page marker. The byte-padded
path in [page_pack_search.h](cpp/page_pack_search.h) disables the unpadded
two-pack rules. It checks the chosen minimum against exhaustive byte costs.

The runner measures buffered O_SYNC writes with per-block and final sync,
then separately prepares streams for single-pass O_DIRECT reads. Both use
512-byte blocks and queue depth one. It checks file cache residency and
storage bytes, not device cache state. The raw TsFile ratio column uses the
inverse convention, so the summary recomputes original bytes / stream bytes.
Average all ten samples per method and phase (five in each order), then take
the unweighted mean across sequences. No outliers are removed.

### Standalone C++ selector test

```sh
mkdir -p target
c++ -std=c++17 -O3 paper/cpp/test_search.cpp -o target/test-search
target/test-search
```

This compares the full and power-of-two selectors with independent exhaustive
costs on both bit-contiguous and byte-padded packs, including tied optima.
