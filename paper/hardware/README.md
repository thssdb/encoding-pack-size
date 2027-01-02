# Figure 17 hardware experiments

The benchmark runs FastLanes and SIMDComp on the CPU. G-ALP encodes on the CPU and decodes on an NVIDIA GPU. The figure compares the original fixed layout and the Prune-RMQ layout in each codec. The build fetches the upstream projects at the following revisions and applies the experiment's integration code.

| Codec | Upstream | Revision |
| --- | --- | --- |
| FastLanes | [cwida/FastLanes](https://github.com/cwida/FastLanes) | `916286313e0c0a43ee6f990a098b1727b36e1a76` |
| SIMDComp | [fast-pack/simdcomp](https://github.com/fast-pack/simdcomp) | `d5301778fe5045ca8099252de5a6ed8016a287df` |
| G-ALP | [cwida/FastLanesGpu-Damon2025](https://github.com/cwida/FastLanesGpu-Damon2025) | `a14ccdeff22da89e43c2f9cf56677baf16e6394f` |

## Build and run

The full experiment requires a little-endian x86-64 Linux system with AVX2, Git, CMake, Make, Clang with C++20 support, Python with the repository requirements, and an NVIDIA GPU. The paper used an A100 with CUDA 12.2. The kernels target SM 80. Set `CUDA_HOME` to the toolkit directory and `CUDA_CXX` to a CUDA-compatible host C++ compiler. The default host compiler for nvcc is `g++`. Clang builds the CPU codecs. Use an idle GPU for the timed runs.

Run from the repository root. The first command uses the Table 2 data sources described in the repository README. If those verified binary files are already available, start at the second command.

```bash
python3 -B paper/inputs.py --source TestData --out target/verified-inputs
bash paper/hardware/build.sh target/hardware-build all
CUDA_VISIBLE_DEVICES=0 python3 -B paper/hardware/run.py \
  --build target/hardware-build --inputs target/verified-inputs --out target/hardware-raw
python3 -B paper/hardware/aggregate.py \
  --raw target/hardware-raw --out target/hardware-summary
python3 -B paper/plot.py 17 --simd target/hardware-summary \
  --out target/hardware-figure --pptx-only
```

Use the [Table 2 manifest](../table2.csv) for AB, CS, CV, FS, MA, MS, MT, ON, RF and TW. The hardware and TsFile experiments each read TW as one complete sequence. See the [input guide](../README.md#input-contract) for offline archives.

Use fresh run, summary, and figure directories. Pass `fl`, `sc`, or `galp` in place of `all` to build a single codec. The run command verifies the point counts and input hashes before starting. It runs the six codec and row-group combinations sequentially. It keeps reference streams and page traces in memory during each run. The largest sequence requires several GiB of RAM beyond the input files on disk.

## Check the selector

The two-pack shortcut respects the physical cost of each layout. If
alignment prevents an endpoint from achieving the lower bound and that
bound cannot rule out the suffix, the selector continues the search.
These tests compare scalar and SIMD decisions to exhaustive enumeration
on 640 pages per codec, including ties, zero widths and endpoint cases.

```sh
mkdir -p target
clang++ -std=c++17 -O3 -mavx2 -Ipaper/hardware paper/hardware/test_search.cpp paper/hardware/search.cpp -o target/test-hardware
clang++ -std=c++17 -O3 -mavx2 -Ipaper/hardware -DSC_TEST paper/hardware/test_search.cpp paper/hardware/operators/search.cpp -o target/test-simdcomp
target/test-hardware
target/test-simdcomp
```

## Timing and aggregation

Each dataset is a complete signed 64-bit integer sequence. FastLanes and SIMDComp receive checked 32-bit integers. G-ALP receives exactly representable single-precision values. Input conversion and disk I/O occur outside the timed regions. A complete row group contains 32 pages of 1,024 values. The final row group has the required number of pages and zero padding in its last page. Compression ratio uses the original `8 × point count` bytes divided by the complete encoded byte count, including metadata and padding.

The runner preflights every group, checks byte identity across scalar and SIMD encoders, and cross-decodes their streams. For G-ALP it also compares GPU output against the input. A fixed-seed shuffle (MT19937, seed 20261220) sets the order of the four layout and backend combinations within each row group. The runner visits datasets in Table 2 order. Each of the 50 rounds measures all four combinations. Each timed encode is checked against its reference bytes, and each timed decode must recover every input value.

For each codec, the full and tail runs write integer nanosecond totals to `totals.csv`. The reducer adds both parts within each round, divides by the real point count, and takes the mean of all 50 rounds per dataset. The plotted overall means give equal weight to each of the ten datasets. The search component comes from an independent selector replay on the same page widths. Other compression time is the measured total minus that replay estimate. G-ALP decompression includes the input and output CUDA transfers. Its two backends use one or 32 active lanes per warp. Timing values depend on hardware, compiler, and system load.

The reducer produces `per_dataset.csv` (120 rows), `timings.csv` (12 rows) and `variation.csv` (520 rows). The corresponding publication summaries are in [paper/figure16](../figure16). The repository uses this directory name for Figure 17.
