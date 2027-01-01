"""Build from pinned Git objects without modifying the supplied checkouts."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ALP = "31ca0ed11c93c99d3f5b5c30e01a3e1c3832d3ce"
LECO = "56dfc9015afe4d42e8e4ac3b8d67fd38d55700be"
NEATS = "2d804ff492e45222e841dc1a50904476fa64f4a0"
TSFILE = "0157b8a4dc7ada165106d231e9170d629ad80853"


def run(*command, **kwargs):
    subprocess.run(command, check=True, **kwargs)


def export(repo, revision, path, destination):
    with subprocess.Popen(["git", "-C", repo, "archive", revision, path],
                          stdout=subprocess.PIPE) as archive:
        run("tar", "-xf", "-", "-C", destination, stdin=archive.stdout)
    if archive.returncode:
        raise RuntimeError(f"cannot export {path} at {revision}")


def adapt(dest, name):
    # The source snapshot must not inherit the parent repository's git prefix.
    run("git", "apply", "--no-index", "--unidiff-zero", HERE / (name.lower() + ".patch"),
        cwd=dest, env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(dest.parent)))
    if name == "TsFile":
        for header in ["bp_prune_rmq.h", "page_pack_search.h"]:
            shutil.copyfile(HERE / header, dest / "cpp/src/encoding/optimal" / header)
        # Figures 16 and 18 share the V3 page codec. Upstream tests retain their own codec.
        for name_in_test in ("page_bits.h", "page_codec.h", "page_tests.inc"):
            shutil.copyfile(HERE / "sprintz_page" / name_in_test, dest / "cpp/test/encoding" / name_in_test)
    for file, expected in json.loads((HERE / "adapted.json").read_text())[name].items():
        if sha256((dest / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"adapted file differs from the experiment: {file}")


def prepare_neats(repo, dest):
    """Extract the measured model fitting and partitioning code without the native index."""
    def header(name):
        return subprocess.check_output(
            ["git", "-C", repo, "show", f"{NEATS}:include/{name}.hpp"], text=True)

    def section(text, start, end):
        i = text.index(start)
        return text[i:text.index(end, i + 1)]

    # Compile the scalar fitters with the same GNU C++17 toolchain as the other layouts.
    dp = header("float_dpfa").replace("std::same_as<", "std::is_same_v<")
    dp = dp.replace("template<typename It>\n        inline size_t search_intersection(It first, It last, const auto &seg)",
                    "template<typename It, typename S>\n        inline size_t search_intersection(It first, It last, const S &seg)")
    dp = dp.replace("constexpr convex_polygon()", "convex_polygon()")
    cost = section(header("algorithms"), "/** Computes (bits_per_correction", "    template<typename A, int64_t epsilon")
    fit = header("float_pfa").replace('#include "float_dpfa.hpp"', '').replace('#include "algorithms.hpp"', '')
    code = "#pragma once\n#include <bits/stdc++.h>\n" + dp + "\n" + cost + "}\n" + fit

    # Expose the fitted segments before NeaTS writes its own residual stream.
    src = header("NeaTS")
    code += "\nnamespace pfa::neats {\n"
    code += section(src, "    template<typename x_t =", "        using int_scalar_t").replace(
        "class compressor {", "struct compressor {")
    code += section(src, "    std::vector<std::pair<uint8_t, out_t>> mem_out", "        MyEliasFano<true>")
    init = section(src, "        explicit compressor(auto bpc", "        template<typename It>")
    code += init.replace("compressor(auto bpc", "compressor(uint8_t bpc").replace(
        "size_t inline weight_ik(auto &&m, auto i = 0, auto k = 0,",
        "template<class M,class I,class K> size_t inline weight_ik(M &&m, I i, K k,")
    code += "    template<typename It>\n"
    code += section(src, "        inline void partitioning(It begin, It end)", "            //make_residuals(begin, end);")
    code += "    }\n};\n}\n"
    code = code.replace("std::to_underlying(poa_t::approx_fun_t::COUNT)",
                        "static_cast<uint8_t>(poa_t::approx_fun_t::COUNT)")
    code = code.replace("static_cast<convex_polygon_t::value_t>", "static_cast<typename convex_polygon_t::value_t>")
    code = code.replace("using polygon_t = poa_t::", "using polygon_t = typename poa_t::")
    code = code.replace("using out_t = poa_t::", "using out_t = typename poa_t::")
    if sha256(code.encode()).hexdigest() != "6edc3b5d7b1e204e450dcc8595d3d2085d9b34612d931aee4c24dc8004356b84":
        raise ValueError("NeaTS segmentation differs from the experiment")
    (dest / "segments.hpp").write_text(code)


def build_sprintz(system, dest, prepare_only):
    """Compile the in-memory adapter against the exact TsFile tree used by Figure 18."""
    cpp = system.resolve() / "cpp"
    build = cpp / "build"
    lib = build / "lib"
    manifest = json.loads((HERE / "adapted.json").read_text())["TsFile"]
    for rel in ("test/encoding/page_codec.h", "test/encoding/page_bits.h",
                "src/encoding/optimal/page_pack_search.h", "src/encoding/optimal/bp_prune_rmq.h"):
        source = cpp / rel
        if not source.is_file() or sha256(source.read_bytes()).hexdigest() != manifest["cpp/" + rel]:
            raise ValueError(f"Build the pinned Figure 18 system tree first: {source}")
    if prepare_only:
        return
    if not (lib / "libtsfile.so").is_file():
        raise ValueError("The system build needs libtsfile.so. Run build.py system without --prepare-only.")
    for name in ("page_pack_search.h", "bp_prune_rmq.h"):
        if (build / "include/encoding/optimal" / name).read_bytes() != (HERE / name).read_bytes():
            raise ValueError(f"Stale TsFile build header: {name}")
    definitions = ("__STDC_FORMAT_MACROS", "ENABLE_GZIP", "ENABLE_LZ4", "ENABLE_LZOKAY",
                   "ENABLE_SNAPPY", "ENABLE_ZLIB")
    includes = [build / "include", build / "third_party", build / "third_party/google_snappy",
                cpp / "third_party/google_snappy", cpp / "third_party/lz4", cpp / "third_party/lzokay",
                cpp / "third_party/zlib-1.2.13", build / "third_party/zlib-1.3.1", cpp / "third_party/zlib-1.3.1"]
    run(os.getenv("CXX", "g++"), "-std=gnu++17", "-O3", "-DNDEBUG", "-march=native", "-ffp-contract=off",
        *("-D" + flag for flag in definitions), "-iquote", cpp / "test/encoding",
        *("-I" + str(h) for h in includes), HERE / "sprintz.cpp", "-o", dest / "sprintz",
        "-L" + str(lib), "-Wl,-rpath," + str(lib), "-ltsfile", "-lcrypto", "-lpthread", cwd=dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="experiment")
    layouts = sub.add_parser("layouts")
    layouts.add_argument("alp", type=Path)
    layouts.add_argument("leco", type=Path)
    layouts.add_argument("neats", type=Path)
    layouts.add_argument("--system", type=Path, help="Figure 18 system build (default: sibling system)")
    sprintz = sub.add_parser("sprintz", help="Build only the Figure 16 Sprintz adapter")
    sprintz.add_argument("system", type=Path, help="Figure 18 system build")
    system = sub.add_parser("system")
    system.add_argument("tsfile", type=Path)
    system.add_argument("--gtest-zip", type=Path)
    for p in (layouts, sprintz, system):
        p.add_argument("destination", type=Path)
        p.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    if args.experiment == "sprintz":
        build_sprintz(args.system, dest, args.prepare_only)
    elif args.experiment == "layouts":
        export(args.alp, ALP, "include", dest)
        export(args.leco, LECO, "headers", dest)
        adapt(dest, "LeCo")
        prepare_neats(args.neats, dest)
        if not args.prepare_only:
            compiler = [os.getenv("CXX", "g++"), "-std=gnu++17", "-O3", "-DNDEBUG",
                        "-march=native", "-ffp-contract=off"]
            run(*compiler, "-Iinclude", "-Iheaders", HERE / "compare.cpp", "-o", "compare", cwd=dest)
            run(*compiler, "-iquote", ".", HERE / "neats.cpp", "-o", "neats", cwd=dest)
            build_sprintz(args.system or dest.parent / "system", dest, False)
    else:
        export(args.tsfile, TSFILE, "cpp", dest)
        adapt(dest, "TsFile")
        # Do not inherit the upstream benchmark's machine-specific fallback directories.
        test = dest / "cpp/test/encoding/sprintz_packsize8_vs_optimal_benchmark_test.cc"
        source = test.read_text()
        start = source.index("    const std::string directory = input_env ?")
        end = source.index("    ensure_dir(output_dir);", start)
        test.write_text(source[:start] + """    ASSERT_NE(input_env, nullptr);
    ASSERT_NE(output_env, nullptr);
    const std::string directory = input_env;
    const std::string output_dir = output_env;
""" + source[end:])
        if args.gtest_zip:
            if sha256(args.gtest_zip.read_bytes()).hexdigest() != (
                    "24564e3b712d3eb30ac9a85d92f7d720f60cc0173730ac166f27dda7fed76cb2"):
                raise ValueError("expected GoogleTest release-1.12.1.zip")
            shutil.copyfile(args.gtest_zip, dest / "cpp/third_party/googletest-release-1.12.1.zip")
        if not args.prepare_only:
            run("cmake", "-S", "cpp", "-B", "cpp/build", "-DBUILD_TEST=ON",
                "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -march=native",
                "-DENABLE_ANTLR4=OFF", "-DENABLE_SNAPPY=ON", "-DENABLE_LZ4=ON",
                "-DENABLE_LZOKAY=ON", "-DENABLE_ZLIB=ON", cwd=dest)
            run("cmake", "--build", "cpp/build", "--target", "TsFile_Test", "-j4", cwd=dest)


if __name__ == "__main__":
    main()
