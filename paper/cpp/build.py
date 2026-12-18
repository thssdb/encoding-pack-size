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
    for file, expected in json.loads((HERE / "adapted.json").read_text())[name].items():
        if sha256((dest / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"adapted file differs from the experiment: {file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="experiment")
    layouts = sub.add_parser("layouts")
    layouts.add_argument("alp", type=Path)
    layouts.add_argument("leco", type=Path)
    system = sub.add_parser("system")
    system.add_argument("tsfile", type=Path)
    system.add_argument("--gtest-zip", type=Path)
    for p in (layouts, system):
        p.add_argument("destination", type=Path)
        p.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    if args.experiment == "layouts":
        export(args.alp, ALP, "include", dest)
        export(args.leco, LECO, "headers", dest)
        adapt(dest, "LeCo")
        if not args.prepare_only:
            run(os.getenv("CXX", "g++"), "-std=gnu++17", "-O3", "-DNDEBUG", "-march=native",
                "-ffp-contract=off", "-Iinclude", "-Iheaders", HERE / "compare.cpp",
                "-o", "compare", cwd=dest)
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
