"""Run the Figure 17 measurements on the ten verified Table 2 inputs."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inputs import EXPECTED
from common import TABLE, check


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build", type=Path, required=True, help="Directory populated by build.sh")
    cli.add_argument("--inputs", type=Path, required=True, help="Verified LABEL.bin files")
    cli.add_argument("--out", type=Path, required=True, help="New output directory")
    args = cli.parse_args()
    check(sys.byteorder == "little", "Requires a little-endian host")
    bins = {(codec, part): (args.build / f"{codec}_{part}").resolve()
            for part in ("tail", "full") for codec in ("fl", "sc", "galp")}
    for binary in bins.values():
        check(os.access(binary, os.X_OK), f"Missing executable: {binary}")
    manifest = []
    for label in TABLE:
        n, checksum = EXPECTED[label]
        path = (args.inputs / f"{label}.bin").resolve()
        check("\n" not in str(path) and "\r" not in str(path), f"Invalid input path: {path}")
        check(path.stat().st_size == n * 8, f"Unexpected input size: {label}")
        digest = hashlib.sha256()
        with path.open("rb") as src:
            for block in iter(lambda: src.read(8 << 20), b""):
                digest.update(block)
        check(digest.hexdigest() == checksum, f"Unexpected input hash: {label}")
        manifest.append(f"{label}\t{n}\t{path}\n")
    args.out.mkdir(parents=True)
    manifest_path = args.out / "inputs.tsv"
    manifest_path.write_text("".join(manifest))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LC_ALL="C")
    for (codec, part), binary in bins.items():
        dest = args.out / f"{codec}-{part}"
        dest.mkdir()
        print(f"Running {codec} {part}, 50 rounds", flush=True)
        with (dest / "run.log").open("x") as log:
            subprocess.run([str(binary), codec, str(manifest_path), str(dest), part, "50"],
                           stdout=log, stderr=subprocess.STDOUT, env=env, check=True)


if __name__ == "__main__":
    main()
