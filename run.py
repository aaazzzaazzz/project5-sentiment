"""Run the complete experiment from the original zip, with no unpacking."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--reuse-vision", action="store_true",
                        help="Only for an unchanged archive with an existing vision.npz")
    args = parser.parse_args()
    source = args.archive.resolve(strict=True)
    steps = ["dataset", "fusion", "crossvalidate", "evaluate", "verify"]
    if not args.reuse_vision:
        steps.insert(1, "vision")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2")
    for step in steps:
        print(f"\n>>> {step}", flush=True)
        subprocess.run([sys.executable, "-u", step + ".py", str(source)],
                       cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
