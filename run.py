"""Reproduce experiments in an empty destination or verify the bundled evidence."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STAGES = ["download", "data", "style", "word2vec", "trees", "ablate", "linear", "refine",
          "bert", "neural", "finetune", "surprisal", "ensemble", "evaluate", "stress", "audit", "figures", "verify"]


def run(folder, stage):
    env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="2",
               MPLCONFIGDIR=str(folder/"tmp"))
    print("Running", stage, flush=True)
    subprocess.run([sys.executable, "-u", "-m", "forensic."+stage], cwd=folder,
                   env=env, check=True)


def reproduce(destination, test):
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for name in ["cache", "models", "results", "tmp", "figures"]:
        (destination/name).mkdir()
    shutil.copytree(ROOT/"forensic", destination/"forensic", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ["requirements.txt", "checksums.txt", "run.py", "demo.html"]:
        shutil.copy2(ROOT/name, destination/name)
    for name in ["assets", "data"]:
        if (ROOT/name).exists():
            shutil.copytree(ROOT/name, destination/name)
    for stage in STAGES:
        if stage == "evaluate" and not test:
            print("Validation complete. Test evaluation was disabled.")
            break
        run(destination, stage)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--new", type=Path, help="New empty experiment directory")
    cli.add_argument("--test", action="store_true", help="Also evaluate and render after selection")
    args = cli.parse_args()
    if args.new:
        reproduce(args.new, args.test)
    else:
        run(ROOT, "verify")
