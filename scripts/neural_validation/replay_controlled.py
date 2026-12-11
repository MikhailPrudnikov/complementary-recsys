"""Train and evaluate a published controlled benchmark configuration from scratch."""

import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TABLE = HERE.parents[1] / "docs/results/controlled-buy-view/runs.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="ID from runs.csv")
    parser.add_argument(
        "--data", type=Path, required=True, help="Prepared dataset directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    with TABLE.open() as stream:
        row = next((r for r in csv.DictReader(stream) if r["id"] == args.run), None)
    if row is None:
        parser.error("Unknown run ID")
    data = args.data.resolve()
    with (data / "benchmark.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["benchmark_sha256"]:
            parser.error("Benchmark fingerprint differs from the recorded run")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    common = ["--data", str(data), "--device", args.device]
    if row["model"] == "popular":
        source = [
            "--popular",
            "--fraction",
            row["fraction"],
            "--mask-seed",
            row["mask_seed"],
        ]
    else:
        steps = 3000 if row["dataset"] == "amazon" else 1200
        train = [
            sys.executable,
            "-m",
            "recsys.controlled",
            *common,
            "--output",
            str(output / "train"),
            "--model",
            row["model"],
            "--steps",
            str(steps),
            "--buy-fraction",
            row["fraction"],
            "--seed",
            row["seed"],
            "--mask-seed",
            row["mask_seed"],
            "--schedule",
            row["schedule"],
            "--view-scope",
            row["view_scope"],
        ]
        if row["graph_seed"]:
            train += ["--shuffle-view", "--graph-seed", row["graph_seed"]]
        subprocess.run(train, cwd=HERE, check=True)
        source = ["--checkpoint", str(output / "train/last.pt")]
    subprocess.run(
        [
            sys.executable,
            str(HERE / "eval_locked.py"),
            *common,
            *source,
            "--output",
            str(output / "test"),
        ],
        cwd=HERE,
        check=True,
    )


if __name__ == "__main__":
    main()
