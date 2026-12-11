"""Train and evaluate a published controlled benchmark configuration from scratch."""

import argparse
import csv
import hashlib
import subprocess
import sys
from itertools import chain
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "docs/results/controlled-buy-view"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, help="ID from runs.csv or transformer.csv"
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="Prepared dataset directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    with (
        (RESULTS / "runs.csv").open() as original,
        (RESULTS / "transformer.csv").open() as transformer,
    ):
        records = chain(csv.DictReader(original), csv.DictReader(transformer))
        row = next((r for r in records if r["id"] == args.run), None)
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
