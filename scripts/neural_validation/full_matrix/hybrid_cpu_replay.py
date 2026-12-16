"""Train two independent Electronics replicas and compare their Hybrid Val scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def replay(data, folder):
    from eval_hybrid import make_queries, measure, weights
    from eval_locked import check_splits, load_checkpoint, prior_period_mask
    from full_matrix.validate_blend import HYBRID, SEEDS
    from recsys import controlled
    from recsys.train import digest

    manifest = json.loads((data / "manifest.json").read_text())
    reference = (
        Path(__file__).resolve().parents[3]
        / "docs/results/full-matrix/blend/electronics/selected_weights.json"
    )
    if (
        digest(data / "benchmark.npz") != manifest["benchmark_sha256"]
        or manifest["benchmark_sha256"]
        != json.loads(reference.read_text())["benchmark_sha256"]
    ):
        raise ValueError("Expected the original Electronics benchmark")
    with np.load(data / "benchmark.npz", allow_pickle=False) as archive:
        cats, tokens, train, view, val, test = [
            archive[k]
            for k in (
                "categories",
                "tokens",
                "train_buy",
                "train_view",
                "validation_buy",
                "test_buy",
            )
        ]
    check_splits(train, val, test, len(cats))
    mask, _ = prior_period_mask(manifest["dataset"], train, val)
    grid = np.array([weights(x) for x in HYBRID])
    models = []
    for seed in SEEDS:
        target = folder / f"seed-{seed}"
        controlled.main(
            [
                "--data",
                str(data),
                "--device",
                "cpu",
                "--model",
                "mixed",
                "--steps",
                "1200",
                "--buy-fraction",
                "1",
                "--seed",
                str(seed),
                "--mask-seed",
                "1729",
                "--output",
                str(target),
            ]
        )
        model, _, visible = load_checkpoint(
            target / "last.pt", manifest, tokens, cats, train, "cpu"
        )
        if not models:
            fixed = visible
        np.testing.assert_array_equal(visible, fixed)
        models.append(model)
    keys, rows = make_queries(cats, fixed, view, train, val)
    dev = np.mean(
        [measure(m, keys, rows, grid)[:, :, 0].mean(axis=0) for m in models], axis=0
    )
    w = grid[dev.argmax()]
    keys, rows = make_queries(cats, fixed, view, mask, test)
    scores = np.stack([measure(m, keys, rows, np.array([w])) for m in models])
    return w, dev, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    first, second = [replay(args.data, args.output / name) for name in ("cpu1", "cpu2")]
    for x, y in zip(first, second, strict=True):
        np.testing.assert_array_equal(x, y)
    w, dev, scores = first
    print(
        "Identical CPU results",
        w,
        dev.max(),
        scores.shape[1],
        scores[:, :, :, 0].mean(),
        scores[:, :, :, 1].mean(),
    )


if __name__ == "__main__":
    main()
