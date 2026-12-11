"""Evaluate one fixed checkpoint on frozen test data. No fitting or checkpoint selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from recsys.models import ContentEncoder, PairTransformer, TwoTower
from recsys.sampling import sha
from recsys.train import density_subset, digest, evaluate


def prior_period_mask(dataset, train, valid):
    name = dataset.lower().replace(" ", "")
    if "electronics" in name or "retailrocket" in name:
        return np.vstack(
            [train, valid]
        ), "self + full historical train BUY + validation BUY (temporal novel pairs)"
    if "amazon" in name:
        return (
            train,
            "self + full train BUY (random static split; no temporal priority for validation)",
        )
    raise ValueError(f"No locked candidate protocol registered for {dataset}")


def check_splits(train, valid, test, n_items):
    keys = []
    for split in (train, valid, test):
        if split.ndim != 2 or split.shape[1] != 2 or not len(split):
            raise ValueError("BUY train/validation/test need nonempty edge lists")
        if (
            split.min() < 0
            or split.max() >= n_items
            or np.any(split[:, 0] == split[:, 1])
        ):
            raise ValueError("Invalid item ID or self-pair in one of the BUY splits")
        if np.unique(split, axis=0).shape[0] != len(split):
            raise ValueError("Expected distinct directed BUY pairs")
        keys.append(
            np.unique(
                np.minimum(split[:, 0], split[:, 1]) * n_items
                + np.maximum(split[:, 0], split[:, 1])
            )
        )
    if any(
        len(np.intersect1d(keys[i], keys[j], assume_unique=True))
        for i, j in [(0, 1), (0, 2), (1, 2)]
    ):
        raise ValueError(
            "An unordered BUY pair occurs across splits; novel-pair evaluation is invalid"
        )


def load_checkpoint(checkpoint, manifest, tokens, categories, train, device):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    if (
        config["benchmark_sha256"] != manifest["benchmark_sha256"]
        or config["dataset"] != manifest["dataset"]
    ):
        raise ValueError("Checkpoint does not match the requested frozen dataset")
    if (
        saved["step"] != config["steps"]
        or config["checkpoint"] != "final fixed step; validation unused during fitting"
    ):
        raise ValueError("Expected a complete fixed-budget checkpoint")
    fraction = float(config["buy_fraction"])
    visible = density_subset(train, fraction, config.get("mask_seed", 1729))
    if sha(visible) != config["visible_buy_edges_sha256"]:
        raise ValueError("Checkpoint BUY subset fingerprint mismatch")
    state = saved["model"]
    vocab_size = manifest["vocab_size"]
    if (
        config["identity_policy"]
        == "one stable identity per item in fixed train-period catalog"
    ):
        first_id = int(tokens[:, :-1].max()) + 1
        tokens = tokens.copy()
        tokens[:, -1] = first_id + np.arange(len(tokens))
        vocab_size = first_id + len(tokens)
    if sha(tokens) != config["tokens_sha256"] or not np.array_equal(
        tokens, state["encoder.tokens"].numpy()
    ):
        raise ValueError("Checkpoint content tokens differ from dataset features")
    if not np.array_equal(categories, state["encoder.categories"].numpy()):
        raise ValueError("Checkpoint category IDs differ from the frozen catalog")
    encoder = ContentEncoder(
        tokens, categories, vocab_size, manifest["n_categories"], config["dim"]
    )
    if config["model"] == "transformer":
        model = PairTransformer(encoder, config["dim"])
    else:
        model = TwoTower(encoder, config["model"] == "shared", config["dim"])
    model.load_state_dict(state, strict=True)
    for param in model.parameters():
        if not torch.isfinite(param).all():
            raise ValueError("Checkpoint contains nonfinite parameters")
    return model.to(device).eval(), config, visible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--popular", action="store_true")
    parser.add_argument("--fraction", type=float, choices=[0.25, 0.5, 1.0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument(
        "--mask-seed", type=int, help="MostPopular BUY thinning seed, default 1729"
    )
    args = parser.parse_args()
    if args.mask_seed is not None and (not args.popular or args.mask_seed < 0):
        parser.error(
            "--mask-seed is nonnegative and only overrides the MostPopular subset"
        )
    if args.popular != (args.fraction is not None):
        parser.error(
            "--fraction is required for --popular and omitted for --checkpoint"
        )
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Refusing to overwrite previous evaluation: {args.output}")
    manifest = json.loads((args.data / "manifest.json").read_text())
    benchmark = args.data / "benchmark.npz"
    if digest(benchmark) != manifest["benchmark_sha256"]:
        raise ValueError("Frozen benchmark checksum mismatch")
    torch.set_num_threads(4)
    with np.load(benchmark, allow_pickle=False) as arrays:
        train = arrays["train_buy"]
        valid = arrays["validation_buy"]
        test = arrays["test_buy"]
        cats = arrays["categories"].astype(np.int64)
        tokens = arrays["tokens"]
    check_splits(train, valid, test, len(cats))
    mask, rule = prior_period_mask(manifest["dataset"], train, valid)
    if args.popular:
        visible = density_subset(
            train, args.fraction, 1729 if args.mask_seed is None else args.mask_seed
        )
        model = None
        pop = np.bincount(visible[:, 1], minlength=len(cats))
        config = {
            "model": "popular",
            "buy_fraction": args.fraction,
            "seed": None,
            "mask_seed": 1729 if args.mask_seed is None else args.mask_seed,
        }
    else:
        model, config, visible = load_checkpoint(
            args.checkpoint, manifest, tokens, cats, train, args.device
        )
        pop = None
    metrics, rows = evaluate(
        model, test, cats, mask, args.device, popularity=pop, include_top10=True
    )
    degree = np.bincount(visible[:, 0], minlength=len(cats))
    if not rows or not all(np.isfinite(metrics[k]) for k in ("ndcg10", "recall10")):
        raise ValueError("Invalid locked test metrics")
    for row in rows:
        row["train_buy_degree"] = int(degree[row["source"]])
    metrics.update(
        dataset=manifest["dataset"],
        benchmark_sha256=manifest["benchmark_sha256"],
        protocol=rule,
        mask_edges_sha256=sha(mask),
        test_edges_sha256=sha(test),
        visible_buy_edges_sha256=sha(visible),
        model=config["model"],
        fraction=config["buy_fraction"],
        seed=config["seed"],
        mask_seed=config.get("mask_seed", 1729),
        device=args.device,
        split="test",
        schedule=config.get("schedule", "baseline"),
        shuffle_view=config.get("shuffle_view", False),
        graph_seed=config.get("graph_seed"),
        view_scope=config.get("view_scope", "all"),
        checkpoint_sha256=digest(args.checkpoint) if args.checkpoint else None,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "test_per_query.json").write_text(
        json.dumps(rows, separators=(",", ":"))
    )
    (args.output / "test.json").write_text(json.dumps(metrics, indent=2))
    print("LOCKED TEST " + json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
