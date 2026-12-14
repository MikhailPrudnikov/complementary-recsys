"""Locked-weight Hybrid ablations on one training catalog."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def table(file):
    with open(file) as h:
        return list(csv.DictReader(h))


def save(out, file, rows):
    with open(out / file, "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def intervals(keys, scores):
    # Every sample includes all categories for each sampled source, with multiplicity.
    rng = np.random.default_rng(20261214)
    ids = np.unique(keys[:, 0], return_inverse=True)[1]
    n = np.bincount(ids)
    sums = np.stack([np.bincount(ids, weights=x) for x in scores.T], axis=1)
    draws = []
    for _ in range(40):
        ix = rng.integers(len(n), size=(100, len(n)))
        draws.append(sums[ix].sum(axis=1) / n[ix].sum(axis=1)[:, None])
    return np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)


def variants(w, cat):
    """Remove one channel at a time without changing the ratio of the others."""
    w = np.asarray(w, dtype=float)
    if (
        w.shape != (3,)
        or not np.isclose(w.sum(), 1)
        or np.any(w < 0)
        or np.count_nonzero(w) < 2
    ):
        raise ValueError(
            "Expected a nonnegative three-way blend with two or more active signals"
        )
    result = {
        "hybrid-val": w,
        "catalog-only-val": cat,
        "hybrid-equal": np.full(3, 1 / 3),
    }
    for i, signal in enumerate(("mixed", "pop", "context")):
        v = w.copy()
        v[i] = 0
        if v.sum() > 0:
            result["without-" + signal] = v / v.sum()
        result[signal + "-only"] = np.eye(3)[i]
    return result


def export_scores(file, keys, metrics, names):
    """Keep local cluster membership for resampling without exporting item IDs."""
    clusters = np.unique(keys[:, 0], return_inverse=True)[1]
    np.savez_compressed(file, clusters=clusters, scores=metrics, variants=list(names))


def run(args):
    import torch
    from eval_hybrid import make_queries, measure, weights
    from eval_locked import check_splits, load_checkpoint, prior_period_mask
    from full_matrix.validate_blend import CATALOG, HYBRID, SEEDS
    from recsys.train import digest

    if not __debug__:
        raise RuntimeError("Run without -O to retain validation checks")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    D = args.domain
    ref = ROOT / "docs/results/full-matrix"
    out = args.output / D
    out.mkdir(parents=True, exist_ok=True)
    view_results = []
    manifest = json.loads((args.data / "manifest.json").read_text())
    saved = json.loads((ref / "blend" / D / "selected_weights.json").read_text())
    assert (
        digest(args.data / "benchmark.npz")
        == manifest["benchmark_sha256"]
        == saved["benchmark_sha256"]
    )
    with np.load(args.data / "benchmark.npz", allow_pickle=False) as data:
        cats, tokens, train, view, val, test = [
            data[k]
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
    mask, policy = prior_period_mask(manifest["dataset"], train, val)
    assert policy == saved["test_mask"]
    grid = np.asarray([weights(x) for x in CATALOG + HYBRID])
    np.testing.assert_allclose(grid, saved["validation_grid"])
    assert list(SEEDS) == saved["seeds"]
    targets = table(ref / "blend" / D / "test_runs.csv")
    summary = table(ref / "retrieval.csv")
    per_seed = []
    results = []
    checks = []
    for pct in (100, 50, 25):
        models = []
        dev = []
        hashes = []
        for seed in SEEDS:
            path = args.models / f"test-{pct}/seed-{seed}/mixed/train/last.pt"
            model, cfg, visible = load_checkpoint(
                path, manifest, tokens, cats, train, "cpu"
            )
            assert (
                cfg["model"] == "mixed"
                and cfg["seed"] == seed
                and cfg.get("mask_seed", 1729) == 1729
                and cfg["buy_fraction"] == pct / 100
            )
            if not models:
                fixed = visible
                vk, vr = make_queries(cats, visible, view, train, val)
            else:
                assert np.array_equal(visible, fixed)
            dev.append(measure(model, vk, vr, grid)[:, :, 0].mean(axis=0))
            models.append(model)
            hashes.append(digest(path))
        avg = np.mean(dev, axis=0)
        ci = np.argmax(avg[: len(CATALOG)])
        hi = len(CATALOG) + np.argmax(avg[len(CATALOG) :])
        spec = saved["fractions"][str(pct)]
        for name, i in [("hybrid-val", hi), ("catalog-only-val", ci)]:
            np.testing.assert_allclose(grid[i], spec[name]["weights"], atol=1e-10)
        ab = variants(grid[hi], grid[ci])
        keys, rows = make_queries(cats, fixed, view, mask, test)
        assert len(set(map(tuple, keys))) == len(keys)
        assert all(
            len(ids) == len(set(ids)) and relevant.issubset(set(ids))
            for ids, relevant, _, _ in rows
        )
        metrics = []
        for model, seed, sha in zip(models, SEEDS, hashes):
            values = measure(model, keys, rows, np.array(list(ab.values())))
            assert np.isfinite(values).all()
            metrics.append(values)
            for i, name in enumerate(ab):
                score, recall = values[:, i].mean(0)
                hit = (values[:, i, 1] > 0).mean()
                per_seed.append(
                    {
                        "domain": D,
                        "buy": pct,
                        "seed": seed,
                        "checkpoint_sha256": sha,
                        "variant": name,
                        "queries": len(keys),
                        "ndcg": score,
                        "recall": recall,
                        "hit": hit,
                    }
                )
                if i < 2:
                    (target,) = [
                        x
                        for x in targets
                        if x["model"] == name
                        and float(x["buy_fraction"]) == pct / 100
                        and int(x["seed"]) == seed
                    ]
                    assert int(target["n_queries"]) == len(keys)
                    checks.append(
                        {
                            "domain": D,
                            "buy": pct,
                            "seed": seed,
                            "variant": name,
                            "validation_delta": avg[[hi, ci][i]]
                            - spec[name]["validation_ndcg10"],
                            "ndcg_delta": score - float(target["ndcg10"]),
                            "recall_delta": recall - float(target["recall10"]),
                            "hit_delta": hit - float(target["hit_rate10"]),
                        }
                    )
        scores = np.mean(metrics, axis=0)
        diff = scores[:, 0:1, 0] - scores[:, :, 0]
        lo, up = intervals(keys, diff)
        export_scores(out / f"paired-{pct}.npz", keys, metrics, ab)
        if args.buy_control:
            # Empty VIEW makes two of the three standardized terms zero. Remove
            # the division by three so that the BUY term carries the whole weight.
            alt_keys, alt = make_queries(cats, fixed, view[:0], mask, test)
            assert np.array_equal(keys, alt_keys)
            assert all(
                np.array_equal(a[0], z[0])
                and a[1] == z[1]
                and np.array_equal(a[2], z[2])
                for a, z in zip(rows, alt, strict=True)
            )
            stripped = [(ids, rel, pop, 3 * ctx) for ids, rel, pop, ctx in alt]
            control = []
            for i, seed in enumerate(SEEDS):
                ck = args.models / f"test-{pct}/seed-{seed}/buy/train/last.pt"
                model, cfg, visible = load_checkpoint(
                    ck, manifest, tokens, cats, train, "cpu"
                )
                assert (
                    cfg["model"] == "buy"
                    and cfg["seed"] == seed
                    and cfg.get("mask_seed", 1729) == 1729
                    and cfg["buy_fraction"] == pct / 100
                )
                assert np.array_equal(fixed, visible)
                w = grid[[hi]]
                control.append(
                    np.stack(
                        [
                            metrics[i][:, 0, :],
                            measure(models[i], keys, stripped, w)[:, 0, :],
                            measure(model, keys, rows, w)[:, 0, :],
                            measure(model, keys, stripped, w)[:, 0, :],
                        ],
                        axis=1,
                    )
                )
            labels = ["full", "no-graph-view", "buy-network", "both-changed"]
            export_scores(out / f"view-{pct}.npz", keys, control, labels)
            means = np.mean(control, axis=0)[:, :, 0]
            effects = means[:, 0:1] - means
            lower, upper = intervals(keys, effects)
            for j, label in enumerate(labels):
                view_results.append(
                    {
                        "domain": D,
                        "buy": pct,
                        "variant": label,
                        "ndcg": means[:, j].mean(),
                        "full_minus_variant": effects[:, j].mean(),
                        "low": lower[j],
                        "high": upper[j],
                    }
                )
            save(out, "view-paths.csv", view_results)
        for j, (name, w) in enumerate(ab.items()):
            estimate = scores[:, j, 0].mean()
            label = {"mixed-only": "mixed", "pop-only": "popular"}.get(name, name)
            base = [
                x
                for x in summary
                if x["dataset"] == D
                and x["model"] == label
                and float(x["buy_fraction"]) == pct / 100
            ]
            if base:
                assert len(base) == 1 and int(base[0]["queries"]) == len(keys)
            results.append(
                {
                    "domain": D,
                    "buy": pct,
                    "variant": name,
                    "queries": len(keys),
                    "sources": len(np.unique(keys[:, 0])),
                    "mixed": w[0],
                    "pop": w[1],
                    "context": w[2],
                    "ndcg": estimate,
                    "recall": scores[:, j, 1].mean(),
                    "full_minus_variant": diff[:, j].mean(),
                    "low": lo[j],
                    "high": up[j],
                    "published_delta": estimate - float(base[0]["ndcg10_mean"])
                    if base
                    else "",
                }
            )
        for f, records in [
            ("summary.csv", results),
            ("checks.csv", checks),
            ("seeds.csv", per_seed),
        ]:
            save(out, f, records)
        print(
            D,
            pct,
            "full",
            scores[:, 0, 0].mean(),
            "largest absolute deviation",
            max(abs(x["ndcg_delta"]) for x in checks),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "domain", choices=["amazon", "electronics", "retailrocket", "cosmetics"]
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--models",
        type=Path,
        required=True,
        help="Directory containing test-100/seed-42/mixed/train/last.pt etc.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--buy-control",
        action="store_true",
        help="Also evaluate Buy-only checkpoints and remove graph VIEW features",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
