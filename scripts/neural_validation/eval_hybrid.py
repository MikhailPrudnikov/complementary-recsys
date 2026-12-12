"""Evaluate validation-selected linear score blends on a fixed category-retrieval test."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from eval_locked import check_splits, load_checkpoint, prior_period_mask
from recsys.train import density_subset, digest, rank_metrics
from scipy import sparse

NAMES = ("popular", "neural", "context_only", "hybrid")


def standardize(values):
    return (values - values.mean()) / max(values.std(), 1e-10)


def graph(rows, cols, shape):
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=shape)


def make_queries(categories, visible, views, mask, targets):
    """Build catalog priors from training edges; labels only define evaluation queries."""
    n = len(categories)
    nc = int(categories.max()) + 1
    popularity = np.bincount(visible[:, 1], minlength=n)
    by_category_buy = graph(categories[visible[:, 0]], visible[:, 1], (nc, n))
    by_category_view = graph(categories[views[:, 0]], views[:, 1], (nc, n))
    buys = graph(*visible.T, (n, n))
    co_views = graph(*views.T, (n, n))
    positive = defaultdict(set)
    blocked = defaultdict(set)
    for s, t in targets:
        positive[int(s), int(categories[t])].add(int(t))
    for s, t in mask:
        blocked[int(s)].add(int(t))
    keys = sorted(positive)
    sources, inverse = np.unique([s for s, _ in keys], return_inverse=True)
    walks = (
        co_views[sources] @ sparse.diags(1 / np.maximum(buys.sum(axis=1).A1, 1)) @ buys
    )
    pools = [np.flatnonzero(categories == c) for c in range(nc)]
    rows = []
    for i, (src, cat) in enumerate(keys):
        excluded = blocked[src] | {src}
        assert not positive[src, cat].intersection(excluded)
        ids = np.array([t for t in pools[cat] if t not in excluded])
        pop = standardize(np.log1p(popularity[ids]))
        signals = [
            by_category_buy[categories[src], ids],
            by_category_view[categories[src], ids],
            walks[inverse[i], ids],
        ]
        context = sum(standardize(np.log1p(x.toarray().ravel())) for x in signals) / 3
        rows.append((ids, positive[src, cat], pop, context))
    return np.array(keys), rows


@torch.inference_mode()
def measure(model, keys, rows, mix):
    n_items = len(model.encoder.categories)
    candidates = torch.cat(
        [
            model.candidate(torch.arange(i, min(i + 512, n_items)))
            for i in range(0, n_items, 512)
        ]
    ).numpy()
    queries = torch.cat(
        [
            model.query(*torch.from_numpy(keys[i : i + 512].T))
            for i in range(0, len(keys), 512)
        ]
    ).numpy()
    values = np.empty((len(keys), len(NAMES), 2))
    for i, (ids, relevant, pop, context) in enumerate(rows):
        neural = standardize(
            np.einsum("ij,j->i", candidates[ids], queries[i]).astype(np.float64)
        )
        scores = np.column_stack([neural, pop, context]) @ mix.T
        for j in range(len(NAMES)):
            top = ids[np.lexsort((ids, -scores[:, j]))[:10]]
            values[i, j] = rank_metrics(top, relevant)
    return values


def weights(pair):
    neural, context_share = pair
    return [neural, (1 - neural) * (1 - context_share), (1 - neural) * context_share]


def evaluate(data, settings, key, checkpoints, output):
    spec = settings[key]
    manifest = json.loads((data / "manifest.json").read_text())
    benchmark = data / "benchmark.npz"
    assert digest(benchmark) == spec["benchmark_sha256"] == manifest["benchmark_sha256"]
    with np.load(benchmark, allow_pickle=False) as arrays:
        train, valid, test = [
            arrays[k + "_buy"] for k in ("train", "validation", "test")
        ]
        cats, tokens, views = [
            arrays[k] for k in ("categories", "tokens", "train_view")
        ]
    check_splits(train, valid, test, len(cats))
    mask, rule = prior_period_mask(manifest["dataset"], train, valid)
    visible = density_subset(train, spec["fraction"], spec["mask_seed"])
    keys, rows = make_queries(cats, visible, views, mask, test)
    mix = np.array(
        [[0, 1, 0], [1, 0, 0], weights(spec["prior"]), weights(spec["hybrid"])]
    )
    all_values = []
    checkpoint_hashes = []
    for seed, checkpoint in zip(spec["seeds"], checkpoints, strict=True):
        model, cfg, subset = load_checkpoint(
            checkpoint, manifest, tokens, cats, train, "cpu"
        )
        assert cfg["seed"] == seed and cfg["buy_fraction"] == spec["fraction"]
        assert cfg["mask_seed"] == spec["mask_seed"] and np.array_equal(subset, visible)
        assert all(cfg[k] == v for k, v in spec["training"].items())
        all_values.append(measure(model, keys, rows, mix))
        checkpoint_hashes.append(digest(checkpoint))
    values = np.stack(all_values)
    assert (
        np.isfinite(values).all()
        and (values >= 0).all()
        and (values <= 1 + 1e-10).all()
    )
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "per_query.npz",
        keys=keys,
        values=values,
        methods=NAMES,
        seeds=spec["seeds"],
    )
    (output / "scores.json").write_text(
        json.dumps(
            dict(
                metrics=["ndcg10", "recall10"],
                mask=rule,
                checkpoints=checkpoint_hashes,
                queries=len(keys),
                sources=len(np.unique(keys[:, 0])),
                scores=dict(zip(NAMES, values.mean(axis=(0, 1)).tolist(), strict=True)),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "settings", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--checkpoints", nargs=3, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    evaluate(
        args.data,
        json.loads(args.settings.read_text()),
        args.key,
        args.checkpoints,
        args.output,
    )
