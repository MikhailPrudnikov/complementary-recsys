"""Reproduce a validation-selected neural retrieval run and its matched popularity baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from eval_locked import check_splits, prior_period_mask
from graph_tower import fit_graph
from recsys.sampling import catalog_tokens
from recsys.train import density_subset, digest, evaluation_queries, rank_metrics
from tower_adapter import fit_adapter

RECIPES = (
    Path(__file__).resolve().parents[2]
    / "docs/results/controlled-buy-view/hybrid_settings.json"
)


class Dataset:
    def __init__(self, path, fraction, window, mask_seed=1729):
        self.manifest = json.loads((path / "manifest.json").read_text())
        archive = path / "benchmark.npz"
        if digest(archive) != self.manifest["benchmark_sha256"]:
            raise ValueError("Benchmark fingerprint mismatch")
        with np.load(archive) as a:
            self.train, self.tokens, self.categories, self.views = [
                a[name] for name in ("train_buy", "tokens", "categories", "train_view")
            ]
            valid = a["validation_buy"]
            if window:
                targets, mask = valid, self.train
                if "test_buy" in a.files:
                    raise ValueError(
                        "Use a catalog prepared with --window-start for a rolling run"
                    )
            else:
                targets = a["test_buy"]
                check_splits(self.train, valid, targets, len(self.categories))
                mask, _ = prior_period_mask(self.manifest["dataset"], self.train, valid)
        self.tokens = catalog_tokens(self.tokens, self.manifest)
        self.categories = self.categories.astype(np.int64)
        self.visible = density_subset(self.train, fraction, mask_seed)
        self.count = np.bincount(self.categories)
        self.start = np.cumsum(self.count) - self.count
        self.pool = np.argsort(self.categories, kind="stable")
        queries = evaluation_queries(targets, self.categories)
        self.keys = np.array([(s, c) for s, c, _ in queries])
        blocked = {}
        for s, t in mask:
            blocked.setdefault(s, set()).add(t)
        self.rows = []
        for s, c, relevant in queries:
            excluded = blocked.get(s, set()) | {s}
            if excluded & relevant:
                raise ValueError("Evaluation target is masked")
            pool = self.pool[self.start[c] : self.start[c] + self.count[c]]
            self.rows.append(
                (np.array([i for i in pool if i not in excluded]), relevant)
            )

    def rank(self, queries, candidates):
        q = queries.detach().cpu().numpy()
        c = candidates.detach().cpu().numpy()
        return np.array(
            [
                rank_metrics(
                    ids[np.lexsort((ids, -np.einsum("ij,j->i", c[ids], v)))[:10]], pos
                )
                for v, (ids, pos) in zip(q, self.rows, strict=True)
            ]
        )

    def popularity(self):
        freq = np.bincount(self.visible[:, 1], minlength=len(self.categories))
        return np.array(
            [
                rank_metrics(ids[np.lexsort((ids, -freq[ids]))[:10]], pos)
                for ids, pos in self.rows
            ]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--method", choices=("adapter", "graph"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--buy-percent", type=int, choices=(25, 50, 100), default=100)
    parser.add_argument(
        "--window", action="store_true", help="Evaluate the next Electronics period"
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Frozen backbone required for --method adapter"
    )
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    if (args.checkpoint is not None) != (args.method == "adapter"):
        parser.error("--checkpoint is required only for an adapter")
    torch.set_num_threads(3)
    data = Dataset(args.data, args.buy_percent / 100, args.window)
    name = data.manifest["dataset"].lower()
    if "electronics" in name:
        domain = "electronics"
    elif "amazon" in name:
        domain = "amazon"
    else:
        parser.error("The frozen recipes cover Amazon and Electronics only")
    if args.window and (domain != "electronics" or args.buy_percent != 100):
        parser.error("Rolling windows use Electronics at full purchase density")
    recipe = json.loads(RECIPES.read_text())[f"{domain}-{args.buy_percent}"]
    if (
        not args.window
        and data.manifest["benchmark_sha256"] != recipe["benchmark_sha256"]
    ):
        raise ValueError("Unexpected fixed test catalog")
    scores = {"popular": data.popularity()}
    if args.method == "graph":
        scores["graph"] = fit_graph(
            data, args.device, args.seed, 360 if domain == "amazon" else 120
        )
    else:
        use_id = domain == "amazon" or args.buy_percent != 25
        scores["backbone"], scores["adapter"] = fit_adapter(
            data,
            args.checkpoint,
            args.device,
            args.seed,
            350 if domain == "amazon" else 100,
            use_id,
            recipe["training"],
        )
    if not all(np.isfinite(v).all() for v in scores.values()):
        raise ValueError("Nonfinite ranking metric")
    print(
        json.dumps(
            {
                "seed": args.seed,
                "queries": len(data.keys),
                "metrics": ["ndcg10", "recall10"],
                "scores": {k: v.mean(axis=0).tolist() for k, v in scores.items()},
            }
        )
    )


if __name__ == "__main__":
    main()
