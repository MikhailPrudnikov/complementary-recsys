"""Run a resumable comparison on fixed controlled catalogs."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import eval_locked
from eval_hybrid import make_queries, measure
from graph_tower import fit_graph
from recsys import controlled, controlled_factors
from recsys.sampling import sha
from recsys.train import digest
from replay_followup import Dataset
from tower_adapter import fit_adapter


DATASETS = ("amazon", "electronics", "retailrocket", "cosmetics")
NEURAL = ("buy", "mixed", "shared", "pretrain", "transformer")
FOLLOWUP = ("graph-tower", "adapter", "hybrid")
CONTROLS = {
    "double-buy": ("buy", ["--schedule", "double-buy"]),
    "alternating": ("mixed", ["--schedule", "alternating"]),
    "same-category": ("mixed", ["--view-scope", "same-category"]),
    "cross-category": ("mixed", ["--view-scope", "cross-category"]),
    "shuffled": ("mixed", ["--shuffle-view", "--graph-seed", "38917"]),
}


def factors():
    config = json.loads((ROOT / "configs/amazon_train_only.json").read_text())
    specs = {"popular": {"name": "MostPopular", "model": "most_popular"}}
    for spec in config["models"]:
        kind = spec["model"]
        if kind == "two_tower":
            continue
        if kind == "graph_paths":
            key = "graph-mixed" if spec["view_weight"] else "graph-buy"
        else:
            key = kind if spec.get("use_views", True) else kind + "-buy"
        specs[key] = spec
    specs["mig_tf-buy"] = dict(specs["mig_tf"], use_views=False, name="MIG-TF buy-only")
    return specs


FACTORS = factors()
PERSONAL = {"tucker3d": dict(name="Tucker 3D", model="tucker", training={"rank": 16}),
            "tucker4d": dict(name="Tucker 4D", model="tucker4d", training={"rank": 16})}


def neural_run(args, path):
    model, options = CONTROLS.get(args.model, (args.model, []))
    common = ["--data", str(args.data), "--device", args.device]
    controlled.main(common + ["--model", model, "--steps", str(args.steps),
                              "--buy-fraction", str(args.fraction), "--seed", str(args.seed),
                              "--mask-seed", str(args.mask_seed), "--output", str(path / "train"),
                              *options])
    eval_locked.main(common + ["--checkpoint", str(path / "train/last.pt"),
                               "--output", str(path / "test")])
    test = json.loads((path / "test/test.json").read_text())
    train = json.loads((path / "train/summary.json").read_text())
    return dict(ndcg10=test["ndcg10"], recall10=test["recall10"], hit_rate10=test["hit_rate10"],
                n_queries=test["n_queries"], fit_seconds=train["train_seconds"],
                evaluation_seconds=test["seconds_including_candidate_encoding"],
                parameters=train["trainable_parameters"],
                visible_buy_edges_sha256=test["visible_buy_edges_sha256"])


def factor_run(args, path, manifest):
    personal = args.model in PERSONAL
    spec = (PERSONAL if personal else FACTORS)[args.model]
    with np.load(args.data / "benchmark.npz", allow_pickle=False) as data:
        model, stats = controlled_factors.fit(data, manifest, spec, args, personal)
        train, valid, test = (data[k + "_buy"] for k in ("train", "validation", "test"))
        eval_locked.check_splits(train, valid, test, len(data["categories"]))
        mask, rule = eval_locked.prior_period_mask(manifest["dataset"], train, valid)
        users = controlled_factors.visible_users(data, args.fraction, args.mask_seed) if personal else None
        metrics, rows = controlled_factors.evaluate(model, data, mask, users)
    if personal:
        counts = manifest["counts"]["test"]
        metrics["known_user_coverage"] = metrics["eligible_user_edges"] / counts["novel_user_edges"]
    (path / "test_per_query.json").write_text(json.dumps(rows, separators=(",", ":")))
    (path / "config.json").write_text(json.dumps(dict(spec=spec, mask=rule,
                                                     sampling=stats.pop("sampling")), indent=2))
    return {**stats, **metrics}


def followup_run(args, folder):
    data = Dataset(args.data, args.fraction, False, args.mask_seed)
    start = perf_counter()
    if args.model == "graph-tower":
        values = fit_graph(data, args.device, args.seed, args.steps)
    else:
        checkpoint = folder / "mixed/train/last.pt"
        if args.model == "adapter":
            _, values = fit_adapter(data, checkpoint, args.device, args.seed, args.steps,
                                    True, {"model": "mixed", "steps": args.backbone_steps})
        else:
            model, config, visible = eval_locked.load_checkpoint(
                checkpoint, data.manifest, data.tokens, data.categories, data.train, "cpu"
            )
            expected = {"model": "mixed", "seed": args.seed, "steps": args.backbone_steps,
                        "buy_fraction": args.fraction, "mask_seed": args.mask_seed}
            if (any(config.get(k) != v for k, v in expected.items())
                    or not np.array_equal(visible, data.visible)):
                raise ValueError(f"Incompatible Mixed checkpoint: {checkpoint}")
            with np.load(args.data / "benchmark.npz") as arrays:
                mask, _ = eval_locked.prior_period_mask(data.manifest["dataset"], data.train,
                                                       arrays["validation_buy"])
                keys, rows = make_queries(data.categories, visible, data.views, mask, arrays["test_buy"])
            # Fixed equal weights for all domains. No weight selection on test.
            values = measure(model, keys, rows, np.full((1, 3), 1 / 3))[:, 0]
    return dict(ndcg10=values[:, 0].mean(), recall10=values[:, 1].mean(),
                hit_rate10=(values[:, 1] > 0).mean(), n_queries=len(values),
                followup_seconds=perf_counter() - start, visible_buy_edges_sha256=sha(data.visible))


def run_one(args, folder, manifest):
    dest = folder / args.model
    if dest.exists():
        saved = json.loads((dest / "metrics.json").read_text())
        expected = {"steps": args.steps, "benchmark_sha256": manifest["benchmark_sha256"],
                    "dataset": args.dataset, "model": args.model, "buy_fraction": args.fraction,
                    "seed": args.seed, "mask_seed": args.mask_seed}
        if any(saved.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Incompatible previous run in {dest}")
        return saved
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp)
        if args.model in FACTORS or args.model in PERSONAL:
            metrics = factor_run(args, path, manifest)
        elif args.model in FOLLOWUP:
            metrics = followup_run(args, folder)
        else:
            metrics = neural_run(args, path)
        row = dict(dataset=args.dataset, protocol="personal" if args.model in PERSONAL else "retrieval",
                   model=args.model, buy_fraction=args.fraction, seed=args.seed, steps=args.steps,
                   mask_seed=args.mask_seed, benchmark_sha256=manifest["benchmark_sha256"], **metrics)
        (path / "metrics.json").write_text(json.dumps(row, indent=2, allow_nan=False))
        path.rename(dest)
        print(dest, metrics["ndcg10"], flush=True)
        return row


def study_models(report):
    """Keep archived Graph Tower available outside the final report."""
    followup = ("adapter", "hybrid") if report else FOLLOWUP
    return [*FACTORS, *NEURAL, *followup, *PERSONAL]


def summarize(output, report=False):
    rows = [json.loads(p.read_text()) for p in sorted(output.glob("*/*/*/*/metrics.json"))
            if p.parent.name in {*FACTORS, *NEURAL, *PERSONAL, *FOLLOWUP, *CONTROLS}]
    if report:
        rows = [r for r in rows if r["model"] != "graph-tower"]
    table = pd.DataFrame(rows)
    groups = ["dataset", "protocol", "buy_fraction"]
    for column in ("visible_buy_edges_sha256", "n_queries", "benchmark_sha256"):
        if table.groupby(groups)[column].nunique().max() != 1:
            raise ValueError(f"Inconsistent {column} within a comparison")
    summary = table.groupby(groups + ["model"]).agg(
        runs=("seed", "size"), queries=("n_queries", "first"),
        ndcg_mean=("ndcg10", "mean"), ndcg_std=("ndcg10", "std"),
        recall_mean=("recall10", "mean"), recall_std=("recall10", "std"),
        hit_rate_mean=("hit_rate10", "mean"), hit_rate_std=("hit_rate10", "std"),
        **{key: (key, "median") for key in ("fit_seconds", "evaluation_seconds", "parameters",
                                            "known_user_coverage", "followup_seconds") if key in table}
    )
    table.to_csv(output / "test_runs.csv", index=False)
    summary.to_csv(output / "test_summary.csv")
    comparisons = [
        ("shared", "buy"), ("shared", "mixed"), ("shared", "pretrain"),
        ("tucker", "popular"), ("tucker", "buy"), ("tucker", "shared"),
        ("tucker4d", "tucker3d"), ("mixed", "shuffled"), ("pretrain", "double-buy"),
        *((kind, kind + "-buy") for kind in ("tucker", "complex", "cp", "distmult", "mig_tf")),
    ]
    metrics = ["ndcg10", "recall10", "hit_rate10"]
    paired = []
    indexed = table.set_index(groups + ["seed"])
    for model, reference in comparisons:
        left = indexed.loc[indexed.model == model, metrics]
        right = indexed.loc[indexed.model == reference, metrics]
        delta = (left - right).dropna()
        if not delta.empty:
            paired.append(delta.add_prefix("delta_").assign(model=model, reference=reference))
    if paired:
        pd.concat(paired).reset_index().to_csv(output / "paired_deltas.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/controlled")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--report", action="store_true", help="Run the report models without the archived Graph Tower")
    group.add_argument("--models", nargs="+", choices=[*FACTORS, *NEURAL, *PERSONAL, *FOLLOWUP, *CONTROLS])
    parser.add_argument("--fractions", nargs="+", type=float, choices=[1, .5, .25], default=[1, .5, .25])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--mask-seed", type=int, default=1729)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, help="Override all training budgets for short runs")
    parser.add_argument("--controls", action="store_true", help="Include extra view and schedule controls")
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("Use a positive step count")
    models = list(args.models or study_models(args.report))
    if args.controls:
        models = list(dict.fromkeys([*models, *CONTROLS]))
    if set(models) & {"hybrid", "adapter"}:
        models = ["mixed"] + [m for m in models if m != "mixed"]
    if set(args.datasets) == {"amazon"} and set(models) <= PERSONAL.keys():
        parser.error("Amazon has no user IDs")
    torch.set_num_threads(4)
    for dataset in args.datasets:
        for personal in (False, True):
            selected = [m for m in models if (m in PERSONAL) == personal]
            if not selected or (personal and dataset == "amazon"):
                continue
            catalog = dataset + "-users" if personal and dataset != "cosmetics" else dataset
            data = args.data_root / catalog
            manifest = json.loads((data / "manifest.json").read_text())
            if dataset not in manifest["dataset"].lower() or digest(data / "benchmark.npz") != manifest["benchmark_sha256"]:
                raise ValueError(f"Wrong or modified benchmark in {data}")
            protocol = "personal" if personal else "retrieval"
            base = args.output / f"{dataset}-{protocol}"
            base.mkdir(parents=True, exist_ok=True)
            steps = args.steps or (3000 if dataset == "amazon" else 1200)
            settings = dict(benchmark_sha256=manifest["benchmark_sha256"], steps=steps,
                            mask_seed=args.mask_seed, device=args.device, override_steps=args.steps)
            record = base / "selected_protocol.json"
            if record.exists() and json.loads(record.read_text()) != settings:
                raise ValueError(f"Incompatible run settings in {base}")
            record.write_text(json.dumps(settings, indent=2))
            for fraction in args.fractions:
                for seed in args.seeds:
                    folder = base / f"test-{int(fraction * 100)}" / f"seed-{seed}"
                    for model in selected:
                        budget = steps
                        if args.steps is None and model == "graph-tower":
                            budget = 360 if dataset == "amazon" else 120
                        if args.steps is None and model == "adapter":
                            budget = 350 if dataset == "amazon" else 100
                        job = argparse.Namespace(dataset=dataset, data=data, steps=budget, seed=seed,
                                                 backbone_steps=steps,
                                                 model=model, fraction=fraction, device=args.device,
                                                 mask_seed=args.mask_seed)
                        run_one(job, folder, manifest)
                    summarize(args.output, report=args.report)


if __name__ == "__main__":
    main()
