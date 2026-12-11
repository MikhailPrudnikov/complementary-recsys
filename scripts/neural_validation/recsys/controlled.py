"""Train fixed-budget buy/view models with paired, train-only samples."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .train import digest, density_subset, evaluate, synchronize
from .sampling import make_batches, sha, shuffle_graph
from .models import ContentEncoder, PairTransformer, TwoTower


def pair_loss(model, pairs, neg, categories, relation, device):
    batch_size, negatives = neg.shape
    source = torch.as_tensor(pairs[:, 0].copy(), device=device, dtype=torch.long)
    candidates = torch.as_tensor(
        np.column_stack([pairs[:, 1], neg]), device=device, dtype=torch.long
    )
    category = torch.as_tensor(categories[pairs[:, 1]], device=device)
    if isinstance(model, TwoTower):
        q = model.query(source, category, relation)
        c = model.candidate(candidates.reshape(-1), relation).reshape(
            batch_size, negatives + 1, -1
        )
        branch = model.branch(relation)
        logits = (q[:, None, :] * c).sum(-1) * model.log_scale[branch].clamp(
            -2, 4.6
        ).exp() + model.bias[branch]
    else:
        logits = model(
            source[:, None].expand_as(candidates).reshape(-1),
            candidates.reshape(-1),
            category[:, None].expand_as(candidates).reshape(-1),
            relation,
        ).reshape(batch_size, -1)
    # Class-balanced sampled BCE: increasing K does not silently increase negative weight.
    return 0.5 * (F.softplus(-logits[:, 0]).mean() + F.softplus(logits[:, 1:]).mean())


def update_schedule(model, schedule, steps):
    if schedule == "alternating":
        for i in range(steps):
            yield "view_pretrain", i
            yield "buy_finetune", i
    else:
        if schedule == "double-buy":
            phases = ["buy_pass_1", "buy_pass_2"]
        elif model == "pretrain":
            phases = ["view_pretrain", "buy_finetune"]
        else:
            phases = ["train"]
        for phase in phases:
            for i in range(steps):
                yield phase, i


def main():
    parser = argparse.ArgumentParser(
        description="Controlled train-only buy/view comparison"
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model", choices=["buy", "mixed", "shared", "pretrain", "transformer"], required=True
    )
    parser.add_argument(
        "--device", choices=["cpu", "mps", "cuda", "auto"], default="auto"
    )
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--dim", type=int, choices=[128, 256], default=256)
    parser.add_argument(
        "--pretrain-steps", type=int, help="If provided, must match --steps"
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--negatives", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--view-weight", type=float, default=0.3)
    parser.add_argument(
        "--buy-fraction", type=float, choices=[1.0, 0.5, 0.25], default=1.0
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--eval-every",
        type=int,
        help="Accepted for compatibility; evaluate fixed final step",
    )
    parser.add_argument(
        "--patience", type=int, help="Accepted for compatibility; no early stopping"
    )
    parser.add_argument("--validation-queries", type=int, default=0)
    parser.add_argument("--shuffle-view", action="store_true")
    parser.add_argument(
        "--schedule",
        choices=["baseline", "alternating", "double-buy"],
        default="baseline",
    )
    parser.add_argument(
        "--graph-seed", type=int, help="Random seed for the VIEW edge-swap null graph"
    )
    parser.add_argument(
        "--view-scope",
        choices=["all", "same-category", "cross-category"],
        default="all",
    )
    parser.add_argument("--mask-seed", type=int, default=1729)
    args = parser.parse_args()
    if args.mask_seed < 0:
        parser.error("--mask-seed must be nonnegative")
    if args.view_scope != "all" and args.model != "mixed":
        parser.error("Category-stratified views require Mixed")
    if args.shuffle_view != (args.graph_seed is not None):
        parser.error("--shuffle-view and --graph-seed must be supplied together")
    if args.graph_seed is not None and args.graph_seed < 0:
        parser.error("--graph-seed must be nonnegative")
    if args.schedule == "alternating" and args.model != "mixed":
        parser.error("Alternating uses one shared pair of heads (Mixed)")
    if args.schedule == "double-buy" and args.model != "buy":
        parser.error("Double-buy requires Buy-only")
    if args.shuffle_view and args.model != "mixed":
        parser.error("--shuffle-view requires Mixed")
    if min(
        args.steps, args.batch_size, args.negatives
    ) < 1 or args.pretrain_steps not in {None, args.steps}:
        parser.error("Use positive budgets with equal BUY and VIEW batch counts")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    device = args.device
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    manifest = json.loads((args.data / "manifest.json").read_text())
    benchmark = args.data / "benchmark.npz"
    if digest(benchmark) != manifest["benchmark_sha256"]:
        raise ValueError("Benchmark fingerprint mismatch")
    with np.load(benchmark, allow_pickle=False) as data:
        categories = data["categories"].astype(np.int64)
        full_buy = data["train_buy"]
        buy = density_subset(full_buy, args.buy_fraction, args.mask_seed)
        tokens = data["tokens"]
        view = data["train_view"] if args.model != "buy" else None
    vocab_size = manifest["vocab_size"]
    identity = "none"
    if "with identity" in manifest["dataset"]:
        # This catalog is explicitly built from all items seen before the temporal split.
        # The old last token encodes presence in either full BUY or VIEW: discard it.
        first_id = int(tokens[:, :-1].max()) + 1
        tokens[:, -1] = first_id + np.arange(len(tokens))
        vocab_size = first_id + len(tokens)
        identity = "one stable identity per item in fixed train-period catalog"
    b_pairs, b_neg, b_stats = make_batches(
        buy, categories, args.steps, args.batch_size, args.negatives, args.seed, 0
    )
    shuffle_stats = None
    v_stats = None
    unfiltered_view_edges = len(view) if view is not None else 0
    if view is not None:
        if args.view_scope != "all":
            same = categories[view[:, 0]] == categories[view[:, 1]]
            view = view[same if args.view_scope == "same-category" else ~same]
            if not len(view):
                raise ValueError(f"No VIEW edges for scope {args.view_scope}")
        if args.shuffle_view:
            view, shuffle_stats = shuffle_graph(view, categories, args.graph_seed)
        v_pairs, v_neg, v_stats = make_batches(
            view, categories, args.steps, args.batch_size, args.negatives, args.seed, 1
        )
    encoder = ContentEncoder(
        tokens, categories, vocab_size, manifest["n_categories"], args.dim
    )
    if args.model == "transformer":
        model = PairTransformer(encoder, args.dim)
    else:
        model = TwoTower(encoder, args.model == "shared", args.dim)
        # Construct identical initial BUY heads for a common seed, including across head counts.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed + 902)
            model.queries[0].reset_parameters()
            model.candidates[0].reset_parameters()
    model = model.to(device)
    torch.manual_seed(args.seed + 1903)
    if device == "mps":
        torch.mps.manual_seed(args.seed + 1903)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        device=device,
        benchmark_sha256=manifest["benchmark_sha256"],
        dataset=manifest["dataset"],
        torch_version=torch.__version__,
        train_buy=len(buy),
        train_view=len(view) if view is not None else 0,
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        sampling_hashes={"buy": b_stats, "view": v_stats},
        shuffle_audit=shuffle_stats,
        identity_policy=identity,
        catalog_unknown_id_fraction=0.0 if identity != "none" else None,
        tokens_sha256=sha(tokens),
        visible_buy_edges_sha256=sha(buy),
        source_sha256={p.name: digest(p) for p in Path(__file__).parent.glob("*.py")},
        loss="balanced sampled BCE; BUY + lambda VIEW for joint; lambda VIEW before BUY for pretrain",
        sampling="relation-specific visible training edges only; uniform within category with replacement; self and observed directed positives excluded",
        evaluation="macro over fixed category queries; mask self + full train BUY only in evaluation",
        checkpoint="final fixed step; validation unused during fitting",
        phases=["view_pretrain", "buy_finetune"]
        if args.model == "pretrain" or args.schedule == "alternating"
        else ["buy_pass_1", "buy_pass_2"]
        if args.schedule == "double-buy"
        else ["train"],
        optimizer_steps=args.steps
        * (2 if args.model == "pretrain" or args.schedule != "baseline" else 1),
    )
    config["train_view_before_scope"] = unfiltered_view_edges
    config["buy_examples_consumed"] = (
        args.steps * args.batch_size * (2 if args.schedule == "double-buy" else 1)
    )
    config["view_examples_consumed"] = (
        args.steps * args.batch_size if view is not None else 0
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2))
    print("SAMPLES " + json.dumps(config["sampling_hashes"]), flush=True)
    phases = config["phases"]
    training_start = time.perf_counter()
    with (args.output / "history.jsonl").open("w") as log:
        for update, (phase, i) in enumerate(
            update_schedule(args.model, args.schedule, args.steps), 1
        ):
            optimizer.zero_grad(set_to_none=True)
            buy_loss = view_loss = None
            if phase != "view_pretrain":
                buy_loss = pair_loss(model, b_pairs[i], b_neg[i], categories, 0, device)
            if view is not None and phase != "buy_finetune":
                view_loss = pair_loss(
                    model,
                    v_pairs[i],
                    v_neg[i],
                    categories,
                    int(args.model in {"shared", "transformer"}),
                    device,
                )
            loss = (buy_loss if buy_loss is not None else 0) + (
                args.view_weight * view_loss if view_loss is not None else 0
            )
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if i % 50 == 0 or i + 1 == args.steps:
                loss_value = float(loss.detach())
                if not math.isfinite(loss_value) or not math.isfinite(
                    float(norm.detach())
                ):
                    raise FloatingPointError(f"Nonfinite training at step {i + 1}")
                log.write(
                    json.dumps(
                        {
                            "phase": phase,
                            "step": i + 1,
                            "update": update,
                            "loss": loss_value,
                        }
                    )
                    + "\n"
                )
    if update != config["optimizer_steps"]:
        raise RuntimeError("The scheduled optimizer budget was not exhausted")
    synchronize(device)
    train_seconds = time.perf_counter() - training_start
    # Validation labels are first materialised after the fixed checkpoint is trained.
    with np.load(benchmark, allow_pickle=False) as data:
        validation = data["validation_buy"]
    metrics, rows = evaluate(
        model,
        validation,
        categories,
        full_buy,
        device,
        args.validation_queries,
        include_top10=True,
    )
    degree = np.bincount(buy[:, 0], minlength=len(categories))
    for row in rows:
        row["train_buy_degree"] = int(degree[row["source"]])
    if not rows or not all(np.isfinite(metrics[k]) for k in ("ndcg10", "recall10")):
        raise ValueError("Invalid validation metrics")
    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "phase": phases[-1],
            "step": args.steps,
        },
        args.output / "last.pt",
    )
    (args.output / "validation.json").write_text(json.dumps(metrics, indent=2))
    (args.output / "validation_per_query.json").write_text(
        json.dumps(rows, separators=(",", ":"))
    )
    summary = {
        "best_validation_ndcg10": metrics["ndcg10"],
        "train_seconds": train_seconds,
        "total_seconds": time.perf_counter() - start,
        "trainable_parameters": config["trainable_parameters"],
        "test_evaluated": False,
        "optimizer_steps": config["optimizer_steps"],
        "validation_source_no_visible_buy_fraction": float(
            np.mean(degree[np.unique(validation[:, 0])] == 0)
        ),
        "validation_target_no_visible_buy_fraction": float(
            np.mean(degree[np.unique(validation[:, 1])] == 0)
        ),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("DONE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
