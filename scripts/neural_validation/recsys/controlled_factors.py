"""Fit project rankers on the controlled benchmark and its paired batches."""
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from complementary_recsys.data.bundle import TrainingData
from complementary_recsys.evaluation.ranking import RankingEvaluator
from complementary_recsys.experiment import build_model
from complementary_recsys.models.base import Query
from complementary_recsys.models.gradient import GradientRanker, TrainingConfig
from complementary_recsys.models.mig_tf import MIGTF

from .sampling import make_batches, sha
from .train import density_subset, synchronize


def sample_users(triples, pairs, n_items, seed, relation):
    # The temporal exporter sorts triples by (source, target, user).
    keys = triples[:, 0] * n_items + triples[:, 1]
    selected = pairs[..., 0].astype(np.int64) * n_items + pairs[..., 1]
    left = keys.searchsorted(selected)
    right = keys.searchsorted(selected, side="right")
    rng = np.random.default_rng([seed, relation, 1907])
    return triples[rng.integers(left, right), 2]


def batches_for(data, edges, categories, args, relation, personal):
    pairs, negatives, stats = make_batches(
        edges, categories, args.steps, 64, 8, args.seed, relation
    )
    users = np.full(pairs.shape[:2], -1, dtype=np.int64)
    if personal:
        name = "user_train_buy" if relation == 0 else "user_train_view"
        users = sample_users(data[name], pairs, len(categories), args.seed, relation)
        stats["users_sha256"] = sha(users)
    return pairs, negatives, users, stats


def batch_loss(model, batch, step, relation, device):
    pairs, negatives, users, _ = batch
    targets = np.column_stack((pairs[step, :, 1], negatives[step]))
    edges = np.empty((*targets.shape, 4), dtype=np.int64)
    edges[:, :, 0] = pairs[step, :, 0, None]
    edges[:, :, 1] = relation
    edges[:, :, 2] = targets
    edges[:, :, 3] = users[step, :, None]
    logits = model(torch.as_tensor(edges.reshape(-1, 4), device=device)).reshape(targets.shape)
    return 0.5 * (F.softplus(-logits[:, 0]).mean() + F.softplus(logits[:, 1:]).mean())


def fit_stage(model, training, batches, seed):
    model.initialize(training, torch.Generator().manual_seed(seed))
    model.to(model.config.device).train()
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=model.config.learning_rate
    )
    for step in range(len(batches[0][0])):
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(model, batches[0], step, 0, model.config.device)
        if len(batches) == 2:
            loss = loss + model.config.view_weight * batch_loss(
                model, batches[1], step, 1, model.config.device
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    model.eval()


def fit(data, manifest, spec, args, personal):
    categories = data["categories"].astype(np.int64)
    buy = density_subset(data["train_buy"], args.fraction, args.mask_seed)
    views = data["train_view"]
    config = TrainingConfig(seed=args.seed, device=args.device, view_weight=0.3)
    model = build_model(spec, config)
    batches = []
    edges = np.empty((0, 4), dtype=np.int64)
    if isinstance(model, GradientRanker):
        for relation, pairs in enumerate((buy, views)[:model.n_relations]):
            batches.append(batches_for(data, pairs, categories, args, relation, personal))
    else:
        edges = np.full((len(buy) + len(views), 4), -1, dtype=np.int64)
        edges[:, [0, 2]] = np.vstack((buy, views))
        edges[:, 1] = np.arange(len(edges)) >= len(buy)
    training = TrainingData(len(categories), edges, np.empty((0, 2), dtype=np.int64),
                            manifest["n_users"] if personal else 0)
    start = perf_counter()
    if batches:
        seed = args.seed
        if isinstance(model, MIGTF):
            fit_stage(model.euclidean, training, batches, seed)
            model.euclidean.requires_grad_(False)
            seed += 1
        fit_stage(model, training, batches, seed)
        synchronize(args.device)
    else:
        model.fit(training)
    return model, dict(fit_seconds=perf_counter() - start, parameters=model.parameter_count,
                       visible_buy_edges_sha256=sha(buy), sampling=[b[-1] for b in batches])


def visible_users(data, fraction, mask_seed):
    buy = density_subset(data["train_buy"], fraction, mask_seed)
    n = len(data["categories"])
    triples = data["user_train_buy"]
    selected = np.isin(triples[:, 0] * n + triples[:, 1], buy[:, 0] * n + buy[:, 1])
    return np.union1d(triples[selected, 2], data["user_train_view"][:, 2])


def evaluate(model, data, mask, users=None):
    categories = data["categories"]
    seen = defaultdict(set)
    for source, target in mask:
        seen[int(source)].add(int(target))
    targets = defaultdict(set)
    if users is not None:
        test = data["user_test_buy"]
        eligible = test[np.isin(test[:, 2], users)]
        for source, target, user in eligible:
            targets[Query(int(source), int(categories[target]), int(user))].add(int(target))
    else:
        for source, target in data["test_buy"]:
            targets[Query(int(source), int(categories[target]), -1)].add(int(target))
    if not targets:
        raise ValueError("No eligible test queries in this cohort")
    blocked = {(q.source, q.user): seen[q.source] for q in targets}
    evaluator = RankingEvaluator(categories, blocked)
    # Bound candidate memory on large temporal catalogs.
    start = perf_counter()
    rows = []
    queries = list(targets)
    for offset in range(0, len(queries), 512):
        chunk = {q: targets[q] for q in queries[offset:offset + 512]}
        cases = evaluator.build_cases(chunk)
        if len(cases) != len(chunk):
            raise ValueError("A test query was lost to the historical mask")
        _, ranks = evaluator.evaluate(model, cases)
        for case, top, recall, ndcg, hit in ranks:
            rows.append(dict(source=case.query.source, category=case.query.category,
                             user=case.query.user, ndcg10=ndcg, recall10=recall,
                             hit_rate10=hit, top10=top.tolist()))
    metrics = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg10", "recall10", "hit_rate10")}
    metrics.update(n_queries=len(rows), evaluation_seconds=perf_counter() - start)
    if users is not None:
        metrics["eligible_user_edges"] = len(eligible)
    return metrics, rows
