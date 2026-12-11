"""Listwise adaptation of frozen query and candidate representations."""

import numpy as np
import torch
from eval_locked import load_checkpoint
from recsys.sampling import make_batches
from torch import nn
from torch.nn import functional as F


class Head(nn.Module):
    def __init__(self, dim, n, categories, ids):
        super().__init__()
        self.query_layer = nn.Linear(dim, dim)
        self.candidate_layer = nn.Linear(dim, dim)
        self.category = nn.Embedding(categories, dim)
        nn.init.zeros_(self.category.weight)
        nn.init.zeros_(self.query_layer.weight)
        nn.init.zeros_(self.candidate_layer.weight)
        nn.init.zeros_(self.query_layer.bias)
        nn.init.zeros_(self.candidate_layer.bias)
        # A learned low-dimensional residual in the same vector space, no scalar frequency features.
        self.item = nn.Embedding(n, 16) if ids else None
        if ids:
            nn.init.zeros_(self.item.weight)
            self.projection = nn.Linear(16, dim, bias=False)

    def query(self, q, cat):
        return q + self.query_layer(q) + self.category(cat)

    def candidate(self, c, ids):
        v = c + self.candidate_layer(c)
        if self.item is not None:
            v = v + self.projection(self.item(ids))
        return v


def fit_adapter(data, checkpoint, device, seed, steps, use_item_id, expected_config):
    model, config, visible = load_checkpoint(
        checkpoint, data.manifest, data.tokens, data.categories, data.train, "cpu"
    )
    if (
        seed != config["seed"]
        or any(config[k] != v for k, v in expected_config.items())
        or not np.array_equal(visible, data.visible)
    ):
        raise ValueError("Checkpoint does not match the requested training recipe")
    categories = data.categories
    train_keys = np.column_stack((visible[:, 0], categories[visible[:, 1]]))
    unique, idx = np.unique(
        np.vstack([data.keys, train_keys]), axis=0, return_inverse=True
    )
    with torch.inference_mode():
        c = torch.cat(
            [model.candidate(x) for x in torch.arange(len(categories)).split(1024)]
        )
        q = torch.cat(
            [model.query(x[:, 0], x[:, 1]) for x in torch.as_tensor(unique).split(1024)]
        )
    candidates = c.clone().to(device)
    queries = q.clone().to(device)
    index = unique[:, 0] * len(data.count) + unique[:, 1]
    torch.manual_seed(seed + 510)
    head = Head(c.shape[1], len(c), len(data.count), use_item_id).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0008, weight_decay=0.03)
    batches = make_batches(visible, categories, steps, 96, 24, seed + 510, 0)[:2]
    for pairs, negative in zip(*batches, strict=True):
        ids = torch.as_tensor(np.column_stack([pairs[:, 1], negative]), device=device)
        cat = categories[pairs[:, 1]]
        keys = pairs[:, 0].astype(np.int64) * len(data.count) + cat
        rows = np.searchsorted(index, keys)
        q = head.query(
            queries[torch.as_tensor(rows, device=device)],
            torch.as_tensor(cat, device=device),
        )
        c = head.candidate(candidates[ids], ids)
        logits = 4 * torch.einsum("bd,bnd->bn", q, c)
        loss = -F.log_softmax(logits, dim=1)[:, 0].mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 3.0)
        optimizer.step()
    with torch.inference_mode():
        q = queries[torch.as_tensor(idx[: len(data.keys)], device=device)]
        original = data.rank(q, candidates)
        fit_q = head.query(q, torch.as_tensor(data.keys[:, 1], device=device))
        ids = torch.arange(len(candidates), device=device)
        fit_c = torch.cat([head.candidate(candidates[i], i) for i in ids.split(4096)])
        return original, data.rank(fit_q, fit_c)
