"""Train category-conditioned retrieval towers on cross-fitted graph neighborhoods."""

import numpy as np
import torch
from scipy import sparse
from torch import nn
from torch.nn import functional as F


def cards(cats, tokens):
    rng = np.random.default_rng(11621)

    def codes(n, d):
        return rng.choice(np.array([-1, 1], np.float32), size=(n, d))

    category = codes(int(cats.max()) + 1, 32)
    token = codes(int(tokens.max()) + 1, 32)
    token[0] = 0
    content = token[tokens].sum(axis=1) / np.sqrt(
        np.maximum((tokens != 0).sum(axis=1, keepdims=True), 1)
    )
    return np.column_stack((category[cats], content, codes(len(cats), 16))).astype(
        np.float32
    ), category


def aggregate(edges, x):
    # Incoming graph: each item receives category, content and identity messages from its neighbors.
    n = len(x)
    g = sparse.csr_matrix(
        (np.ones(len(edges), np.float32), (edges[:, 1], edges[:, 0])), shape=(n, n)
    )
    sums = g @ x
    sums /= np.sqrt(np.maximum(g.sum(axis=1).A, 1.0))
    return (np.sign(sums) * np.log1p(abs(sums))).astype(np.float32)


class GraphInputs:
    def __init__(self, dataset, device):
        self.device = device
        self.visible = dataset.visible
        self.cat = dataset.categories
        self.pool = dataset.pool
        self.count = dataset.count
        self.start = dataset.start
        self.n = len(self.cat)
        card, category = cards(self.cat, dataset.tokens)
        self.forbidden = np.unique(self.visible[:, 0] * self.n + self.visible[:, 1])
        packed = np.min(self.visible, axis=1) * self.n + np.max(self.visible, axis=1)
        unique, inv = np.unique(packed, return_inverse=True)
        assignment = np.random.default_rng(1907).permutation(len(unique)) % 5
        self.fold = assignment[inv]
        self.groups = [np.flatnonzero(self.fold == i) for i in range(5)]
        self.category = self.tensor(category)
        self.card = self.tensor(card)
        self.views = self.tensor(aggregate(dataset.views, card))
        self.buys = []
        for i in range(6):
            edges = self.visible[self.fold != i]
            if i < 5:
                assert not np.intersect1d(
                    packed[self.fold != i], packed[self.fold == i]
                ).size
            self.buys.append(self.tensor(aggregate(edges, card)))

    def tensor(self, values):
        return torch.as_tensor(values, device=self.device)

    def inputs(self, fold):
        return torch.cat([self.card, self.views, self.buys[fold]], dim=1)

    def negatives(self, rng, sources, cats):
        shape = (len(sources), 32)
        ids = self.pool[
            self.start[cats, None]
            + (rng.random(shape) * self.count[cats, None]).astype(int)
        ]
        # If a dense query has few valid negatives, mask collisions rather than resampling it indefinitely.
        block = (ids == sources[:, None]) | np.isin(
            sources[:, None] * self.n + ids, self.forbidden, kind="sort"
        )
        return ids, block


class Towers(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Sequential(
            nn.Linear(width + 32, 72), nn.GELU(), nn.Linear(72, 32)
        )
        self.candidate = nn.Sequential(
            nn.Linear(width, 72), nn.GELU(), nn.Linear(72, 32)
        )


def fit_graph(dataset, device, seed, steps):
    data = GraphInputs(dataset, device)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    inputs = [data.inputs(i) for i in range(6)]
    model = Towers(inputs[-1].shape[1]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    for _ in range(steps):
        f = int(rng.integers(5))
        pairs = data.visible[rng.choice(data.groups[f], 192)]
        s, t = pairs.T
        c = data.cat[t]
        neg, blocked = data.negatives(rng, s, c)
        ids = data.tensor(np.column_stack((t, neg)))
        x = inputs[f]
        query = model.query(
            torch.cat([x[data.tensor(s)], data.category[data.tensor(c)]], dim=1)
        )
        cand = model.candidate(x[ids])
        logits = torch.einsum("bd,bnd->bn", query, cand) / np.sqrt(32.0)
        mask = data.tensor(np.column_stack((np.zeros(len(s), bool), blocked)))
        loss = -F.log_softmax(logits.masked_fill(mask, -1e6), dim=1)[:, 0].mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optim.step()
    with torch.inference_mode():
        x = inputs[-1]
        cand = torch.cat([model.candidate(v) for v in x.split(4096)])
        src, cat = data.tensor(dataset.keys).T
        queries = model.query(torch.cat([x[src], data.category[cat]], dim=1))
    return dataset.rank(queries, cand)
