"""Train-only sampling for fixed, paired buy/view experiments."""

from collections import defaultdict
import hashlib

import numpy as np


def catalog_tokens(tokens, manifest):
    """Use one ID per catalog item, independent of hidden BUY and VIEW edges."""
    if "with identity" not in manifest["dataset"]:
        return tokens
    result = tokens.copy()
    result[:, -1] = int(tokens[:, :-1].max()) + 1 + np.arange(len(tokens))
    return result


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def make_batches(edges, categories, steps, batch_size, negatives, seed, relation):
    """Sample positive rows uniformly; negatives uniformly with replacement within category."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, relation, 9083]))
    cards = np.bincount(categories)
    pool = np.argsort(categories, kind="stable")
    starts = np.cumsum(cards) - cards
    n_items = len(categories)
    n_cat = len(cards)
    src, dst = edges.T
    group = src * n_cat + categories[dst]
    unique_group, counts = np.unique(group, return_counts=True)
    blocked = np.unique(src * n_items + dst)
    if len(blocked) != len(edges) or np.any(src == dst):
        raise ValueError("Expected distinct directed, non-self positive edges")
    available = (
        cards[categories[dst]]
        - counts[np.searchsorted(unique_group, group)]
        - (categories[src] == categories[dst])
    )
    eligible = np.flatnonzero(available > 0)
    if not len(eligible):
        raise ValueError("No edges admit a category-matched negative")
    pairs = edges[rng.choice(eligible, size=(steps, batch_size))].astype(np.int32)
    result = np.empty((steps, batch_size, negatives), dtype=np.int32)

    # Bound transient memory; use exact membership against sorted positive keys.
    def forbidden(keys):
        pos = np.searchsorted(blocked, keys)
        return (pos < len(blocked)) & (
            blocked[np.minimum(pos, len(blocked) - 1)] == keys
        )

    for i in range(0, steps, 32):
        chunk = pairs[i : i + 32]
        sources = (
            np.broadcast_to(chunk[:, :, 0, None], (*chunk.shape[:2], negatives))
            .ravel()
            .astype(np.int64)
        )
        cats = np.broadcast_to(
            categories[chunk[:, :, 1, None]], (*chunk.shape[:2], negatives)
        ).ravel()
        draw = np.empty(len(cats), dtype=np.int64)
        pending = np.arange(len(cats))
        while len(pending):
            c = cats[pending]
            t = pool[starts[c] + rng.integers(cards[c])]
            s = sources[pending]
            draw[pending] = t
            pending = pending[(s == t) | forbidden(s * n_items + t)]
        result[i : i + len(chunk)] = draw.reshape((*chunk.shape[:2], negatives))
    fingerprints = {
        "pairs_sha256": sha(pairs),
        "negatives_sha256": sha(result),
        "edge_sha256": sha(edges),
        "eligible_positive_edges": len(eligible),
        "n_positive_examples": int(steps * batch_size),
        "n_negative_examples": int(result.size),
    }
    return pairs, result, fingerprints


def shuffle_graph(edges, categories, seed=38917):
    """Within a category pair, swap target endpoints without self-loops or duplicate edges."""
    rng = np.random.default_rng(seed)
    n_items = len(categories)
    n_cat = int(max(categories)) + 1
    code = edges[:, 0] * n_items + edges[:, 1]
    reverse = edges[:, 1] * n_items + edges[:, 0]
    symmetric = np.array_equal(np.sort(code), np.sort(reverse))
    if symmetric:
        a, b = edges.T
        selected = (categories[a] < categories[b]) | (
            (categories[a] == categories[b]) & (a < b)
        )
        edges0 = edges[selected]
    else:
        edges0 = edges
    src = edges0[:, 0].copy()
    dst = edges0[:, 1].copy()

    def key(a, b):
        if symmetric and a > b:
            a, b = b, a
        return (a, b)

    known = {key(int(a), int(b)) for a, b in zip(src, dst)}
    groups = defaultdict(list)
    for i, g in enumerate(categories[src] * n_cat + categories[dst]):
        groups[int(g)].append(i)
    swaps = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        indices = np.asarray(indices)
        for _ in range(4):
            perm = rng.permutation(indices)
            for i, j in zip(perm[::2], perm[1::2]):
                a, b, c, d = int(src[i]), int(dst[i]), int(src[j]), int(dst[j])
                if a == c or b == d or a == d or c == b:
                    continue
                new1, new2 = key(a, d), key(c, b)
                if new1 in known or new2 in known or new1 == new2:
                    continue
                known.remove(key(a, b))
                known.remove(key(c, d))
                known.add(new1)
                known.add(new2)
                dst[i], dst[j] = d, b
                swaps += 1
    changed = np.column_stack([src, dst])
    if symmetric:
        changed = np.vstack([changed, changed[:, ::-1]])
    out = changed[np.lexsort((changed[:, 1], changed[:, 0]))].copy()
    out_codes = out[:, 0] * n_items + out[:, 1]
    for j in (0, 1):
        assert np.array_equal(
            np.bincount(out[:, j], minlength=n_items),
            np.bincount(edges[:, j], minlength=n_items),
        )

    def catpair(e):
        return np.bincount(
            categories[e[:, 0]] * n_cat + categories[e[:, 1]], minlength=n_cat * n_cat
        )

    assert np.array_equal(catpair(out), catpair(edges))
    assert len(np.unique(out_codes)) == len(code) and not np.any(out[:, 0] == out[:, 1])
    overlap = len(np.intersect1d(out_codes, code, assume_unique=True))
    reciprocity_before = len(np.intersect1d(code, reverse, assume_unique=True)) / len(
        code
    )
    reciprocity_after = len(
        np.intersect1d(out_codes, out[:, 1] * n_items + out[:, 0], assume_unique=True)
    ) / len(code)
    return out, {
        "reciprocity_before": reciprocity_before,
        "reciprocity_after": reciprocity_after,
        "graph_seed": seed,
        "n_edges": len(code),
        "symmetric": symmetric,
        "successful_swaps": swaps,
        "overlap": overlap,
        "changed_fraction": 1 - overlap / len(code),
        "category_pair_counts_and_both_degrees_preserved": True,
    }
