"""Category-conditioned temporal retrieval benchmark for Retailrocket."""

from pathlib import Path
from itertools import combinations
from collections import defaultdict
import hashlib
import json
import argparse
import zipfile

import numpy as np
import pandas as pd

SOURCE = "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc(ms):
    return pd.to_datetime(ms, unit="ms", utc=True).isoformat()


def snapshot(before, observed, properties):
    """Streaming filter, stable tie handling across original files; earlier data only."""
    chunks = []
    observed_set = set(observed)
    for path in properties:
        compression = "zip" if zipfile.is_zipfile(path) else "infer"
        for block in pd.read_csv(
            path,
            compression=compression,
            chunksize=500_000,
            dtype={"property": "string", "value": "string"},
        ):
            block = block[
                (block.timestamp < before)
                & block.property.isin(["categoryid", "available"])
                & block.itemid.isin(observed_set)
            ]
            if len(block):
                chunks.append(
                    block.sort_values("timestamp", kind="stable").drop_duplicates(
                        ["itemid", "property"], keep="last"
                    )
                )
    selected = pd.concat(chunks).sort_values("timestamp", kind="stable")
    selected = selected.drop_duplicates(["itemid", "property"], keep="last")
    result = selected.pivot(index="itemid", columns="property", values="value").dropna(
        subset=["categoryid"]
    )
    assert selected.timestamp.max() < before
    return result, int(selected.timestamp.max())


def directed(keys, n):
    keys = np.asarray(sorted(keys), dtype="int64")
    pairs = np.stack((keys // n, keys % n), axis=1)
    direct = np.concatenate((pairs, pairs[:, ::-1]))
    return direct[np.lexsort((direct[:, 1], direct[:, 0]))]


def links(groups, lookup, category, n, *, views):
    groups = groups.drop_duplicates(["group", "itemid"])
    sizes = groups.groupby("group", sort=False).itemid.transform("size")
    allowed = (sizes >= 2) & ((sizes <= 50) if views else True)
    ids = groups.loc[allowed, ["group", "itemid"]].copy()
    ids["idx"] = ids.itemid.map(lookup)
    ids = ids.dropna(subset=["idx"])
    result = set()
    for points in ids.groupby("group", sort=False).idx:
        indices = sorted(points[1].astype(int).tolist())
        result.update(
            a * n + b
            for a, b in combinations(indices, 2)
            if views or category[a] != category[b]
        )
    return result


def query_audit(edges, category, bought):
    by_key = defaultdict(set)
    for a, b in edges:
        by_key[(int(a), int(category[b]))].add(int(b))
    counts = np.bincount(category)
    degrees = []
    for (a, c), ys in by_key.items():
        excluded = bought[a] | {a}
        assert not ys & excluded
        degrees.append(int(counts[c]) - sum(category[b] == c for b in excluded))
    return {
        "queries": len(by_key),
        "mean_candidates": round(float(np.mean(degrees)), 2),
        "min_candidates": int(min(degrees)),
        "median_candidates": int(np.median(degrees)),
        "max_candidates": int(max(degrees)),
        "unique_sources": len(set(a for a, c in by_key)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument(
        "--properties", type=Path, nargs=2, required=True, metavar=("PART1", "PART2")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Choose an empty output directory")
    raw = args.properties
    e = pd.read_csv(
        args.events,
        compression="zip" if zipfile.is_zipfile(args.events) else "infer",
        dtype={"event": "category"},
    ).drop_duplicates()
    e = e.dropna(subset=["timestamp", "itemid", "visitorid"]).sort_values(
        ["visitorid", "timestamp"], kind="stable"
    )
    e["session"] = (
        e.visitorid.ne(e.visitorid.shift()) | e.timestamp.diff().gt(30 * 60 * 1000)
    ).cumsum()
    ordered = np.sort(e.timestamp.to_numpy())
    c1, c2 = [int(ordered[int(len(ordered) * v)]) for v in (0.8, 0.9)]
    e["period"] = (e.timestamp >= c1).astype("int8") + (e.timestamp >= c2).astype(
        "int8"
    )
    tr = e.loc[e.period == 0]
    observed = tr.itemid.unique()
    items, last_prop = snapshot(c1, observed, raw)
    items["categoryid"] = items.categoryid.astype(int)
    items = (
        items[items.categoryid.map(items.categoryid.value_counts()) >= 20]
        .sort_index()
        .reset_index()
    )
    lookup = dict(zip(items.itemid, items.index))
    category, names = pd.factorize(items.categoryid, sort=True)
    n = len(items)
    arr = {
        "categories": category.astype("int64"),
        "holdout": np.empty((0, 2), dtype="int64"),
    }
    view = e[e.event == "view"].copy()
    # Discard full sessions crossing a cutoff using all event types.
    sessions = e.groupby("session").period.agg(["min", "max"])
    train_sessions = sessions.index[sessions["max"] == 0]
    train_view = links(
        view.loc[view.session.isin(train_sessions)].rename(
            columns={"session": "group"}
        ),
        lookup,
        category,
        n,
        views=True,
    )
    arr["train_view"] = directed(train_view, n)
    purchases = e[(e.event == "transaction") & e.transactionid.notna()].copy()
    purchases["group"] = purchases.groupby(["visitorid", "transactionid"]).ngroup()
    boundaries = purchases.groupby("group").period.agg(["min", "max"])
    purchases = purchases[
        purchases.group.isin(boundaries.index[boundaries["min"] == boundaries["max"]])
    ]
    seen = set()
    stats = {}
    split_keys = {}
    for period, label in enumerate(("train", "validation", "test")):
        keys = links(
            purchases[purchases.period == period], lookup, category, n, views=False
        )
        novel = keys - seen
        stats[label] = {
            "observed_unordered_buy": len(keys),
            "dropped_prior_buy": len(keys & seen),
            "novel_buys_previously_viewed_in_train": len(novel & train_view),
            "retained_unordered_buy": len(novel),
        }
        seen |= keys
        split_keys[label] = novel
        arr[label + "_buy"] = directed(novel, n)
    assert all(
        not split_keys[a] & split_keys[b] for a, b in combinations(split_keys, 2)
    )
    assert all(
        len(arr[k]) for k in ("train_view", "train_buy", "validation_buy", "test_buy")
    )
    # All catalog items were observed before the cutoff. The ID column is independent
    # of the BUY fraction, VIEW exposure and held-out labels for every model.
    warm = np.zeros(n, dtype=bool)
    warm[arr["train_view"].ravel()] = True
    warm[arr["train_buy"].ravel()] = True
    avail_values = sorted(set(items.available.dropna()))
    avail_map = {value: 2 + i for i, value in enumerate(avail_values)}
    availability = (
        items.available.map(avail_map, na_action="ignore")
        .fillna(1)
        .astype("int64")
        .to_numpy()
    )
    category_tokens = category + 2 + len(avail_values)
    first_id = int(category_tokens.max()) + 1
    arr["tokens"] = np.column_stack(
        (category_tokens, availability, first_id + np.arange(n, dtype="int64"))
    )
    assert all(k not in arr for k in ("validation_view", "test_view"))
    for relation in ("train_view", "train_buy", "validation_buy", "test_buy"):
        edges = arr[relation]
        assert (
            edges.min() >= 0 and edges.max() < n and np.all(edges[:, 0] != edges[:, 1])
        )
    blocked = defaultdict(set)
    for a, b in arr["train_buy"]:
        blocked[int(a)].add(int(b))
    qa = {
        p: query_audit(arr[p + "_buy"], category, blocked)
        for p in ("validation", "test")
    }
    for source, target in arr["validation_buy"]:
        blocked[int(source)].add(int(target))
    qa["test"] = query_audit(arr["test_buy"], category, blocked)
    np.savez_compressed(output / "benchmark.npz", **arr)
    items.rename(columns={"itemid": "item_id", "categoryid": "category"}).to_csv(
        output / "items.csv.gz", index=False
    )
    m = {
        "dataset": "Retailrocket with identity",
        "source": SOURCE,
        "cutoffs": [utc(c1), utc(c2)],
        "max_feature_timestamp": utc(last_prop),
        "source_hashes": {p.name: sha(p) for p in [args.events, *raw]},
        "n_items": n,
        "n_categories": len(names),
        "vocab_size": first_id + n,
        "category_names": list(map(str, names)),
        "observation": {
            "train_observed_items": len(observed),
            "identity_items": n,
            "items_with_train_edge": int(warm.sum()),
            "events_after_dedup": len(e),
            "excluded_cross_boundary_sessions": int(
                (sessions["min"] != sessions["max"]).sum()
            ),
            "excluded_cross_boundary_transactions": int(
                (boundaries["min"] != boundaries["max"]).sum()
            ),
        },
        "feature_ablation": "A stable ID for every train-observed catalog item; last token, identical across models, independent of BUY fraction and VIEW exposure. Other inputs are train-period category and the last known availability flag.",
        "policy": "Global 80/90% timestamp cutoffs, frozen train catalog and properties. Minimum 20 items per train category. Pair distinct items within a transaction for cross-category BUY, within a 30-min session of at most 50 unique viewed products for VIEW. Novel evaluation BUY pairs exclude previously purchased pairs; previously viewed pairs remain. Both directions of each pair stay together. No future negatives mask.",
        "counts": {
            k: len(v) for k, v in arr.items() if k not in ("tokens", "categories")
        },
        "split_diagnostics": stats,
        "query_audit": qa,
        "benchmark_sha256": sha(output / "benchmark.npz"),
    }
    (output / "manifest.json").write_text(
        json.dumps(m, indent=2, ensure_ascii=False) + "\n"
    )
    print(
        json.dumps(
            {
                k: m[k]
                for k in (
                    "n_items",
                    "n_categories",
                    "counts",
                    "split_diagnostics",
                    "query_audit",
                    "benchmark_sha256",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
