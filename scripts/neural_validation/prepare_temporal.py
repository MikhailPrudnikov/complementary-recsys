"""Build the Cosmetics benchmark and user-aware controls from project time splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recsys.train import digest


def cohort(path, limit):
    # Count distinct multi-product purchase sessions without loading all VIEW rows.
    sessions = []
    for frame in pd.read_csv(path, usecols=["user_id", "group_id", "relation"],
                             dtype=str, chunksize=500_000):
        sessions.append(frame.loc[frame.relation == "buy", ["user_id", "group_id"]].drop_duplicates())
    counts = pd.concat(sessions).drop_duplicates().groupby("user_id").size()
    return counts.sort_values(ascending=False, kind="stable").head(limit).index


def read_pairs(path, users):
    columns = ["user_id", "source_id", "target_id", "relation", "source_category", "target_category"]
    frames = []
    for frame in pd.read_csv(path, usecols=columns, dtype=str, chunksize=300_000):
        if users is not None:
            frame = frame.loc[frame.user_id.isin(users)]
        frames.append(frame.dropna().drop_duplicates())
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def catalog(train, limit):
    ends = [train[[side + "_id", side + "_category"]].set_axis(["item_id", "category"], axis=1)
            for side in ("source", "target")]
    freq = pd.concat(ends).value_counts().rename("count").reset_index()
    items = freq.sort_values(["count", "category"], ascending=[False, True]).drop_duplicates("item_id")
    buys = train.loc[train.relation == "buy"]
    degree = pd.concat([buys.source_id, buys.target_id]).value_counts()
    items = items.assign(degree=items.item_id.map(degree).fillna(0))
    items = items.sort_values(["degree", "item_id"], ascending=[False, True]).head(limit)
    items = items[items.groupby("category").item_id.transform("size") >= 20]
    return items.sort_values("item_id").reset_index(drop=True)


def prepare(split, output, name, limit, max_users):
    train_path = split / "train.csv.gz"
    users = cohort(train_path, max_users) if name == "cosmetics" else None
    train = read_pairs(train_path, users)
    items = catalog(train, limit)
    ids = pd.Series(items.index, index=items.item_id)
    cats = pd.factorize(items.category, sort=True)[0].astype(np.int64)
    user_ids = pd.Index(sorted(train.user_id.unique()))
    arrays = {"categories": cats, "tokens": np.column_stack((cats + 1, cats.max() + 2 + np.arange(len(cats))))}
    counts = {}

    def triples(frame):
        src = ids.reindex(frame.source_id).fillna(-1).to_numpy(dtype=np.int64)
        dst = ids.reindex(frame.target_id).fillna(-1).to_numpy(dtype=np.int64)
        user = user_ids.get_indexer(frame.user_id)
        keep = (src >= 0) & (dst >= 0) & (src != dst)
        a, b = src[keep], dst[keep]
        return np.unique(np.vstack((np.column_stack((a, b, user[keep])),
                                    np.column_stack((b, a, user[keep])))), axis=0)

    views = triples(train[train.relation == "view"])
    arrays["train_view"] = np.unique(views[:, :2], axis=0)
    arrays["user_train_view"] = views
    prior = np.empty(0, dtype=np.int64)
    for phase in ("train", "validation", "test"):
        frame = train if phase == "train" else read_pairs(split / f"{phase}.csv.gz", users)
        edges = triples(frame[frame.relation == "buy"])
        edges = edges[cats[edges[:, 0]] != cats[edges[:, 1]]]
        keys = edges[:, 0] * len(items) + edges[:, 1]
        edges = edges[~np.isin(keys, prior)]
        prior = np.union1d(prior, keys)
        arrays[phase + "_buy"] = np.unique(edges[:, :2], axis=0)
        arrays["user_" + phase + "_buy"] = edges[edges[:, 2] >= 0]
        counts[phase] = {"novel_user_edges": len(edges), "known_user_edges": int((edges[:, 2] >= 0).sum())}
    if not all(len(arrays[k]) for k in ("train_buy", "train_view", "validation_buy", "test_buy")):
        raise ValueError("Empty split after filtering the training catalog")
    output.mkdir(parents=True, exist_ok=False)
    items.to_csv(output / "items.csv.gz", index=False)
    path = output / "benchmark.npz"
    np.savez_compressed(path, **arrays)
    manifest = dict(dataset=name + " with identity", n_items=len(items), n_users=len(user_ids),
                    n_categories=int(cats.max()) + 1, vocab_size=int(arrays["tokens"].max()) + 1,
                    benchmark_sha256=digest(path), counts=counts, split=str(split),
                    max_items=limit, max_users=max_users if users is not None else None,
                    policy="Train-only category mode and BUY degree, minimum 20 items per category. "
                           "Bidirectional pairs, novel cross-category BUY. User controls on known users.")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", choices=["cosmetics", "electronics", "retailrocket"], required=True)
    parser.add_argument("--max-items", type=int, default=20_000)
    parser.add_argument("--max-users", type=int, default=3_000)
    args = parser.parse_args()
    prepare(args.split, args.output, args.dataset, args.max_items, args.max_users)
