"""Audit archived means and paired intervals without training or product IDs."""

import argparse
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "docs/results/hybrid-ablations"


def records(folder, name):
    with open(folder / name) as stream:
        return list(csv.DictReader(stream))


def check_array(file, rows, fraction, domain, seeds=None):
    with np.load(file, allow_pickle=False) as data:
        names = list(data["variants"])
        scores = data["scores"]
        clusters = data["clusters"]
    assert len(names) == len(set(names)) == (4 if seeds is None else 9)
    assert scores.shape == (3, len(clusters), len(names), 2)
    assert np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))
    by_query = scores.mean(axis=0)
    effect = by_query[:, 0:1, 0] - by_query[:, :, 0]
    counts = np.bincount(clusters)
    assert np.all(counts > 0)
    sums = np.stack([np.bincount(clusters, weights=x) for x in effect.T], axis=1)
    rng = np.random.default_rng(20261214)
    draws = []
    for _ in range(40):
        ids = rng.integers(len(counts), size=(100, len(counts)))
        draws.append(sums[ids].sum(axis=1) / counts[ids].sum(axis=1)[:, None])
    lo, hi = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    for i, name in enumerate(names):
        (r,) = [
            r
            for r in rows
            if int(r["buy"]) == fraction
            and r["variant"] == name
            and r["domain"] == domain
        ]
        expected = [float(r[k]) for k in ("ndcg", "full_minus_variant", "low", "high")]
        np.testing.assert_allclose(
            [by_query[:, i, 0].mean(), effect[:, i].mean(), lo[i], hi[i]],
            expected,
            atol=1e-10,
            rtol=0,
        )
        if seeds is None:
            continue
        assert int(r["queries"]) == len(clusters) and int(r["sources"]) == len(counts)
        assert abs(sum(float(r[k]) for k in ("mixed", "pop", "context")) - 1) < 1e-12
        np.testing.assert_allclose(
            by_query[:, i, 1].mean(), float(r["recall"]), atol=1e-10, rtol=0
        )
        for j in range(3):
            (s,) = [
                s
                for s in seeds
                if int(s["buy"]) == fraction
                and s["variant"] == name
                and int(s["seed"]) == 42 + j
                and s["domain"] == domain
            ]
            ndcg, recall = scores[j, :, i].mean(0)
            hit = (scores[j, :, i, 1] > 0).mean()
            np.testing.assert_allclose(
                [ndcg, recall, hit],
                [float(s[k]) for k in ("ndcg", "recall", "hit")],
                rtol=0,
                atol=1e-10,
            )
    return clusters, scores[:, :, 0, :]


def verify(folder):
    for domain in ("amazon", "electronics", "retailrocket"):
        path = folder / domain
        rows = records(path, "summary.csv")
        seeds = records(path, "seeds.csv")
        controls = records(path, "view-paths.csv")
        assert (len(rows), len(seeds), len(controls)) == (27, 81, 12)
        for f in (100, 50, 25):
            main = check_array(path / f"paired-{f}.npz", rows, f, domain, seeds)
            control = check_array(path / f"view-{f}.npz", controls, f, domain)
            np.testing.assert_array_equal(main[0], control[0])
            np.testing.assert_allclose(main[1], control[1], atol=1e-12, rtol=0)
        old = records(ROOT / "docs/results/full-matrix/blend" / domain, "test_runs.csv")
        checks = records(path, "checks.csv")
        assert len(checks) == len(old) == 18
        for r in old:

            def match(x, r=r):
                return (
                    x["variant"] == r["model"]
                    and x["seed"] == r["seed"]
                    and int(x["buy"]) == round(100 * float(r["buy_fraction"]))
                )

            (new,) = filter(match, seeds)
            (diff,) = filter(match, checks)
            for key, prior in [
                ("ndcg", "ndcg10"),
                ("recall", "recall10"),
                ("hit", "hit_rate10"),
            ]:
                np.testing.assert_allclose(
                    float(new[key]) - float(r[prior]),
                    float(diff[key + "_delta"]),
                    rtol=0,
                    atol=1e-10,
                )
    print(
        "Verified 81 component rows, 36 VIEW rows, 243 seed rows and 54 baseline comparisons."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=RESULTS)
    verify(parser.parse_args().folder)
