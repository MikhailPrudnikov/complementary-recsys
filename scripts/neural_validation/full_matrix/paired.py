"""Estimate paired differences with a cluster bootstrap on matched ranking queries."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / 'runs/full-matrix'
SEEDS = (42, 43, 44)
FRACTIONS = (100, 50, 25)
METRICS = ['ndcg10', 'recall10', 'hit_rate10']


def prediction(folder):
    paths = [folder / 'test_per_query.json', folder / 'test/test_per_query.json']
    return next((path for path in paths if path.is_file()), None)


def by_query(path, keys):
    frame = pd.DataFrame(json.loads(path.read_text()))
    if 'hit_rate10' not in frame:
        frame['hit_rate10'] = frame.recall10.gt(0).astype(float)
    return frame.set_index(keys, verify_integrity=True)[METRICS].sort_index()


def estimate(paths, cluster):
    keys = ['source', 'category'] + (['user'] if cluster == 'user' else [])
    paired = []
    for first, second in paths:
        a, b = by_query(first, keys), by_query(second, keys)
        if not a.index.equals(b.index):
            raise ValueError(f'Query sets do not match: {first} and {second}')
        paired.append(a - b)
    if any(not paired[0].index.equals(frame.index) for frame in paired[1:]):
        raise ValueError('Seeds use different query sets')
    deltas = sum(paired) / len(paired)
    grouped = deltas.groupby(level=cluster)
    sums, counts = grouped.sum().to_numpy(), grouped.size().to_numpy()
    rng = np.random.default_rng(20261212)
    results = []
    for _ in range(4000):
        draw = rng.integers(len(counts), size=len(counts))
        results.append(sums[draw].sum(axis=0) / counts[draw].sum())
    low, high = np.quantile(results, [0.025, 0.975], axis=0)
    return [dict(metric=metric, difference=delta, ci_low=lo, ci_high=hi,
                 queries=len(deltas), clusters=len(counts), bootstrap_unit=cluster)
            for metric, delta, lo, hi in zip(METRICS, deltas.mean(), low, high, strict=True)]


def check(output, folders, dataset, first, second, cluster, fractions=FRACTIONS):
    for percent in fractions:
        paths = [[prediction(folders[0] / f'test-{percent}/seed-{seed}' / first),
                  prediction(folders[1] / f'test-{percent}/seed-{seed}' / second)] for seed in SEEDS]
        if all(left and right for left, right in paths):
            for row in estimate(paths, cluster):
                output.append(dict(dataset=dataset, buy_percent=percent, model=first, reference=second, **row))


def main():
    result = []
    amazon = ROOT / 'runs/amazon-tucker/amazon-retrieval'
    for reference in ('tucker-buy', 'popular', 'buy', 'shared'):
        check(result, (amazon, amazon), 'amazon', 'tucker', reference, 'source')
    for dataset in ('amazon', 'electronics', 'retailrocket', 'cosmetics'):
        folder = HOME / 'factors' / f'{dataset}-retrieval'
        for model in ('cp', 'complex', 'distmult', 'mig_tf', *((['tucker']) if dataset != 'amazon' else [])):
            check(result, (folder, folder), dataset, model, model + '-buy', 'source')
    for size in (3000, 1500):
        dataset = f'cosmetics-{size}'
        for fractions, home in [((100,), ROOT / 'runs'), ((50, 25), HOME)]:
            name = dataset if fractions == (100,) else 'personal-' + dataset
            folder = home / name / 'cosmetics-personal'
            check(result, (folder, folder), dataset, 'tucker4d', 'tucker3d', 'user', fractions)
    for dataset in ('electronics', 'retailrocket'):
        folder = HOME / 'personal-other' / f'{dataset}-personal'
        check(result, (folder, folder), dataset, 'tucker4d', 'tucker3d', 'user')
    if not result:
        raise RuntimeError('No complete matched comparisons')
    path = HOME / 'paired_intervals.csv'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    temporary.replace(path)
    print(len(result), 'paired intervals', flush=True)


if __name__ == '__main__':
    main()
