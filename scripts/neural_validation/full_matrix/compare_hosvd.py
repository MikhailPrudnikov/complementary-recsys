"""Draft paired ablation of VIEW in the repository's rank-32 HOSVD."""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from eval_locked import check_splits, prior_period_mask
from recsys import controlled_factors
from recsys.train import digest


ROOT = Path(__file__).resolve().parents[3]
SEEDS = (42, 43, 44)
FRACTIONS = (0.25, 0.5, 1.0)
METRICS = ['ndcg10', 'recall10', 'hit_rate10']
KEYS = ['source', 'category']
BOOTSTRAP_DRAWS = 4000


def expected_fingerprint(dataset):
    with (ROOT / 'docs/results/controlled-buy-view/runs.csv').open() as stream:
        hashes = {row['benchmark_sha256'] for row in csv.DictReader(stream)
                  if row['dataset'] == dataset}
    if len(hashes) != 1:
        raise ValueError(f'Expected one published benchmark for {dataset}: {hashes}')
    return hashes.pop()


def paired_interval(frame):
    # Average within each query across the fixed seeds before resampling source items.
    per_source = frame.groupby('source')[METRICS].sum().to_numpy()
    counts = frame.groupby('source').size().to_numpy()
    rng = np.random.default_rng(20261212)
    estimates = []
    for _ in range(BOOTSTRAP_DRAWS):
        selected = rng.integers(len(counts), size=len(counts))
        estimates.append(per_source[selected].sum(axis=0) / counts[selected].sum())
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0)
    return zip(METRICS, frame[METRICS].mean(), bounds[0], bounds[1])


def compare(data, manifest, mask, spec, output):
    runs = []
    summaries = []
    for fraction in FRACTIONS:
        deltas = []
        for seed in SEEDS:
            args = SimpleNamespace(fraction=fraction, mask_seed=1729, seed=seed, device='cpu')
            evaluated = []
            buy_hashes = []
            for label, inputs in (('buy', {**data, 'train_view': data['train_view'][:0]}),
                                  ('buy_view', data)):
                model, stats = controlled_factors.fit(inputs, manifest, spec, args, personal=False)
                metrics, rows = controlled_factors.evaluate(model, data, mask)
                buy_hashes.append(stats['visible_buy_edges_sha256'])
                runs.append(dict(fraction=fraction, seed=seed, mode=label,
                                 view_edges=len(inputs['train_view']), **stats, **metrics))
                evaluated.append(pd.DataFrame(rows).set_index(KEYS, verify_integrity=True)[METRICS])
            buy, buy_view = evaluated
            if len(set(buy_hashes)) != 1 or not buy.index.equals(buy_view.index):
                raise ValueError('HOSVD arms have different BUY inputs or test queries')
            deltas.append(buy_view.subtract(buy))
            pd.DataFrame(runs).drop(columns='sampling').to_csv(output / 'runs.csv', index=False)
        paired = pd.concat(deltas, keys=SEEDS, names=['seed']).reset_index()
        paired.to_csv(output / f'paired_queries_{int(fraction * 100)}.csv.gz', index=False)
        by_query = paired.groupby(KEYS)[METRICS].mean().reset_index()
        for metric, delta, low, high in paired_interval(by_query):
            recent = pd.DataFrame(runs).query('fraction == @fraction')
            means = recent.groupby('mode')[metric].mean()
            summaries.append(dict(fraction=fraction, metric=metric, queries=len(by_query),
                                  sources=by_query.source.nunique(), buy=means['buy'],
                                  buy_view=means['buy_view'], delta=delta, ci_low=low, ci_high=high))
        pd.DataFrame(summaries).to_csv(output / 'paired_summary.csv', index=False)
        print(f'{manifest["dataset"]} | BUY {fraction:.0%} | {len(by_query)} queries', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['amazon', 'electronics', 'retailrocket', 'cosmetics'])
    args = parser.parse_args()
    benchmark = ROOT / 'data/controlled' / args.dataset
    manifest = json.loads((benchmark / 'manifest.json').read_text())
    npz = benchmark / 'benchmark.npz'
    expected = (expected_fingerprint(args.dataset) if args.dataset != 'cosmetics'
                else '3dbeb371c8348f87cc82702915d16e76b95c34abef20b60e6bbded95b85fc9bd')
    if not expected == manifest['benchmark_sha256'] == digest(npz):
        raise ValueError(f'{args.dataset} does not match the published benchmark')
    with np.load(npz, allow_pickle=False) as archive:
        data = dict(archive)
    train, valid, test = (data[key + '_buy'] for key in ('train', 'validation', 'test'))
    check_splits(train, valid, test, len(data['categories']))
    mask, rule = prior_period_mask(manifest['dataset'], train, valid)
    config = json.loads((ROOT / 'configs/amazon_train_only.json').read_text())
    spec = next(model for model in config['models'] if model['model'] == 'hosvd')
    spec = {**spec, 'relation_rank': 2}
    parent = ('hosvd-draft' if args.dataset in ('amazon', 'retailrocket') else 'full-matrix')
    output = ROOT / 'runs' / parent / args.dataset
    output.mkdir(parents=True, exist_ok=True)
    (output / 'protocol.json').write_text(json.dumps(dict(
        dataset=args.dataset, benchmark_sha256=expected, model=spec, seeds=SEEDS,
        buy_fractions=FRACTIONS, mask_seed=1729, candidate_mask=rule,
        primary_metric='ndcg10', primary_fraction=0.25, bootstrap_draws=BOOTSTRAP_DRAWS,
        bootstrap_unit='source item', confidence_interval='unadjusted percentile, fixed SVD seeds',
        view_control='empty VIEW matrix vs all train VIEW; both score reconstructed BUY',
    ), indent=2) + '\n')
    compare(data, manifest, mask, spec, output)


if __name__ == '__main__':
    main()
