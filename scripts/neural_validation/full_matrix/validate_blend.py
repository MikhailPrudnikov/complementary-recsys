"""Select Catalog-only and Hybrid mixture weights on validation, score frozen test."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from eval_hybrid import make_queries, measure, weights
from eval_locked import check_splits, load_checkpoint, prior_period_mask
from recsys.train import digest


ROOT = Path(__file__).resolve().parents[3]
SEEDS = (42, 43, 44)
FRACTIONS = (1.0, 0.5, 0.25)
CATALOG = [(0.0, x) for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
HYBRID = [(n, x) for n in (0.25, 0.55, 0.75, 0.9)
          for x in (0.0, 0.25, 0.5, 0.75, 1.0)]


def run(dataset, catalog, backbones, output):
    manifest = json.loads((catalog / 'manifest.json').read_text())
    archive_path = catalog / 'benchmark.npz'
    if digest(archive_path) != manifest['benchmark_sha256']:
        raise ValueError(f'Benchmark mismatch: {catalog}')
    with np.load(archive_path, allow_pickle=False) as archive:
        categories, tokens, train, views, validation, test = (
            archive[key] for key in ('categories', 'tokens', 'train_buy', 'train_view', 'validation_buy', 'test_buy'))
    check_splits(train, validation, test, len(categories))
    test_mask, mask_name = prior_period_mask(manifest['dataset'], train, validation)
    results = []
    spec = {}
    grid = np.asarray([weights(pair) for pair in CATALOG + HYBRID])
    for fraction in FRACTIONS:
        percent = int(fraction * 100)
        models, val_scores = [], []
        visible = None
        for seed in SEEDS:
            checkpoint = backbones / f'{dataset}-retrieval/test-{percent}/seed-{seed}/mixed/train/last.pt'
            model, config, current = load_checkpoint(checkpoint, manifest, tokens, categories, train, 'cpu')
            if config['seed'] != seed or config['buy_fraction'] != fraction or config['mask_seed'] != 1729:
                raise ValueError(f'Unexpected checkpoint settings: {checkpoint}')
            if visible is None:
                visible = current
                val_keys, val_rows = make_queries(categories, visible, views, train, validation)
            elif not np.array_equal(visible, current):
                raise ValueError('Visible BUY differs between seeds')
            val_scores.append(measure(model, val_keys, val_rows, grid)[..., 0].mean(axis=0))
            models.append(model)
        means = np.mean(val_scores, axis=0)
        chosen = [int(np.argmax(means[:len(CATALOG)])),
                  int(len(CATALOG) + np.argmax(means[len(CATALOG):]))]
        spec[str(percent)] = {label: dict(weights=grid[i].tolist(), validation_ndcg10=float(means[i]))
                              for label, i in zip(('catalog-only-val', 'hybrid-val'), chosen, strict=True)}
        (output / 'selected_weights.json').write_text(json.dumps(dict(
            dataset=dataset, benchmark_sha256=manifest['benchmark_sha256'], test_mask=mask_name,
            seeds=SEEDS, validation_grid=grid.tolist(), fractions=spec), indent=2) + '\n')
        test_keys, test_rows = make_queries(categories, visible, views, test_mask, test)
        for seed, model in zip(SEEDS, models, strict=True):
            scores = measure(model, test_keys, test_rows, grid[chosen])
            np.savez_compressed(output / f'queries-{percent}-seed-{seed}.npz', keys=test_keys, scores=scores)
            for i, label in enumerate(('catalog-only-val', 'hybrid-val')):
                ndcg, recall = scores[:, i].mean(axis=0)
                results.append(dict(dataset=dataset, model=label, buy_fraction=fraction, seed=seed,
                                    n_queries=len(test_keys), ndcg10=ndcg, recall10=recall,
                                    hit_rate10=(scores[:, i, 1] > 0).mean()))
        with (output / 'test_runs.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        print(dataset, percent, spec[str(percent)], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['amazon', 'electronics', 'retailrocket', 'cosmetics'])
    args = parser.parse_args()
    torch.set_num_threads(4)
    home = ROOT / 'runs/full-matrix'
    output = home / 'blend-validation' / args.dataset
    output.mkdir(exist_ok=True, parents=True)
    run(args.dataset, ROOT / 'data/controlled' / args.dataset, home / 'neural', output)


if __name__ == '__main__':
    main()
