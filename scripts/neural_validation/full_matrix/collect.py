"""Validate complete seed groups and export the comparison grid with pending cells."""

import csv
import json
from pathlib import Path
from statistics import median, mean, stdev
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / 'runs/full-matrix'
WORKSPACE = HOME
PUBLISHED = ROOT / 'docs/results/controlled-buy-view'
DATASETS = ('amazon', 'electronics', 'retailrocket', 'cosmetics')
FRACTIONS = (1.0, 0.5, 0.25)
SEEDS = (42, 43, 44)
BASE = ('popular', 'buy', 'mixed', 'shared', 'pretrain', 'transformer')
FACTORS = ('tucker', 'tucker-buy', 'hosvd', 'hosvd-buy', 'distmult', 'distmult-buy', 'cp', 'cp-buy',
           'complex', 'complex-buy', 'mig_tf', 'mig_tf-buy', 'graph-buy', 'graph-mixed')
FOLLOWUP = ('graph-tower-fixed', 'adapter-fixed', 'hybrid-equal', 'catalog-only-val', 'hybrid-val')
PREFERRED = {dataset: (ROOT / 'data/controlled' / dataset / 'manifest.json') for dataset in DATASETS}
METRICS = ('ndcg10', 'recall10', 'hit_rate10')
COSTS = ('fit_seconds', 'evaluation_seconds', 'parameters', 'followup_seconds', 'known_user_coverage')


def csv_rows(path):
    if path.exists():
        with path.open() as stream:
            return list(csv.DictReader(stream))
    return []


def merge(target, dataset, model, records, source):
    for record in records:
        seed = int(record['seed'])
        fraction = float(record.get('buy_fraction', record.get('fraction')))
        slot = target.setdefault((dataset, fraction, model), {})
        if seed in slot:
            raise ValueError(f'Duplicate {dataset} {fraction} {model} {seed}')
        data = {field: float(record[field]) for field in METRICS + COSTS if record.get(field) not in (None, '')}
        data['n_queries'] = int(record.get('n_queries', record.get('queries')))
        data['source'] = source
        slot[seed] = data


def load_published(target, hashes):
    for filename in ('runs.csv', 'transformer.csv'):
        for row in csv_rows(PUBLISHED / filename):
            model, dataset = row['model'], row['dataset']
            if (model not in BASE or row['stage'] != 'baseline' or row['schedule'] != 'baseline'
                    or row['view_scope'] != 'all' or row['mask_seed'] != '1729' or row['graph_seed']):
                continue
            if row['benchmark_sha256'] != hashes[dataset]:
                raise ValueError(f'Published benchmark mismatch on {dataset}')
            seed = int(row['seed'])
            expected = SEEDS if model != 'popular' else (0,)
            if seed not in expected:
                continue
            new = dict(row, ndcg10=row['test_ndcg10'], recall10=row['test_recall10'],
                       parameters=row.get('parameters'), fit_seconds=row.get('training_seconds'),
                       evaluation_seconds=row.get('test_seconds'))
            merge(target, dataset, model, [new], 'Published test')


def load_runs(target, folder, hashes, select=lambda row: True, rename=None):
    for path in sorted(folder.glob('*/*/*/*/metrics.json')):
        row = json.loads(path.read_text())
        if not select(row):
            continue
        dataset, model = row['dataset'], row['model']
        if row['benchmark_sha256'] != hashes[dataset] or row['mask_seed'] != 1729:
            raise ValueError(f'Mismatched benchmark or BUY seed: {path}')
        merge(target, dataset, (rename or {}).get(model, model), [row], str(folder.relative_to(ROOT)))


def export(path, groups, expected, ordered_models):
    rows = []
    for dataset in expected:
        for fraction in FRACTIONS:
            for model in ordered_models:
                records = groups.get((dataset, fraction, model), {})
                seeds = (0,) if model == 'popular' and 0 in records else SEEDS
                if not set(records) <= set(seeds):
                    raise ValueError('Unexpected seed')
                queries = {item['n_queries'] for item in records.values()}
                sources = {item['source'] for item in records.values()}
                if len(queries) > 1 or len(sources) > 1:
                    raise ValueError(f'Mismatched query counts or sources for {dataset} {model}')
                row = dict(dataset=dataset, buy_fraction=fraction, model=model, runs=len(records),
                           expected_runs=len(seeds), status='complete' if set(records) == set(seeds) else 'pending',
                           queries=next(iter(queries), ''), source=next(iter(sources), ''))
                if row['status'] == 'complete':
                    for field in METRICS + COSTS:
                        if all(field in info for info in records.values()):
                            values = [info[field] for info in records.values()]
                            if field in METRICS:
                                row[field + '_mean'] = mean(values)
                                row[field + '_sd'] = stdev(values) if len(values) > 1 else 0
                            else:
                                row[field] = median(values)
                rows.append(row)
    column_names = list(dict.fromkeys(key for row in rows for key in row))
    with NamedTemporaryFile(mode='w', newline='', dir=path.parent, delete=False) as stream:
        partial = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=column_names)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)
    return sum(row['status'] == 'complete' for row in rows), len(rows)


def main():
    hashes = {dataset: json.loads(path.read_text())['benchmark_sha256'] for dataset, path in PREFERRED.items()}
    target = {}
    load_published(target, hashes)
    load_runs(target, ROOT / 'runs/amazon-tucker', hashes, lambda row: row['model'] in ('tucker', 'tucker-buy'))
    load_runs(target, HOME / 'factors', hashes)
    names = {'graph-tower': 'graph-tower-fixed', 'adapter': 'adapter-fixed', 'hybrid': 'hybrid-equal'}
    load_runs(target, HOME / 'neural', hashes, lambda row: row['dataset'] == 'cosmetics' or row['model'] in names, names)
    for dataset in DATASETS:
        folder = (ROOT / 'runs/hosvd-draft' if dataset in ('amazon', 'retailrocket') else HOME) / dataset
        if (folder / 'protocol.json').exists():
            protocol = json.loads((folder / 'protocol.json').read_text())
            if protocol['benchmark_sha256'] != hashes[dataset] or protocol['mask_seed'] != 1729:
                raise ValueError('HOSVD protocol does not match the catalog')
        for row in csv_rows(folder / 'runs.csv'):
            model = 'hosvd-buy' if row['mode'] == 'buy' else 'hosvd'
            merge(target, dataset, model, [row], 'Paired HOSVD')
        for row in csv_rows(HOME / 'blend-validation' / dataset / 'test_runs.csv'):
            merge(target, dataset, row['model'], [row], 'Validation-selected blend')
    print('retrieval', *export(WORKSPACE / 'recsys-retrieval-matrix.csv', target, DATASETS, BASE + FACTORS + FOLLOWUP))

    personal = {}
    personal_hashes = {dataset: json.loads((ROOT / 'data/controlled' / f'{dataset}-users' / 'manifest.json').read_text())['benchmark_sha256']
                       for dataset in ('electronics', 'retailrocket')}
    load_runs(personal, HOME / 'personal-other', personal_hashes)
    for size in (3000, 1500):
        label = f'cosmetics-{size}'
        fold_hash = json.loads((ROOT / 'data/controlled' / label / 'cosmetics/manifest.json').read_text())['benchmark_sha256']
        current = {}
        for folder in (ROOT / f'runs/{label}', HOME / f'personal-{label}'):
            load_runs(current, folder, {'cosmetics': fold_hash})
        for (_, fraction, model), scores in current.items():
            personal[label, fraction, model] = scores
    print('personal', *export(WORKSPACE / 'recsys-personal-matrix.csv', personal,
                              ('cosmetics-3000', 'cosmetics-1500', 'electronics', 'retailrocket'), ('tucker3d', 'tucker4d')))


if __name__ == '__main__':
    main()
