"""Verify held-out query keys, masks, and saved ranking metrics on completed runs."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from eval_locked import check_splits, prior_period_mask
from recsys.controlled_factors import visible_users
from recsys.sampling import sha
from recsys.train import density_subset, rank_metrics


ROOT = Path(__file__).resolve().parents[3]
HOME = ROOT / 'runs/full-matrix'


def expected(data_dir, fraction, personal):
    manifest = json.loads((data_dir / 'manifest.json').read_text())
    with np.load(data_dir / 'benchmark.npz') as data:
        categories = data['categories']
        train, valid, test = (data[key + '_buy'] for key in ('train', 'validation', 'test'))
        check_splits(train, valid, test, len(categories))
        mask, _ = prior_period_mask(manifest['dataset'], train, valid)
        seen = defaultdict(set)
        for source, target in mask.tolist():
            seen[source].add(target)
        positives = defaultdict(set)
        if personal:
            users = set(visible_users(data, fraction, 1729))
            for source, target, user in data['user_test_buy'].tolist():
                if user in users:
                    positives[(source, categories[target], user)].add(target)
        else:
            for source, target in test.tolist():
                positives[(source, categories[target], -1)].add(target)
        for (source, _, _), targets in positives.items():
            assert source not in targets and not targets.intersection(seen[source])
        category_sizes = np.bincount(categories)
        sizes = {(source, category): int(category_sizes[category] - (categories[source] == category) -
                                        sum(categories[item] == category for item in seen[source]))
                 for source, category, _ in positives}
        hashes = (manifest['benchmark_sha256'], sha(density_subset(train, fraction, 1729)), sha(mask), sha(test))
    return categories, seen, dict(positives), sizes, hashes


def audit(file, data):
    categories, seen, positives, sizes, hashes = data
    row = json.loads(file.read_text())
    assert row['benchmark_sha256'] == hashes[0], file
    assert row['visible_buy_edges_sha256'] == hashes[1], file
    assert row['n_queries'] == len(positives), file
    path = file.with_name('test_per_query.json')
    if not path.exists():
        path = file.parent / 'test/test_per_query.json'
    if not path.exists():
        return False
    if path.parent.name == 'test':
        saved = json.loads(path.with_name('test.json').read_text())
        for key, value in zip(('benchmark_sha256', 'visible_buy_edges_sha256', 'mask_edges_sha256',
                               'test_edges_sha256'), hashes, strict=True):
            assert saved[key] == value, (key, file)
    observed = set()
    metric_sum = np.zeros(3)
    for result in json.loads(path.read_text()):
        source, category, user = result['source'], result['category'], result.get('user', -1)
        key = source, category, user
        assert key in positives and key not in observed, (file, key)
        observed.add(key)
        top = result['top10']
        assert len(top) == min(10, sizes[source, category]) == len(set(top)), (file, key)
        assert all(0 <= target < len(categories) and categories[target] == category
                   and target != source and target not in seen[source] for target in top), (file, key)
        assert result.get('n_candidates', sizes[source, category]) == sizes[source, category], (file, key)
        ndcg, recall = rank_metrics(top, positives[key])
        assert abs(result['ndcg10'] - ndcg) < 1e-12 and abs(result['recall10'] - recall) < 1e-12, (file, key)
        metric_sum += ndcg, recall, int(recall > 0)
    assert len(observed) == len(positives), file
    assert np.allclose(metric_sum / len(observed), [row[k] for k in ('ndcg10', 'recall10', 'hit_rate10')]), file
    return True


def main():
    folders = [ROOT / 'runs/amazon-tucker', ROOT / 'runs/cosmetics-3000', ROOT / 'runs/cosmetics-1500']
    folders.extend(HOME / path for path in ('factors', 'neural', 'personal-other',
                                            'personal-cosmetics-3000', 'personal-cosmetics-1500', 'personal-retailrocket'))
    cache = {}
    counts = Counter()
    per_domain = Counter()
    for folder in folders:
        for file in sorted(folder.glob('*/*/*/*/metrics.json')):
            saved = json.loads(file.read_text())
            domain = saved['dataset']
            personal = saved['protocol'] == 'personal'
            catalog = ROOT / 'data/controlled' / domain
            if personal:
                catalog = (catalog.with_name(domain + '-users') if domain != 'cosmetics' else
                           catalog.with_name('cosmetics-1500' if '1500' in folder.name else 'cosmetics-3000') / 'cosmetics')
                if domain == 'cosmetics' and '1500' not in folder.name and not catalog.exists():
                    catalog = ROOT / 'data/controlled/cosmetics'
            cache_key = catalog, saved['buy_fraction'], personal
            if cache_key not in cache:
                cache[cache_key] = expected(*cache_key)
            status = 'rankings_verified' if audit(file, cache[cache_key]) else 'aggregate_only'
            counts[status] += 1
            per_domain[domain, status] += 1
    print(dict(counts))
    for key, count in sorted(per_domain.items()):
        print(*key, count)


if __name__ == '__main__':
    main()
