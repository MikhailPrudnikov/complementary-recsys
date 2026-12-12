"""Attach observed user IDs to the frozen Electronics and Retailrocket graphs."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
PERIODS = ['train', 'validation', 'test']


def periods(timestamps, cutoffs):
    start, end = [pd.Timestamp(point) for point in cutoffs]
    return (timestamps >= start).astype('int8') + (timestamps >= end).astype('int8')


def within_period(frame, keys):
    period = frame.groupby(keys, sort=False).period
    return frame.loc[period.transform('min').eq(period.transform('max'))].copy()


def read_events(raw, dataset, cutoffs):
    if dataset == 'electronics':
        events = pd.read_csv(raw, dtype='string').drop_duplicates()
        events = events.dropna(subset=['event_time', 'user_id', 'product_id', 'user_session']).copy()
        events['period'] = periods(pd.to_datetime(events.event_time, utc=True), cutoffs)
        events = within_period(events, ['user_id', 'user_session'])
        return {
            relation: events.loc[events.event_type.eq(event)].rename(
                columns={'user_id': 'user', 'product_id': 'item', 'user_session': 'group'})
            for relation, event in [('buy', 'purchase'), ('view', 'view')]
        }
    events = pd.read_csv(raw, dtype={'event': 'category'}).drop_duplicates()
    events = events.dropna(subset=['timestamp', 'itemid', 'visitorid']).sort_values(
        ['visitorid', 'timestamp'], kind='stable')
    events['period'] = periods(pd.to_datetime(events.timestamp, utc=True, unit='ms'), cutoffs)
    events['session'] = (events.visitorid.ne(events.visitorid.shift()) |
                         events.timestamp.diff().gt(30 * 60 * 1000)).cumsum()
    view = within_period(events, ['session'])
    buy = within_period(events.loc[events.event.eq('transaction') & events.transactionid.notna()],
                        ['visitorid', 'transactionid'])
    return {
        relation: frame.rename(columns={'visitorid': 'user', 'itemid': 'item', group: 'group'})
        for relation, frame, group in [('buy', buy, 'transactionid'),
                                       ('view', view.loc[view.event.eq('view')], 'session')]
    }


def user_edges(frame, lookup, allowed, n_items, view):
    groups = frame[['user', 'group', 'item']].drop_duplicates()
    if view:
        sizes = groups.groupby(['user', 'group'], sort=False).item.transform('size')
        groups = groups.loc[sizes.between(2, 50)]
    groups = groups.assign(item=groups.item.map(lookup)).dropna(subset=['item'])
    groups['item'] = groups.item.astype('int64')
    items = groups.groupby(['user', 'group'], sort=False).item.unique()
    triples = set()
    for (user, _), group in items.items():
        for one, two in combinations(sorted(group), 2):
            if one * n_items + two in allowed:
                triples.update(((one, two, user), (two, one, user)))
    return triples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=['electronics', 'retailrocket'])
    args = parser.parse_args()
    base = ROOT / 'data/controlled' / args.dataset
    manifest = json.loads((base / 'manifest.json').read_text())
    archive_path = base / 'benchmark.npz'
    with archive_path.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == manifest['benchmark_sha256']
    with np.load(archive_path, allow_pickle=False) as archive:
        arrays = dict(archive)
    items = pd.read_csv(base / 'items.csv.gz', usecols=['item_id'], dtype='string')
    lookup = dict(zip(items.item_id, range(len(items)), strict=True))
    folder = 'rees46_electronics' if args.dataset == 'electronics' else args.dataset
    events = read_events(ROOT / 'data/raw' / folder / 'events.csv', args.dataset, manifest['cutoffs'])
    n_items = len(items)
    user_ids = {}
    counts = {}
    for phase, relation in [('train', 'view'), *((phase, 'buy') for phase in PERIODS)]:
        key = f'{phase}_{relation}'
        frozen = arrays[key]
        allowed = set(frozen[:, 0] * n_items + frozen[:, 1])
        frame = events[relation].loc[events[relation].period.eq(PERIODS.index(phase))].copy()
        frame['item'] = frame.item.astype('string')
        frame['user'] = frame.user.astype('string')
        triples = user_edges(frame, lookup, allowed, n_items, relation == 'view')
        reconstructed = {one * n_items + two for one, two, _ in triples}
        if reconstructed != allowed:
            raise ValueError(f'{key}: {len(allowed - reconstructed)} frozen directed pairs missing')
        if phase == 'train':
            for user in sorted({user for _, _, user in triples}):
                user_ids.setdefault(user, len(user_ids))
        known = sorted((one, two, user_ids[user]) for one, two, user in triples if user in user_ids)
        arrays['user_' + key] = np.asarray(known, dtype='int64').reshape(-1, 3)
        counts[phase if relation == 'buy' else key] = {
            'novel_user_edges': len(triples), 'known_user_edges': len(known)}
        print(args.dataset, key, len(triples), len(known), flush=True)
    out = base.with_name(f'{args.dataset}-users')
    out.mkdir()
    archive_path = out / 'benchmark.npz'
    np.savez_compressed(archive_path, **arrays)
    with archive_path.open('rb') as stream:
        fingerprint = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest.update(retrieval_benchmark_sha256=manifest['benchmark_sha256'],
                    benchmark_sha256=fingerprint, n_users=len(user_ids), counts=counts,
                    personal_protocol='Frozen retrieval catalog and item pairs, users restored from source groups')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
