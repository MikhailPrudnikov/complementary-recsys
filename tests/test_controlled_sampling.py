"""Guard the order of purchase thinning and negative sampling."""

import hashlib
import json
import sys

import numpy as np
import pytest

from scripts.neural_validation.recsys import controlled


@pytest.mark.parametrize("fraction", [0.25, 0.5])
def test_first_sampler_sees_only_visible_purchase_pairs(
    tmp_path, monkeypatch, fraction
):
    train = np.array([(i, i + 1) for i in range(10)] + [(i + 1, i) for i in range(10)])
    benchmark = tmp_path / "benchmark.npz"
    np.savez(
        benchmark,
        train_buy=train,
        categories=np.zeros(11, dtype=int),
        tokens=np.zeros((11, 1), dtype=int),
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "benchmark_sha256": hashlib.sha256(benchmark.read_bytes()).hexdigest(),
                "vocab_size": 1,
                "dataset": "example",
            }
        )
    )
    expected = controlled.density_subset(train, fraction, 123)

    class SamplerReached(Exception):
        pass

    def inspect(edges, categories, steps, batch_size, negatives, seed, relation):
        assert relation == 0
        assert len(edges) < len(train)
        np.testing.assert_array_equal(edges, expected)
        raise SamplerReached

    monkeypatch.setattr(controlled, "make_batches", inspect)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--model",
            "buy",
            "--device",
            "cpu",
            "--data",
            str(tmp_path),
            "--output",
            str(tmp_path / "run"),
            "--buy-fraction",
            str(fraction),
            "--mask-seed",
            "123",
        ],
    )
    with pytest.raises(SamplerReached):
        controlled.main()


def test_catalog_ids_ignore_hidden_electronics_purchases():
    from scripts.neural_validation.recsys.sampling import catalog_tokens

    metadata = {"dataset": "REES46 Electronics with identity"}
    tokens = np.array([[1, 2, 4], [1, 3, 5], [2, 3, 4]])
    hidden = tokens.copy()
    hidden[0, -1] = 6
    stable = catalog_tokens(tokens, metadata)
    np.testing.assert_array_equal(stable, catalog_tokens(hidden, metadata))
    np.testing.assert_array_equal(stable[:, :-1], tokens[:, :-1])
    assert len(np.unique(stable[:, -1])) == len(tokens)


def test_controlled_factors_match_neural_buy_batches():
    from argparse import Namespace
    from scripts.neural_validation.recsys.controlled_factors import batches_for

    buy = np.array([[0, 3], [1, 4], [2, 5], [3, 0], [4, 1], [5, 2]])
    cats = np.repeat([0, 1], 3)
    visible = controlled.density_subset(buy, .5)
    args = Namespace(steps=2, seed=42)
    triples = np.column_stack((buy, np.arange(len(buy))))
    actual = batches_for({"user_train_buy": triples}, visible, cats, args, 0, True)
    expected = controlled.make_batches(visible, cats, 2, 64, 8, 42, 0)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_array_equal(triples[actual[2], :2], actual[0])
    assert set(map(tuple, actual[0].reshape(-1, 2))) == set(map(tuple, visible))


def test_personalization_filters_users_after_thinning():
    from scripts.neural_validation.recsys.controlled_factors import visible_users

    buy = np.array([[0, 3], [1, 4], [2, 5], [3, 0], [4, 1], [5, 2]])
    data = {
        "train_buy": buy,
        "user_train_buy": np.column_stack((buy, [0, 1, 2, 0, 1, 2])),
        "user_train_view": np.array([[0, 1, 9]]),
        "categories": np.repeat([0, 1], 3),
    }
    active = visible_users(data, .5, 1729)
    assert len(active) == 2 and 9 in active
    np.testing.assert_array_equal(visible_users(data, 1, 1729), [0, 1, 2, 9])
