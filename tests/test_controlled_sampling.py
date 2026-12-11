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
