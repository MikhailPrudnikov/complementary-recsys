"""Both relation tokens must participate in a controlled Transformer fit."""

import json
import sys
from pathlib import Path

import numpy as np

from scripts.neural_validation.recsys import controlled


def test_transformer_uses_both_tokens_and_scores_test(tmp_path, monkeypatch):
    # Disjoint unordered pairs in three periods, with eligible in-category negatives.
    datasets = {
        "train_buy": [(0, 4), (1, 5), (2, 6), (3, 7)],
        "train_view": [(0, 7), (1, 4), (2, 5), (3, 6)],
        "validation_buy": [(0, 5), (1, 6)],
        "test_buy": [(0, 6), (1, 7)],
    }
    benchmark = tmp_path / "benchmark.npz"
    np.savez(
        benchmark,
        **{name: np.array(edges) for name, edges in datasets.items()},
        categories=np.repeat([0, 1], 4),
        tokens=np.arange(1, 9)[:, None],
    )
    manifest = {
        "dataset": "amazon_fixture",
        "vocab_size": 9,
        "n_categories": 2,
        "benchmark_sha256": controlled.digest(benchmark),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    used_tokens = []
    original = controlled.pair_loss

    def record(model, pairs, negatives, categories, relation, device):
        used_tokens.append(relation)
        return original(model, pairs, negatives, categories, relation, device)

    monkeypatch.setattr(controlled, "pair_loss", record)
    run = tmp_path / "fit"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--model",
            "transformer",
            "--device",
            "cpu",
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--negatives",
            "1",
            "--data",
            str(tmp_path),
            "--output",
            str(run),
        ],
    )
    controlled.main()
    assert used_tokens == [0, 1]

    # Import the evaluator through its normal top-level script layout.
    monkeypatch.syspath_prepend(str(Path(controlled.__file__).resolve().parents[1]))
    import eval_locked

    output = tmp_path / "test"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate",
            "--device",
            "cpu",
            "--data",
            str(tmp_path),
            "--checkpoint",
            str(run / "last.pt"),
            "--output",
            str(output),
        ],
    )
    eval_locked.main()
    result = json.loads((output / "test.json").read_text())
    assert result["model"] == "transformer" and result["n_queries"] == 2
    assert 0 < result["ndcg10"] <= 1 and result["recall10"] == 1
