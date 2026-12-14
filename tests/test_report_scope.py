from pathlib import Path

import pytest

from scripts.neural_validation.full_matrix.report_results import (
    MATRIX,
    claims,
    read,
    select,
)


def test_published_report_scope_and_counts():
    matrix = select(read(MATRIX / "retrieval.csv"))
    assert len(matrix) == 276
    assert not {m for _, _, m in matrix} & {"catalog-only-val", "graph-tower-fixed"}
    assert matrix["cosmetics", 1, "mixed"]["queries"] == "42523"
    counts = claims(matrix)
    assert counts["Mixed > Shared (Recall)"] == 11
    assert counts["Shared gain grows from 100% to 25% (domains)"] == 4
    assert counts["Tucker gain grows from 100% to 25% (domains)"] == 0
    assert counts["Equal > both baselines"] == 9
    assert counts["Val > both baselines"] == 7


def test_reject_mixed_catalog_counts():
    rows = read(MATRIX / "retrieval.csv")
    next(r for r in rows if r["dataset"] == "cosmetics" and r["model"] == "mixed")[
        "queries"
    ] = "31536"
    with pytest.raises(ValueError, match="Query counts"):
        select(rows)


def test_incomplete_report_is_not_exported():
    rows = read(MATRIX / "retrieval.csv")
    with pytest.raises(ValueError, match="missing conditions"):
        select([r for r in rows if r["model"] != "hybrid-val"])


def test_report_training_scope(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts/neural_validation")
    )
    from scripts.neural_validation import run_study

    assert "graph-tower" in run_study.study_models(report=False)
    models = run_study.study_models(report=True)
    assert "graph-tower" not in models
    assert {"graph-buy", "graph-mixed", "mixed", "hybrid", "adapter"} <= set(models)


def test_resume_rejects_stale_buy_mask(monkeypatch, tmp_path):
    import json
    from argparse import Namespace

    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts/neural_validation")
    )
    from scripts.neural_validation import run_study

    args = Namespace(
        model="hybrid",
        dataset="amazon",
        seed=42,
        mask_seed=1729,
        fraction=0.25,
        steps=3000,
    )
    folder = tmp_path / "hybrid"
    folder.mkdir()
    record = {
        "steps": 3000,
        "benchmark_sha256": "same",
        "model": "hybrid",
        "dataset": "amazon",
        "buy_fraction": 0.25,
        "seed": 42,
        "mask_seed": 1729,
    }
    for mask in [1729, 99]:
        record["mask_seed"] = mask
        (folder / "metrics.json").write_text(json.dumps(record))
        if mask == 1729:
            assert run_study.run_one(args, tmp_path, record) == record
        else:
            with pytest.raises(ValueError, match="Incompatible previous run"):
                run_study.run_one(args, tmp_path, record)
