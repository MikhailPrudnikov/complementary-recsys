import numpy as np
import pytest

from scripts.neural_validation.full_matrix.hybrid_ablation import (
    export_scores,
    intervals,
    variants,
)


def test_removing_signal_preserves_relative_weights_and_input():
    full = np.array([0.25, 0.1875, 0.5625])
    mixtures = variants(full, [0, 0.5, 0.5])
    np.testing.assert_allclose(mixtures["without-mixed"], [0, 0.25, 0.75])
    np.testing.assert_allclose(mixtures["without-pop"], [4 / 13, 0, 9 / 13])
    np.testing.assert_allclose(mixtures["without-context"], [4 / 7, 3 / 7, 0])
    np.testing.assert_array_equal(full, [0.25, 0.1875, 0.5625])


def test_disabling_zero_weight_is_noop():
    full = [0.25, 0, 0.75]
    np.testing.assert_array_equal(variants(full, [0, 0.5, 0.5])["without-pop"], full)


@pytest.mark.parametrize(
    "bad", [[1, 0, 0], [0.5, 0.4, 0.4], [0.9, 0.2, -0.1], [0.5, 0.5]]
)
def test_reject_invalid_weights(bad):
    with pytest.raises(ValueError):
        variants(bad, [0, 0.5, 0.5])


def test_cluster_bootstrap_keeps_queries_together():
    keys = np.array([[101, 11], [101, 12], [509, 13]])
    differences = np.array([[0.25], [-0.25], [0.0]])
    np.testing.assert_array_equal(intervals(keys, differences), [[0.0], [0.0]])


def test_release_has_no_catalog_keys(tmp_path):
    path = tmp_path / "scores.npz"
    export_scores(
        path,
        np.array([[101, 11], [101, 12], [509, 13]]),
        np.zeros((3, 3, 1, 2)),
        ["full"],
    )
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {"scores", "variants", "clusters"}
        np.testing.assert_array_equal(data["clusters"], [0, 0, 1])
