"""Unit tests for :mod:`pyaucell.results` (the ``AUCellResult`` container).

The R package stores the output of ``AUCell_buildRankings`` / ``AUCell_calcAUC``
in an ``aucellResults`` object holding a single assay ("ranking" or "AUC").
``AUCellResult`` is the Python equivalent.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyaucell.results import AUCellResult


@pytest.fixture
def auc_matrix() -> np.ndarray:
    return np.array([[0.3, 0.4], [0.1, 0.9]], dtype=float)


@pytest.fixture
def auc_result(auc_matrix: np.ndarray) -> AUCellResult:
    return AUCellResult(
        matrix=auc_matrix,
        name="AUC",
        row_names=["set1", "set2"],
        col_names=["c1", "c2"],
        n_genes_detected=np.array([10, 12]),
    )


def test_get_auc_returns_matrix(auc_result: AUCellResult, auc_matrix: np.ndarray):
    result = auc_result.get_auc()
    np.testing.assert_array_equal(result, auc_matrix)


def test_get_ranking_raises_for_auc_object(auc_result: AUCellResult):
    with pytest.raises(ValueError, match="does not contain a ranking"):
        auc_result.get_ranking()


def test_get_ranking_returns_matrix_for_ranking_object():
    ranking = np.array([[1, 2], [2, 1]])
    result = AUCellResult(matrix=ranking, name="ranking")
    np.testing.assert_array_equal(result.get_ranking(), ranking)
    with pytest.raises(ValueError, match="does not contain an AUC"):
        result.get_auc()


def test_invalid_name_raises(auc_matrix: np.ndarray):
    with pytest.raises(ValueError, match="name.*AUC.*ranking"):
        AUCellResult(matrix=auc_matrix, name="bogus")


def test_row_subset_by_name_keeps_result_type(auc_result: AUCellResult):
    sub = auc_result[["set2"], :]
    assert isinstance(sub, AUCellResult)
    assert sub.get_auc().shape == (1, 2)
    assert sub.row_names == ["set2"]


def test_single_string_row_keeps_2d(auc_result: AUCellResult):
    # R: cellsAUC[geneSetName, ] returns a 1-row matrix (drop=FALSE).
    sub = auc_result["set2", :]
    assert sub.get_auc().shape == (1, 2)
    assert len(sub.row_names) == 1
    assert sub.row_names[0] == "set2"


def test_column_subset_keeps_column_names(auc_result: AUCellResult):
    sub = auc_result[:, ["c1"]]
    assert sub.get_auc().shape == (2, 1)
    assert sub.col_names == ["c1"]


def test_both_axes_subset(auc_result: AUCellResult):
    sub = auc_result[["set2"], ["c2"]]
    assert sub.get_auc().shape == (1, 1)
    assert sub.get_auc()[0, 0] == pytest.approx(0.9)
    assert sub.row_names == ["set2"]
    assert sub.col_names == ["c2"]


def test_slice_row_subset(auc_result: AUCellResult):
    sub = auc_result[:1, :]
    assert sub.get_auc().shape == (1, 2)
    assert sub.row_names == ["set1"]


def test_repr_describes_content(auc_result: AUCellResult):
    text = repr(auc_result)
    assert "AUC" in text
    assert "2" in text  # number of rows


def test_n_genes_detected_carried_through_subset(auc_result: AUCellResult):
    sub = auc_result[:, :1]
    assert sub.n_genes_detected is not None
    np.testing.assert_array_equal(sub.n_genes_detected, auc_result.n_genes_detected)
