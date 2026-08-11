"""Unit tests for combining ``AUCellResult`` objects (mirror of the R
``cbind`` / ``rbind`` methods on ``aucellResults``).

These replicate the assertions in ``AUCell/tests/testthat/test_class_aucResults.R``:
merging two ranking objects by cells (cbind) works when the row dimension
matches and no cell IDs are duplicated, and fails otherwise.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyaucell.results import AUCellResult, cbind_results, rbind_results


@pytest.fixture
def ranking_a() -> AUCellResult:
    return AUCellResult(
        matrix=np.array([[1, 2], [3, 4]]),
        name="ranking",
        row_names=["g1", "g2"],
        col_names=["c1", "c2"],
    )


@pytest.fixture
def ranking_b() -> AUCellResult:
    return AUCellResult(
        matrix=np.array([[5], [6]]),
        name="ranking",
        row_names=["g1", "g2"],
        col_names=["c3"],
    )


def test_cbind_merges_columns(ranking_a: AUCellResult, ranking_b: AUCellResult):
    merged = cbind_results(ranking_a, ranking_b)
    assert merged.name == "ranking"
    assert merged.matrix.shape == (2, 3)
    assert list(merged.col_names) == ["c1", "c2", "c3"]
    assert list(merged.row_names) == ["g1", "g2"]


def test_cbind_row_count_mismatch_raises(ranking_a: AUCellResult):
    other = AUCellResult(
        matrix=np.array([[5]]),
        name="ranking",
        row_names=["g1"],
        col_names=["c3"],
    )
    with pytest.raises(ValueError, match="rows"):
        cbind_results(ranking_a, other)


def test_cbind_duplicate_columns_raise(ranking_a: AUCellResult):
    dup = AUCellResult(
        matrix=np.array([[5], [6]]),
        name="ranking",
        row_names=["g1", "g2"],
        col_names=["c2"],  # overlaps with ranking_a's c2
    )
    with pytest.raises(ValueError, match="duplicated"):
        cbind_results(ranking_a, dup)


def test_cbind_type_mismatch_raises(ranking_a: AUCellResult):
    auc = AUCellResult(matrix=np.array([[0.5, 0.5]]), name="AUC")
    with pytest.raises(ValueError, match="same type"):
        cbind_results(ranking_a, auc)


def test_rbind_merges_rows():
    a = AUCellResult(
        matrix=np.array([[1, 2]]),
        name="AUC",
        row_names=["s1"],
        col_names=["c1", "c2"],
    )
    b = AUCellResult(
        matrix=np.array([[3, 4]]),
        name="AUC",
        row_names=["s2"],
        col_names=["c1", "c2"],
    )
    merged = rbind_results(a, b)
    assert merged.matrix.shape == (2, 2)
    assert list(merged.row_names) == ["s1", "s2"]


def test_rbind_column_mismatch_raises():
    a = AUCellResult(matrix=np.array([[1, 2]]), name="AUC", col_names=["c1", "c2"])
    b = AUCellResult(matrix=np.array([[3]]), name="AUC", col_names=["c1"])
    with pytest.raises(ValueError, match="columns"):
        rbind_results(a, b)


def test_combine_sparse():
    import scipy.sparse as sp

    a = AUCellResult(
        matrix=sp.csr_matrix([[1, 2], [3, 4]]),
        name="ranking",
        row_names=["g1", "g2"],
        col_names=["c1", "c2"],
    )
    b = AUCellResult(
        matrix=sp.csr_matrix([[5], [6]]),
        name="ranking",
        row_names=["g1", "g2"],
        col_names=["c3"],
    )
    merged = cbind_results(a, b)
    assert sp.issparse(merged.matrix)
    assert merged.matrix.shape == (2, 3)
