"""Unit tests for :func:`pyaucell.rankings.build_rankings`.

Semantics (mirroring the R ``AUCell_buildRankings``): for every cell the genes
are ranked from highest to lowest expression, rank 1 being the most expressed
gene; genes with the same value (including zeroes) are ordered randomly at the
end of the ranking.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyaucell import AUCellResult
from pyaucell.rankings import build_rankings


def test_returns_ranking_result(synthetic_expr_matrix):
    res = build_rankings(synthetic_expr_matrix, n_jobs=1)
    assert isinstance(res, AUCellResult)
    assert res.name == "ranking"
    assert res.matrix.shape == (20, 500)


def test_rank_one_is_maximum_expression(synthetic_expr_matrix):
    res = build_rankings(synthetic_expr_matrix, n_jobs=1)
    ranks = res.matrix
    for cell in range(synthetic_expr_matrix.shape[1]):
        col = synthetic_expr_matrix[:, cell]
        rank1_gene = int(np.argmax(ranks[:, cell] == 1))
        assert col[rank1_gene] == col.max()


def test_unique_maximum_gets_rank_one(synthetic_expr_matrix):
    res = build_rankings(synthetic_expr_matrix, n_jobs=1)
    ranks = res.matrix
    for cell in range(synthetic_expr_matrix.shape[1]):
        col = synthetic_expr_matrix[:, cell]
        max_idx = np.where(col == col.max())[0]
        if len(max_idx) == 1:
            assert ranks[max_idx[0], cell] == 1


def test_ranks_are_a_permutation_per_cell(synthetic_expr_matrix):
    res = build_rankings(synthetic_expr_matrix, n_jobs=1)
    for cell in range(synthetic_expr_matrix.shape[1]):
        np.testing.assert_array_equal(
            np.sort(res.matrix[:, cell]), np.arange(1, 21)
        )


def test_zero_expression_ranked_at_end(synthetic_expr_matrix):
    res = build_rankings(synthetic_expr_matrix, n_jobs=1)
    ranks = res.matrix
    for cell in range(synthetic_expr_matrix.shape[1]):
        col = synthetic_expr_matrix[:, cell]
        if (col == 0).any() and (col > 0).any():
            zero_ranks = ranks[col == 0, cell]
            nonzero_ranks = ranks[col > 0, cell]
            assert zero_ranks.min() > nonzero_ranks.max()
            return
    pytest.fail("no cell with both zero and non-zero expression found")


def test_strictly_greater_expression_gets_smaller_rank(synthetic_expr_matrix):
    res = build_rankings(synthetic_expr_matrix, n_jobs=1)
    ranks = res.matrix
    x = synthetic_expr_matrix
    for cell in range(x.shape[1]):
        for i in range(x.shape[0]):
            for j in range(x.shape[0]):
                if x[i, cell] > x[j, cell]:
                    assert ranks[i, cell] < ranks[j, cell]


def test_n_genes_detected_counts_nonzero(synthetic_expr_matrix):
    res = build_rankings(synthetic_expr_matrix, n_jobs=1)
    expected = (synthetic_expr_matrix > 0).sum(axis=0)
    np.testing.assert_array_equal(res.n_genes_detected, expected)


def test_accepts_anndata(synthetic_expr_matrix, synthetic_gene_names, synthetic_cell_names):
    import anndata as ad
    import pandas as pd

    adata = ad.AnnData(
        X=synthetic_expr_matrix.T,  # cells x genes
        var=pd.DataFrame(index=synthetic_gene_names),
        obs=pd.DataFrame(index=synthetic_cell_names),
    )
    res = build_rankings(adata, n_jobs=1)
    assert res.matrix.shape == (20, 500)
    assert list(res.row_names) == synthetic_gene_names
    assert list(res.col_names) == synthetic_cell_names


def test_accepts_sparse_matrix(synthetic_expr_matrix):
    import scipy.sparse as sp

    res = build_rankings(sp.csr_matrix(synthetic_expr_matrix), n_jobs=1)
    assert res.matrix.shape == (20, 500)


def test_keep_zeroes_as_na(synthetic_expr_matrix):
    res = build_rankings(synthetic_expr_matrix, keep_zeroes_as_na=True, n_jobs=1)
    col = synthetic_expr_matrix[:, 0]
    assert np.isnan(res.matrix[col == 0, 0]).all()
    assert np.isfinite(res.matrix[col > 0, 0]).all()


def test_n_jobs_does_not_change_result(synthetic_expr_matrix):
    r1 = build_rankings(synthetic_expr_matrix, n_jobs=1, seed=0)
    r2 = build_rankings(synthetic_expr_matrix, n_jobs=8, seed=0)
    np.testing.assert_array_equal(r1.matrix, r2.matrix)


def test_seed_gives_reproducible_ties(synthetic_expr_matrix):
    a = build_rankings(synthetic_expr_matrix, n_jobs=1, seed=7)
    b = build_rankings(synthetic_expr_matrix, n_jobs=1, seed=7)
    np.testing.assert_array_equal(a.matrix, b.matrix)
