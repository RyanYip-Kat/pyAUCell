"""Unit tests for :func:`pyaucell.run.aucell_run` (the one-stop entry point).

``aucell_run`` should be equivalent to running ``build_rankings`` followed by
``calc_auc`` (the vignette states exactly this for the R ``AUCell_run``).
"""

from __future__ import annotations

import numpy as np
import pytest

from pyaucell.run import aucell_run
from pyaucell.rankings import build_rankings
from pyaucell.calc_auc import calc_auc


@pytest.fixture
def adata(synthetic_expr_matrix, synthetic_gene_names, synthetic_cell_names):
    import anndata as ad
    import pandas as pd

    return ad.AnnData(
        X=synthetic_expr_matrix.T,  # cells x genes
        var=pd.DataFrame(index=synthetic_gene_names),
        obs=pd.DataFrame(index=synthetic_cell_names),
    )


def test_run_returns_auc_result(adata):
    gene_sets = {"gs1": ["Gene1", "Gene2", "Gene3"]}
    res = aucell_run(adata, gene_sets, n_jobs=1, seed=0, verbose=False)
    assert res.name == "AUC"
    assert res.get_auc().shape == (1, adata.n_obs)
    assert list(res.row_names) == ["gs1"]


def test_run_equals_build_plus_calc(adata, synthetic_gene_names):
    gene_sets = {
        "a": synthetic_gene_names[:4],
        "b": synthetic_gene_names[6:10],
    }
    direct = aucell_run(adata, gene_sets, n_jobs=1, seed=0, verbose=False)

    rankings = build_rankings(adata, n_jobs=1, seed=0, verbose=False)
    manual = calc_auc(gene_sets, rankings, n_jobs=1, verbose=False)

    np.testing.assert_allclose(direct.get_auc(), manual.get_auc())


def test_run_accepts_raw_matrix(
    synthetic_expr_matrix, synthetic_gene_names, synthetic_cell_names
):
    gene_sets = {"gs1": ["Gene1", "Gene2"]}
    # Raw matrices must already be genes x cells; names passed explicitly.
    res = aucell_run(
        synthetic_expr_matrix,
        gene_sets,
        gene_names=synthetic_gene_names,
        cell_names=synthetic_cell_names,
        n_jobs=1,
        seed=0,
        verbose=False,
    )
    assert res.get_auc().shape == (1, 500)


def test_run_auc_max_rank_respected(adata):
    gene_sets = {"gs1": ["Gene1", "Gene2", "Gene3"]}
    r1 = aucell_run(adata, gene_sets, auc_max_rank=2, n_jobs=1, seed=0, verbose=False)
    r2 = aucell_run(adata, gene_sets, auc_max_rank=10, n_jobs=1, seed=0, verbose=False)
    assert not np.allclose(r1.get_auc(), r2.get_auc())
