"""Unit tests for :mod:`pyaucell.io`.

The R package expects a *genes x cells* expression matrix; an AnnData object
stores *cells x genes*.  :func:`pyaucell.io.extract_expr_matrix` bridges the
two without copying the sparse layout.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from pyaucell.io import extract_expr_matrix


@pytest.fixture
def adata():
    import anndata as ad
    import pandas as pd

    x = sp.csr_matrix(
        np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 4.0], [5.0, 6.0, 0.0]])
    )
    return ad.AnnData(
        X=x,
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
        obs=pd.DataFrame(index=["c1", "c2", "c3"]),
    )


def test_anndata_matrix_is_transposed_to_genes_x_cells(adata):
    mat, genes, cells = extract_expr_matrix(adata)
    assert mat.shape == (3, 3)  # genes x cells
    assert list(genes) == ["g1", "g2", "g3"]
    assert list(cells) == ["c1", "c2", "c3"]


def test_anndata_preserves_sparsity(adata):
    mat, _, _ = extract_expr_matrix(adata)
    assert sp.issparse(mat)
    # X[c1, g1] == 0 -> transposed mat[g1, c1] == 0
    assert mat[0, 0] == 0.0
    assert mat[1, 0] == 1.0  # X[c1, g2]


def test_anndata_layer_selection(adata):
    adata.layers["counts"] = sp.csr_matrix(
        np.array([[9.0, 9.0, 9.0], [9.0, 9.0, 9.0], [9.0, 9.0, 9.0]])
    )
    mat, _, _ = extract_expr_matrix(adata, layer="counts")
    assert mat.shape == (3, 3)
    assert mat[0, 0] == 9.0


def test_anndata_unknown_layer_raises(adata):
    with pytest.raises(KeyError, match="counts"):
        extract_expr_matrix(adata, layer="counts")


def test_raw_sparse_matrix_passthrough():
    x = sp.csc_matrix(np.arange(12).reshape(4, 3))
    mat, genes, cells = extract_expr_matrix(x)
    assert mat.shape == (4, 3)  # already genes x cells: not transposed
    assert genes is None
    assert cells is None
    assert sp.issparse(mat)
