"""Input handling: convert AnnData / matrix objects into AUCell's expected
*genes x cells* layout.

AUCell (both R and Python) works on a matrix with genes as rows and cells as
columns.  AnnData stores the expression matrix transposed (cells x genes).
This module provides :func:`extract_expr_matrix`, the single entry point used
by the public API to obtain a gene-major matrix together with the gene and
cell labels.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import scipy.sparse as sp

from pyaucell._utils import MatrixT

#: A vector of labels for a matrix axis (or ``None`` when unknown).
Labels = np.ndarray | None


def extract_expr_matrix(
    data: ad.AnnData | MatrixT,
    layer: str | None = None,
) -> tuple[MatrixT, Labels, Labels]:
    """Return ``(expr_mat, gene_names, cell_names)`` in AUCell's layout.

    ``expr_mat`` is always *genes x cells*.  When ``data`` is an AnnData
    object the input matrix (``data.X`` or ``data.layers[layer]``) is
    transposed in place via a lazy sparse transpose (no dense copy), and the
    gene/cell names come from ``var_names`` / ``obs_names``.  When ``data``
    is already a matrix it is assumed to be in *genes x cells* order and is
    returned unchanged with ``None`` labels.

    Parameters
    ----------
    data:
        An :class:`anndata.AnnData` object or a dense/scipy-sparse matrix.
    layer:
        Name of an AnnData layer to use instead of ``data.X``.  Ignored for
        plain matrices.

    Returns
    -------
    tuple[MatrixT, Labels, Labels]
        ``(expr_mat, gene_names, cell_names)``.
    """
    if isinstance(data, ad.AnnData):
        if layer is not None and layer not in data.layers:
            raise KeyError(
                f"There isn't a layer named {layer!r}. "
                f"Available layers: {sorted(data.layers)}"
            )
        x = data.layers[layer] if layer is not None else data.X
        # cells x genes -> genes x cells (lazy for sparse matrices).
        expr_mat: MatrixT = x.T
        gene_names: Labels = np.asarray(data.var_names)
        cell_names: Labels = np.asarray(data.obs_names)
        return expr_mat, gene_names, cell_names

    if sp.issparse(data) or isinstance(data, np.ndarray):
        return data, None, None

    raise TypeError(
        "data should be an AnnData object or a dense/sparse matrix, "
        f"got {type(data).__name__}."
    )
