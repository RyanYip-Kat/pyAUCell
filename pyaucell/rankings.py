"""Building per-cell gene rankings (mirror of ``AUCell_buildRankings``).

For every cell the genes are ranked from highest to lowest expression.  Ties
(equal values, including zeroes) are broken randomly, so genes with expression
0 end up randomly shuffled at the *end* of the ranking.

The ranking is the intermediate representation on which :func:`pyaucell.calc_auc`
later computes AUC scores, and, like in R, it is kept as a separate step so it
can be reused or persisted.
"""

from __future__ import annotations

from collections.abc import Sequence

import anndata as ad
import numpy as np
import scipy.sparse as sp

from pyaucell._config import DEFAULT_N_JOBS
from pyaucell._utils import MatrixT, parallel_map
from pyaucell.io import extract_expr_matrix
from pyaucell.results import AUCellResult

#: Default number of cells processed at once while ranking (bounds the memory
#: used by the temporary dense block and the sort workspace).
_BLOCK_SIZE = 1000


def build_rankings(
    expr_mat: ad.AnnData | MatrixT,
    feature_type: str = "genes",
    plot_stats: bool = False,
    keep_zeroes_as_na: bool = False,
    split_by_blocks: bool = True,
    verbose: bool = True,
    n_jobs: int | None = None,
    layer: str | None = None,
    seed: int | None = None,
    gene_names: Sequence[str] | None = None,
    cell_names: Sequence[str] | None = None,
) -> AUCellResult:
    """Rank the genes within each cell of the expression matrix.

    Parameters
    ----------
    expr_mat:
        An :class:`anndata.AnnData` object (cells x genes) or a dense / scipy
        sparse matrix already in *genes x cells* order.
    feature_type:
        Label for the rows (e.g. ``"genes"``); only used for naming the
        result axes, as in R.
    plot_stats:
        If ``True`` the number of detected genes per cell is computed and
        stored (mirrors the R ``plotStats`` argument; the histogram itself is
        available through :func:`pyaucell.plot_gene_count`).
    keep_zeroes_as_na:
        If ``True``, genes with expression 0 are marked ``NaN`` in the ranking
        instead of being randomly placed at its end.
    split_by_blocks:
        Accepted for API compatibility with R.  pyaucell always processes the
        matrix in blocks of cells to bound memory.
    verbose:
        Reserved for progress messages (currently a no-op).
    n_jobs:
        Number of worker threads for the block-wise ranking.  Defaults to 8.
    layer:
        AnnData layer to use instead of ``X``.
    seed:
        Seed for the random tie-breaking.  ``None`` uses the global RNG.
    gene_names:
        Explicit row (gene) labels, used when ``expr_mat`` is a plain matrix
        that does not carry its own names.  Overrides AnnData ``var_names``.
    cell_names:
        Explicit column (cell) labels, used when ``expr_mat`` is a plain
        matrix.  Overrides AnnData ``obs_names``.

    Returns
    -------
    AUCellResult
        An ``AUCellResult`` with ``name="ranking"`` holding the
        *genes x cells* ranking matrix, plus ``n_genes_detected``.
    """
    mat, extracted_gene_names, extracted_cell_names = extract_expr_matrix(
        expr_mat, layer=layer
    )
    if gene_names is None:
        gene_names = extracted_gene_names
    if cell_names is None:
        cell_names = extracted_cell_names
    gene_names = np.asarray(gene_names) if gene_names is not None else None
    cell_names = np.asarray(cell_names) if cell_names is not None else None
    mat = mat.tocsr() if sp.issparse(mat) else mat
    n_genes, n_cells = mat.shape
    if n_genes == 0 or n_cells == 0:
        raise ValueError("The expression matrix should not be empty.")

    n_genes_detected = _count_detected_genes(mat)
    ranking = _rank_cells(
        mat,
        keep_zeroes_as_na=keep_zeroes_as_na,
        n_jobs=DEFAULT_N_JOBS if n_jobs is None else n_jobs,
        seed=seed,
    )

    return AUCellResult(
        matrix=ranking,
        name="ranking",
        n_genes_detected=n_genes_detected,
        feature_type=feature_type,
        row_names=gene_names,
        col_names=cell_names,
    )


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _count_detected_genes(mat: MatrixT) -> np.ndarray:
    """Number of genes with expression > 0 per cell (mirror of ``colSums``)."""
    detected = (mat > 0).sum(axis=0)
    return np.asarray(detected).ravel()


def _rank_cells(
    mat: MatrixT,
    keep_zeroes_as_na: bool,
    n_jobs: int,
    seed: int | None,
) -> np.ndarray:
    """Rank every cell column, processing the matrix in blocks."""
    _, n_cells = mat.shape
    n_blocks = (n_cells + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    block_ranges = [
        (b * _BLOCK_SIZE, min((b + 1) * _BLOCK_SIZE, n_cells))
        for b in range(n_blocks)
    ]

    def _work(block_range: tuple[int, int]) -> np.ndarray:
        start, end = block_range
        # A per-block RNG seeded from the master seed keeps the result
        # reproducible and independent of thread scheduling.
        block_rng = np.random.default_rng(None if seed is None else seed + start)
        block = mat[:, start:end].toarray() if sp.issparse(mat) else mat[:, start:end]
        return _rank_block(block, block_rng, keep_zeroes_as_na)

    parts = parallel_map(_work, block_ranges, n_jobs=n_jobs)
    return np.hstack(parts)


def _rank_block(
    block: np.ndarray,
    rng: np.random.Generator,
    keep_zeroes_as_na: bool,
) -> np.ndarray:
    """Rank a dense *genes x cells* block.

    ``np.lexsort`` sorts each column by (expression, jitter): negating the
    expression makes the ascending sort equivalent to a descending sort on the
    original values, and the random jitter breaks ties.  Fully vectorised,
    no Python loop over cells.
    """
    n_genes, n_cells = block.shape
    zero_mask = block == 0

    # (n_cells, n_genes) negated copy: lexsort-ascending on the negated values
    # equals value-descending on the original ones.  ``-block.T`` allocates a
    # fresh array so the caller's input is never mutated.
    x = -block.T
    jitter = rng.random(x.shape, dtype=np.float32)

    order = np.lexsort((jitter, x), axis=1)  # type: ignore[call-overload]
    ranks = np.empty(x.shape, dtype=np.int32)
    np.put_along_axis(ranks, order, np.arange(1, n_genes + 1)[None, :], axis=1)
    ranks = ranks.T

    if keep_zeroes_as_na:
        ranks = ranks.astype(np.float64)
        ranks[zero_mask] = np.nan
    return ranks
