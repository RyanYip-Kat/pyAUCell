"""One-stop AUCell pipeline (mirror of ``AUCell_run``).

``aucell_run`` is equivalent to running :func:`pyaucell.build_rankings`
followed by :func:`pyaucell.calc_auc` (exactly as documented for the R
``AUCell_run`` in the AUCell vignette), without exposing the intermediate
ranking object.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import anndata as ad

from pyaucell._utils import MatrixT
from pyaucell.calc_auc import calc_auc
from pyaucell.rankings import build_rankings
from pyaucell.results import AUCellResult


def aucell_run(
    expr_mat: ad.AnnData | MatrixT,
    gene_sets: Mapping[str, Sequence[str]] | Sequence[str],
    feature_type: str = "genes",
    keep_zeroes_as_na: bool = False,
    norm_auc: bool = True,
    auc_max_rank: int | None = None,
    verbose: bool = True,
    n_jobs: int | None = None,
    layer: str | None = None,
    seed: int | None = None,
    gene_names: Sequence[str] | None = None,
    cell_names: Sequence[str] | None = None,
) -> AUCellResult:
    """Score gene sets per cell (build rankings, then calculate AUC).

    Parameters
    ----------
    expr_mat:
        An :class:`anndata.AnnData` object (cells x genes) or a dense / scipy
        sparse matrix already in *genes x cells* order.
    gene_sets:
        A mapping ``{gene_set_name: [genes...]}`` or a plain gene sequence.
    feature_type:
        Row label for the intermediate ranking (``"genes"`` by default).
    keep_zeroes_as_na:
        Passed to :func:`pyaucell.build_rankings`.
    norm_auc:
        Whether to normalise the maximum possible AUC to 1 (default ``True``).
    auc_max_rank:
        Number of top-ranked genes considered per cell.  Defaults to
        ``ceiling(0.05 * n_genes)``.
    verbose:
        If ``True``, print a message listing missing genes.
    n_jobs:
        Number of worker threads.  Defaults to 8.
    layer:
        AnnData layer to use instead of ``X``.
    seed:
        Seed for the random tie-breaking in the ranking step.
    gene_names:
        Explicit gene labels for plain-matrix inputs (see
        :func:`pyaucell.build_rankings`).
    cell_names:
        Explicit cell labels for plain-matrix inputs.

    Returns
    -------
    AUCellResult
        An ``AUCellResult`` with ``name="AUC"`` holding the
        *gene sets x cells* AUC matrix.
    """
    rankings = build_rankings(
        expr_mat,
        feature_type=feature_type,
        keep_zeroes_as_na=keep_zeroes_as_na,
        verbose=verbose,
        n_jobs=n_jobs,
        layer=layer,
        seed=seed,
        gene_names=gene_names,
        cell_names=cell_names,
    )
    return calc_auc(
        gene_sets,
        rankings,
        norm_auc=norm_auc,
        auc_max_rank=auc_max_rank,
        verbose=verbose,
        n_jobs=n_jobs,
    )
