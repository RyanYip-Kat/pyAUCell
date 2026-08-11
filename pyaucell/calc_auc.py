"""Calculating AUC scores for gene sets (mirror of ``AUCell_calcAUC``).

Given the per-cell gene rankings built by :func:`pyaucell.build_rankings`, the
AUC of a gene set in a cell measures how much of the set is enriched among the
top ``auc_max_rank`` genes of that cell.

The R implementation accumulates a recovery curve and integrates it.  For
sorted ranks ``x`` (values below ``auc_max_rank``) this integral has a closed
form:

    AUC_num = m * auc_max_rank - sum(x)      (m = len(x))

which is what makes the whole computation vectorisable across cells without a
single Python loop.  ``maxAUC`` normalises the score to ``[0, 1]``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence

import numpy as np

from pyaucell._config import DEFAULT_N_JOBS
from pyaucell._utils import parallel_map
from pyaucell.results import AUCellResult


def calc_auc(
    gene_sets: Mapping[str, Sequence[str]] | Sequence[str],
    rankings: AUCellResult,
    norm_auc: bool = True,
    auc_max_rank: int | None = None,
    verbose: bool = True,
    n_jobs: int | None = None,
) -> AUCellResult:
    """Calculate the AUC of every gene set in every cell.

    Parameters
    ----------
    gene_sets:
        A mapping ``{gene_set_name: [genes...]}``, or a plain sequence of
        genes (interpreted as a single gene set named ``"geneSet"``).
    rankings:
        The ``AUCellResult`` returned by :func:`pyaucell.build_rankings`.
    norm_auc:
        Whether to normalise the maximum possible AUC to 1 (default ``True``).
    auc_max_rank:
        Number of top-ranked genes taken into account per cell.  Defaults to
        ``ceiling(0.05 * n_genes)``, as in R.
    verbose:
        If ``True``, print a message listing the genes of each set that are
        not available in the rankings.
    n_jobs:
        Number of worker threads used for the per-gene-set computations.
        Defaults to 8.

    Returns
    -------
    AUCellResult
        An ``AUCellResult`` with ``name="AUC"`` holding the
        *gene sets x cells* AUC matrix.

    Raises
    ------
    ValueError
        If ``gene_sets`` is not a non-empty named mapping, or if fewer than
        20% of the genes of every gene set are present in the rankings.
    """
    gene_sets = _normalise_gene_sets(gene_sets)
    if rankings.name != "ranking":
        raise ValueError("'rankings' should be the output of build_rankings().")
    ranking = rankings.get_ranking()
    gene_names = rankings.row_names
    if gene_names is None:
        raise ValueError("The rankings are missing gene (row) names.")

    n_genes, n_cells = ranking.shape
    if auc_max_rank is None:
        auc_max_rank = math.ceil(0.05 * n_genes)
    if auc_max_rank <= 0:
        raise ValueError("auc_max_rank should be a positive value.")
    if auc_max_rank < 300 and verbose:
        warnings.warn(
            f"Using only the first {auc_max_rank} genes (aucMaxRank) "
            "to calculate the AUC.",
            UserWarning,
        )

    # Drop empty sets, mirroring the R warning.
    empty = [name for name, genes in gene_sets.items() if len(genes) == 0]
    if empty:
        warnings.warn(f"Ignoring the following empty sets: {', '.join(empty)}")
        gene_sets = {k: v for k, v in gene_sets.items() if len(v) > 0}
    if not gene_sets:
        raise ValueError("No geneSets provided or remaining.")

    name_to_pos = {name: i for i, name in enumerate(gene_names)}
    sets_for_auc = {
        name: _present_genes(genes, name_to_pos, verbose=verbose)
        for name, genes in gene_sets.items()
    }

    n_jobs = DEFAULT_N_JOBS if n_jobs is None else n_jobs

    def _compute(name: str) -> np.ndarray | None:
        positions, n_total = sets_for_auc[name]
        if len(positions) == 0:
            return None
        missing = n_total - len(positions)
        if missing / n_total >= 0.80:
            return None  # excluded, reported below
        return _auc_for_set(ranking, positions, auc_max_rank, norm_auc)

    results = parallel_map(_compute, list(sets_for_auc), n_jobs=n_jobs)

    # Missing-gene bookkeeping, mirroring the R error/warning order.
    missing_percent = {
        name: (n_total - len(positions)) / n_total
        for name, (positions, n_total) in sets_for_auc.items()
        if n_total > 0
    }
    if missing_percent and all(p >= 0.80 for p in missing_percent.values()):
        raise ValueError(
            "Fewer than 20% of the genes in the gene sets are included in "
            "the rankings. Check whether the gene IDs in the 'rankings' and "
            "'geneSets' match."
        )

    # Exclude sets that lost >= 80% of their genes (R filters with
    # missingPercent < .80) but warn only when some set lost > 80% (R uses
    # `any(missingPercent > .80)`), so a set at exactly 80% is excluded
    # silently, exactly like in R.
    excluded = [name for name, p in missing_percent.items() if p >= 0.80]
    if any(p > 0.80 for p in missing_percent.values()):
        warnings.warn(
            "The following gene sets will be excluded from the analysis "
            "(less than 20% of their genes are available): "
            + ", ".join(excluded),
            UserWarning,
        )
    kept = [name for name in sets_for_auc if name not in excluded]
    if not kept:
        raise ValueError(
            "No gene sets are available after removing the ones with less "
            "than 20% of their genes in the rankings."
        )

    result_by_name = dict(zip(sets_for_auc, results))
    auc_matrix = np.vstack([result_by_name[name] for name in kept])
    return AUCellResult(
        matrix=auc_matrix,
        name="AUC",
        row_names=kept,
        col_names=rankings.col_names,
    )


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _normalise_gene_sets(
    gene_sets: Mapping[str, Sequence[str]] | Sequence[str],
) -> dict[str, list[str]]:
    """Coerce the accepted gene-set input shapes into a named dict."""
    if isinstance(gene_sets, Mapping):
        out = {str(k): list(v) for k, v in gene_sets.items()}
    else:
        out = {"geneSet": list(gene_sets)}
    if not out or any(not isinstance(k, str) for k in out):
        raise ValueError("geneSets should be a named list of gene vectors.")
    return out


def _present_genes(
    genes: Sequence[str],
    name_to_pos: Mapping[str, int],
    verbose: bool,
) -> tuple[list[int], int]:
    """Map a gene set to ranking positions, dropping genes not present."""
    n_total = len(genes)
    present = [name_to_pos[g] for g in genes if g in name_to_pos]
    missing = n_total - len(present)
    if verbose and missing > 0:
        print(
            f"Genes in the gene sets NOT available in the dataset: "
            f"{missing} ({int(round(missing / n_total * 100))}% of {n_total})."
        )
    return present, n_total


def _auc_for_set(
    ranking: np.ndarray,
    positions: list[int],
    auc_max_rank: int,
    norm_auc: bool,
) -> np.ndarray:
    """Vectorised AUC of one gene set across all cells.

    Uses ``AUC_num = m * auc_max_rank - sum(x)`` for each cell, where ``x``
    are the set-gene ranks below ``auc_max_rank`` (the closed form of the
    R recovery-curve integral).
    """
    gset_ranks = ranking[positions, :]  # (m, n_cells)
    if gset_ranks.ndim == 1:
        gset_ranks = gset_ranks[None, :]

    below = gset_ranks < auc_max_rank  # bool mask, NaNs excluded
    m = below.sum(axis=0).astype(np.float64)
    sum_x = np.where(below, gset_ranks, 0.0).sum(axis=0)
    auc_num = m * auc_max_rank - sum_x

    if not norm_auc:
        return auc_num

    # maxAUC: recovery curve when every set gene sits at rank 1..n_set.
    # R: x_th <- 1:m_set; x_th <- x_th[x_th < aucThreshold]  -> 1..k with
    # k = min(m_set, aucMaxRank - 1); maxAUC = k * aucMaxRank - sum(x_th).
    m_set = gset_ranks.shape[0]
    k = min(m_set, auc_max_rank - 1)
    if k <= 0:
        return np.zeros_like(auc_num)
    x_th = np.arange(1, k + 1)  # 1..k (values < aucMaxRank)
    max_auc = k * auc_max_rank - x_th.sum()
    return auc_num / max_auc
