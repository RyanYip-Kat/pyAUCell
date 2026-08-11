"""Gene-set utilities (mirror of AUCell's ``GSEABase`` helpers).

The R package manipulates ``GeneSet`` / ``GeneSetCollection`` objects from
``GSEABase``; pyaucell uses the equivalent plain ``dict[str, list[str]]``
representation.  This module provides the operations AUCell exports on top of
them (``nGenes``, ``subsetGeneSets``, ``setGeneSetNames``, ``getSetNames``)
as well as the downstream helpers ``orderAUC`` and ``binarizeAUC``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from pyaucell.results import AUCellResult
from pyaucell.thresholds import ThresholdResult, get_threshold_selected


# --------------------------------------------------------------------------- #
# Gene-set manipulation (mirror GSEABase helpers)
# --------------------------------------------------------------------------- #


def n_genes(gene_sets: Mapping[str, Sequence[str]]) -> dict[str, int]:
    """Number of genes in each gene set (mirror of ``nGenes``)."""
    return {name: len(genes) for name, genes in gene_sets.items()}


def subset_gene_sets(
    gene_sets: Mapping[str, Sequence[str]],
    gene_names: Sequence[str],
) -> dict[str, list[str]]:
    """Intersect every gene set with ``gene_names``, keeping set names.

    Equivalent to ``subsetGeneSets``.
    """
    present = set(gene_names)
    return {
        name: [g for g in genes if g in present]
        for name, genes in gene_sets.items()
    }


def read_gmt(path: str | Path) -> dict[str, list[str]]:
    """Read a gene-set collection from a GMT file (mirror of ``getGmt``).

    Every non-comment line has the format
    ``<set name>\\t<description>\\t<gene1>\\t<gene2>...``; the description
    column is dropped and only the gene names are kept.  Gene tokens are
    trimmed of stray whitespace (the AUCell ``geneSignatures.gmt`` contains a
    few genes with trailing spaces, e.g. ``"Sparc  "``), so that they can
    match the expression-matrix gene names.
    """
    out: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                name = parts[0].strip()
                genes = [g.strip() for g in parts[2:] if g.strip()]
                if name:
                    out[name] = genes
    return out


def set_gene_set_names(
    gene_sets: Mapping[str, Sequence[str]],
    new_names: Sequence[str],
) -> dict[str, list[str]]:
    """Rename the gene sets (mirror of ``setGeneSetNames``)."""
    if len(gene_sets) != len(new_names):
        raise ValueError("The number of gene sets and new names do not match.")
    return {
        str(new_name): list(genes)
        for (_, genes), new_name in zip(gene_sets.items(), new_names)
    }


def get_set_names(
    auc: AUCellResult,
    patterns: Mapping[str, str],
    start_chr: str = "^",
    end_chr: str = " |_",
) -> dict[str, list[str]]:
    """Find gene-set names matching each pattern (mirror of ``getSetNames``).

    For every pattern the regex ``start_chr + pattern + end_chr`` is matched
    against the row names of the AUC result.
    """
    rows = auc.row_names
    if rows is None:
        rows = np.arange(auc.matrix.shape[0])
    rows = [str(r) for r in rows]

    out: dict[str, list[str]] = {}
    for name, pattern in patterns.items():
        regex = start_chr + pattern + end_chr
        out[name] = [r for r in rows if re.search(regex, r)]
    return out


# --------------------------------------------------------------------------- #
# Downstream helpers (mirror orderAUC / binarizeAUC)
# --------------------------------------------------------------------------- #


def order_auc(auc: AUCellResult) -> list[str]:
    """Suggest an ordering of the gene sets by AUC similarity.

    Mirrors ``orderAUC``: gene sets with a constant AUC are dropped, the
    remaining ones are clustered by their Spearman correlation and returned
    ordered so that correlated sets are adjacent.

    Note: the R implementation uses ``dynamicTreeCut::cutreeDynamic`` for the
    cluster partition; here a ``maxclust`` cut of the Ward dendrogram is used
    as a deterministic approximation (see ``findings.md``).
    """
    matrix = np.asarray(auc.get_auc())
    row_names = auc.row_names
    if row_names is None:
        row_names = np.arange(matrix.shape[0])
    row_names = np.asarray(row_names)

    sd = np.std(matrix, axis=1, ddof=1)
    variable = sd > 0
    if variable.sum() <= 1:
        return [str(x) for x in row_names[variable]]

    sub = matrix[variable]
    corr = spearmanr(sub, axis=1).statistic  # (n, n) correlation
    dist = np.clip(1.0 - corr, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    condensed = squareform(dist, checks=False)
    z = linkage(condensed, method="ward")
    n_clusters = int(min(10, max(1, round(np.sqrt(variable.sum())))))
    clusters = fcluster(z, t=n_clusters, criterion="maxclust")

    order = leaves_list(z)
    labels = row_names[variable]
    ordered = labels[order]
    ordered = ordered[np.argsort(-clusters[order], kind="stable")]
    return [str(x) for x in ordered]


def binarize_auc(
    auc: AUCellResult,
    thresholds: Mapping[str, ThresholdResult],
) -> pd.DataFrame:
    """Convert the AUC matrix into a binary cell x gene-set matrix.

    Mirrors ``binarizeAUC``: a cell is 1 for a gene set when its AUC is above
    the set's selected threshold.  The result is a :class:`pandas.DataFrame`
    (cells as rows, gene sets as columns); cells that are not assigned to any
    gene set are dropped, as in R.
    """
    selected = get_threshold_selected(thresholds)
    matrix = np.asarray(auc.get_auc())
    row_names = auc.row_names
    col_names = auc.col_names
    if row_names is None:
        row_names = np.arange(matrix.shape[0])
    if col_names is None:
        col_names = np.arange(matrix.shape[1])
    row_names = [str(r) for r in row_names]
    col_names = [str(c) for c in col_names]

    pairs: list[tuple[str, str]] = []
    for i, name in enumerate(row_names):
        thr = selected.get(name)
        if thr is None:
            continue
        assigned = [col_names[j] for j in np.nonzero(matrix[i, :] > thr)[0]]
        pairs.extend((name, cell) for cell in assigned)

    if not pairs:
        return pd.DataFrame(index=col_names)

    table = pd.DataFrame(pairs, columns=["set", "cell"])
    binary = table.pivot_table(index="cell", columns="set", aggfunc="size", fill_value=0)
    return binary
