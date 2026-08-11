"""pyaucell: Analysis of gene set activity in single-cell RNA-seq data.

A Python port of the R ``AUCell`` package.  AUCell uses the area under the
curve (AUC) to determine whether a subset of a gene set is enriched among the
top-ranked genes in each cell, providing a ranking-based, unit-independent
score for the activity of a gene signature per cell.

Typical workflow (mirroring the AUCell vignette)::

    import pyaucell as ac

    cells_auc   = ac.aucell_run(adata, gene_sets)          # score gene sets
    assignment  = ac.explore_thresholds(cells_auc, assign_cells=True)
"""

from __future__ import annotations

from pyaucell._version import __version__
from pyaucell.calc_auc import calc_auc
from pyaucell.gene_sets import (
    binarize_auc,
    get_set_names,
    n_genes,
    order_auc,
    read_gmt,
    set_gene_set_names,
    subset_gene_sets,
)
from pyaucell.io import extract_expr_matrix
from pyaucell.plotting import (
    plot_assignment_heatmap,
    plot_auc_tsne_pass_fail,
    plot_emb_rgb,
    plot_embedding_values,
    plot_gene_count,
    plot_hist,
    plot_threshold_histogram,
    plot_thresholds_grid,
    plot_tsne,
    plot_tsne_cell_props,
)
from pyaucell.rankings import build_rankings
from pyaucell.results import AUCellResult, cbind_results, rbind_results
from pyaucell.run import aucell_run
from pyaucell.thresholds import (
    ThresholdResult,
    assign_cells,
    explore_thresholds,
    get_assignments,
    get_threshold_selected,
)

__all__ = [
    "__version__",
    # core workflow
    "AUCellResult",
    "cbind_results",
    "rbind_results",
    "aucell_run",
    "build_rankings",
    "calc_auc",
    "explore_thresholds",
    "assign_cells",
    "ThresholdResult",
    "get_threshold_selected",
    "get_assignments",
    # input handling
    "extract_expr_matrix",
    # gene-set utilities
    "n_genes",
    "subset_gene_sets",
    "set_gene_set_names",
    "get_set_names",
    "read_gmt",
    "order_auc",
    "binarize_auc",
    # plotting
    "plot_gene_count",
    "plot_hist",
    "plot_threshold_histogram",
    "plot_thresholds_grid",
    "plot_auc_tsne_pass_fail",
    "plot_embedding_values",
    "plot_assignment_heatmap",
    "plot_tsne",
    "plot_emb_rgb",
    "plot_tsne_cell_props",
]
