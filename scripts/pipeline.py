#!/usr/bin/env python
"""pyaucell pipeline replicating the AUCell vignette on the PBMC 50k dataset.

Reference: ``AUCell/vignettes/AUCell.Rmd`` (the AUCell tutorial).

Input
-----
``testdata/pbmc50k_data.h5ad`` — the ``celltype`` column of ``adata.obs`` is
used as the cell annotation for validation (confusion matrix, sanity checks).

Workflow (numbered to mirror the vignette sections)
---------------------------------------------------
0. Load the expression matrix and the gene sets (markers + control sets)
1. Check the number of detected genes per cell (``plot_gene_count``)
1.1. Build the rankings (``build_rankings``)
1.2. Score the gene sets (``aucell_run`` == build_rankings + calc_auc)
2. Explore assignment thresholds (``explore_thresholds``, 3x3 histogram grid)
2.  Plot the AUC histogram of a single gene set (``plot_hist``)
Follow-up examples:
   - t-SNE coloured by AUC (pass/fail, binary and continuous)
   - assignment incidence table + heatmap
   - mean expression per gene set on the t-SNE
   - number of detected genes per cell on the t-SNE
   - confusion matrix of the assignment vs. the ``celltype`` annotation

Output
------
- ``./results/``            analysed AnnData (``pbmc50k_aucell.h5ad``)
- ``./results/tables/``     thresholds, assignment, incidence, confusion matrix
- ``./results/figures/``    all figures (same style/colours as the vignette)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import anndata as ad
import scanpy as sc

import pyaucell as ac

# --------------------------------------------------------------------------- #
# Paths & defaults
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parent.parent
H5AD = ROOT / "testdata" / "pbmc50k_data.h5ad"
# Default gene sets: the human MSigDB Hallmark collection (works with the human
# PBMC data).  The vignette's mouse ``geneSignatures.gmt`` is not used here
# because its symbols are mouse-only and would not match the human dataset.
DEFAULT_GMT = ROOT / "data" / "h.all.v7.4.symbols.gmt"

RESULT_DIR = ROOT / "results"
FIG_DIR = RESULT_DIR / "figures"
TAB_DIR = RESULT_DIR / "tables"

N_JOBS = 8


def load_subset(n_cells_per_type: int = 120, max_cells: int = 2000) -> ad.AnnData:
    """0. Load the scRNA-seq dataset (all genes, subset of the cells).

    By default a cell-type-balanced subset of the PBMC 50k data is loaded (the
    vignette uses a few thousand cells).  ``max_cells < 0`` disables the cap
    and loads **all** cells.  Genes are selected later by :func:`select_genes`
    so that the marker genes are never dropped.
    """
    adata = ad.read_h5ad(H5AD, backed="r")
    try:
        if max_cells < 0:
            # Use every cell (and gene) of the dataset.
            sub = adata[:, :].to_memory()
        else:
            celltype = adata.obs["celltype"].astype(str)
            chosen: list[str] = []
            for label in sorted(set(celltype)):
                idx = celltype.index[celltype == label].tolist()
                chosen.extend(idx[:n_cells_per_type])
                if len(chosen) >= max_cells:
                    break
            chosen = chosen[:max_cells]
            sub = adata[chosen, :].to_memory()
    finally:
        adata.file.close()
    sub.obs["celltype"] = sub.obs["celltype"].astype(str)
    return sub


def select_genes(adata: ad.AnnData, gene_sets: dict[str, list[str]], n_genes: int) -> ad.AnnData:
    """Keep every marker gene plus the most-variable background genes.

    The marker gene sets are small (5-20 genes), so sampling the first ``n``
    genes would drop most of them.  We therefore keep all marker genes and fill
    up to ``n_genes`` with the most frequently detected non-marker genes
    (a fast proxy for informative genes, matching the vignette's 5000-gene
    working matrix).  ``n_genes < 0`` keeps **all** genes.
    """
    if n_genes < 0:
        return adata.copy()

    marker = set().union(*(set(gs) for gs in gene_sets.values()))
    all_var = np.asarray(adata.var_names)
    marker_pos = [i for i, g in enumerate(all_var) if g in marker]

    detection = np.asarray((adata.X > 0).astype(np.float32).sum(axis=0)).ravel()
    marker_set = set(marker_pos)
    background = [i for i in range(len(all_var)) if i not in marker_set]
    background.sort(key=lambda i: -detection[i])

    keep = marker_pos + background[: max(0, n_genes - len(marker_pos))]
    return adata[:, sorted(keep)].copy()


def celltype_marker_gene_sets(
    adata: ad.AnnData, n_markers: int = 50, min_cells: int = 5
) -> dict[str, list[str]]:
    """Derive cell-type-specific marker gene sets from the data.

    Fallback used when no GMT file is provided: for every cell type in
    ``adata.obs["celltype"]``, take the genes most *specifically* detected in
    that type (high detection frequency inside the type relative to outside),
    so that the gene-set names -- and the AUC plot titles -- reflect cell
    types.
    """
    x = adata.X
    celltype = adata.obs["celltype"].astype(str)
    detection = np.asarray((x > 0).astype(np.float32).sum(axis=0)).ravel()
    n_cells = adata.n_obs

    gene_sets: dict[str, list[str]] = {}
    for label in sorted(set(celltype)):
        mask = (celltype == label).values
        if mask.sum() < min_cells:
            continue
        freq_in = np.asarray((x[mask] > 0).astype(np.float32).sum(axis=0)).ravel() / mask.sum()
        freq_out = (detection - freq_in * mask.sum()) / (n_cells - mask.sum())
        specificity = freq_in / (freq_out + 1e-6)
        specificity[freq_in == 0] = 0.0
        top = [int(i) for i in np.argsort(-specificity)[:n_markers] if freq_in[i] > 0]
        gene_sets[label] = [str(adata.var_names[i]) for i in top]
    return gene_sets


def load_gene_sets(adata: ad.AnnData, gmt: str | Path | None = None) -> dict[str, list[str]]:
    """0. Load the gene sets and add the vignette's control sets.

    When ``gmt`` is ``None`` or points to a missing / empty file, cell-type
    marker gene sets are derived from ``adata.obs["celltype"]`` instead
    (so the AUC plot titles are cell-type names).
    """
    gmt_path = None if gmt is None else Path(gmt)
    if gmt_path is not None and gmt_path.exists() and gmt_path.stat().st_size > 0:
        gene_sets = ac.read_gmt(gmt_path)
        print(f"    gene sets from: {gmt_path.name}")
    else:
        if gmt is not None:
            print(f"    warning: gene-set file {gmt_path} missing or empty; "
                  "deriving cell-type marker gene sets from the data instead")
        gene_sets = celltype_marker_gene_sets(adata)
        print("    gene sets from: celltype-derived markers")
    gene_sets = ac.subset_gene_sets(gene_sets, adata.var_names)

    rng = np.random.default_rng(321)  # vignette: set.seed(321)
    var = np.asarray(adata.var_names)
    gene_sets["Random (50g)"] = list(rng.choice(var, 50, replace=False))
    gene_sets["Random (500g)"] = list(rng.choice(var, 500, replace=False))

    counts_per_gene = np.asarray((adata.X > 0).sum(axis=0)).ravel()
    hk_candidates = np.where(counts_per_gene > np.quantile(counts_per_gene, 0.95))[0]
    gene_sets["HK-like (100g)"] = list(rng.choice(var[hk_candidates], 100, replace=False))

    # vignette: append the gene-set size to every name.
    sizes = ac.n_genes(gene_sets)
    gene_sets = ac.set_gene_set_names(
        gene_sets, [f"{name} ({sizes[name]}g)" for name in gene_sets]
    )
    return gene_sets


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def save_figure(fig: matplotlib.figure.Figure, name: str) -> None:
    """Save a figure to ``results/figures`` and close it."""
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    saved figure: {name}")


def save_table(df: pd.DataFrame, name: str, index: bool = True) -> None:
    df.to_csv(TAB_DIR / name, sep="\t", index=index)
    print(f"    saved table : {name}")


def hclust_order(mat: np.ndarray, method: str = "complete") -> np.ndarray:
    """Leaf order from hierarchical clustering of the matrix rows.

    Mirrors the default clustering of ``NMF::aheatmap`` (Euclidean distance +
    complete linkage): used to reorder the rows/columns of the assignment
    heatmap so that similar profiles end up adjacent.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import pdist

    n = mat.shape[0]
    if n < 2:
        return np.arange(n)
    dist = pdist(mat, metric="euclidean")
    if np.all(dist == 0):  # all profiles identical -> keep the input order
        return np.arange(n)
    return leaves_list(linkage(dist, method=method))


# --------------------------------------------------------------------------- #
# Pipeline steps (numbered to mirror the vignette)
# --------------------------------------------------------------------------- #


def main(
    n_cells_per_type: int = 120,
    n_genes: int = 5000,
    max_cells: int = 2000,
    gmt: str | Path | None = None,
    n_hist: int = 9,
) -> None:
    t0 = time.time()
    RESULT_DIR.mkdir(exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 0. Load dataset + gene sets --------------------------------------- #
    print("\n## 0. Load scRNA-seq dataset and gene sets")
    adata = load_subset(n_cells_per_type=n_cells_per_type, max_cells=max_cells)
    gene_sets = load_gene_sets(adata, gmt)
    adata = select_genes(adata, gene_sets, n_genes=n_genes)
    print(f"    {adata.n_obs} cells x {adata.n_vars} genes "
          f"({adata.obs['celltype'].nunique()} cell types)")
    print(f"    {len(gene_sets)} gene sets (+ Random/HK-like controls)")

    expr_mat = adata.X.T.tocsr()  # genes x cells (AUCell layout)
    gene_names = np.asarray(adata.var_names)

    # ---- 1. Number of detected genes per cell ------------------------------ #
    print("\n## 1. Score the gene signatures")
    print("    Plotting the number of genes detected per cell...")
    fig = ac.plot_gene_count(expr_mat)
    save_figure(fig, "01_genes_detected_per_cell.png")

    # ---- 1.1 + 1.2. Build rankings + calculate AUC (aucell_run) ----------- #
    print("    Running aucell_run (build_rankings + calc_auc)...")
    cells_auc = ac.aucell_run(
        adata, gene_sets, n_jobs=N_JOBS, seed=0, verbose=False
    )
    auc_matrix = cells_auc.get_auc()
    print(f"    AUC matrix: {auc_matrix.shape[0]} gene sets x "
          f"{auc_matrix.shape[1]} cells, range "
          f"[{auc_matrix.min():.3f}, {auc_matrix.max():.3f}]")

    # ---- 2. Assignment thresholds (exploreThresholds) ---------------------- #
    print("\n## 2. Determine the cells with active gene sets")
    print("    Computing thresholds for all gene sets...")
    cells_assignment = ac.explore_thresholds(
        cells_auc, assign_cells=True, n_jobs=N_JOBS, seed=333
    )
    # Display the AUC histograms of the first n_hist gene sets in a 3x3 grid
    # (mirroring par(mfrow=c(3,3))); with 50+ Hallmark sets a full grid would
    # be unwieldy, but thresholds are still computed for every set.
    print(f"    Plotting the AUC histograms of the first {n_hist} gene sets "
          "(3x3 grid)...")
    hist_sets = {
        k: cells_assignment[k] for k in list(cells_assignment)[:n_hist]
    }
    thr_fig = ac.plot_thresholds_grid(hist_sets, ncols=3)
    save_figure(thr_fig, "02_explore_thresholds_grid.png")

    selected = ac.get_threshold_selected(cells_assignment)
    thr_table = pd.DataFrame(
        {
            "geneSet": list(selected),
            "selected_threshold": list(selected.values()),
            "n_assigned": [
                len(cells_assignment[g].assignment) for g in selected
            ],
            "comment": [cells_assignment[g].comment for g in selected],
        }
    )
    save_table(thr_table, "thresholds.tsv", index=False)

    # AUCell_plotHist for one gene set (vignette: Oligodendrocyte example).
    gs_plot = next(iter(selected))  # first gene set
    fig_list = ac.plot_hist(cells_auc[gs_plot, :], auc_thr=selected[gs_plot])
    save_figure(fig_list[0], "03_auc_histogram_single_set.png")

    # ---- Follow-up: t-SNE -------------------------------------------------- #
    print("\n## Follow-up examples (t-SNE embedding)")
    print("    Computing PCA + t-SNE on the expression matrix...")
    sc.pp.pca(adata, n_comps=50, random_state=123)
    sc.tl.tsne(adata, use_rep="X_pca", random_state=123, n_jobs=N_JOBS)
    embedding = adata.obsm["X_tsne"]

    # Reference: t-SNE coloured by the celltype annotation (mirrors
    # plotTsne_cellProps in the vignette), so the cell-type structure stays
    # visible alongside the AUC-based plots.
    print("    Plotting t-SNE coloured by celltype (reference)...")
    ct_figs = ac.plot_tsne_cell_props(embedding, adata.obs[["celltype"]])
    save_figure(ct_figs[0], "09_tsne_celltype.png")

    # t-SNE coloured by AUC, split into pass/fail groups (vignette custom plot).
    print("    Plotting t-SNE coloured by AUC (pass/fail, 2x3 grid)...")
    first_sets = list(selected)[:6]
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    for i, gs in enumerate(first_sets):
        ax = axes.ravel()[i]
        ac.plot_auc_tsne_pass_fail(
            embedding,
            auc_matrix[list(selected).index(gs)],
            threshold=selected[gs],
            title=gs,
            ax=ax,
        )
    save_figure(fig, "04_tsne_auc_pass_fail.png")

    # AUCell_plotTSNE style (binary + continuous + expression).
    print("    Plotting AUCell_plotTSNE (binary / AUC / expression)...")
    tsne_figs = ac.plot_tsne(
        embedding,
        cells_auc=cells_auc[first_sets, :],
        thresholds=selected,
        plots=("binaryAUC", "AUC", "expression"),
        expr_mat=expr_mat,
        expr_gene_names=gene_names,
    )
    for j, fig in enumerate(tsne_figs):
        save_figure(fig, f"05_tsne_aucell_plot_{j:02d}.png")

    # ---- Assignment table + heatmap ---------------------------------------- #
    print("\n## Exploring the cell-assignment (table & heatmap)")
    binary = ac.binarize_auc(cells_auc, cells_assignment)  # cells x gene sets
    save_table(binary, "assignment_incidence.tsv")

    assignment_table = pd.DataFrame(
        [
            (set_name, cell)
            for set_name, res in cells_assignment.items()
            for cell in res.assignment
        ],
        columns=["geneSet", "cell"],
    )
    save_table(assignment_table, "assignment.tsv", index=False)

    rng = np.random.default_rng(123)  # vignette: set.seed(123)
    n_cols = min(100, binary.shape[0])
    sampled_cells = rng.choice(binary.index, n_cols, replace=False)
    mini = binary.loc[sampled_cells].T  # gene sets x sampled cells

    # Hierarchically cluster both axes, mirroring NMF::aheatmap (which clusters
    # rows and columns by default, complete linkage / Euclidean distance).
    row_order = hclust_order(mini.values)
    col_order = hclust_order(mini.values.T)  # columns are cells
    mini = mini.iloc[row_order, col_order]

    fig = ac.plot_assignment_heatmap(
        mini.values,
        row_names=mini.index,
        col_names=mini.columns,
        title="Cell assignment (incidence)",
    )
    save_figure(fig, "06_assignment_heatmap.png")

    # ---- Mean expression per gene set on the t-SNE ------------------------- #
    print("\n## Comparison with mean expression")
    mean_by_gs: dict[str, np.ndarray] = {}
    for gs in gene_sets:
        pos = [int(np.nonzero(gene_names == g)[0][0]) for g in gene_sets[gs] if g in gene_names]
        if pos:
            # Densify only the genes of this set (keeps the memory bounded even
            # when all genes are used).
            subset = expr_mat[pos, :].toarray()
            mean_by_gs[gs] = np.log2(subset + 2).mean(axis=0)
    for i, gs in enumerate(list(mean_by_gs)[:6]):
        fig = ac.plot_embedding_values(
            embedding, mean_by_gs[gs], title=f"{gs} - expression mean",
            palette=("black", "red"), n_breaks=5,
        )
        save_figure(fig, f"07_tsne_mean_expression_{i:02d}.png")

    n_genes_per_cell = np.asarray((adata.X > 0).sum(axis=1)).ravel()
    fig = ac.plot_embedding_values(
        embedding, n_genes_per_cell, title="Number of detected genes",
        palette=("darkgreen", "yellow", "red"), n_breaks=10,
    )
    save_figure(fig, "08_tsne_ngenes_per_cell.png")

    # ---- Confusion matrix (assignment vs celltype) ------------------------- #
    print("\n## Confusion matrix (assignment vs. celltype annotation)")
    celltype = adata.obs["celltype"].astype(str)
    celltype_names = sorted(set(celltype))
    conf_rows: dict[str, list[int]] = {}
    for gs, res in cells_assignment.items():
        counts = celltype.loc[res.assignment].value_counts() if res.assignment else pd.Series(dtype=int)
        conf_rows[gs] = [int(counts.get(ct, 0)) for ct in celltype_names]
    conf_matrix = pd.DataFrame(conf_rows, index=celltype_names).T
    save_table(conf_matrix, "confusion_matrix.tsv")

    # Simple sanity check: for the first few gene sets, report the dominant
    # cell type among the assigned cells (works for any gene-set collection;
    # the CD14-monocyte check applied when using the cell-type markers).
    print("    Dominant cell type among the assigned cells (first 3 gene sets):")
    for gs in list(selected)[:3]:
        assigned = cells_assignment[gs].assignment
        if not assigned:
            print(f"      {gs}: 0 cells assigned")
            continue
        top_ct = celltype.loc[assigned].value_counts().index[0]
        frac = (celltype.loc[assigned] == top_ct).mean()
        print(f"      {gs}: {len(assigned)} cells, mostly {top_ct} ({frac:.0%})")

    # ---- Save the analysed AnnData ----------------------------------------- #
    print("\n## Saving the analysed AnnData")
    adata.obsm["X_aucell"] = auc_matrix.T  # cells x gene sets
    adata.uns["aucell_gene_sets"] = {k: list(v) for k, v in gene_sets.items()}
    adata.uns["aucell_selected_thresholds"] = {k: float(v) for k, v in selected.items()}
    out_h5ad = RESULT_DIR / "pbmc50k_aucell.h5ad"
    adata.write_h5ad(out_h5ad)
    print(f"    saved AnnData: {out_h5ad}")

    print(f"\nDone in {time.time() - t0:.1f}s. Outputs under {RESULT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells-per-type", type=int, default=120,
                        help="cells sampled per cell type (default 120)")
    parser.add_argument("--genes", type=int, default=5000,
                        help="number of genes kept (default 5000); -1 = use all genes")
    parser.add_argument("--max-cells", type=int, default=2000,
                        help="cap on the total number of cells (default 2000); "
                             "-1 = use all cells")
    parser.add_argument("--gmt", type=str, default=None,
                        help="GMT file with the gene sets to score; if omitted "
                             "or the file is missing/empty, cell-type marker "
                             "gene sets are derived from the data. "
                             f"e.g. {DEFAULT_GMT.name} for the MSigDB Hallmark "
                             "collection")
    parser.add_argument("--n-hist", type=int, default=9,
                        help="number of gene sets to show in the 3x3 threshold "
                             "histogram grid (default 9)")
    args = parser.parse_args()
    main(
        n_cells_per_type=args.cells_per_type,
        n_genes=args.genes,
        max_cells=args.max_cells,
        gmt=args.gmt,
        n_hist=args.n_hist,
    )
