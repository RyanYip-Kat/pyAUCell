#!/usr/bin/env python
"""Replicate the workflow of ``getAUC.md`` with pyaucell.

Reference (``getAUC.md``): build the per-cell gene rankings, score the MSigDB
Hallmark gene sets with ``aucMaxRank = 10%`` of the genes, extract the AUC of
``HALLMARK_INFLAMMATORY_RESPONSE``, store it in the AnnData ``obs`` and plot
the UMAP coloured by this AUC (magma palette, i.e. ``viridis::scale_color_
viridis(option = "A")``) with the cell-type labels at their median positions.

The R script works on a Seurat ``pbmc.rds``; here we use the equivalent
AnnData ``testdata/pbmc50k_data.h5ad`` (which already contains a UMAP
embedding and the ``celltype`` annotation column).

Usage::

    python scripts/get_auc.py [--max-cells 5000] [--gmt data/h.all.v7.4.symbols.gmt]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import anndata as ad

import pyaucell as ac

ROOT = Path(__file__).resolve().parent.parent
H5AD = ROOT / "testdata" / "pbmc50k_data.h5ad"
DEFAULT_GMT = ROOT / "data" / "h.all.v7.4.symbols.gmt"

# getAUC.md: AUCell_calcAUC(..., aucMaxRank = nrow(cells_rankings) * 0.1)
AUC_MAX_RANK_FRACTION = 0.1
DEFAULT_GENE_SET = "HALLMARK_INFLAMMATORY_RESPONSE"
N_JOBS = 8


def load_adata(max_cells: int) -> ad.AnnData:
    """Load pbmc50k, optionally as a cell-type-balanced subset."""
    adata = ad.read_h5ad(H5AD)
    if max_cells < 0 or adata.n_obs <= max_cells:
        return adata
    celltype = adata.obs["celltype"].astype(str)
    n_types = celltype.nunique()
    per_type = max(20, int(np.ceil(max_cells / n_types)))
    chosen: list[str] = []
    for label in sorted(set(celltype)):
        idx = celltype.index[celltype == label].tolist()
        chosen.extend(idx[:per_type])
    adata = adata[chosen[:max_cells]].copy()
    return adata


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-cells", type=int, default=-1,
                        help="max number of cells to use (-1 = all, default)")
    parser.add_argument("--gmt", type=str, default=str(DEFAULT_GMT),
                        help="GMT file with the gene sets to score "
                             f"(default: {DEFAULT_GMT.name})")
    parser.add_argument("--gene-set", type=str, default=DEFAULT_GENE_SET,
                        help="gene set whose AUC is plotted "
                             f"(default: {DEFAULT_GENE_SET})")
    args = parser.parse_args()

    # ---- 1. Load the data (getAUC.md: pbmc <- readRDS("pbmc.rds")) -------- #
    print("Loading the PBMC 50k dataset ...")
    adata = load_adata(args.max_cells)
    if "X_umap" not in adata.obsm:
        raise RuntimeError("The dataset has no UMAP embedding (obsm['X_umap']).")
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes")

    # ---- 2. Read the gene sets (getAUC.md: read.gmt(...)) ------------------ #
    gene_sets = ac.read_gmt(args.gmt)
    gene_sets = ac.subset_gene_sets(gene_sets, adata.var_names)
    print(f"  {len(gene_sets)} gene sets from {Path(args.gmt).name}")

    # ---- 3. Build rankings + calculate AUC (aucMaxRank = 10% of genes) ----- #
    print("  Building the cell rankings ...")
    cells_rankings = ac.build_rankings(adata, n_jobs=N_JOBS, seed=0)
    auc_max_rank = int(round(adata.n_vars * AUC_MAX_RANK_FRACTION))
    print(f"  aucMaxRank = {auc_max_rank} (10% of {adata.n_vars} genes)")
    cells_auc = ac.calc_auc(
        gene_sets, cells_rankings,
        auc_max_rank=auc_max_rank, n_jobs=N_JOBS, verbose=False,
    )
    print(f"  AUC matrix: {cells_auc.get_auc().shape[0]} gene sets x "
          f"{cells_auc.get_auc().shape[1]} cells")

    # ---- 4. Extract the AUC of the gene set of interest -------------------- #
    # getAUC.md: grep("INFLAMMATORY", rownames(...)) -> HALLMARK_INFLAMMATORY_RESPONSE
    matching = [g for g in cells_auc.row_names if "INFLAMMATORY" in g]
    print(f"  gene sets matching 'INFLAMMATORY': {matching}")
    if args.gene_set not in cells_auc.row_names:
        raise ValueError(
            f"Gene set {args.gene_set!r} not in the AUC matrix; "
            f"available sets containing it: {matching}"
        )
    aucs = np.asarray(cells_auc.get_auc())[list(cells_auc.row_names).index(args.gene_set), :]
    adata.obs["AUC"] = aucs  # getAUC.md: pbmc$AUC <- aucs

    # ---- 5. Plot the UMAP coloured by AUC (magma = viridis option A) ------- #
    umap = adata.obsm["X_umap"]
    df = pd.DataFrame({
        "UMAP_1": umap[:, 0],
        "UMAP_2": umap[:, 1],
        "AUC": aucs,
        "cell_type": adata.obs["celltype"].astype(str).values,
    })

    # class_avg: median UMAP coordinates per cell type (getAUC.md step).
    class_avg = df.groupby("cell_type")[["UMAP_1", "UMAP_2"]].median().reset_index()

    fig, ax = plt.subplots(figsize=(9, 7))
    sc = ax.scatter(
        df["UMAP_1"], df["UMAP_2"], c=df["AUC"],
        cmap="magma", s=3, alpha=0.8, linewidths=0,
    )
    fig.colorbar(sc, ax=ax, label=f"{args.gene_set} AUC")
    for _, row in class_avg.iterrows():
        ax.annotate(
            row["cell_type"], (row["UMAP_1"], row["UMAP_2"]),
            fontsize=8, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="grey", alpha=0.8, lw=0.5),
        )
    ax.set_xlabel("UMAP_1")
    ax.set_ylabel("UMAP_2")
    fig.tight_layout()

    out_dir = ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "get_auc_umap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved figure: {out}")

    print(f"Done in {time.time() - t0:.1f}s. AUC stored in adata.obs['AUC'].")


if __name__ == "__main__":
    main()
