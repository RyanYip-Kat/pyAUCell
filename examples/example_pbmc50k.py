"""End-to-end pyaucell example on the PBMC 50k dataset.

Reproduces the workflow of the AUCell vignette
(``AUCell/vignettes/AUCell.Rmd``) using ``testdata/pbmc50k_data.h5ad``:

    1. load a cell-type-balanced subset of the dataset,
    2. derive a marker gene set per cell type from the data,
    3. score the gene sets with ``aucell_run``,
    4. compute automatic assignment thresholds,
    5. sanity-check the CD14 assignment against the ``celltype`` annotation.

Run from the repository root::

    python examples/example_pbmc50k.py
"""

from __future__ import annotations

import numpy as np

import anndata as ad

import pyaucell as ac

H5AD = "testdata/pbmc50k_data.h5ad"
N_CELLS_PER_TYPE = 40
N_GENES = 5000


def load_subset() -> ad.AnnData:
    """Load a small, cell-type-balanced subset of the PBMC 50k dataset."""
    adata = ad.read_h5ad(H5AD, backed="r")
    try:
        celltype = adata.obs["celltype"].astype(str)
        chosen: list[str] = []
        for label in sorted(set(celltype)):
            idx = celltype.index[celltype == label].tolist()
            chosen.extend(idx[:N_CELLS_PER_TYPE])
            if len(chosen) >= 600:
                break
        chosen = chosen[:600]
        return adata[chosen, :N_GENES].to_memory()
    finally:
        adata.file.close()


def marker_gene_sets(adata: ad.AnnData) -> dict[str, list[str]]:
    """Naive cell-type markers: genes most specifically detected per type."""
    x = adata.X
    det = np.asarray((x > 0).astype(np.float32).sum(axis=0)).ravel()
    n_cells = adata.n_obs
    celltype = adata.obs["celltype"].astype(str)

    gene_sets: dict[str, list[str]] = {}
    for label in sorted(set(celltype)):
        mask = (celltype == label).values
        if mask.sum() < 5:
            continue
        freq_in = np.asarray((x[mask] > 0).astype(np.float32).sum(axis=0)).ravel() / mask.sum()
        freq_out = (det - freq_in * mask.sum()) / (n_cells - mask.sum())
        specificity = freq_in / (freq_out + 1e-6)
        specificity[freq_in == 0] = 0.0
        top = [int(i) for i in np.argsort(-specificity)[:50] if freq_in[i] > 0]
        gene_sets[label] = [str(adata.var_names[i]) for i in top]
    return gene_sets


def main() -> None:
    print("Loading a subset of pbmc50k ...")
    adata = load_subset()
    print(f"  {adata.n_obs} cells x {adata.n_vars} genes")

    print("Deriving marker gene sets per cell type ...")
    gene_sets = marker_gene_sets(adata)
    print(f"  {len(gene_sets)} gene sets "
          f"(e.g. CD14: {len(gene_sets['CD14'])} genes)")

    print("Scoring gene sets with aucell_run ...")
    cells_auc = ac.aucell_run(adata, gene_sets, n_jobs=8, seed=0)
    auc = cells_auc.get_auc()
    print(f"  AUC matrix: {auc.shape[0]} gene sets x {auc.shape[1]} cells")
    print(f"  AUC range: [{auc.min():.3f}, {auc.max():.3f}]")

    print("Computing automatic assignment thresholds ...")
    assignment = ac.explore_thresholds(cells_auc, assign_cells=True, n_jobs=8)
    selected = ac.get_threshold_selected(assignment)

    print("\nSelected threshold and assigned cells (first 6 gene sets):")
    for name in list(selected)[:6]:
        n_assigned = len(assignment[name].assignment)
        print(f"  {name:<18} thr={selected[name]:.4f}  "
              f"{n_assigned:>4} cells assigned")

    print("\nBiology sanity check (CD14 markers vs celltype annotation):")
    cd14 = (adata.obs["celltype"].astype(str) == "CD14").values
    cd14_auc = auc[list(gene_sets).index("CD14")]
    mean_cd14 = cd14_auc[cd14].mean()
    mean_other = cd14_auc[~cd14].mean()
    print(f"  mean AUC in CD14 cells:      {mean_cd14:.4f}")
    print(f"  mean AUC in other cells:     {mean_other:.4f}")

    assigned = assignment["CD14"].assignment
    ct = adata.obs["celltype"].astype(str)
    frac_assigned_cd14 = (ct.loc[assigned] == "CD14").mean()
    frac_total_cd14 = cd14.mean()
    print(f"  CD14 fraction among assigned: {frac_assigned_cd14:.1%} "
          f"(vs {frac_total_cd14:.1%} overall)")


if __name__ == "__main__":
    main()
