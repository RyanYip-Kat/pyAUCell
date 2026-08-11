"""End-to-end integration tests on the real PBMC 50k dataset.

These use a cell-type-balanced subset of ``testdata/pbmc50k_data.h5ad`` and
verify that the whole pipeline produces biologically meaningful results: the
CD14 marker gene set must yield higher AUC scores in CD14 cells than in the
rest of the dataset, and the cells assigned by the automatic threshold must be
enriched in CD14.
"""

from __future__ import annotations

from pyaucell import aucell_run, explore_thresholds


def test_pbmc_aucell_run_shape(pbmc_adata, pbmc_gene_sets):
    gene_sets = {"CD14": pbmc_gene_sets["CD14"]}
    cells_auc = aucell_run(pbmc_adata, gene_sets, n_jobs=8, seed=0, verbose=False)
    assert cells_auc.name == "AUC"
    assert cells_auc.get_auc().shape == (1, pbmc_adata.n_obs)
    assert list(cells_auc.row_names) == ["CD14"]


def test_pbmc_cd14_markers_separate_cell_types(pbmc_adata, pbmc_gene_sets):
    gene_sets = {"CD14": pbmc_gene_sets["CD14"]}
    cells_auc = aucell_run(pbmc_adata, gene_sets, n_jobs=8, seed=0, verbose=False)
    auc = cells_auc.get_auc()[0]
    celltype = pbmc_adata.obs["celltype"].astype(str).values

    cd14 = celltype == "CD14"
    mean_cd14 = auc[cd14].mean()
    mean_other = auc[~cd14].mean()

    # CD14 cells should score markedly higher on the CD14 markers.
    assert mean_cd14 > 3 * mean_other, f"{mean_cd14:.4f} vs {mean_other:.4f}"
    assert mean_cd14 > 0.01


def test_pbmc_threshold_assignment_enriches_cd14(pbmc_adata, pbmc_gene_sets):
    gene_sets = {"CD14": pbmc_gene_sets["CD14"]}
    cells_auc = aucell_run(pbmc_adata, gene_sets, n_jobs=8, seed=0, verbose=False)
    out = explore_thresholds(cells_auc, assign_cells=True, n_jobs=8)

    assigned = out["CD14"].assignment
    assert len(assigned) > 0

    celltype = pbmc_adata.obs["celltype"].astype(str)
    frac_assigned_cd14 = (celltype.loc[assigned] == "CD14").mean()
    frac_total_cd14 = (celltype == "CD14").mean()

    # CD14 is a small fraction of the subset, so a good assignment must
    # enrich it substantially.
    assert frac_assigned_cd14 > 2 * frac_total_cd14
    assert frac_assigned_cd14 > 0.3
