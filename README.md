# pyaucell

A Python port of the R package
[AUCell](https://github.com/aertslab/AUCell): identification of cells with
active gene sets (signatures, modules) in single-cell RNA-seq data.

AUCell uses the **Area Under the Curve (AUC)** to determine whether a subset
of a gene set is enriched among the top-ranked genes of each cell.  Because
the score is computed per cell from a within-cell gene ranking, it is
independent of the gene-expression units and of the library-size
normalisation, exactly as in R.

## Installation

Requirements: **Python >= 3.12**.

### With uv (recommended)

```bash
uv venv --python 3.12        # create a fresh virtual environment
uv sync                      # install the package + dev/test dependencies
source .venv/bin/activate
```

`uv sync` reads `pyproject.toml` (runtime deps) and installs the package
itself.  Use `uv sync --extra test` to also install the test dependencies.

### With pip

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .             # editable install of the package
pip install -e ".[test]"     # + test dependencies
```

Runtime dependencies: `numpy`, `pandas`, `scipy`, `anndata`, `matplotlib`,
`scikit-learn`, `scanpy`, `seaborn`, `networkx`, `joblib`, `rdata`.

## Quickstart

```python
import pyaucell as ac
import anndata as ad

adata = ad.read_h5ad("testdata/pbmc50k_data.h5ad")

# A named dictionary of gene sets (a GMT file can be read with ac.read_gmt).
gene_sets = {
    "CD14_monocytes": ["CD14", "LYZ", "S100A8", "S100A9", "FCGR3A"],
    "T_cells":        ["CD3D", "CD3E", "IL7R"],
}

# One-stop scoring: rankings + AUC (default auc_max_rank = 5% of the genes).
cells_auc = ac.aucell_run(adata, gene_sets, n_jobs=8)

# Optional: automatic assignment thresholds for each gene set.
cells_assignment = ac.explore_thresholds(cells_auc, assign_cells=True, n_jobs=8)

# The AUC score of every gene set per cell:
auc_matrix = cells_auc.get_auc()          # gene sets x cells
selected   = ac.get_threshold_selected(cells_assignment)   # {set: threshold}
assigned   = ac.get_assignments(cells_assignment)          # {set: [cells...]}
```

The pipeline can also be run step by step (identical results to
`aucell_run`):

```python
rankings = ac.build_rankings(adata, n_jobs=8)
cells_auc = ac.calc_auc(gene_sets, rankings, n_jobs=8)
```

## Full pipeline on PBMC data

`scripts/pipeline.py` replicates the
[AUCell vignette](AUCell/vignettes/AUCell.Rmd) workflow on
`testdata/pbmc50k_data.h5ad` (the `celltype` column is used as the cell
annotation).  It produces an analysed `AnnData`, summary tables and all the
vignette figures:

```bash
python scripts/pipeline.py                  # cell-type markers (no GMT needed)
python scripts/pipeline.py --gmt data/h.all.v7.4.symbols.gmt   # MSigDB Hallmark
```

- Outputs go to `./results/` (AnnData), `./results/tables/` and
  `./results/figures/`.
- See **[usage.md](usage.md)** for a figure-by-figure walkthrough.

## R → Python function mapping

| R (AUCell)                        | Python (pyaucell)                    |
|-----------------------------------|--------------------------------------|
| `AUCell_run(exprMat, geneSets)`   | `aucell_run(adata, gene_sets)`       |
| `AUCell_buildRankings`            | `build_rankings`                     |
| `AUCell_calcAUC`                  | `calc_auc`                           |
| `AUCell_exploreThresholds`        | `explore_thresholds`                 |
| `AUCell_assignCells`              | `assign_cells`                       |
| `aucellResults` class             | `AUCellResult` (dataclass)           |
| `getAUC` / `getRanking`           | `.get_auc()` / `.get_ranking()`      |
| `getThresholdSelected`            | `get_threshold_selected`             |
| `getAssignments`                  | `get_assignments`                    |
| `nGenes`                          | `n_genes`                            |
| `subsetGeneSets`                  | `subset_gene_sets`                   |
| `setGeneSetNames`                 | `set_gene_set_names`                 |
| `getSetNames`                     | `get_set_names`                      |
| `getGmt` (GSEABase)               | `read_gmt`                           |
| `orderAUC`                        | `order_auc` (see note)               |
| `binarizeAUC`                     | `binarize_auc`                       |
| `plotGeneCount`                   | `plot_gene_count`                    |
| `AUCell_plotHist`                 | `plot_hist`                          |
| `AUCell_plotTSNE`                 | `plot_tsne`                          |
| `plotEmb_rgb`                     | `plot_emb_rgb`                       |
| `plotTsne_cellProps`              | `plot_tsne_cell_props`               |

### Input format

The R package works on a *genes x cells* matrix.  pyaucell accepts an
:class:`anndata.AnnData` object (the public, recommended input; the matrix is
lazily transposed) or a dense / scipy-sparse matrix already in *genes x cells*
order.  Gene-set names and cell names are taken from `var_names` /
`obs_names`.

### Known divergences from R (documented)

- The ranking tie-breaking is random in both implementations; results are not
  expected to be byte-identical between R and Python (use `seed=` for
  reproducibility within pyaucell).
- `explore_thresholds` uses `sklearn.mixture.GaussianMixture` instead of
  `mixtools::normalmixEM`, and a two-sample KS test against a sampled normal
  (scipy `ks_2samp`) like R's `ks.test`; the fit initialisation differs, so
  the mixture-based thresholds may differ slightly.
- `order_auc` uses a `maxclust` cut of the Ward dendrogram as a
  deterministic stand-in for `dynamicTreeCut::cutreeDynamic`.
- Multi-core execution uses threads (`n_jobs`, default 8) rather than R's
  foreach/doMC.

## Development

Run the tests (synthetic unit tests + integration tests on a subset of
`testdata/pbmc50k_data.h5ad`):

```bash
source .venv/bin/activate
pytest                       # or: pip install -e ".[test]" && pytest
```

The integration tests derive a CD14 monocyte marker gene set from the
`celltype` annotation column of `testdata/pbmc50k_data.h5ad` and verify that
it scores CD14 cells significantly higher than the rest of the dataset.

## License

GPL-3.0-or-later (same as the R AUCell package).
