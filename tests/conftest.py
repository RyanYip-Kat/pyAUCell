"""Shared pytest fixtures for pyaucell.

Two kinds of fixtures are provided:

- **Synthetic** (fast, deterministic): small dense matrices used for unit
  tests, mirroring the fixtures of the R ``AUCell`` test suite
  (``AUCell/tests/testthat/*.R``).
- **Real** (slow): a subset of ``testdata/pbmc50k_data.h5ad`` used for the
  integration tests and the biology sanity checks.  The subset is loaded once
  per session.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

TESTDATA = Path(__file__).parent.parent / "testdata" / "pbmc50k_data.h5ad"

# --------------------------------------------------------------------------- #
# Synthetic fixtures (mirror the R test suite)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    """A seeded RNG used by the synthetic fixtures."""
    return np.random.default_rng(123)


@pytest.fixture
def synthetic_expr_matrix(rng: np.random.Generator) -> np.ndarray:
    """20 genes x 500 cells matrix replicating the R test fixture.

    Function-scoped: each test gets a fresh copy so that no test can
    accidentally corrupt a shared fixture.
    """
    # Replicate the exact draw used by the R test suite.
    zeros = np.zeros(5000, dtype=float)
    vals = np.random.default_rng(123).integers(1, 4, size=5000).astype(float)
    pool = np.concatenate([zeros, vals])
    rng.shuffle(pool)
    mat = pool.reshape(20, 500)
    return mat


@pytest.fixture
def synthetic_gene_names(synthetic_expr_matrix: np.ndarray) -> list[str]:
    """Gene row names for :data:`synthetic_expr_matrix`."""
    return [f"Gene{i + 1}" for i in range(synthetic_expr_matrix.shape[0])]


@pytest.fixture
def synthetic_cell_names(synthetic_expr_matrix: np.ndarray) -> list[str]:
    """Cell column names for :data:`synthetic_expr_matrix`."""
    return [f"Cell{i + 1}" for i in range(synthetic_expr_matrix.shape[1])]


@pytest.fixture(scope="session")
def bimodal_auc() -> np.ndarray:
    """100 cells, 30% with a clearly higher AUC (well-separated mixture)."""
    rng = np.random.default_rng(0)
    low = np.clip(rng.normal(0.10, 0.02, 70), 0, 1)
    high = np.clip(rng.normal(0.60, 0.05, 30), 0, 1)
    return np.concatenate([low, high])


# --------------------------------------------------------------------------- #
# Real data fixtures (subset of pbmc50k_data.h5ad)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="session")
def pbmc_adata() -> ad.AnnData:
    """A small, cell-type-balanced subset of the PBMC 50k dataset.

    The full file is 58677 x 33421, which is too slow for unit tests.  We
    subsample up to ``n_cells_per_type`` cells of each annotated cell type and
    a deterministic block of ``n_genes`` genes, and load the result into
    memory as a sparse :class:`anndata.AnnData`.
    """
    n_cells_per_type = 40
    n_genes = 5000
    max_cells = 600

    if not TESTDATA.exists():
        pytest.skip(f"test data not found: {TESTDATA}")

    adata = ad.read_h5ad(TESTDATA, backed="r")
    try:
        # Stratified sample of cells, keeping the `celltype` column.
        rng_local = np.random.default_rng(42)
        celltype = adata.obs["celltype"].astype(str)
        chosen: list[str] = []
        for label in sorted(celltype.cat.categories) if hasattr(celltype, "cat") else sorted(set(celltype)):
            idx = celltype.index[celltype == label].tolist()
            if len(idx) > n_cells_per_type:
                idx = list(rng_local.choice(idx, n_cells_per_type, replace=False))
            chosen.extend(idx)
            if len(chosen) >= max_cells:
                break
        chosen = chosen[:max_cells]

        sub = adata[chosen, :n_genes].to_memory()
    finally:
        adata.file.close()

    return sub


@pytest.fixture(scope="session")
def pbmc_gene_sets(pbmc_adata: ad.AnnData) -> dict[str, list[str]]:
    """Marker gene sets derived from the PBMC data.

    For every cell type present in :data:`pbmc_adata` we take the genes that
    are most *specifically* detected in that type: genes whose detection
    frequency inside the type is high relative to the frequency outside it
    (a simple specificity score).  This yields marker gene sets that the
    integration tests use to check that AUC scores separate the cell types.
    """
    x = pbmc_adata.X
    if sp.issparse(x):
        detection = np.asarray((x > 0).astype(np.float32).sum(axis=0)).ravel()
    else:
        detection = np.asarray((x > 0).sum(axis=0), dtype=np.float32)

    n_cells = pbmc_adata.n_obs
    celltype = pbmc_adata.obs["celltype"].astype(str)

    gene_sets: dict[str, list[str]] = {}
    for label in sorted(celltype.unique()):
        mask = (celltype == label).values
        if mask.sum() < 5:
            continue
        if sp.issparse(x):
            freq_in = np.asarray((x[mask] > 0).astype(np.float32).sum(axis=0)).ravel() / mask.sum()
        else:
            freq_in = np.asarray((x[mask] > 0).sum(axis=0), dtype=np.float32) / mask.sum()
        n_other = n_cells - mask.sum()
        freq_out = (detection - freq_in * mask.sum()) / n_other if n_other else np.zeros_like(detection)
        specificity = freq_in / (freq_out + 1e-6)
        specificity[freq_in == 0] = 0.0

        top = np.argsort(-specificity)[:50]
        top = [int(i) for i in top if freq_in[i] > 0]
        gene_sets[label] = [str(pbmc_adata.var_names[i]) for i in top]
    return gene_sets
