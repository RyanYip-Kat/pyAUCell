"""Unit tests for :mod:`pyaucell.plotting`.

Every plotting function must return a :class:`matplotlib.figure.Figure` (or a
list of figures) so that the results can be embedded, saved or inspected
programmatically.  The colour conventions mirror the R AUCell plots.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless backend (safe in CI / notebooks-less envs)

import numpy as np
from matplotlib.figure import Figure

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
from pyaucell.results import AUCellResult
from pyaucell.thresholds import explore_thresholds


def test_plot_gene_count_returns_figure(synthetic_expr_matrix):
    fig = plot_gene_count(synthetic_expr_matrix)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2  # boxplot + histogram


def test_plot_hist_returns_figure_per_gene_set():
    auc = np.array([[0.1, 0.5, 0.9, 0.4]])
    result = AUCellResult(
        matrix=auc, name="AUC", row_names=["s1"], col_names=["c1", "c2", "c3", "c4"]
    )
    figs = plot_hist(result, auc_thr=0.6)
    assert isinstance(figs, list)
    assert len(figs) == 1
    assert isinstance(figs[0], Figure)


def test_plot_threshold_histogram_returns_figure(bimodal_auc):
    fig = plot_threshold_histogram(
        auc=bimodal_auc,
        auc_thrs={"L_k2": 0.17, "minimumDens": 0.45},
        selected=0.45,
        n_breaks=100,
        dens_y=None,
        grid=None,
        k2=None,
        k3=None,
    )
    assert isinstance(fig, Figure)


def test_plot_thresholds_grid_returns_figure(bimodal_auc):
    result = AUCellResult(
        matrix=bimodal_auc[None, :],
        name="AUC",
        row_names=["bimodal"],
        col_names=[f"c{i}" for i in range(len(bimodal_auc))],
    )
    results = explore_thresholds(result, seed=0)
    fig = plot_thresholds_grid(results)
    assert isinstance(fig, Figure)
    # grid is ncols wide; the first panel holds the histogram, the rest are off
    assert len(fig.axes) == 3
    assert fig.axes[0].get_title() == "bimodal"


def test_plot_thresholds_grid_with_three_sets():
    rng = np.random.default_rng(0)
    auc = np.vstack(
        [
            np.clip(rng.normal(0.2, 0.02, 100), 0, 1),
            np.clip(rng.normal(0.5, 0.02, 100), 0, 1),
            np.clip(rng.normal(0.8, 0.02, 100), 0, 1),
        ]
    )
    result = AUCellResult(
        matrix=auc,
        name="AUC",
        row_names=["a", "b", "c"],
        col_names=[f"c{i}" for i in range(100)],
    )
    results = explore_thresholds(result, seed=0)
    fig = plot_thresholds_grid(results, ncols=3)
    assert len(fig.axes) == 3


def test_plot_tsne_returns_figures():
    embedding = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.5], [3.0, 2.0]])
    auc = np.array([[0.1, 0.2, 0.8, 0.9]])
    result = AUCellResult(
        matrix=auc,
        name="AUC",
        row_names=["s1"],
        col_names=["c1", "c2", "c3", "c4"],
    )
    figs = plot_tsne(embedding, cells_auc=result, thresholds={"s1": 0.5})
    assert isinstance(figs, list)
    assert len(figs) > 0
    assert all(isinstance(f, Figure) for f in figs)


def test_plot_emb_rgb_returns_figure():
    embedding = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]])
    auc = np.array([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1]])
    result = AUCellResult(
        matrix=auc, name="AUC", row_names=["r", "g"], col_names=["c1", "c2", "c3"]
    )
    fig = plot_emb_rgb(result, embedding, {"red": ["r"], "green": ["g"]})
    assert isinstance(fig, Figure)


def test_plot_auc_tsne_pass_fail_returns_figure():
    embedding = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]])
    auc = np.array([0.1, 0.9, 0.4])
    fig = plot_auc_tsne_pass_fail(embedding, auc, threshold=0.5, title="CD14")
    assert isinstance(fig, Figure)


def test_plot_embedding_values_returns_figure():
    embedding = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]])
    fig = plot_embedding_values(embedding, np.array([1, 5, 9]), title="mean expr")
    assert isinstance(fig, Figure)


def test_plot_assignment_heatmap_returns_figure():
    data = np.array([[1, 0, 1], [0, 1, 0]])
    fig = plot_assignment_heatmap(data, row_names=["s1", "s2"], col_names=["c1", "c2", "c3"])
    assert isinstance(fig, Figure)


def test_plot_tsne_expression_type(bimodal_auc):
    embedding = np.arange(60, dtype=float).reshape(30, 2)
    auc = np.linspace(0, 1, 30)[None, :]
    result = AUCellResult(
        matrix=auc,
        name="AUC",
        row_names=["CD14 (10g)"],
        col_names=[f"c{i}" for i in range(30)],
    )
    expr = np.ones((1, 30))
    figs = plot_tsne(
        embedding,
        cells_auc=result,
        plots=("expression",),
        expr_mat=expr,
        expr_gene_names=["CD14"],
    )
    assert len(figs) == 1
    assert isinstance(figs[0], Figure)


def test_plot_tsne_cell_props_returns_figure():
    import pandas as pd

    embedding = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.5]])
    cell_info = pd.DataFrame(
        {"celltype": ["a", "b", "a"]}, index=["c1", "c2", "c3"]
    )
    figs = plot_tsne_cell_props(embedding, cell_info)
    assert isinstance(figs, list)
    assert len(figs) == 1  # one figure per column of cell_info
    assert isinstance(figs[0], Figure)
