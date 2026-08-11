"""Visualisation helpers (mirror of the AUCell plotting functions).

Every function returns :class:`matplotlib.figure.Figure` objects so that the
plots can be embedded, saved or further annotated programmatically.  The
colour conventions mirror the R AUCell defaults (``"dodgerblue4"`` /
``"slategray2"`` for the histograms, ``"dodgerblue4"`` / ``"lightgray"`` for
the t-SNE binary plots).
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from scipy.stats import norm

from pyaucell._config import PLOT_HIST_OFF_COLOR, PLOT_HIST_ON_COLOR
from pyaucell.io import extract_expr_matrix
from pyaucell.results import AUCellResult
from pyaucell.thresholds import ThresholdResult, get_threshold_selected


def plot_gene_count(expr_mat, plot_stats: bool = True, verbose: bool = True) -> Figure:
    """Histogram + boxplot of the number of detected genes per cell.

    Mirrors ``plotGeneCount``.  The boxplot (top) and histogram (bottom) show
    how many genes are detected in each cell, which is the quantity to keep in
    mind when choosing ``auc_max_rank``.
    """
    mat, _, _ = extract_expr_matrix(expr_mat)
    counts = np.asarray((mat > 0).sum(axis=0)).ravel()

    fig, (ax_box, ax_hist) = plt.subplots(
        2, 1, figsize=(6, 6), gridspec_kw={"height_ratios": [1, 2]}
    )
    ax_box.boxplot(
        counts,
        orientation="horizontal",
        patch_artist=True,
        boxprops=dict(facecolor="skyblue"),
        widths=0.4,
    )
    ax_box.set_xlim(0, max(float(counts.max()), 1))
    ax_box.set_yticks([])

    ax_hist.hist(counts, bins=30, color="skyblue", edgecolor="white")
    ax_hist.set_xlabel("# of genes")
    ax_hist.set_ylabel("# of cells")
    fig.suptitle("# of genes detected by cell")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def plot_hist(
    cells_auc: AUCellResult,
    auc_thr: float | None = None,
    n_breaks: int = 100,
    on_color: str = PLOT_HIST_ON_COLOR,
    off_color: str = PLOT_HIST_OFF_COLOR,
) -> list[Figure]:
    """Plot the AUC distribution of every gene set as a histogram.

    Mirrors ``AUCell_plotHist``.  Bars at or above ``auc_thr`` are drawn with
    ``on_color``, the rest with ``off_color``.
    """
    if cells_auc.name != "AUC":
        raise ValueError("The first argument should be the output from calc_auc().")
    auc_matrix = cells_auc.get_auc()
    row_names = cells_auc.row_names
    if row_names is None:
        row_names = np.arange(auc_matrix.shape[0])

    if auc_thr is None:
        auc_thr = float(np.max(auc_matrix))

    figs: list[Figure] = []
    for i, name in enumerate(row_names):
        auc = np.asarray(auc_matrix[i, :]).ravel()
        fig, ax = plt.subplots(figsize=(6, 4))
        counts, edges = np.histogram(auc, bins=n_breaks)
        # Bars whose lower edge is at/above the threshold get the on-color,
        # mirroring R's `breaks >= aucThr` (and its cornflowerblue border).
        pass_thr = [e >= auc_thr for e in edges[:-1]]
        colors = [on_color if p else off_color for p in pass_thr]
        borders = ["#6495ED" if p else "#CAE1FF" for p in pass_thr]
        ax.bar(
            edges[:-1],
            counts,
            width=np.diff(edges),
            color=colors,
            edgecolor=borders,  # "cornflowerblue" / "lightsteelblue1"
            align="edge",
        )
        ax.set_xlim(0, max(float(auc.max()), auc_thr))
        ax.set_title(str(name))
        ax.set_xlabel("AUC histogram")
        figs.append(fig)
    return figs


#: Per-method (line colour, label colour, label y-position) used when drawing
#: the threshold lines, mirroring the ``pars`` list in the R ``priv_auc.*``
#: plot section.
_THR_STYLE = {
    "Global_k1": ("#909090", "black", 0.9),
    "L_k2": ("red", "darkred", 0.8),
    "R_k3": ("magenta", "magenta", 0.6),
    "minimumDens": ("blue", "darkblue", 0.4),
    "tenPercentOfMax": ("darkgreen", "darkgreen", 0.9),
    "outlierOfGlobal": ("darkgreen", "darkgreen", 0.9),
}


def plot_threshold_histogram(
    auc: np.ndarray,
    auc_thrs: Mapping[str, float],
    selected: float,
    n_breaks: int = 100,
    dens_y: np.ndarray | None = None,
    grid: np.ndarray | None = None,
    k2: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    k3: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ax: plt.Axes | None = None,
    title: str = "AUC histogram",
) -> Figure:
    """Annotated AUC histogram used by ``explore_thresholds(plot_hist=True)``.

    Overlays the fitted density (blue), the global normal (grey, dashed), the
    left/right mixture components (red / magenta) and the computed thresholds
    as vertical lines (the selected one thicker, with an ``"AUC > X (N cells)"``
    label), mirroring the R AUCell histogram plot.

    Parameters
    ----------
    ax:
        If given, draw onto this axes instead of creating a new figure.
    title:
        Title of the histogram (the gene-set name in the vignette).
    """
    auc = np.asarray(auc).ravel()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
        new_fig = True
    else:
        fig = ax.figure
        new_fig = False

    counts, edges = np.histogram(auc, bins=n_breaks)
    pass_thr = [e >= selected for e in edges[:-1]]
    colors = [PLOT_HIST_ON_COLOR if p else PLOT_HIST_OFF_COLOR for p in pass_thr]
    borders = ["#6495ED" if p else "#CAE1FF" for p in pass_thr]
    ax.bar(
        edges[:-1],
        counts,
        width=np.diff(edges),
        color=colors,
        edgecolor=borders,  # "cornflowerblue" / "lightsteelblue1"
        align="edge",
    )
    hist_max = max(float(counts.max()), 1.0)

    if dens_y is not None and grid is not None and dens_y.max() > 0:
        ax.plot(grid, dens_y * (hist_max / dens_y.max()), color="blue")

    mean_auc = float(np.mean(auc))
    sd_auc = float(np.std(auc, ddof=1))
    xs = np.linspace(float(auc.min()), float(auc.max()), 200)
    if sd_auc > 0:
        gauss = norm.pdf(xs, mean_auc, sd_auc)
        ax.plot(xs, gauss * (hist_max / gauss.max()) * 0.95, color="darkgrey", ls="--")

    if k2 is not None:
        mu, sigma, _ = k2
        comp_l = int(np.argmin(mu))
        comp = norm.pdf(xs, mu[comp_l], sigma[comp_l])
        ax.plot(xs, comp * (hist_max / comp.max()) * 0.95, color="red", ls="--")
    if k3 is not None:
        mu, sigma, _ = k3
        comp_r = int(np.argmax(mu))
        comp = norm.pdf(xs, mu[comp_r], sigma[comp_r])
        ax.plot(xs, comp * (hist_max / comp.max()) * 0.95, color="magenta", ls="--")

    for thr_name, thr in auc_thrs.items():
        is_selected = thr == selected
        col1, col2, pos = _THR_STYLE.get(thr_name, ("grey", "black", 0.9))
        ax.axvline(thr, color=col1, lw=5 if is_selected else 2, ls="-" if is_selected else ":")
        if is_selected:
            x_pos = thr * 1.01 if thr <= 0.8 * float(auc.max()) else 0.0
            ax.text(
                x_pos,
                hist_max * pos,
                f"AUC > {thr:.2g}\n({(auc > thr).sum()} cells)",
                fontsize=8,
                color=col2,
                va="top",
            )

    ax.set_title(title)
    ax.set_xlabel("AUC")
    if new_fig:
        fig.tight_layout()
    return fig


def plot_thresholds_grid(
    threshold_results: Mapping[str, ThresholdResult],
    ncols: int = 3,
) -> Figure:
    """Plot every gene-set AUC histogram in a grid (mirrors R's
    ``par(mfrow=c(3, 3))`` around ``AUCell_exploreThresholds``).

    ``threshold_results`` is the output of
    :func:`pyaucell.explore_thresholds`; each panel uses the histogram data
    stored while computing the thresholds, so no recomputation is needed.
    """
    items = list(threshold_results.items())
    n = len(items)
    nrows = max(1, math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    flat = axes.ravel()
    for i, (name, res) in enumerate(items):
        ax = flat[i]
        data = getattr(res, "_plot_data", None)
        if data is None:
            ax.set_title(str(name))
            continue
        plot_threshold_histogram(
            auc=data["auc"],
            auc_thrs=data["auc_thrs"],
            selected=data["selected"],
            n_breaks=data["n_breaks"],
            dens_y=data["dens_y"],
            grid=data["grid"],
            k2=data["k2"],
            k3=data["k3"],
            ax=ax,
            title=str(name),
        )
    for j in range(n, len(flat)):
        flat[j].axis("off")
    # Empty panels in the grid can make tight_layout warn; that is expected.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout()
    return fig


def plot_tsne(
    embedding: np.ndarray,
    cells_auc: AUCellResult | None = None,
    thresholds: Mapping[str, float | ThresholdResult] | None = None,
    plots: Sequence[str] = ("AUC", "binaryAUC"),
    expr_mat: np.ndarray | None = None,
    expr_gene_names: Sequence[str] | None = None,
    on_color: str = "#104E8B",
    off_color: str = "lightgray",
    alpha_on: float = 1.0,
    alpha_off: float = 0.2,
    cex: float = 1.0,
) -> list[Figure]:
    """Colour an embedding by AUC score, binary activity or expression.

    Mirrors ``AUCell_plotTSNE``.  Supported ``plots`` values:
    ``"AUC"`` (continuous gradient), ``"binaryAUC"`` (cells above the
    threshold coloured) and ``"expression"`` (expression of the marker gene
    matching the gene-set name, with the ``" (Ng)"`` size suffix stripped).
    One figure is returned per gene set and plot type.
    """
    embedding = np.asarray(embedding)
    if cells_auc is None:
        raise ValueError("cellsAUC should be provided to colour the embedding.")

    auc_matrix = cells_auc.get_auc()
    row_names = cells_auc.row_names
    if row_names is None:
        row_names = np.arange(auc_matrix.shape[0])

    thr_values = _resolve_thresholds(thresholds)

    expr_mat = np.asarray(expr_mat) if expr_mat is not None else None
    expr_names = list(expr_gene_names) if expr_gene_names is not None else None

    figs: list[Figure] = []
    for i, name in enumerate(row_names):
        auc_row = np.asarray(auc_matrix[i, :]).ravel()
        for plot_type in plots:
            fig, ax = plt.subplots(figsize=(6, 5))
            plot_type_l = plot_type.lower()
            if plot_type_l in ("auc", "continuous", "cont"):
                ax.scatter(embedding[:, 0], embedding[:, 1], c=auc_row, cmap=_AUC_CMAP, s=cex * 10)
                ax.set_title(str(name))
                ax.set_xlabel("Gene set activity (AUC)")
            elif plot_type_l in ("binary", "binaryauc"):
                thr = thr_values.get(name) if thr_values else None
                assigned = auc_row > (thr if thr is not None else 0.5)
                on = np.nonzero(assigned)[0]
                off = np.nonzero(~assigned)[0]
                if len(off):
                    ax.scatter(embedding[off, 0], embedding[off, 1], c=off_color, s=cex * 10, alpha=alpha_off)
                if len(on):
                    ax.scatter(embedding[on, 0], embedding[on, 1], c=on_color, s=cex * 10, alpha=alpha_on)
                txt = "Cells with AUC > " + (f"{thr:.2f}" if thr is not None else "threshold")
                ax.set_title(str(name))
                ax.set_xlabel(txt)
            elif plot_type_l == "expression":
                # R: strip the " (Ng)" size suffix and look up the marker gene.
                gene = re.sub(r"\s\(\d+g\)", "", str(name))
                if expr_mat is None or expr_names is None or gene not in expr_names:
                    ax.set_title(f"{gene} (expression not available)")
                    figs.append(fig)
                    continue
                expr_vals = expr_mat[expr_names.index(gene), :]
                ax.scatter(embedding[:, 0], embedding[:, 1], c=expr_vals, cmap=_EXPR_CMAP, s=cex * 10)
                ax.set_title(f"{gene} expression")
                ax.set_xlabel("")
            else:
                continue
            figs.append(fig)
    return figs


def plot_auc_tsne_pass_fail(
    embedding: np.ndarray,
    auc_values: np.ndarray,
    threshold: float,
    title: str = "",
    n_breaks: int = 5,
    sub: str = "Pink/red cells pass the threshold",
    cex: float = 1.0,
    ax: plt.Axes | None = None,
) -> Figure:
    """Colour an embedding by AUC, splitting cells into pass / fail groups.

    Mirrors the custom t-SNE loop in the AUCell vignette: cells below the
    threshold are coloured with a black->blue->skyblue gradient and cells
    above it with a pink->magenta->red gradient, each cut into ``n_breaks``
    levels.
    """
    embedding = np.asarray(embedding)
    auc_values = np.asarray(auc_values).ravel()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
        new_fig = True
    else:
        fig = ax.figure
        new_fig = False

    pal_neg = LinearSegmentedColormap.from_list("", ["black", "blue", "skyblue"])(np.linspace(0, 1, n_breaks))
    pal_pos = LinearSegmentedColormap.from_list("", ["pink", "magenta", "red"])(np.linspace(0, 1, n_breaks))

    cell_colors = np.zeros((len(auc_values), 4))
    pass_mask = auc_values > threshold
    for group_mask, palette in ((~pass_mask, pal_neg), (pass_mask, pal_pos)):
        idx = np.nonzero(group_mask)[0]
        if len(idx) == 0:
            continue
        vals = auc_values[idx]
        edges = np.linspace(float(vals.min()), float(vals.max()) + 1e-9, n_breaks + 1)
        bins = np.clip(np.digitize(vals, edges) - 1, 0, n_breaks - 1)
        cell_colors[idx] = palette[bins]

    ax.scatter(embedding[:, 0], embedding[:, 1], c=cell_colors, s=cex * 10, linewidths=0)
    ax.set_title(title)
    ax.set_xlabel(sub)
    if new_fig:
        fig.tight_layout()
    return fig


def plot_embedding_values(
    embedding: np.ndarray,
    values: np.ndarray,
    title: str = "",
    palette: Sequence[str] = ("black", "red"),
    n_breaks: int = 10,
    sub: str = "",
    cex: float = 1.0,
    ax: plt.Axes | None = None,
) -> Figure:
    """Colour an embedding by a numeric value, cut into ``n_breaks`` levels.

    Mirrors the vignette's mean-expression / nGenes-per-cell t-SNE plots
    (``colorRampPalette(...)(nBreaks)`` + ``cut(..., breaks=nBreaks)``).
    """
    embedding = np.asarray(embedding)
    values = np.asarray(values).ravel()
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
        new_fig = True
    else:
        fig = ax.figure
        new_fig = False

    cmap = LinearSegmentedColormap.from_list("", list(palette))
    palette_colors = cmap(np.linspace(0, 1, n_breaks))
    edges = np.linspace(float(values.min()), float(values.max()) + 1e-9, n_breaks + 1)
    bins = np.clip(np.digitize(values, edges) - 1, 0, n_breaks - 1)
    cell_colors = palette_colors[bins]

    ax.scatter(embedding[:, 0], embedding[:, 1], c=cell_colors, s=cex * 10, linewidths=0)
    ax.set_title(title)
    if sub:
        ax.set_xlabel(sub)
    if new_fig:
        fig.tight_layout()
    return fig


def plot_assignment_heatmap(
    binary_matrix: np.ndarray,
    row_names: Sequence[str] | None = None,
    col_names: Sequence[str] | None = None,
    title: str = "Cell assignment",
    cmap: str = "Greys",
    ax: plt.Axes | None = None,
) -> Figure:
    """Incidence heatmap of the cell assignment (mirror of ``NMF::aheatmap``
    with ``color="black"``, ``scale="none"``, ``legend=FALSE``)."""
    data = np.asarray(binary_matrix)
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(5, data.shape[1] * 0.2), max(3, data.shape[0] * 0.4)))
        new_fig = True
    else:
        fig = ax.figure
        new_fig = False

    ax.imshow(data, cmap=cmap, aspect="auto")
    ax.set_title(title)
    if row_names is not None:
        ax.set_yticks(range(data.shape[0]))
        ax.set_yticklabels([str(r) for r in row_names], fontsize=7)
    if col_names is not None:
        ax.set_xticks(range(data.shape[1]))
        ax.set_xticklabels([str(c) for c in col_names], rotation=90, fontsize=6)
    if new_fig:
        fig.tight_layout()
    return fig


def plot_emb_rgb(
    auc_mat: AUCellResult,
    embedding: np.ndarray,
    gene_sets_by_col: Mapping[str, Sequence[str]] | Sequence[str],
    auc_type: str = "AUC",
    auc_max_contrast: float = 0.8,
    off_color: str = "#c0c0c030",
    show_plot: bool = True,
) -> Figure | None:
    """Colour the embedding in RGB by the activity of up to 3 gene-set groups.

    Mirrors ``plotEmb_rgb``: the average AUC (or binary activity) of the gene
    sets assigned to each channel (``"red"``, ``"green"``, ``"blue"``) is
    converted into an RGB colour per cell.
    """
    auc_matrix = np.asarray(auc_mat.get_auc())
    row_names = auc_mat.row_names
    if row_names is None:
        row_names = np.arange(auc_matrix.shape[0])
    row_to_pos = {str(name): i for i, name in enumerate(row_names)}

    groups: dict[str, list[str]]
    if isinstance(gene_sets_by_col, Mapping):
        groups = {str(k): [str(s) for s in v] for k, v in gene_sets_by_col.items()}
    else:
        labels = ["red", "green", "blue"][: len(gene_sets_by_col)]
        groups = {c: [str(gene_sets_by_col[i])] for i, c in enumerate(labels)}

    n_cells = auc_matrix.shape[1]
    binary = auc_type.lower() in ("binary", "bin")
    channels: dict[str, np.ndarray] = {}
    for color in ("red", "green", "blue"):
        sets = [s for s in groups.get(color, []) if s in row_to_pos]
        if not sets:
            channels[color] = np.zeros(n_cells)
            continue
        rows = np.vstack([auc_matrix[row_to_pos[s], :] for s in sets])
        if binary:
            chan = rows.mean(axis=0)
        else:
            avg = rows.mean(axis=0)
            maxv = avg.max() * auc_max_contrast
            chan = np.clip(avg / maxv, 0.0, 1.0) if maxv > 0 else np.zeros(n_cells)
        channels[color] = chan

    rgb = np.column_stack([channels[c] for c in ("red", "green", "blue")])
    rgba = np.column_stack([rgb, np.full(n_cells, 0.8)])

    fig: Figure | None = None
    if show_plot:
        embedding = np.asarray(embedding)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(embedding[:, 0], embedding[:, 1], c=rgba, s=8)
        ax.set_title("RGB: average gene-set activity")
    return fig


def plot_tsne_cell_props(
    tSNE: np.ndarray,
    cell_info: pd.DataFrame,
    col_vars: Mapping[str, Mapping[str, str]] | None = None,
    cex: float = 1.0,
    sub: str = "",
) -> list[Figure]:
    """Colour the embedding by the values of each cell-info column.

    Mirrors ``plotTsne_cellProps``: numeric columns are drawn as a gradient,
    categorical columns with one colour per level.
    """
    tSNE = np.asarray(tSNE)
    cell_info = pd.DataFrame(cell_info)
    figs: list[Figure] = []
    for var in cell_info.columns:
        fig, ax = plt.subplots(figsize=(6, 5))
        vals = cell_info[var]
        if pd.api.types.is_numeric_dtype(vals):
            sc = ax.scatter(tSNE[:, 0], tSNE[:, 1], c=vals.to_numpy(dtype=float), cmap="YlOrRd", s=cex * 10)
            fig.colorbar(sc, ax=ax, label=str(var))
        else:
            cats = vals.astype(str).to_numpy()
            levels = list(dict.fromkeys(cats))
            # tab20 avoids repeating colours when there are many levels
            # (e.g. the 17 cell types of the PBMC subset).
            palette_cmap = plt.cm.tab20 if len(levels) > 10 else plt.cm.tab10
            palette = palette_cmap(np.linspace(0, 1, len(levels)))
            level_to_color = dict(zip(levels, palette))
            ax.scatter(tSNE[:, 0], tSNE[:, 1], c=[level_to_color[c] for c in cats], s=cex * 10)
            # legend, mirroring plotTsne_cellProps
            handles = [
                plt.Line2D(
                    [0], [0], marker="o", color="w",
                    markerfacecolor=level_to_color[level], markersize=6, label=level,
                )
                for level in levels
            ]
            ax.legend(
                handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left",
                fontsize=7, frameon=False,
            )
        ax.set_title(str(var))
        if sub:
            ax.set_xlabel(sub)
        figs.append(fig)
    return figs


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

#: Gradient used for the continuous AUC t-SNE plots (mirrors the R default
#: ``colorRampPalette(c("mistyrose", "red"))``).
_AUC_CMAP = LinearSegmentedColormap.from_list("auc_gradient", ["mistyrose", "red"])

#: Gradient used for the expression t-SNE plots (mirrors the R default
#: ``exprCols = c("goldenrod1", "darkorange", "brown")``, given as hex because
#: the CSS4 names are not all available in this matplotlib).
_EXPR_CMAP = LinearSegmentedColormap.from_list(
    "expression_gradient", ["#FFC125", "#FF8C00", "#A52A2A"]
)


def _resolve_thresholds(
    thresholds: Mapping[str, float | ThresholdResult] | None,
) -> dict[str, float] | None:
    """Normalise a thresholds mapping into ``{name: float}``."""
    if thresholds is None:
        return None
    if all(isinstance(v, ThresholdResult) for v in thresholds.values()):
        return get_threshold_selected(thresholds)  # type: ignore[arg-type]
    return {str(k): float(v) for k, v in thresholds.items()}
