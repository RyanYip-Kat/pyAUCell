"""Automatic assignment thresholds for gene sets (mirror of
``AUCell_exploreThresholds``).

For every gene set the distribution of its per-cell AUC values is explored by
fitting several distributions — a global normal, 2- and 3-component Gaussian
mixtures (``sklearn`` replaces ``mixtools``), and the kernel density curve —
and a single "best" assignment threshold is selected.

The algorithm is a faithful structural port of the R function
``.auc_assignmnetThreshold_v6``; the statistical primitives are the scipy /
scikit-learn equivalents (documented divergences in ``findings.md`` §4.3):
``normalmixEM`` -> :class:`sklearn.mixture.GaussianMixture`,
``density`` -> :func:`_r_density` (R ``bw.nrd0`` bandwidth),
``ks.test`` -> :func:`scipy.stats.kstest` (one-sample vs theoretical normal),
``qnorm`` -> :func:`scipy.stats.norm.ppf`.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import ks_2samp, norm

from pyaucell._config import DEFAULT_N_JOBS
from pyaucell._utils import MatrixT, parallel_map
from pyaucell.results import AUCellResult

#: Above this number of cells the per-gene-set AUC distribution is subsampled
#: before fitting the density / Gaussian mixtures / KS test.  The threshold is
#: a distributional estimate, so a few thousand points give essentially the
#: same result while bounding the runtime on full-size datasets.
_THRESHOLD_MAX_SAMPLES = 10_000


@dataclass
class ThresholdResult:
    """Thresholds and cell assignment computed for a single gene set.

    Attributes
    ----------
    selected:
        The automatically selected AUC threshold (cells with ``AUC > selected``
        are considered "active").  ``None`` when no threshold was available.
    thresholds:
        Mapping ``{method_name: threshold_value}`` with every threshold
        computed for this gene set (e.g. ``"Global_k1"``, ``"L_k2"``,
        ``"R_k3"``, ``"minimumDens"``, ...).
    comment:
        Free-text notes about the distribution of the AUC values.
    assignment:
        Names of the cells that pass ``selected``.
    """

    selected: float | None
    thresholds: dict[str, float] = field(default_factory=dict)
    comment: str = ""
    assignment: list[str] = field(default_factory=list)

    #: Internal: the data needed to redraw the annotated AUC histogram for
    #: this gene set (used by :func:`pyaucell.plot_thresholds_grid`).  Not
    #: part of the public API.
    _plot_data: dict | None = field(default=None, repr=False, compare=False)


def explore_thresholds(
    cells_auc: AUCellResult | MatrixT,
    thr_p: float = 0.01,
    smallest_pop_percent: float = 0.25,
    plot_hist: bool = False,
    dens_adjust: float = 2.0,
    assign_cells: bool = False,
    n_breaks: int = 100,
    verbose: bool = True,
    n_jobs: int | None = None,
    seed: int | None = 0,
) -> dict[str, ThresholdResult] | tuple[dict[str, ThresholdResult], object]:
    """Compute an assignment threshold for every gene set.

    Parameters
    ----------
    cells_auc:
        The ``AUCellResult`` returned by :func:`pyaucell.calc_auc`, or a
        dense ``(gene sets x cells)`` AUC matrix.
    thr_p:
        Tail probability used to determine outliers in each fitted
        distribution (mirrors R ``thrP = 0.01``).
    smallest_pop_percent:
        Expected size of the smallest cell population, as a fraction of the
        dataset, used by some of the thresholds.
    plot_hist:
        If ``True``, plot the AUC histogram for every gene set together with
        the fitted distributions and threshold lines.
    dens_adjust:
        Bandwidth adjustment for the density estimate (R ``densAdjust``).
    assign_cells:
        If ``True``, return the list of cells passing the selected threshold
        in ``ThresholdResult.assignment``.
    n_breaks:
        Number of histogram bins.
    verbose:
        Reserved for progress messages.
    n_jobs:
        Number of worker threads used for the per-gene-set computations.
        Defaults to 8.
    seed:
        Random seed for the Gaussian-mixture initialisation (``None`` uses
        the global RNG).  Defaults to 0 for reproducible thresholds.

    Returns
    -------
    dict[str, ThresholdResult] | tuple[dict[str, ThresholdResult], Figure]
        A mapping from gene-set name to its :class:`ThresholdResult`.  When
        ``plot_hist=True`` a tuple ``(results, figure)`` is returned, with
        ``figure`` being the grid of AUC histograms (mirroring R's
        ``par(mfrow=c(3,3))``).
    """
    auc_matrix, row_names, col_names = _get_auc_matrix(cells_auc)

    row_sums = np.asarray(auc_matrix.sum(axis=1)).ravel()
    zero_rows = np.nonzero(row_sums == 0)[0]
    if len(zero_rows) > 0:
        names = (
            [str(row_names[i]) for i in zero_rows]
            if row_names is not None
            else [str(i) for i in zero_rows]
        )
        warnings.warn(
            "Skipping genesets with all AUC 0: " + ", ".join(names),
            UserWarning,
        )
    keep = row_sums > 0
    auc_matrix = auc_matrix[keep]
    if row_names is not None:
        row_names = np.asarray(row_names)[keep]
    else:
        row_names = np.arange(auc_matrix.shape[0])

    n_jobs = DEFAULT_N_JOBS if n_jobs is None else n_jobs
    names = [str(name) for name in row_names]

    def _work(i: int) -> ThresholdResult:
        auc_row = np.asarray(auc_matrix[i, :]).ravel()
        return _threshold_for_row(
            auc_row,
            thr_p=thr_p,
            smallest_pop_percent=smallest_pop_percent,
            dens_adjust=dens_adjust,
            n_breaks=n_breaks,
            seed=seed,
        )

    results = parallel_map(_work, range(len(names)), n_jobs=n_jobs)

    out: dict[str, ThresholdResult] = {}
    for i, name in enumerate(names):
        res = results[i]
        if not assign_cells:
            res.assignment = []
        elif col_names is not None:
            auc_row = np.asarray(auc_matrix[i, :]).ravel()
            if res.selected is not None:
                res.assignment = [
                    str(col_names[j])
                    for j in np.nonzero(auc_row > res.selected)[0]
                ]
            else:
                res.assignment = []
        out[name] = res

    if plot_hist:
        # Mirror R's plotHist=TRUE: render the per-gene-set histograms in a
        # grid (par(mfrow=c(3,3))) and return it alongside the results.
        from pyaucell.plotting import plot_thresholds_grid

        fig = plot_thresholds_grid(out)
        return out, fig
    return out


def assign_cells(
    cells_auc: AUCellResult | MatrixT,
    thresholds: Mapping[str, float],
    n_jobs: int | None = None,
) -> dict[str, ThresholdResult]:
    """Assign cells to gene sets using explicit thresholds.

    Mirrors ``AUCell_assignCells``: for every gene set, the cells with
    ``AUC > threshold`` are reported as its assignment.

    Parameters
    ----------
    cells_auc:
        An ``AUCellResult`` (``name="AUC"``) or a dense AUC matrix.
    thresholds:
        Mapping ``{gene_set_name: threshold}``.
    n_jobs:
        Number of worker threads.  Defaults to 8.

    Returns
    -------
    dict[str, ThresholdResult]
        One :class:`ThresholdResult` per gene set, with ``selected`` set to
        the given threshold and ``assignment`` to the passing cells.
    """
    auc_matrix, row_names, col_names = _get_auc_matrix(cells_auc)
    n_jobs = DEFAULT_N_JOBS if n_jobs is None else n_jobs

    def _work(name: str) -> ThresholdResult:
        row_pos = int(np.nonzero(np.asarray(row_names) == name)[0][0])
        auc_row = np.asarray(auc_matrix[row_pos, :]).ravel()
        thr = thresholds.get(name)
        if thr is None:
            return ThresholdResult(selected=None)
        assigned = (
            [str(col_names[i]) for i in np.nonzero(auc_row > thr)[0]]
            if col_names is not None
            else [str(i) for i in np.nonzero(auc_row > thr)[0]]
        )
        return ThresholdResult(selected=float(thr), assignment=assigned)

    names = [str(name) for name in row_names]
    results = parallel_map(_work, names, n_jobs=n_jobs)
    return dict(zip(names, results))


def get_threshold_selected(
    thresholds_results: Mapping[str, ThresholdResult],
) -> dict[str, float]:
    """Extract the selected threshold of every gene set.

    Mirrors ``getThresholdSelected``.
    """
    return {name: res.selected for name, res in thresholds_results.items()}


def get_assignments(
    thresholds_results: Mapping[str, ThresholdResult],
) -> dict[str, list[str]]:
    """Extract the cell assignment of every gene set.

    Mirrors ``getAssignments``.
    """
    return {name: res.assignment for name, res in thresholds_results.items()}


# --------------------------------------------------------------------------- #
# Internals
# --------------------------------------------------------------------------- #


def _get_auc_matrix(
    cells_auc: AUCellResult | MatrixT,
) -> tuple[MatrixT, np.ndarray | None, np.ndarray | None]:
    """Normalise the ``cells_auc`` input into (matrix, row_names, col_names)."""
    if isinstance(cells_auc, AUCellResult):
        if cells_auc.name != "AUC":
            raise ValueError("cellsAUC should contain the AUC values.")
        return cells_auc.get_auc(), cells_auc.row_names, cells_auc.col_names
    if isinstance(cells_auc, np.ndarray):
        return cells_auc, np.arange(cells_auc.shape[0]), np.arange(cells_auc.shape[1])
    raise TypeError(
        "cellsAUC should be an AUCellResult or a dense AUC matrix, "
        f"got {type(cells_auc).__name__}."
    )


def _threshold_for_row(
    auc: np.ndarray,
    thr_p: float,
    smallest_pop_percent: float,
    dens_adjust: float,
    n_breaks: int,
    seed: int | None,
) -> ThresholdResult:
    """Port of ``.auc_assignmnetThreshold_v6`` for a single AUC vector."""
    auc = np.asarray(auc, dtype=float).ravel()
    n_cells = len(auc)
    # On large datasets the threshold is a distributional estimate: subsample
    # to bound the cost of the density / Gaussian-mixture / KS steps.  The cell
    # assignment itself is computed on the full AUC vector by the caller, and
    # the qnorm probabilities below keep the full cell count (as in R).
    if n_cells > _THRESHOLD_MAX_SAMPLES:
        idx = np.random.default_rng(seed).choice(
            n_cells, _THRESHOLD_MAX_SAMPLES, replace=False
        )
        auc = auc[idx]
    n_used = len(auc)
    skip_global = True
    skip_red = False
    skip_small_dens = False
    comment = ""
    auc_thrs: dict[str, float] = {}

    not_pop_percent = 1.0 - smallest_pop_percent

    # R: signif(sum(auc > 0.20)/length(auc), 2) — round to 2 *significant*
    # digits (not 2 decimals).
    high_val_cells = float(f"{(auc > 0.20).sum() / n_used:.2g}")
    if high_val_cells < 0.05:
        comment += (
            f"Few cells have high AUC values "
            f"({high_val_cells}% cells with AUC> 0.20). "
        )

    if (auc == 0).sum() > n_used * not_pop_percent:
        skip_global = False
        comment += (
            f"{round((auc == 0).sum() / n_used * 100)}% "
            f"(more than {not_pop_percent}%) of AUC are zero. "
        )

    mean_auc = float(np.mean(auc))
    sd_auc = float(np.std(auc, ddof=1))
    # R: ks.test(auc, rnorm(max(100, length(auc)), mean, sd), alternative="less")
    # is a *two-sample* test against a sampled normal; replicate it with
    # scipy's ks_2samp (a one-sample test against the theoretical CDF would
    # use a different null distribution).
    normal_sample = np.random.default_rng(seed).normal(
        mean_auc, sd_auc, size=max(100, n_cells)
    )
    _, ks_p = ks_2samp(auc, normal_sample, alternative="less")
    if sd_auc > 0 and not (ks_p < 0.01):  # AUC might follow a normal distribution
        comment += "The AUC might follow a normal distribution (random gene-set?). "
        skip_global = False
        auc_thrs["outlierOfGlobal"] = float(
            norm.ppf(1 - thr_p / n_cells, loc=mean_auc, scale=sd_auc)
        )

    if auc.max() > 0:
        hist_counts = _hist_counts(np.concatenate([[0.0], auc / auc.max()]), n_breaks)
        total = int(hist_counts.sum())
        if total > 0:
            if hist_counts[:5].sum() / total >= not_pop_percent * 0.75:
                skip_global = False
                skip_red = True
                skip_small_dens = True
            if hist_counts[:10].sum() / total >= not_pop_percent * 0.50:
                skip_small_dens = True
                skip_global = False
                auc_thrs["tenPercentOfMax"] = float(auc.max() * 0.10)

    grid, dens_y = _r_density(auc, adjust=dens_adjust, cut=0.0)
    infl = np.diff(np.sign(np.diff(dens_y)))
    maxima = np.nonzero(infl == -2)[0]
    minima = np.nonzero(infl == 2)[0]

    global_max = (
        int(maxima[np.argmax(dens_y[maxima])]) if len(maxima) > 0 else -1
    )
    small_min: int | None = None
    if not skip_small_dens:
        below = minima[minima < global_max]
        if len(below) > 0:
            small_min = int(below[-1])
    minima_final = ([small_min] if small_min is not None else []) + minima[
        minima > global_max
    ].tolist()

    dens_trh: float | None = None
    if len(minima_final) > 0:
        dens_trh = float(grid[min(minima_final)])
        if len(maxima) > 0:
            next_maxs = maxima[grid[maxima] > dens_trh]
            if len(next_maxs) > 0 and dens_y[next_maxs].max() / dens_y.max() < 0.05:
                dens_trh = None

    sorted_auc = np.sort(auc)
    global_distr = {
        "mu": [mean_auc, np.nan],
        "sigma": [sd_auc, np.nan],
        "x": sorted_auc,
    }

    k2 = _fit_mixture(sorted_auc, k=2, seed=seed)
    k3 = _fit_mixture(sorted_auc, k=3, seed=seed)

    if k2 is None and k3 is None:
        if (auc == 0).sum() < n_used * not_pop_percent * 0.5:
            skip_global = False
    if k2 is not None:
        mu, sigma, lam = k2
        comp_l = int(np.argmin(mu))
        comp_r = int(np.argmax(mu))
        height1 = 0.4 / sigma[comp_l] * lam[comp_l]
        height2 = 0.4 / sigma[comp_r] * lam[comp_r]
        taller = height1 < height2
        global_incl_in_first = global_distr["mu"][0] < mu[comp_l] + 1.5 * sigma[comp_l]
        included_in_global = (
            mu[comp_l] > global_distr["mu"][0] - global_distr["sigma"][0]
        ) and (mu[comp_r] < global_distr["mu"][0] + global_distr["sigma"][0])
        if taller or (global_incl_in_first and included_in_global):
            skip_global = False
            if global_incl_in_first and included_in_global:
                comment += "The global distribution overlaps the partial distributions. "
            if taller and not included_in_global:
                comment += "The right distribution is taller. "

    gl_prob = 1 - (thr_p / n_cells + smallest_pop_percent)
    if sd_auc > 0:
        auc_thrs["Global_k1"] = float(norm.ppf(gl_prob, loc=mean_auc, scale=sd_auc))
    if k2 is not None and k2[1][int(np.argmin(k2[0]))] > 0:
        k2_l = int(np.argmin(k2[0]))
        auc_thrs["L_k2"] = float(
            norm.ppf(1 - thr_p / n_cells, loc=k2[0][k2_l], scale=k2[1][k2_l])
        )
    if k3 is not None and k3[1][int(np.argmax(k3[0]))] > 0:
        k3_r = int(np.argmax(k3[0]))
        k3_thr = norm.ppf(thr_p, loc=k3[0][k3_r], scale=k3[1][k3_r])
        if k3_thr > 0:
            auc_thrs["R_k3"] = float(k3_thr)
    if dens_trh is not None:
        auc_thrs["minimumDens"] = dens_trh

    # ---- automatic selection (mirror the R skip logic) ------------------ #
    filtered = {k: v for k, v in auc_thrs.items() if not np.isnan(v)}
    if skip_global:
        filtered = {k: v for k, v in filtered.items() if k != "Global_k1"}
    if skip_red:
        filtered = {k: v for k, v in filtered.items() if k != "L_k2"}

    selected: float
    if filtered:
        selected = float(max(filtered.values()))
    else:
        full = {k: v for k, v in auc_thrs.items() if not np.isnan(v)}
        selected = float(max(full.values())) if full else 1.0

    if "minimumDens" in filtered:
        selected = filtered["minimumDens"]

    assignment: list[str] = []
    # Store everything needed to redraw the annotated histogram later (see
    # pyaucell.plotting.plot_thresholds_grid).  The plot section of the R
    # function uses the full, non-NaN threshold set.
    plot_data = {
        "auc": auc,
        "auc_thrs": {k: v for k, v in auc_thrs.items() if not np.isnan(v)},
        "selected": selected,
        "n_breaks": n_breaks,
        "dens_y": dens_y,
        "grid": grid,
        "k2": k2,
        "k3": k3,
    }
    return ThresholdResult(
        selected=selected,
        thresholds={k: float(v) for k, v in filtered.items()},
        comment=comment,
        assignment=assignment,
        _plot_data=plot_data,
    )


# --------------------------------------------------------------------------- #
# Statistical helpers
# --------------------------------------------------------------------------- #


def _r_bw_nrd0(x: np.ndarray) -> float:
    """R's default bandwidth rule ``bw.nrd0``."""
    n = len(x)
    hi = float(np.std(x, ddof=1))
    q1, q3 = np.quantile(x, [0.25, 0.75])
    lo = min(hi, (q3 - q1) / 1.34)
    if lo == 0:
        lo = hi if hi != 0 else (abs(float(x[0])) if abs(float(x[0])) != 0 else 1.0)
    return 0.9 * lo * n ** (-0.2)


def _r_density(x: np.ndarray, adjust: float = 2.0, n: int = 512, cut: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Replicate R's ``density(x, adjust, n, cut)`` with a Gaussian kernel."""
    x = np.asarray(x, dtype=float)
    n_pts = len(x)
    bw = adjust * _r_bw_nrd0(x)
    if bw == 0:
        bw = 1e-6
    lo = float(np.min(x)) - cut * bw
    hi = float(np.max(x)) + cut * bw
    grid = np.linspace(lo, hi, n)
    # float32 halves the (n x n_pts) workspace and speeds up the kernel sum on
    # large inputs, with negligible effect on the density values.
    z = (grid[:, None].astype(np.float32) - x[None, :].astype(np.float32)) / bw
    y = (
        np.sum(np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi), axis=1, dtype=np.float64)
        / (n_pts * bw)
    )
    return grid, y


def _hist_counts(v: np.ndarray, breaks: int) -> np.ndarray:
    """Histogram counts (approximation of R's ``hist(..., plot=FALSE)$count``)."""
    counts, _ = np.histogram(v, bins=breaks)
    return counts


def _fit_mixture(
    x: np.ndarray, k: int, seed: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit a k-component Gaussian mixture; return (mu, sigma, lambda).

    scikit-learn replaces R's ``mixtools::normalmixEM``; the fitted
    parameters may differ slightly because of the different initialisation.
    """
    from sklearn.mixture import GaussianMixture

    x2 = np.asarray(x, dtype=float).reshape(-1, 1)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gmm = GaussianMixture(
                n_components=k,
                random_state=seed,
                covariance_type="full",
                max_iter=200,
            ).fit(x2)
        mu = gmm.means_[:, 0]
        sigma = np.sqrt(gmm.covariances_[:, 0, 0])
        lam = gmm.weights_
    except (ValueError, FloatingPointError):
        return None
    return mu, sigma, lam
