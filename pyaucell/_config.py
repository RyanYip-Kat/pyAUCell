"""Global configuration and defaults for pyaucell.

These values mirror the defaults of the R ``AUCell`` package
(see ``DESCRIPTION`` and the function documentation in ``AUCell/R/``).
"""

from __future__ import annotations

#: Default fraction of the total number of genes used to compute the AUC
#: (mirrors ``aucMaxRank = ceiling(0.05 * nrow(rankings))`` in R).
DEFAULT_AUC_MAX_RANK_FRACTION: float = 0.05

#: Default number of worker threads used for parallel sections of the code.
DEFAULT_N_JOBS: int = 8

#: Threshold probability used by :func:`pyaucell.explore_thresholds`
#: (mirrors ``thrP = 0.01`` in R).
DEFAULT_THR_P: float = 0.01

#: Default smallest expected population size (fraction of cells)
#: used when calculating the thresholds.
DEFAULT_SMALLEST_POP_PERCENT: float = 0.25

#: Histogram ``on`` color for :func:`pyaucell.plot_hist`
#: (mirrors R ``onColor = "dodgerblue4"``, given as its hex equivalent because
#: the CSS4 colour name is not available in all matplotlib versions).
PLOT_HIST_ON_COLOR: str = "#104E8B"

#: Histogram ``off`` color for :func:`pyaucell.plot_hist`
#: (mirrors R ``offColor = "slategray2"``; see note above).
PLOT_HIST_OFF_COLOR: str = "#B9D3EE"
