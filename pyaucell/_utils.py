"""Shared internal helpers for pyaucell.

Contains utilities that do not belong to a single domain module:

- :func:`parallel_map`: a thin, lazy wrapper over
  :class:`concurrent.futures.ThreadPoolExecutor` used to parallelise the
  embarrassingly-parallel sections of the pipeline (per gene-set, per cell
  block).  Numpy / SciPy / scikit-learn release the GIL for most heavy
  operations, so threads give near-linear speedups here without the memory
  overhead of processes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import numpy as np
import scipy.sparse as sp

from pyaucell._config import DEFAULT_N_JOBS

T = TypeVar("T")
R = TypeVar("R")

#: The matrix flavours accepted by pyaucell (dense numpy or scipy sparse).
MatrixT = np.ndarray | sp.spmatrix


def parallel_map(
    func: Callable[[T], R],
    items: Iterable[T],
    n_jobs: int | None = None,
) -> list[R]:
    """Apply ``func`` to every item using up to ``n_jobs`` worker threads.

    The results are returned in the same order as the input.  When
    ``n_jobs`` is ``None`` or ``1`` the items are processed sequentially in
    the calling thread (useful for debugging / deterministic runs).

    Parameters
    ----------
    func:
        Callable to apply to each item.
    items:
        Iterable of items to process.
    n_jobs:
        Number of worker threads.  Defaults to
        :data:`pyaucell._config.DEFAULT_N_JOBS`.

    Returns
    -------
    list[R]
        ``[func(item) for item in items]`` computed across the thread pool.
    """
    n_jobs = DEFAULT_N_JOBS if n_jobs is None else max(1, int(n_jobs))
    items = list(items)
    if n_jobs == 1 or len(items) <= 1:
        return [func(item) for item in items]

    with ThreadPoolExecutor(max_workers=n_jobs) as pool:
        return list(pool.map(func, items))
