"""Container for AUCell results.

The R ``AUCell`` package stores the output of ``AUCell_buildRankings`` and
``AUCell_calcAUC`` in an ``aucellResults`` S4 object holding a single assay
(``"ranking"`` or ``"AUC"``) plus the number of detected genes per cell.
:class:`AUCellResult` is the Python equivalent: a lightweight, immutable-by-
convention container that mirrors the R accessors (``getAUC``, ``getRanking``)
and the subsetting behaviour used throughout the AUCell vignette (e.g.
``cells_AUC[geneSetName, ]``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from pyaucell._utils import MatrixT

# A single index for one axis of the matrix.  ``None`` means "all".
_Index = int | slice | str | list[str] | list[int] | np.ndarray | None


@dataclass
class AUCellResult:
    """Holds either the per-cell gene ranking or the gene-set AUC matrix.

    Attributes
    ----------
    matrix:
        The assay matrix.  Rows are genes (``name="ranking"``) or gene sets
        (``name="AUC"``), columns are cells.
    name:
        One of ``"ranking"`` or ``"AUC"``, mirroring the R assay name.
    n_genes_detected:
        Number of detected genes per cell (population-level statistics),
        stored as in the R object.  Carried over unchanged by row/column
        subsetting, exactly like the R ``nGenesDetected`` slot.
    feature_type:
        Label for the rows (e.g. ``"genes"``).  Only used for naming.
    row_names:
        Labels for the matrix rows (gene sets or genes).  ``None`` if unknown.
    col_names:
        Labels for the matrix columns (cells).  ``None`` if unknown.
    dim_names:
        Names of the two axes, mirroring R's ``names(dimnames(...))``.
    """

    matrix: MatrixT
    name: str
    n_genes_detected: np.ndarray | None = None
    feature_type: str = "genes"
    row_names: list[str] | np.ndarray | None = None
    col_names: list[str] | np.ndarray | None = None
    dim_names: tuple[str, str] | None = None

    def __post_init__(self) -> None:
        if self.name not in ("AUC", "ranking"):
            raise ValueError(
                f"'name' should be 'AUC' or 'ranking', got {self.name!r}."
            )
        if self.dim_names is None:
            row_axis = "gene sets" if self.name == "AUC" else self.feature_type
            self.dim_names = (row_axis, "cells")
        if self.row_names is not None:
            self.row_names = np.asarray(self.row_names)
        if self.col_names is not None:
            self.col_names = np.asarray(self.col_names)

    # ------------------------------------------------------------------ #
    # Accessors (mirror getAUC / getRanking)
    # ------------------------------------------------------------------ #

    def get_auc(self) -> MatrixT:
        """Return the AUC matrix, or raise if this object holds rankings."""
        if self.name == "AUC":
            return self.matrix
        raise ValueError("This object does not contain an AUC matrix.")

    def get_ranking(self) -> MatrixT:
        """Return the ranking matrix, or raise if this object holds AUC."""
        if self.name == "ranking":
            return self.matrix
        raise ValueError("This object does not contain a ranking.")

    # ------------------------------------------------------------------ #
    # Subsetting (mirror the R ``[`` behaviour, e.g. ``cellsAUC[gs, ]``)
    # ------------------------------------------------------------------ #

    def __getitem__(self, index: _Index | tuple[_Index, _Index]) -> "AUCellResult":
        """Return a subset of the result.

        ``result[rows, cols]`` subsets both axes; ``result[rows]`` only the
        rows.  Rows/columns can be selected by position (int, slice, list of
        ints) or by label (str, list of str), as in R.
        """
        if isinstance(index, tuple):
            rows, cols = index
        else:
            rows, cols = index, None

        n_rows, n_cols = self.matrix.shape
        row_pos = _resolve_axis(rows, n_rows, self.row_names, "row")
        col_pos = _resolve_axis(cols, n_cols, self.col_names, "column")

        # Pairing fancy indices would drop dimensions (mat[[1],[1]] -> shape
        # (1,)); use ix_ to keep a 2D result whenever both axes are sequences.
        if isinstance(row_pos, (list, np.ndarray)) and isinstance(
            col_pos, (list, np.ndarray)
        ):
            new_matrix = self.matrix[np.ix_(row_pos, col_pos)]
        else:
            new_matrix = self.matrix[row_pos, col_pos]
        return AUCellResult(
            matrix=new_matrix,
            name=self.name,
            n_genes_detected=self.n_genes_detected,
            feature_type=self.feature_type,
            row_names=_subset_labels(self.row_names, row_pos),
            col_names=_subset_labels(self.col_names, col_pos),
            dim_names=self.dim_names,
        )

    # ------------------------------------------------------------------ #
    # Display (mirror the R ``show`` method)
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        n_rows, n_cols = self.matrix.shape
        row_axis, col_axis = self.dim_names
        title = "AUC" if self.name == "AUC" else "Ranking"
        lines = [
            f"{title} for {n_rows} {row_axis} (rows) and "
            f"{n_cols} {col_axis} (columns).",
            "",
            f"Top-left corner of the {self.name.lower()} matrix:",
            repr(self.matrix[:5, :5]),
        ]
        if (
            self.name == "ranking"
            and self.n_genes_detected is not None
            and len(self.n_genes_detected) > 0
        ):
            lines += [
                "",
                "Quantiles for the number of genes detected by cell:",
                repr(
                    np.quantile(
                        self.n_genes_detected,
                        [0.0, 0.01, 0.05, 0.10, 0.50, 1.0],
                    )
                ),
            ]
        return "\n".join(lines)


def cbind_results(*results: "AUCellResult") -> "AUCellResult":
    """Combine AUCell results by columns (cells).

    Mirrors the R ``cbind`` method on ``aucellResults``: all objects must be
    of the same type (all ``"ranking"`` or all ``"AUC"``), have matching row
    counts and row names, and their cell IDs must not overlap.
    """
    return _combine_results(list(results), axis=1)


def rbind_results(*results: "AUCellResult") -> "AUCellResult":
    """Combine AUCell results by rows (gene sets / genes).

    Mirrors the R ``rbind`` method on ``aucellResults``: all objects must be
    of the same type, have matching column counts and cell names, and their
    row IDs must not overlap.
    """
    return _combine_results(list(results), axis=0)


def _combine_results(results: list["AUCellResult"], axis: int) -> "AUCellResult":
    if len(results) == 0:
        raise ValueError("At least one object is required to combine results.")

    object_types = {r.name for r in results}
    if len(object_types) > 1:
        raise ValueError(
            "All objects should be of the same type (e.g. ranking OR AUC)."
        )
    dim_names = {r.dim_names for r in results}
    if len(dim_names) > 1:
        raise ValueError("Dimnames do not match.")

    fixed_axis = 1 - axis  # the dimension that must be identical
    sizes = {r.matrix.shape[fixed_axis] for r in results}
    if len(sizes) > 1:
        label = "rows" if axis == 1 else "columns"
        raise ValueError(f"Number of {label} do not match.")

    # The labels of the fixed axis must be identical across objects.
    fixed_labels = [r.row_names if axis == 1 else r.col_names for r in results]
    ref = fixed_labels[0]
    for labels in fixed_labels[1:]:
        if ref is not None and labels is not None and not np.array_equal(ref, labels):
            label = "Rownames" if axis == 1 else "Column names"
            raise ValueError(f"{label} do not match.")

    # Merged-axis labels must be unique (R checks for duplicated IDs).
    merged_labels: list[str] = []
    for r in results:
        labels = r.col_names if axis == 1 else r.row_names
        merged_labels.extend(list(labels) if labels is not None else [])
    if len(set(merged_labels)) != len(merged_labels):
        label = "column" if axis == 1 else "row"
        raise ValueError(f"Some {label} IDs are duplicated.")

    if all(sp.issparse(r.matrix) for r in results):
        merged = (
            sp.hstack([r.matrix for r in results])
            if axis == 1
            else sp.vstack([r.matrix for r in results])
        )
    else:
        merged = (
            np.hstack([np.asarray(r.matrix) for r in results])
            if axis == 1
            else np.vstack([np.asarray(r.matrix) for r in results])
        )

    return AUCellResult(
        matrix=merged,
        name=results[0].name,
        n_genes_detected=results[0].n_genes_detected,
        feature_type=results[0].feature_type,
        row_names=merged_labels if axis == 0 else ref,
        col_names=merged_labels if axis == 1 else ref,
        dim_names=results[0].dim_names,
    )


def _resolve_axis(
    idx: _Index,
    size: int,
    labels: np.ndarray | None,
    axis: str,
) -> int | slice | list[int] | np.ndarray:
    """Translate a user index into a numpy-valid index for one matrix axis."""
    if idx is None or isinstance(idx, slice):
        return idx if idx is not None else slice(None)
    if isinstance(idx, (int, np.integer)):
        return int(idx)
    if isinstance(idx, str):
        if labels is None:
            raise KeyError(f"Cannot subset {axis} by name: no {axis} names set.")
        # Return a single-element list so that ``matrix[[pos], ...]`` keeps a
        # 2D result (like R's drop=FALSE), not a 0-d/labelled 1D slice.
        return [int(np.nonzero(labels == idx)[0][0])]
    arr = np.asarray(idx)
    if arr.dtype.kind in {"U", "S", "O"}:
        if labels is None:
            raise KeyError(f"Cannot subset {axis} by name: no {axis} names set.")
        return [int(np.nonzero(labels == label)[0][0]) for label in arr.tolist()]
    return arr


def _subset_labels(
    labels: np.ndarray | None,
    pos: int | slice | list[int] | np.ndarray,
) -> np.ndarray | None:
    """Apply an index to a labels array, returning ``None`` when unset."""
    if labels is None:
        return None
    return labels[pos]
