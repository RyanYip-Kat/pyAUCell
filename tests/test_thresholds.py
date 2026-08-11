"""Unit tests for :mod:`pyaucell.thresholds`.

``explore_thresholds`` fits several distributions to the per-gene-set AUC
values (a global normal, 2- and 3-component Gaussian mixtures, the density
curve) and selects one assignment threshold per gene set.  The R equivalent is
``AUCell_exploreThresholds`` / ``.auc_assignmnetThreshold_v6``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyaucell.results import AUCellResult
from pyaucell.thresholds import (
    ThresholdResult,
    assign_cells,
    explore_thresholds,
    get_assignments,
    get_threshold_selected,
)


@pytest.fixture
def bimodal_result(bimodal_auc: np.ndarray) -> AUCellResult:
    cell_names = [f"c{i + 1}" for i in range(len(bimodal_auc))]
    return AUCellResult(
        matrix=bimodal_auc[None, :],
        name="AUC",
        row_names=["bimodal"],
        col_names=cell_names,
    )


def test_explore_returns_mapping_keyed_by_set(bimodal_result: AUCellResult):
    out = explore_thresholds(bimodal_result, assign_cells=True)
    assert set(out) == {"bimodal"}
    assert isinstance(out["bimodal"], ThresholdResult)


def test_threshold_result_has_expected_attributes(bimodal_result: AUCellResult):
    out = explore_thresholds(bimodal_result)
    r = out["bimodal"]
    assert r.selected is not None
    assert isinstance(r.thresholds, dict)
    assert isinstance(r.comment, str)
    assert isinstance(r.assignment, list)


def test_selected_is_within_unit_range(bimodal_result: AUCellResult):
    out = explore_thresholds(bimodal_result)
    assert 0.0 <= out["bimodal"].selected <= 1.0


def test_assignment_cells_pass_the_selected_threshold(bimodal_result: AUCellResult):
    out = explore_thresholds(bimodal_result, assign_cells=True)
    r = out["bimodal"]
    auc = bimodal_result.get_auc()[0]
    name_to_pos = {name: i for i, name in enumerate(bimodal_result.col_names)}
    for cell in r.assignment:
        assert auc[name_to_pos[cell]] > r.selected


def test_bimodal_assignment_is_meaningful(bimodal_result: AUCellResult):
    out = explore_thresholds(bimodal_result, assign_cells=True)
    assigned = len(out["bimodal"].assignment)
    # The high-expressing population (30 cells) should be captured approximately.
    assert 10 <= assigned <= 60


def test_all_zero_rows_are_skipped_with_warning(bimodal_auc: np.ndarray):
    auc = np.vstack([np.zeros(100), bimodal_auc])
    result = AUCellResult(
        matrix=auc,
        name="AUC",
        row_names=["zero", "bimodal"],
        col_names=[f"c{i + 1}" for i in range(100)],
    )
    with pytest.warns(UserWarning, match="AUC 0"):
        out = explore_thresholds(result)
    assert "zero" not in out
    assert "bimodal" in out


def test_assign_cells_with_given_thresholds():
    auc = np.array([[0.1, 0.5, 0.9]])
    result = AUCellResult(
        matrix=auc,
        name="AUC",
        row_names=["s1"],
        col_names=["c1", "c2", "c3"],
    )
    out = assign_cells(result, {"s1": 0.6})
    assert out["s1"].selected == pytest.approx(0.6)
    assert out["s1"].assignment == ["c3"]


def test_assign_cells_missing_threshold_gives_empty_assignment():
    auc = np.array([[0.1, 0.5, 0.9]])
    result = AUCellResult(
        matrix=auc, name="AUC", row_names=["s1"], col_names=["c1", "c2", "c3"]
    )
    out = assign_cells(result, {"other": 0.6})
    assert out["s1"].assignment == []
    assert out["s1"].selected is None


def test_get_threshold_selected(bimodal_result: AUCellResult):
    out = explore_thresholds(bimodal_result)
    sel = get_threshold_selected(out)
    assert sel == {"bimodal": out["bimodal"].selected}


def test_get_assignments(bimodal_result: AUCellResult):
    out = explore_thresholds(bimodal_result, assign_cells=True)
    assig = get_assignments(out)
    assert set(assig) == {"bimodal"}
    assert isinstance(assig["bimodal"], list)


def test_reproducible_with_seed(bimodal_result: AUCellResult):
    a = explore_thresholds(bimodal_result, seed=0)
    b = explore_thresholds(bimodal_result, seed=0)
    assert a["bimodal"].selected == b["bimodal"].selected


def test_n_jobs_does_not_change_result(bimodal_result: AUCellResult):
    a = explore_thresholds(bimodal_result, n_jobs=1, seed=0)
    b = explore_thresholds(bimodal_result, n_jobs=8, seed=0)
    assert a["bimodal"].selected == b["bimodal"].selected
