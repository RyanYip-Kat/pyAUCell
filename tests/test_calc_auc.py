"""Unit tests for :func:`pyaucell.calc_auc.calc_auc`.

The AUC is computed per gene-set and per cell from the ranking matrix using
the closed form ``AUC_num = m * auc_max_rank - sum(x)`` (see ``findings.md``,
section 4.2), normalised by ``maxAUC`` so that the score lies in ``[0, 1]``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyaucell.calc_auc import calc_auc
from pyaucell.results import AUCellResult

# 10 genes x 3 cells, hand-crafted rank values (1 = best).
_FAKE_RANKINGS = np.array(
    [
        [1, 1, 1],  # g1
        [3, 2, 2],  # g2
        [2, 3, 3],  # g3
        [6, 4, 4],  # g4
        [4, 5, 5],  # g5
        [5, 6, 6],  # g6
        [7, 7, 7],  # g7
        [8, 8, 8],  # g8
        [9, 9, 9],  # g9
        [10, 10, 10],  # g10
    ],
    dtype=int,
)


@pytest.fixture
def fake_rankings() -> AUCellResult:
    return AUCellResult(
        matrix=_FAKE_RANKINGS,
        name="ranking",
        row_names=[f"g{i}" for i in range(1, 11)],
        col_names=[f"c{i}" for i in range(1, 4)],
    )


def test_returns_auc_result(fake_rankings: AUCellResult):
    res = calc_auc({"set1": ["g3", "g5"]}, fake_rankings, auc_max_rank=5, verbose=False)
    assert res.name == "AUC"
    assert res.get_auc().shape == (1, 3)
    assert list(res.row_names) == ["set1"]
    assert list(res.col_names) == ["c1", "c2", "c3"]


def test_auc_known_value(fake_rankings: AUCellResult):
    # set {"g3","g5"}: cell1 ranks [2,4] -> (2*5 - (2+4)) / (2*5 - (1+2))
    # cell2/3 ranks [3,5] -> (1*5 - 3) / 7
    res = calc_auc({"set1": ["g3", "g5"]}, fake_rankings, auc_max_rank=5, verbose=False)
    expected = np.array([4 / 7, 2 / 7, 2 / 7])
    np.testing.assert_allclose(res.get_auc()[0], expected, atol=1e-12)


def test_auc_in_unit_range(fake_rankings: AUCellResult):
    res = calc_auc(
        {"a": ["g1", "g2"], "b": ["g9", "g10"], "c": ["g1", "g4", "g7"]},
        fake_rankings,
        auc_max_rank=5,
        verbose=False,
    )
    auc = res.get_auc()
    assert auc.min() >= 0.0 and auc.max() <= 1.0


def test_top_ranked_set_scores_higher_than_bottom(fake_rankings: AUCellResult):
    res = calc_auc(
        {"top": ["g1", "g2"], "bottom": ["g9", "g10"]},
        fake_rankings,
        auc_max_rank=5,
        verbose=False,
    )
    auc = res.get_auc()
    assert list(res.row_names) == ["top", "bottom"]
    assert auc[0].mean() > auc[1].mean()


def test_missing_genes_do_not_raise_when_partial(fake_rankings: AUCellResult):
    res = calc_auc(
        {"partial": ["g1", "g2", "nope1"]}, fake_rankings, auc_max_rank=5,
        verbose=False,
    )
    assert "partial" in res.row_names


def test_sets_with_most_genes_missing_are_excluded(fake_rankings: AUCellResult):
    bad = {
        "bad": ["g1", "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9"],
        "good": ["g1", "g2"],
    }
    with pytest.warns(UserWarning, match="excluded"):
        res = calc_auc(bad, fake_rankings, auc_max_rank=5, verbose=False)
    assert "bad" not in res.row_names
    assert list(res.row_names) == ["good"]


def test_all_sets_missing_raises(fake_rankings: AUCellResult):
    bad = {"bad": ["x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10"]}
    with pytest.raises(ValueError, match="20%"):
        calc_auc(bad, fake_rankings, auc_max_rank=5, verbose=False)


def test_empty_gene_set_removed_with_warning(fake_rankings: AUCellResult):
    with pytest.warns(UserWarning, match="empty"):
        res = calc_auc({"empty": [], "ok": ["g1", "g2"]}, fake_rankings, auc_max_rank=5, verbose=False)
    assert "empty" not in res.row_names
    assert "ok" in res.row_names


def test_default_auc_max_rank_is_five_percent(fake_rankings: AUCellResult):
    # 10 genes -> ceiling(0.05 * 10) = 1
    res = calc_auc({"s": ["g1"]}, fake_rankings, verbose=False)
    assert res.get_auc().shape == (1, 3)


def test_norm_auc_false_returns_raw(fake_rankings: AUCellResult):
    res = calc_auc({"set1": ["g3", "g5"]}, fake_rankings, auc_max_rank=5, norm_auc=False, verbose=False)
    # cell1: 2*5 - (2+4) = 4
    assert res.get_auc()[0, 0] == pytest.approx(4.0)


def test_single_gene_list_is_wrapped(fake_rankings: AUCellResult):
    res = calc_auc(["g1", "g2"], fake_rankings, auc_max_rank=5, verbose=False)
    assert res.get_auc().shape == (1, 3)
    assert list(res.row_names) == ["geneSet"]


def test_n_jobs_consistency(fake_rankings: AUCellResult):
    gene_sets = {f"s{i}": [f"g{i % 10 + 1}"] for i in range(20)}
    r1 = calc_auc(gene_sets, fake_rankings, auc_max_rank=5, n_jobs=1, verbose=False)
    r2 = calc_auc(gene_sets, fake_rankings, auc_max_rank=5, n_jobs=8, verbose=False)
    np.testing.assert_allclose(r1.get_auc(), r2.get_auc())


def test_set_larger_than_auc_max_rank_is_normalised_to_one(fake_rankings: AUCellResult):
    # A gene set containing *all* genes covers every top rank, so its AUC
    # must be 1.0 in every cell.  With m_set > auc_max_rank - 1, maxAUC must
    # be computed from len(x_th), not m_set (this mirrors R's
    # ``maxAUC <- sum(diff(c(x_th, aucThreshold)) * y_th)``).
    all_genes = [f"g{i}" for i in range(1, 11)]
    res = calc_auc({"all": all_genes}, fake_rankings, auc_max_rank=5, verbose=False)
    np.testing.assert_allclose(res.get_auc()[0], np.ones(3), atol=1e-12)
