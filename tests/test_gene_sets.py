"""Unit tests for :mod:`pyaucell.gene_sets` (gene-set utilities).

These mirror the R ``GSEABase`` helper functions exported by AUCell
(``nGenes``, ``subsetGeneSets``, ``setGeneSetNames``, ``getSetNames``) plus
the ``orderAUC`` and ``binarizeAUC`` helpers.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyaucell.gene_sets import (
    binarize_auc,
    get_set_names,
    n_genes,
    order_auc,
    read_gmt,
    set_gene_set_names,
    subset_gene_sets,
)
from pyaucell.results import AUCellResult
from pyaucell.thresholds import ThresholdResult


@pytest.fixture
def gene_sets() -> dict[str, list[str]]:
    return {"gs1": ["g1", "g2", "g3"], "gs2": ["g2", "g4"], "gs3": []}


def test_n_genes(gene_sets: dict[str, list[str]]):
    assert n_genes(gene_sets) == {"gs1": 3, "gs2": 2, "gs3": 0}


def test_subset_gene_sets(gene_sets: dict[str, list[str]]):
    out = subset_gene_sets(gene_sets, ["g1", "g2"])
    assert out == {"gs1": ["g1", "g2"], "gs2": ["g2"], "gs3": []}


def test_set_gene_set_names(gene_sets: dict[str, list[str]]):
    out = set_gene_set_names(gene_sets, ["A", "B", "C"])
    assert list(out) == ["A", "B", "C"]
    assert out["A"] == ["g1", "g2", "g3"]


def test_set_gene_set_names_length_mismatch(gene_sets: dict[str, list[str]]):
    with pytest.raises(ValueError, match="do not match"):
        set_gene_set_names(gene_sets, ["A", "B"])


def test_get_set_names_by_pattern():
    auc = AUCellResult(
        matrix=np.zeros((4, 3)),
        name="AUC",
        row_names=["TF1 (200g)", "TF2 (50g)", "TF1_extended (10g)", "other"],
    )
    # endChr=" |_" is an alternation, so a pattern also matches every name
    # containing an underscore (mirroring R's grep behaviour).
    out = get_set_names(auc, {"tf1": "TF1", "tf2": "TF2"})
    assert out["tf1"] == ["TF1 (200g)", "TF1_extended (10g)"]
    assert out["tf2"] == ["TF2 (50g)", "TF1_extended (10g)"]


def test_order_auc_returns_reordered_names():
    # Two clearly correlated gene sets + one anti-correlated.
    auc = np.array(
        [
            [0.9, 0.8, 0.1, 0.2],
            [0.8, 0.9, 0.2, 0.1],
            [0.1, 0.2, 0.9, 0.8],
        ]
    )
    result = AUCellResult(
        matrix=auc,
        name="AUC",
        row_names=["A", "B", "C"],
        col_names=["c1", "c2", "c3", "c4"],
    )
    order = order_auc(result)
    assert isinstance(order, list)
    assert set(order) == {"A", "B", "C"}
    # Correlated sets A/B should be adjacent.
    assert abs(order.index("A") - order.index("B")) == 1


def test_binarize_auc():
    auc = np.array([[0.1, 0.9, 0.5], [0.8, 0.2, 0.3]])
    result = AUCellResult(
        matrix=auc,
        name="AUC",
        row_names=["s1", "s2"],
        col_names=["c1", "c2", "c3"],
    )
    thresholds = {
        "s1": ThresholdResult(selected=0.6),
        "s2": ThresholdResult(selected=0.7),
    }
    binary = binarize_auc(result, thresholds)
    # s1: c2 (0.9>0.6); s2: c1 (0.8>0.7)
    assert binary.loc["c2", "s1"] == 1
    assert binary.loc["c1", "s2"] == 1
    assert (binary.values <= 1).all() and (binary.values >= 0).all()


def test_read_gmt(tmp_path):
    gmt = tmp_path / "sets.gmt"
    gmt.write_text(
        "set1\tfirst set\tg1\tg2\tg3\n"
        "set2\tsecond set\tg4\tg5\n"
        "# comment line\n"
    )
    out = read_gmt(gmt)
    assert out == {"set1": ["g1", "g2", "g3"], "set2": ["g4", "g5"]}


def test_read_gmt_strips_whitespace_from_genes(tmp_path):
    # The AUCell geneSignatures.gmt contains genes with stray trailing spaces
    # (e.g. "Sparc  ", "LOC545465 "); they must be trimmed so they can match
    # the expression-matrix gene names.
    gmt = tmp_path / "messy.gmt"
    gmt.write_text("set1\tdesc\tg1\tSparc  \tLOC545465 \tg2\n")
    out = read_gmt(gmt)
    assert out == {"set1": ["g1", "Sparc", "LOC545465", "g2"]}
