from io import BytesIO

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from eyck import m


@pytest.fixture
def cells():
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(
                ["A", "A", "B", "Unresolved", "A"],
                categories=["B", "A", "Unresolved", "unused"],
            ),
            "source_label": ["old", "old", "old", "other", "other"],
            "donor": ["d1", "d1", "d2", "d2", "d1"],
            "condition": ["control", "control", "control", "control", "treated"],
        },
        index=list("abcde"),
    )
    var = pd.DataFrame({"symbol": ["alpha", "beta"]}, index=["m1", "m2"])
    obj = ad.AnnData(X=np.zeros((5, 2)), obs=obs, var=var)
    obj.layers["counts"] = sparse.csr_matrix([[1, 0], [0, 2], [5, 4], [0, 1], [2, 2]])
    yield obj
    plt.close("all")


def check_export(ax):
    buf = BytesIO()
    ax.figure.savefig(buf, format="svg", bbox_inches="tight")
    assert b"<svg" in buf.getvalue()


def test_marker_layer_detection_and_area(cells):
    norm = Normalize(0, 7)
    ax, table = m.t.plot_marker_dots(
        cells,
        ["alpha", "m2"],
        layer="counts",
        threshold=1,
        label_colors={"A": "red"},
        norm=norm,
    )
    assert list(table.group) == ["B", "A", "Unresolved"] * 2
    assert list(table.detected) == [1, 1, 0, 1, 2, 0]
    np.testing.assert_allclose(table["mean"], [5, 1, 0, 4, 4 / 3, 1])
    np.testing.assert_allclose(
        ax.collections[0].get_sizes() / ax.collections[0].get_sizes()[0],
        [1, 1 / 3, 0, 1, 2 / 3, 0],
    )
    assert ax.collections[0].norm is norm
    assert ax.get_yticklabels()[1].get_color() == "red"
    check_export(ax)


def test_all_zero_and_invalid_features(cells):
    ax, table = m.t.plot_marker_dots(cells, "m1")
    assert not table.detected.any()
    check_export(ax)
    cells.var["symbol"] = "duplicate"
    with pytest.raises(ValueError, match="unique"):
        m.t.plot_marker_dots(cells, ["duplicate"])
    with pytest.raises(ValueError, match="unique"):
        m.t.plot_marker_dots(cells, ["unknown"])
    cells.X[0, 0] = -1
    with pytest.raises(ValueError, match="nonnegative"):
        m.t.plot_marker_dots(cells, ["m1"])


def test_label_changes_preserve_totals_and_display_order(cells):
    ax, counts = m.t.plot_label_changes(cells.obs, label_colors={"A": "blue"})
    assert list(counts.columns) == ["B", "A", "Unresolved"]
    np.testing.assert_array_equal(counts, [[1, 2, 0], [0, 1, 1]])
    np.testing.assert_allclose(
        ax.images[0].get_array(), [[1 / 3, 2 / 3, 0], [0, 0.5, 0.5]]
    )
    assert "2\n66.7%" in [t.get_text() for t in ax.texts]
    assert ax.get_xticklabels()[1].get_color() == "blue"
    check_export(ax)


def test_donors_include_zeros_keep_denominator_and_split_visits(cells):
    fig, ax = plt.subplots()
    plotted, table = m.t.plot_composition(
        cells, donor="donor", condition="condition", show="B", ax=ax
    )
    assert plotted is ax
    assert list(table.donor) == ["d1", "d2", "d1"]
    assert list(table.total) == [2, 2, 1]
    assert list(table.percent) == [0, 50, 0]
    assert ax.collections[1].get_segments()[0][0, 0] == 25
    check_export(ax)
    _, all_types = m.t.plot_composition(cells.obs, donor="donor", condition="condition")
    np.testing.assert_allclose(
        all_types.groupby(["condition", "donor"]).percent.sum(), 100
    )


def test_no_silent_drops(cells):
    cells.obs.loc["b", "donor"] = None
    with pytest.raises(ValueError, match="Missing"):
        m.t.plot_composition(cells, donor="donor", condition="condition")
    with pytest.raises(ValueError, match="observed"):
        m.t.plot_composition(
            cells.obs.dropna(), donor="donor", condition="condition", show=["unknown"]
        )
    with pytest.raises(ValueError, match="at least one"):
        m.t.plot_label_changes(cells.obs.iloc[:0])
