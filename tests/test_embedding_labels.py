from io import BytesIO

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from eyck.modalities.transcriptome import label_embedding, plot_embedding, plot_umap


def test_callouts_on_disconnected_and_rare_populations():
    rng = np.random.default_rng(42)
    xy = np.vstack(
        [
            rng.normal((-3, 0), 0.1, (100, 2)),
            rng.normal((3, 0), 0.8, (100, 2)),
            [[0, 0], [1, 0], [np.nan, 0]],
        ]
    )
    labels = np.array(["split"] * 200 + ["rare", "rare", "missing"])
    fig, ax = plt.subplots()
    ax.scatter(*xy.T)
    notes = label_embedding(ax, xy, labels, positions={"rare": (1.5, 0.4)})
    assert set(notes) == {"split", "rare"}
    assert notes["split"].xy[0] < -2
    for name, note in notes.items():
        assert (xy[labels == name] == note.xy).all(axis=1).any()
    fig.canvas.draw()
    assert notes["rare"].get_position() == (1.5, 0.4)
    plt.close(fig)


def test_resize_and_export():
    xy = np.array([[0, 0], [0, 0], [0.1, -0.02], [0.1, 0.01], [0.1, 0.05]])
    fig, ax = plt.subplots()
    ax.set(xlim=(-2, 2), ylim=(-2, 2))
    names = ["Stellate", "Macrophage", "KC", "LSEC", "DC"]
    notes = label_embedding(ax, xy, names)
    for width in [6, 4, 6]:
        fig.set_size_inches(width, 4)
        fig.canvas.draw()
        boxes = [n.get_bbox_patch().get_window_extent() for n in notes.values()]
        for i, box in enumerate(boxes):
            assert all(ax.bbox.contains(*p) for p in box.get_points())
            assert not any(box.overlaps(other) for other in boxes[:i])
        out = BytesIO()
        fig.savefig(out, format="svg", bbox_inches="tight")
        assert out.getvalue().count(b"<svg") == 1
        assert len(ax.texts) == len(names)
    plt.close(fig)


def test_active_cells_and_overrides():
    obs = pd.DataFrame(
        {
            "kind": pd.Categorical(["a", "inactive", None, "b", "a"]),
            "active": [True, False, True, True, True],
        }
    )
    data = ad.AnnData(obs=obs, obsm={"X_umap": np.arange(10).reshape(5, 2)})
    fig, ax = plt.subplots()
    plot_umap(
        data,
        color="kind",
        ax=ax,
        cells_oi=[3, 2, 1, 0],
        active="active",
        legend={"kind": "callouts"},
        label_colors={"b": "red"},
        label_positions={"b": (3, 4)},
        label_fontsize=10,
        title=False,
    )
    fig.canvas.draw()
    notes = {n.get_text(): n for n in ax.texts}
    assert set(notes) == {"a", "b"}
    np.testing.assert_array_equal(notes["a"].xy, [0, 1])
    assert notes["b"].get_position() == (3, 4)
    assert notes["b"].get_color() == (1, 0, 0)
    assert notes["b"].get_fontsize() == 10
    plt.close(fig)


def test_grid_and_continuous_panels():
    obs = pd.DataFrame({"kind": ["a", "b", "a"], "score": [0.0, 0.5, 1.0]})
    data = ad.AnnData(obs=obs, obsm={"X_umap": np.array([[0, 1], [1, 0], [0, 0]])})
    fig = plot_embedding(
        data, ["kind", "score"], legend="callouts", panel_size=4, show_norm=False
    )
    fig.plot()
    fig.canvas.draw()
    assert [len(ax.texts) for ax in fig.axes] == [2, 0]
    plt.close(fig)


def test_empty_and_misaligned_inputs():
    fig, ax = plt.subplots()
    assert label_embedding(ax, [[0, 0]], [None]) == {}
    with pytest.raises(ValueError, match="coordinates"):
        label_embedding(ax, [[0, 0]], ["a", "b"])
    plt.close(fig)
