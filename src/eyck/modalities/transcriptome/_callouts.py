"""Direct labels for categorical embeddings, independent of how the points were drawn."""

import matplotlib.patheffects as effects
import numpy as np
import pandas as pd
from matplotlib.artist import Artist
from matplotlib.colors import to_rgb
from matplotlib.text import Text
from scipy.spatial import cKDTree


def _anchors(xy, codes):
    """Choose real cells with both same-class density and local class support."""
    tree = cKDTree(xy)
    scale = np.linalg.norm(np.ptp(xy, axis=0)) or 1.0
    for code in range(int(codes.max()) + 1):
        members = np.flatnonzero(codes == code)
        k = min(len(members), 60, max(10, len(members) // 12))
        distances = cKDTree(xy[members]).query(xy[members], k=[k])[0].ravel()
        dense = distances.argsort(kind="stable")[:2000]
        candidates = members[dense]
        neighbors = tree.query(xy[candidates], k=np.arange(1, min(60, len(xy)) + 1))[1]
        support = (codes[neighbors] == code).sum(axis=1)
        score = (support + 2) / (distances[dense] / scale + 0.003) ** 0.65
        yield xy[candidates[score.argmax()]]


def _intersects(start, end, center, half):
    """Segment versus rectangle using the overlap of x/y parameter intervals."""
    delta = end - start
    delta = np.where(delta == 0, 1e-12, delta)
    a = (center - half - start) / delta
    b = (center + half - start) / delta
    return np.maximum(0, np.minimum(a, b).max(axis=-1)) <= np.minimum(
        1, np.maximum(a, b).min(axis=-1)
    )


def _place(anchor, half, bounds, occupied, anchors, placed, unit):
    # Search in display coordinates. Each ray starts just beyond the text box.
    angles = np.arange(24) * np.pi / 12
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    edge = 1 / np.max(abs(rays) / half, axis=1)
    gaps = unit * np.arange(0.6, 14, 0.7)
    offsets = rays[None, :, :] * (edge + gaps[:, None])[:, :, None]
    centers = (anchor + offsets.reshape(-1, 2)).clip(bounds[0] + half, bounds[1] - half)
    starts = centers - anchor
    lengths = np.linalg.norm(starts, axis=1)
    # Prefer short lines and open space. Always return a best effort on tiny axes.
    score = (lengths / unit) ** 1.18 + 2.4 * np.log1p(occupied(centers, half))
    score += 500 * (np.abs(centers[:, None] - anchors) <= half).all(axis=2).sum(axis=1)
    for tip, other, radius in placed:
        overlap = half + radius - abs(centers - other)
        score += 10000 * (overlap > 0).all(axis=1)
        score += 300 * _intersects(anchor, centers, other, radius)
        score += 300 * _intersects(tip, other, centers, half)

        # Penalize leader crossings using signed areas on either side of each line.
        def side(direction, offset):
            return (
                direction[..., 0] * offset[..., 1] - direction[..., 1] * offset[..., 0]
            )

        crosses = side(starts, tip - anchor) * side(starts, other - anchor) < 0
        crosses &= (
            side(other - tip, anchor - tip) * side(other - tip, centers - tip) < 0
        )
        score += 40 * crosses
    return centers[score.argmin()]


class _Layout(Artist):
    """Position annotations just before drawing them, after axes layout and DPI are known."""

    def __init__(self, xy, notes, fixed):
        super().__init__()
        self.xy = xy
        self.notes = notes
        self.fixed = fixed
        self.set_zorder(3.9)
        self.set_in_layout(False)

    def draw(self, renderer):
        ax = self.axes
        transform = ax.transData
        anchors = transform.transform([n.xy for n in self.notes])
        bounds = ax.bbox.get_points().copy()
        unit = renderer.points_to_pixels(self.notes[0].get_fontsize())
        bounds += np.array([[1], [-1]]) * unit * 0.35
        # Summed-area table for fast counts under candidate boxes.
        pixels = transform.transform(self.xy)
        hist = np.histogram2d(*pixels.T, bins=128, range=bounds.T)[0]
        counts = np.pad(hist.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

        def occupied(center, half):
            def lookup(points):
                i, j = (
                    np.clip(
                        128 * (points - bounds[0]) / (bounds[1] - bounds[0]), 0, 128
                    )
                    .astype(int)
                    .T
                )
                return counts[i, j]

            corner = half * [1, -1]
            return (
                lookup(center + half)
                + lookup(center - half)
                - lookup(center + corner)
                - lookup(center - corner)
            )

        placed = []
        # Reserve hand-set positions first, then tackle crowded neighborhoods.
        crowd = cKDTree(anchors).query_ball_point(anchors, 5 * unit, return_length=True)
        for i in sorted(
            range(len(anchors)), key=lambda j: (j not in self.fixed, -int(crowd[j]))
        ):
            note = self.notes[i]
            half = Text.get_window_extent(note, renderer).size / 2 + unit * 0.32
            if i in self.fixed:
                center = transform.transform(note.get_position())
            else:
                center = _place(
                    anchors[i], half, bounds, occupied, anchors, placed, unit
                )
                note.set_position(transform.inverted().transform(center))
            placed.append((anchors[i], center, half))
        self.stale = False


def label_embedding(ax, xy, labels, *, colors=None, positions=None, fontsize=9):
    """Label an existing Matplotlib embedding and return annotations keyed by category.

    Pass the plotted (n, 2) coordinates and n category values in matching order.
    Missing categories and nonfinite coordinates are skipped. Each leader ends on
    an observed cell. Optional mappings give text/line colors and fixed text
    centers (x, y) in data coordinates. All other centers adapt at draw time.
    Inspect crowded panels at their final size and override positions as needed.
    """
    xy = np.asarray(xy, dtype=float)
    labels = pd.Categorical(labels)
    if xy.shape != (len(labels), 2):
        raise ValueError("Expected one pair of coordinates per label")
    valid = np.isfinite(xy).all(axis=1) & ~pd.isna(labels)
    if not valid.any():
        return {}
    xy = xy[valid]
    labels = labels[valid].remove_unused_categories()
    notes = {}
    fixed = set()
    for i, (name, point) in enumerate(
        zip(labels.categories, _anchors(xy, labels.codes))
    ):
        color = colors.get(name, "#263748") if colors is not None else "#263748"
        if positions is not None and name in positions:
            fixed.add(i)
            center = positions[name]
        else:
            center = point
        note = ax.annotate(
            str(name),
            point,
            xytext=center,
            ha="center",
            va="center",
            color=to_rgb(color),
            fontsize=fontsize,
            fontweight="bold",
            zorder=4,
            bbox=dict(
                boxstyle="round,pad=.09",
                facecolor="white",
                edgecolor="none",
                alpha=0.94,
            ),
            arrowprops=dict(arrowstyle="-", lw=0.8, color=color, shrinkA=2, shrinkB=0),
        )
        note.arrow_patch.set_path_effects(
            [effects.Stroke(linewidth=1.65, foreground="white"), effects.Normal()]
        )
        notes[name] = note
    ax.add_artist(_Layout(xy, list(notes.values()), fixed))
    return notes
