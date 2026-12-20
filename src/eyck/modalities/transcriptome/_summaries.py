"""Small, auditable summaries of cell identities in a selected set of observations."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .plot import _as_transcriptome_view, _get_gene_values


def _obs(data, *columns):
    obs = data if isinstance(data, pd.DataFrame) else data.obs
    if len(set(columns)) != len(columns):
        raise ValueError("Select distinct observation columns")
    result = obs.loc[:, list(columns)]
    if result.empty:
        raise ValueError("Select at least one observation")
    if result.isna().any().any():
        raise ValueError(
            f"Missing values in {columns}. Label or filter them explicitly."
        )
    return result


def _levels(values):
    if isinstance(values.dtype, pd.CategoricalDtype):
        return values.cat.remove_unused_categories().cat.categories
    return pd.Index(values.unique())


def _axes(ax, width, height):
    if ax is None:
        _, ax = plt.subplots(
            figsize=(max(5, width), max(2.5, height)), layout="constrained"
        )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9)
    return ax


def _labels(ticks, values, colors):
    if colors is not None:
        for tick, value in zip(ticks, values, strict=True):
            tick.label1.set_color(colors.get(value, "#263748"))


def marker_cmap():
    """Return a fresh low-to-high colormap for nonnegative marker signal."""
    return LinearSegmentedColormap.from_list(
        "eyck_marker", ["#e2e8eb", "#9fd4c9", "#269a99", "#14577a", "#341353"], N=256
    )


def plot_marker_dots(
    data,
    markers,
    *,
    groupby="cell_type",
    layer=None,
    threshold=0,
    signal_label=None,
    label_colors=None,
    cmap=None,
    norm=None,
    vmax=None,
    ax=None,
):
    """Plot detection by area and arithmetic mean across all cells by color.

    Pass AnnData or Transcriptome and a sequence of feature IDs or unique var.symbol
    values. Use nonnegative measurements, e.g. counts or log1p-normalized signal.
    The selected layer supplies both statistics. A value strictly above threshold
    counts as detected. The mean includes zeros. No normalization is applied.
    By default, color uses marker_cmap() and a power scale (gamma 0.55) from
    zero to the largest mean. Set the same vmax for comparable panels.
    A custom Matplotlib norm replaces this scale and sets its own limits.
    Return the axes and a long table with cell counts, fractions and means.
    """
    if vmax is not None:
        if norm is not None:
            raise ValueError("Choose either norm or vmax")
        if not np.isfinite(vmax) or vmax <= 0:
            raise ValueError("vmax must be finite and positive")
    view = _as_transcriptome_view(data)
    obs = _obs(view, groupby)
    if not view.adata.obs_names.equals(obs.index) or not view.adata.var_names.equals(
        view.var.index
    ):
        raise ValueError("Observation and variable order must match the matrix")
    markers = [markers] if isinstance(markers, str) else list(markers)
    if not markers or not pd.Index(markers).is_unique:
        raise ValueError("Provide a nonempty sequence of distinct markers")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Use a finite nonnegative detection threshold")
    groups = _levels(obs[groupby])
    codes = groups.get_indexer(obs[groupby])
    sizes = np.bincount(codes)
    positions = np.arange(len(obs))
    rows = []
    for marker in markers:
        matches = view.var.index[view.var.index == marker]
        if len(matches) == 0 and "symbol" in view.var:
            matches = view.var.index[view.var.symbol.eq(marker).fillna(False)]
        if len(matches) != 1 or not view.var.index.is_unique:
            raise ValueError(f"Expected a unique feature ID or symbol for {marker!r}")
        values = _get_gene_values(view.adata, positions, matches[0], layer)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Expected finite nonnegative signal for {marker!r}")
        detected = np.bincount(codes[values > threshold], minlength=len(groups))
        means = np.bincount(codes, weights=values) / sizes
        rows.append(
            pd.DataFrame(
                dict(
                    group=groups,
                    marker=marker,
                    n=sizes,
                    detected=detected,
                    fraction=detected / sizes,
                    mean=means,
                )
            )
        )
    table = pd.concat(rows, ignore_index=True)
    ax = _axes(ax, 3.8 + 0.4 * len(markers), 1.4 + 0.34 * len(groups))
    if cmap is None:
        cmap = marker_cmap()
    if norm is None:
        norm = PowerNorm(0.55, vmin=0, vmax=vmax or table["mean"].max() or 1)
    area = 175
    dots = ax.scatter(
        np.repeat(np.arange(len(markers)), len(groups)),
        np.tile(np.arange(len(groups)), len(markers)),
        s=area * table.fraction,
        c=table["mean"],
        cmap=cmap,
        norm=norm,
        linewidths=0.4,
        edgecolors="#597287",
    )
    ax.set_xticks(
        range(len(markers)), markers, rotation=55, ha="right", rotation_mode="anchor"
    )
    _labels(ax.set_yticks(range(len(groups)), groups), groups, label_colors)
    ax.set(xlim=(-0.5, len(markers) - 0.5), ylim=(len(groups) - 0.5, -0.5))
    ax.set_axisbelow(True)
    ax.grid(color="#e6ebef", linewidth=0.5)
    handles = [
        ax.scatter([], [], s=area * f, color="#647989", label=f"{f:.0%}")
        for f in (0.1, 0.5, 1)
    ]
    ax.legend(
        handles=handles,
        title="Detected",
        bbox_to_anchor=(1, 1),
        loc="upper left",
        frameon=False,
        fontsize=8,
        title_fontsize=9,
        labelspacing=1,
    )
    bar = ax.figure.colorbar(
        dots,
        ax=ax,
        location="bottom",
        fraction=0.07,
        aspect=32,
        pad=0.04,
        extend="max" if table["mean"].max() > dots.norm.vmax else "neither",
    )
    bar.set_label(
        signal_label or f"Mean signal ({layer if layer is not None else 'X'})",
        fontsize=9,
    )
    bar.ax.tick_params(labelsize=8)
    return ax, table


def plot_label_changes(
    data,
    *,
    source="source_label",
    target="cell_type",
    label_colors=None,
    cmap="BuGn",
    ax=None,
):
    """Plot original versus current identities, with counts and within-row percentages.

    Accepts an observation table, AnnData or Transcriptome. Every supplied row counts
    once, including explicit unresolved calls. Blank tiles are zero. Return the axes
    and the integer count matrix in display order.
    """
    obs = _obs(data, source, target)
    before, after = _levels(obs[source]), _levels(obs[target])
    counts = pd.crosstab(obs[source], obs[target]).reindex(
        index=before, columns=after, fill_value=0
    )
    fractions = counts.div(counts.sum(axis=1), axis=0)
    ax = _axes(ax, 2.1 + 0.77 * len(after), 1.5 + 0.55 * len(before))
    image = ax.imshow(
        fractions, vmin=0, vmax=1, cmap=cmap, aspect="auto", interpolation="nearest"
    )
    ax.set_xticks(np.arange(len(after) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(before) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1)
    ax.tick_params(which="minor", length=0)
    _labels(
        ax.set_xticks(
            range(len(after)), after, rotation=50, ha="right", rotation_mode="anchor"
        ),
        after,
        label_colors,
    )
    ax.set_yticks(
        range(len(before)), [f"{s} ({n:,})" for s, n in counts.sum(axis=1).items()]
    )
    ax.set(xlabel=target.replace("_", " "), ylabel=source.replace("_", " "))
    for i, j in zip(*np.nonzero(counts.to_numpy())):
        f = fractions.iat[i, j]
        rgb = image.cmap(f)[:3]
        ink = "white" if np.dot(rgb, [0.213, 0.715, 0.072]) < 0.5 else "#172c36"
        percent = "<0.1%" if f < 0.001 else (">99.9%" if 0.999 < f < 1 else f"{f:.1%}")
        ax.text(
            j,
            i,
            f"{counts.iat[i, j]:,}\n{percent}",
            ha="center",
            va="center",
            color=ink,
            fontsize=8,
        )
    return ax, counts


def plot_composition(
    data,
    *,
    donor,
    condition,
    cell_type="cell_type",
    show=None,
    label_colors=None,
    marker="o",
    xlabel="Share of selected cells (%)",
    ax=None,
):
    """Show one point per donor and condition, with a vertical bar at the median.

    Accepts an observation table, AnnData or Transcriptome. Filter to the desired
    denominator first. The optional sequence show restricts the rows displayed
    without changing denominators. A donor with no cells of a displayed type has
    a zero share. Return the axes and one row per displayed type and donor-condition.
    """
    obs = _obs(data, donor, condition, cell_type)
    groups = _levels(obs[condition])
    types = _levels(obs[cell_type])
    if show is not None:
        show = pd.Index([show] if isinstance(show, str) else show)
        if not len(show) or not show.is_unique or not show.isin(types).all():
            raise ValueError("show must contain distinct observed cell types")
        types = show
    counts = (
        obs.groupby([condition, donor, cell_type], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    totals = counts.sum(axis=1)
    rows = []
    for name in types:
        for group in groups:
            n = counts.loc[group, name]
            total = totals.loc[group]
            rows.append(
                pd.DataFrame(
                    dict(
                        cell_type=name,
                        condition=group,
                        donor=n.index,
                        count=n.values,
                        total=total.values,
                        percent=100 * n.values / total.values,
                    )
                )
            )
    table = pd.concat(rows, ignore_index=True)
    ax = _axes(ax, 7.2, 0.8 + 0.48 * len(rows))
    tick_labels, positions = [], []
    for i, block in enumerate(rows):
        name, group = block.iloc[0][["cell_type", "condition"]]
        y = i + 0.4 * (i // len(groups))
        values = np.sort(block.percent.to_numpy())
        # Keep each point's exact percentage, staggering neighbors vertically.
        offsets = ((np.arange(len(values)) * 0.61803398875 + 0.5) % 1 - 0.5) * 0.6
        ink = (
            label_colors.get(name, "#365e79") if label_colors is not None else "#365e79"
        )
        ax.scatter(
            values,
            y + offsets,
            s=24,
            marker=marker,
            facecolor=ink,
            edgecolor="white",
            linewidth=0.6,
        )
        ax.vlines(
            np.median(values),
            y - 0.34,
            y + 0.34,
            color="#142635",
            linewidth=2,
            zorder=0.8,
        )
        tick_labels.append(f"{name}   {group}  (n={len(values)})")
        positions.append(y)
    ax.set_yticks(positions, tick_labels)
    ax.set_ylim(positions[-1] + 0.55, -0.55)
    ax.set_xlabel(xlabel)
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                linestyle="none",
                marker="|",
                markersize=11,
                markeredgewidth=2,
                color="#142635",
                label="Donor median",
            )
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1),
        frameon=False,
        fontsize=9,
    )
    ax.set_xlim(
        left=-max(1, table.percent.max()) * 0.025,
        right=max(1, table.percent.max()) * 1.04,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8ec")
    return ax, table
