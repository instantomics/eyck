---
name: eyck-figures
description: Make or review single-cell RNA, ATAC and multiome figures in Python with Eyck. Use for labelled UMAPs, marker detection dot plots, cell-type reassignment or donor-level composition using AnnData or observation tables.
---

# Eyck figures

Start from the existing observation set, embedding, labels, assay layer and comparison.
Inspect the plotting script and figure before revising either. For an ALN experiment,
use the ALN skill to locate the inputs and keep the figure, script and methods together.
Keep cross-study comparisons in the shared overview when the project uses one.

## Choose the figure

Import `eyck` and use `t = eyck.m.t`. Confirm that the installed revision exposes
the requested function. Record the revision and the plotted input IDs. Select QC
passes explicitly when appropriate. Keep the denominator, sampling and original
labels visible. Avoid fitting new embeddings just to change a figure.

- **Where are the cells?** For a new categorical map use
  `t.plot_umap(adata, color="cell_type", ax=ax, legend="callouts", title=False, rasterized=True)`.
  For a saved embedding with a different key use `t.plot_embedding` with `embedding=key`.
  Preserve the same coordinates across overlays. RNA, ATAC and joint spaces have
  independent axes unless they were deliberately aligned.
- **What supports the labels?** Use `t.plot_marker_dots(adata, genes, groupby="cell_type", layer=layer, signal_label=units)`.
  Choose a nonnegative assay layer and specify the detection threshold and units.
  Area shows the detected fraction. Color shows the mean across all cells including
  zeros. Use unique feature IDs for ambiguous symbols. Separate assays and keep the
  same marker order. Compare color intensities only on matched scales. A held-out
  enrichment score alone cannot supply detection rates.
- **Which labels changed?** Use `t.plot_label_changes(obs, source="source_label", target="cell_type")`.
  Read across each source row. Check that the count matrix sums to the input size.
  Keep unresolved assignments visible. Missing source labels need an explicit
  decision, such as a labelled missing category on a plotting copy.
- **How common is a population?** Use `t.plot_composition(obs, donor="donor", condition="condition", show=types)`.
  Each row of the input represents a cell. Use individual IDs that remain unique
  across studies. Count paired modalities once and separate independent assays.
  A selected lineage as input gives within-lineage fractions. Selecting `show`
  only hides rows. State the denominator with `xlabel`. Check true zeros separately
  from individuals without an eligible denominator. Compare donor medians and
  report the number of individuals. Recovered proportions depend on capture and QC.

## Keep the visual encoding consistent

Use the Eyck marker ramp for nonnegative marker dots, including in composite
panels. Keep the low end light grey, then teal and the high end dark purple.
Use `plot_marker_dots(..., vmax=upper)` with its default palette. For existing
composites use `t.marker_cmap()` and `PowerNorm(0.55, vmin=0, vmax=upper)`.
Use an area legend at 10%, 50% and 100%. Check the exported dots against the
colorbar and flag saturated values. Preserve the measured quantity.

For joint liver figures, use 4.25 for mean per-nucleus ln(1 + RNA per 10,000
UMIs), 1.15 for mean ln(1 + local ATAC midpoints per 10,000 nuclear fragments),
and 1 for existing fractions of each marker's maximum mean. For other units
choose one explicit upper limit across comparable panels and label the units.
Keep relative and absolute values distinct. Avoid independent autoscaling.

Use the project's palette keyed by label. Use fill colors for points, darker ink for
text and leader lines, and a distinct neutral for unresolved calls. Preserve the
category order using an ordered categorical after checking that every value occurs
in the palette. For example, pass `palettes={"cell_type": fills}, label_colors=inks`
to a new identity UMAP. Use `label_colors=inks` for the summary plots.

For an existing scatter plot, keep its points and legend. Add the labels only once.

```python
notes = t.label_embedding(ax, xy, categories, colors=inks, positions=pins, fontsize=9)
fig.canvas.draw()
boxes = [note.get_bbox_patch().get_window_extent() for note in notes.values()]
assert not any(box.overlaps(other) for i, box in enumerate(boxes) for other in boxes[:i])
```

Supply the plotted coordinates and categories in the same row order. Start with
`pins={}`. A pin maps a category to its text center in data coordinates. With
`plot_umap` the equivalent option is `label_positions`. Enlarge crowded panels or
move individual labels. Check that leader tips land on cells of the stated category,
including rare types. A label marks one representative region of a population.
Keep continuous signals on a quantitative scale.

## Verify the export

The three summary functions return `ax, table`. Compare the numerical table with
the source data before reporting a value. Check a sparse group and a common one.
Use `ax.figure.savefig("figure.svg", bbox_inches="tight")` for an SVG. Keep SVG
text editable with `matplotlib.rcParams["svg.fonttype"] = "none"` when suitable.
Inspect the exported file at its intended display size for clipped labels, crossing
leaders, unreadable ticks and ambiguous units. Keep the caption, methods and
interpretation in the surrounding experiment text.
