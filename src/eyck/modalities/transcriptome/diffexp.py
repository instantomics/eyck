import scanpy as sc
import numpy as np

import pandas as pd
from eyck.modalities.transcriptome import symbol


def compare_two_groups(adata, grouping1, grouping2=None, **kwargs):
    """Rank genes between two groups of cells (boolean masks over adata's cells; grouping2 defaults
    to the other cells, and a cell in both counts in grouping1). adata is not modified. pct.1 and
    pct.2 are the fractions of all cells of each group in which the gene is detected."""
    grouping1 = np.asarray(grouping1, dtype=bool)
    grouping2 = ~grouping1 if grouping2 is None else np.asarray(grouping2, dtype=bool)

    if grouping1.mean() == 1:
        raise ValueError("Grouping 1 is all true")
    if grouping1.mean() == 0:
        raise ValueError("Grouping 1 is all false")
    if grouping2.mean() == 0:
        raise ValueError("Grouping 2 is all false")

    tested = grouping1 | grouping2
    adata_test = adata[tested].copy()
    in1 = grouping1[tested]
    adata_test.obs["oi"] = pd.Categorical(np.where(in1, "oi", "ref"))
    sc.tl.rank_genes_groups(
        adata_test, "oi", groups=["oi"], reference="ref", key_added="27vs6", **kwargs
    )
    diffexp = sc.get.rank_genes_groups_df(adata_test, "oi", key="27vs6").set_index(
        "names"
    )
    diffexp = diffexp.loc[adata_test.var.index]

    X1 = adata_test.X[in1]
    X2 = adata_test.X[~in1]
    lfc = pd.Series(
        np.asarray(X1.mean(0)).ravel() - np.asarray(X2.mean(0)).ravel(),
        index=adata_test.var.index,
    )
    if "symbol" in adata.var.columns:
        diffexp = diffexp.assign(symbol=lambda x: symbol(adata.var, x.index).values)
    diffexp.index.name = "gene"
    diffexp = diffexp.assign(
        lfc=lfc,
    )

    diffexp["pct.1"] = np.asarray((X1 > 0).mean(0)).ravel()
    diffexp["pct.2"] = np.asarray((X2 > 0).mean(0)).ravel()
    diffexp["scoreLM"] = np.where(
        diffexp["lfc"] >= 0,
        ((diffexp["pct.1"] + 0.01) / (diffexp["pct.2"] + 0.01)) * diffexp["lfc"],
        ((diffexp["pct.2"] + 0.01) / (diffexp["pct.1"] + 0.01)) * diffexp["lfc"],
    )
    diffexp = diffexp.sort_values("scoreLM", ascending=False)

    return diffexp


def compare_all_groups(adata, column):
    diffexp = pd.DataFrame()
    for group in adata.obs[column].cat.categories:
        diffexp_group = compare_two_groups(adata, adata.obs[column] == group)
        diffexp_group["group"] = group
        diffexp = pd.concat([diffexp, diffexp_group])
    return diffexp
