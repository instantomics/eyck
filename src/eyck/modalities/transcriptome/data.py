from __future__ import annotations

import numpy as np
import pandas as pd
import pathlib
from typing import Union

from eyck.flow import Flow, Stored, StoredDict, TSV
from eyck.flow.memorymap import Memorymaps
from typing import TYPE_CHECKING
import eyck
import matplotlib as mpl
import scipy

if TYPE_CHECKING:
    import scanpy as sc


def is_scipysparse(value):
    import scipy
    return isinstance(value, scipy.sparse.spmatrix)




def symbol(var, gene_id, column="symbol"):
    """Symbols of gene ids. Without a `column`, the var index holds the symbols, as scanpy reads them."""
    assert all(pd.Series(gene_id).isin(var.index)), set(
        pd.Series(gene_id)[~pd.Series(gene_id).isin(var.index)]
    )
    if column not in var.columns:
        return pd.Series(var.index, index=var.index, name=column).loc[gene_id]
    return var.loc[gene_id][column]


def _gene_ids_by_symbol(var, column):
    symbols = var[column].to_numpy() if column in var.columns else var.index.to_numpy()
    lookup = pd.Series(var.index.to_numpy(), index=pd.Index(symbols, name=column), name="gene")
    return lookup.groupby(level=0, sort=False).first()


def gene_id(var, symbol, column="symbol", optional=False, found=False):
    """Gene ids (the var index, whatever it is named) of symbols. Without a `column`, the var index
    holds the symbols, as scanpy reads them."""
    lookup = _gene_ids_by_symbol(var, column)
    if found:
        return lookup.reindex(symbol)
    if optional:
        symbol = pd.Series(symbol)[pd.Series(symbol).isin(lookup.index)]

    assert all(pd.Series(symbol).isin(lookup.index)), set(
        pd.Series(symbol)[~pd.Series(symbol).isin(lookup.index)]
    )
    return lookup.loc[symbol]


def get_diffexp(adata, key = "rank_genes_groups", groups = None):
    import scanpy as sc
    groups = adata.uns[key]["names"].dtype.names
    diffexp = pd.concat(
        [
            sc.get.rank_genes_groups_df(adata, group=group, key = key)
            .assign(symbol=lambda x: np.asarray(symbol(adata.var, x.names)))
            .assign(group=group)
            .rename(columns={"names": "gene"})
            for group in groups
        ]
    ).set_index(["group", "gene"])
    return diffexp

class Transcriptome(Flow):
    """
    A transcriptome containing counts for each gene in each cell.
    """

    var: pd.DataFrame = TSV(index_name="gene")
    obs: pd.DataFrame = TSV(index_name="cell")

    adata = Stored()
    "Anndata object containing the transcriptome data."

    def gene_id(self, symbol, column="symbol", optional=False, found=False):
        """
        Get the gene id for a given gene symbol.
        """
        return gene_id(self.var, symbol, column=column)

    def symbol(self, gene_id, column="symbol"):
        """
        Get the gene symbol for a given gene ID (e.g. Ensembl ID).
        """
        return symbol(self.var, gene_id, column=column)

    def gene_ix(self, symbol):
        """
        Get the gene index for a given gene symbol.
        """
        self.var["ix"] = np.arange(self.var.shape[0])
        assert all(pd.Series(symbol).isin(self.var["symbol"])), set(
            pd.Series(symbol)[~pd.Series(symbol).isin(self.var["symbol"])]
        )
        return self.var.reset_index("gene").set_index("symbol").loc[symbol]["ix"]

    @classmethod
    def from_adata(
        cls,
        adata: sc.AnnData,
        path: Union[pathlib.Path, str] = None,
        overwrite=False,
    ):
        """
        Create a Transcriptome object from an AnnData object.

        Parameters:
            adata:
                Anndata object containing the transcriptome data.
            path:
                Folder in which the transcriptome data will be stored.
            overwrite:
                Whether to overwrite the data if it already exists.
        """

        transcriptome = cls(path=path, reset=overwrite)
        transcriptome.adata = adata

        for k, v in adata.layers.items():
            if is_scipysparse(v):
                if not isinstance(v, scipy.sparse._csr.csr_matrix):
                    v = v.tocsr()
            transcriptome.layers[k] = v
        v = adata.X
        transcriptome.layers["X"] = v
        transcriptome.var = adata.var
        transcriptome.obs = adata.obs
        return transcriptome

    @property
    def X(self):
        return self.layers[list(self.layers.keys())[0]]

    @X.setter
    def X(self, value):
        self.layers["X"] = value

    layers = StoredDict(Memorymaps, kwargs=dict(dtype="<f4"))
    "Dictionary of layers, such as raw, normalized and imputed data."

    def filter_genes(self, genes, path=None):
        """
        Filter genes

        Parameters:
            genes:
                Genes to filter.
        """

        self.var["ix"] = np.arange(self.var.shape[0])
        gene_ixs = self.var["ix"].loc[genes]

        layers = {}
        for k, v in self.layers.items():
            layers[k] = v[:, gene_ixs]
        X = self.X[:, gene_ixs]

        return Transcriptome.create(
            var=self.var.loc[genes],
            obs=self.obs,
            X=X,
            layers=layers,
            path=path,
        )

    def filter_cells(self, cells, path=None):
        """
        Filter cells

        Parameters:
            cells:
                Cells to filter.
        """

        self.obs["ix"] = np.arange(self.obs.shape[0])
        cell_ixs = self.obs["ix"].loc[cells]

        layers = {}
        for k, v in self.layers.items():
            layers[k] = v[cell_ixs, :]
        X = self.X[cell_ixs, :]

        if self.o.adata.exists(self):
            adata = self.adata[cell_ixs, :]
        else:
            adata = None

        return Transcriptome.create(
            var=self.var,
            obs=self.obs.loc[cells],
            X=X,
            layers=layers,
            path=path,
            adata=adata,
        )
    
    def get_X(self, gene_ids, layer=None):
        """
        Get the counts for a given set of genes.
        """

        if isinstance(gene_ids, str):
            gene_ixs = self.var.index.get_loc(gene_ids)
        else:
            gene_ixs = self.var.index.get_indexer(gene_ids)

        if layer is None:
            value = self.X[:, gene_ixs]
        else:
            value = self.layers[layer][:, gene_ixs]

        if is_scipysparse(value):
            value = np.array(value.todense())
            if isinstance(gene_ids, str):
                value = value[:, 0]
        return value


class ClusterTranscriptome(Flow):
    var = Stored()
    obs = Stored()
    adata = Stored()
    X = Stored()

    def gene_id(self, symbol):
        assert all(pd.Series(symbol).isin(self.var["symbol"])), set(
            pd.Series(symbol)[~pd.Series(symbol).isin(self.var["symbol"])]
        )
        return self.var.reset_index("gene").set_index("symbol").loc[symbol]["gene"]

    def symbol(self, gene_id):
        assert all(pd.Series(gene_id).isin(self.var.index)), set(
            pd.Series(gene_id)[~pd.Series(gene_id).isin(self.var.index)]
        )
        return self.var.loc[gene_id]["symbol"]

    def gene_ix(self, symbol):
        self.var["ix"] = np.arange(self.var.shape[0])
        assert all(pd.Series(symbol).isin(self.var["symbol"])), set(
            pd.Series(symbol)[~pd.Series(symbol).isin(self.var["symbol"])]
        )
        return self.var.reset_index("gene").set_index("symbol").loc[symbol]["ix"]


class ClusteredTranscriptome(Flow):
    donors_info = Stored()
    clusters_info = Stored()
    var = Stored()
    X = Stored()

    def gene_id(self, symbol):
        assert all(pd.Series(symbol).isin(self.var["symbol"])), set(
            pd.Series(symbol)[~pd.Series(symbol).isin(self.var["symbol"])]
        )
        return self.var.reset_index("gene").set_index("symbol").loc[symbol]["gene"]

    def symbol(self, gene_id):
        assert all(pd.Series(gene_id).isin(self.var.index)), set(
            pd.Series(gene_id)[~pd.Series(gene_id).isin(self.var.index)]
        )
        return self.var.loc[gene_id]["symbol"]

    def gene_ix(self, symbol):
        self.var["ix"] = np.arange(self.var.shape[0])
        assert all(pd.Series(symbol).isin(self.var["symbol"])), set(
            pd.Series(symbol)[~pd.Series(symbol).isin(self.var["symbol"])]
        )
        return self.var.reset_index("gene").set_index("symbol").loc[symbol]["ix"]
