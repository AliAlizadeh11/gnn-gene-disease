"""Construct the heterogeneous gene-disease graph G described in Section 3.

G has two node types (gene, disease) and three edge relations:
  - gene <-> disease  : known associations (DisGeNET/OMIM/Orphanet), weighted by score
  - gene <-> gene     : protein-protein interactions (STRING/BioGRID), weighted
  - disease <-> disease: phenotype similarity from HPO term overlap, weighted

Rather than PyG's ``HeteroData`` (which forces homogeneous convs to reconcile
per-type feature widths internally), we use a light explicit container and a
single global index space [0, num_genes) for genes and
[num_genes, num_genes + num_diseases) for diseases. This lets every
architecture -- GCN/GraphSAGE/GAT/VGAE (relation-agnostic message passing)
and R-GCN (relation-aware) -- share one edge_index/edge_type representation,
matching the paper's description that only R-GCN is explicitly relation-aware.
"""

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import torch

from gdgnn.data.preprocessing import ProcessedTables


@dataclass
class GeneDiseaseGraph:
    """Global-index representation of the heterogeneous graph G."""

    num_genes: int
    num_diseases: int
    gene_x: torch.Tensor          # [num_genes, gene_feat_dim]
    disease_x: torch.Tensor       # [num_diseases, disease_feat_dim]
    gene_disease_index: torch.Tensor   # [2, E_gd] local (gene_idx, disease_idx)
    gene_disease_weight: torch.Tensor  # [E_gd]
    gene_gene_index: torch.Tensor      # [2, E_gg] local gene indices, both directions
    gene_gene_weight: torch.Tensor
    disease_disease_index: torch.Tensor  # [2, E_dd] local disease indices, both directions
    disease_disease_weight: torch.Tensor
    gene_id_to_idx: Dict[str, int] = field(default_factory=dict)
    disease_id_to_idx: Dict[str, int] = field(default_factory=dict)

    @property
    def gene_feat_dim(self) -> int:
        return self.gene_x.size(1)

    @property
    def disease_feat_dim(self) -> int:
        return self.disease_x.size(1)

    def disease_global_offset(self) -> int:
        """Global index of the first disease node (genes occupy [0, num_genes))."""
        return self.num_genes

    def gene_disease_global_index(self) -> torch.Tensor:
        """Gene-disease edges remapped to the shared global index space."""
        gd = self.gene_disease_index.clone()
        gd[1] += self.disease_global_offset()
        return gd

    def gene_gene_global_index(self) -> torch.Tensor:
        return self.gene_gene_index  # genes already occupy [0, num_genes)

    def to_global_pairs(self, local_gd_index: torch.Tensor) -> torch.Tensor:
        """Remap local (gene_idx, disease_idx) query pairs to the shared
        global node-index space used by the encoders (row0=gene stays as-is,
        row1=disease gets the num_genes offset added)."""
        global_index = local_gd_index.clone()
        global_index[1] += self.disease_global_offset()
        return global_index

    def disease_disease_global_index(self) -> torch.Tensor:
        dd = self.disease_disease_index.clone()
        dd += self.disease_global_offset()
        return dd

    def full_message_passing_edges(self, gene_disease_edge_index_local: torch.Tensor):
        """Build the global edge_index/edge_type for the full auxiliary graph
        (gene-gene + disease-disease, always known) plus a given set of
        gene-disease edges to use for message passing (e.g. train-only edges).

        Relation ids: 0 = gene-disease, 1 = gene-gene, 2 = disease-disease.
        Both directions are added for every relation (undirected message passing).
        """
        offset = self.disease_global_offset()

        gd = gene_disease_edge_index_local.clone()
        gd[1] += offset
        gd_rev = gd.flip(0)
        gd_full = torch.cat([gd, gd_rev], dim=1)
        gd_type = torch.zeros(gd_full.size(1), dtype=torch.long)

        gg_full = self.gene_gene_global_index()
        gg_type = torch.ones(gg_full.size(1), dtype=torch.long)

        dd_full = self.disease_disease_global_index()
        dd_type = torch.full((dd_full.size(1),), 2, dtype=torch.long)

        edge_index = torch.cat([gd_full, gg_full, dd_full], dim=1)
        edge_type = torch.cat([gd_type, gg_type, dd_type], dim=0)
        return edge_index, edge_type


def _build_id_index(ids: list) -> Dict[str, int]:
    return {gid: i for i, gid in enumerate(ids)}


def build_graph(tables: ProcessedTables) -> GeneDiseaseGraph:
    """Build a GeneDiseaseGraph from preprocessed tables."""
    gene_ids = tables.genes["hgnc_id"].tolist()
    disease_ids = tables.diseases["disease_id"].tolist()
    gene_id_to_idx = _build_id_index(gene_ids)
    disease_id_to_idx = _build_id_index(disease_ids)

    gene_feature_cols = [c for c in tables.genes.columns if c.startswith("gtype_")]
    gene_x = torch.tensor(
        tables.genes[gene_feature_cols].values.astype(np.float32), dtype=torch.float
    )

    disease_source_dummies = pd_get_dummies_source(tables.diseases)
    disease_x = torch.tensor(disease_source_dummies.astype(np.float32), dtype=torch.float)

    gd = tables.gene_disease
    gd_gene_idx = gd["hgnc_id"].map(gene_id_to_idx)
    gd_dis_idx = gd["disease_id"].map(disease_id_to_idx)
    valid_mask = gd_gene_idx.notna() & gd_dis_idx.notna()
    gene_disease_index = torch.tensor(
        np.stack([gd_gene_idx[valid_mask].values, gd_dis_idx[valid_mask].values]).astype(
            np.int64
        )
    )
    gene_disease_weight = torch.tensor(
        gd.loc[valid_mask, "score"].values.astype(np.float32), dtype=torch.float
    )

    gg = tables.gene_gene
    g1 = gg["hgnc_id_1"].map(gene_id_to_idx)
    g2 = gg["hgnc_id_2"].map(gene_id_to_idx)
    valid = g1.notna() & g2.notna()
    gg_fwd = np.stack([g1[valid].values, g2[valid].values]).astype(np.int64)
    gg_bwd = gg_fwd[::-1, :]
    gene_gene_index = torch.tensor(np.concatenate([gg_fwd, gg_bwd], axis=1))
    w = gg.loc[valid, "weight"].values.astype(np.float32)
    gene_gene_weight = torch.tensor(np.concatenate([w, w]), dtype=torch.float)

    dd = tables.disease_disease
    d1 = dd["disease_id_1"].map(disease_id_to_idx)
    d2 = dd["disease_id_2"].map(disease_id_to_idx)
    valid = d1.notna() & d2.notna()
    dd_fwd = np.stack([d1[valid].values, d2[valid].values]).astype(np.int64)
    dd_bwd = dd_fwd[::-1, :]
    disease_disease_index = torch.tensor(np.concatenate([dd_fwd, dd_bwd], axis=1))
    w = dd.loc[valid, "weight"].values.astype(np.float32)
    disease_disease_weight = torch.tensor(np.concatenate([w, w]), dtype=torch.float)

    return GeneDiseaseGraph(
        num_genes=len(gene_ids),
        num_diseases=len(disease_ids),
        gene_x=gene_x,
        disease_x=disease_x,
        gene_disease_index=gene_disease_index,
        gene_disease_weight=gene_disease_weight,
        gene_gene_index=gene_gene_index,
        gene_gene_weight=gene_gene_weight,
        disease_disease_index=disease_disease_index,
        disease_disease_weight=disease_disease_weight,
        gene_id_to_idx=gene_id_to_idx,
        disease_id_to_idx=disease_id_to_idx,
    )


def pd_get_dummies_source(diseases_df) -> np.ndarray:
    """One-hot encode the disease 'source' categorical column (OMIM / Orphanet)."""
    import pandas as pd

    dummies = pd.get_dummies(diseases_df["source"], prefix="src")
    return dummies.values
