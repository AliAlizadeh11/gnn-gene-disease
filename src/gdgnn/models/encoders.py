"""GNN encoder architectures evaluated in the paper (Section 3, "GNN Architectures").

All encoders share the same contract: given per-type raw node features and a
global (relation-agnostic, except R-GCN) edge_index, produce a single
[num_nodes, out_channels] embedding table over the shared gene+disease index
space. Each model has 2-3 hidden layers, ReLU activations, and dropout, per
the paper.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, RGCNConv, SAGEConv


class HeteroInputProjection(nn.Module):
    """Projects gene and disease raw features (different widths) into a
    shared hidden dimension so relation-agnostic convs can operate on one
    global node-embedding table."""

    def __init__(self, gene_feat_dim: int, disease_feat_dim: int, hidden_channels: int):
        super().__init__()
        self.gene_proj = nn.Linear(gene_feat_dim, hidden_channels)
        self.disease_proj = nn.Linear(disease_feat_dim, hidden_channels)

    def forward(self, gene_x: torch.Tensor, disease_x: torch.Tensor) -> torch.Tensor:
        gene_h = self.gene_proj(gene_x)
        disease_h = self.disease_proj(disease_x)
        return torch.cat([gene_h, disease_h], dim=0)


class GCNEncoder(nn.Module):
    """Graph Convolutional Network (Kipf & Welling, 2017): normalized-adjacency
    neighbor aggregation."""

    def __init__(
        self,
        gene_feat_dim: int,
        disease_feat_dim: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_proj = HeteroInputProjection(gene_feat_dim, disease_feat_dim, hidden_channels)
        self.dropout = dropout
        dims = [hidden_channels] * num_layers + [out_channels]
        self.convs = nn.ModuleList(
            [GCNConv(dims[i], dims[i + 1]) for i in range(num_layers)]
        )

    def forward(
        self,
        gene_x: torch.Tensor,
        disease_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.input_proj(gene_x, disease_x)
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if i < len(self.convs) - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h


class GraphSAGEEncoder(nn.Module):
    """GraphSAGE (Hamilton et al., 2017): inductive mean-aggregation encoder."""

    def __init__(
        self,
        gene_feat_dim: int,
        disease_feat_dim: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_proj = HeteroInputProjection(gene_feat_dim, disease_feat_dim, hidden_channels)
        self.dropout = dropout
        dims = [hidden_channels] * num_layers + [out_channels]
        self.convs = nn.ModuleList(
            [SAGEConv(dims[i], dims[i + 1], aggr="mean") for i in range(num_layers)]
        )

    def forward(
        self,
        gene_x: torch.Tensor,
        disease_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.input_proj(gene_x, disease_x)
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if i < len(self.convs) - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h


class GATEncoder(nn.Module):
    """Graph Attention Network (Velickovic et al., 2018): attention-weighted
    neighbor aggregation for interpretable edge importance."""

    def __init__(
        self,
        gene_feat_dim: int,
        disease_feat_dim: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        heads: int = 4,
    ):
        super().__init__()
        self.input_proj = HeteroInputProjection(gene_feat_dim, disease_feat_dim, hidden_channels)
        self.dropout = dropout
        self.convs = nn.ModuleList()
        in_dim = hidden_channels
        for i in range(num_layers):
            is_last = i == num_layers - 1
            out_dim = out_channels if is_last else hidden_channels
            layer_heads = 1 if is_last else heads
            concat = not is_last
            self.convs.append(
                GATConv(
                    in_dim,
                    out_dim,
                    heads=layer_heads,
                    concat=concat,
                    dropout=dropout,
                )
            )
            in_dim = out_dim * layer_heads if concat else out_dim

    def forward(
        self,
        gene_x: torch.Tensor,
        disease_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.input_proj(gene_x, disease_x)
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index)
            if i < len(self.convs) - 1:
                h = F.elu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h


class RGCNEncoder(nn.Module):
    """Relational GCN (Schlichtkrull et al., 2018): relation-specific weight
    matrices for gene-disease / gene-gene / disease-disease edge types, per
    the paper's description of R-GCN extending GCN to multiple edge types."""

    NUM_RELATIONS = 3  # 0=gene-disease, 1=gene-gene, 2=disease-disease

    def __init__(
        self,
        gene_feat_dim: int,
        disease_feat_dim: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_bases: Optional[int] = 4,
    ):
        super().__init__()
        self.input_proj = HeteroInputProjection(gene_feat_dim, disease_feat_dim, hidden_channels)
        self.dropout = dropout
        dims = [hidden_channels] * num_layers + [out_channels]
        self.convs = nn.ModuleList(
            [
                RGCNConv(
                    dims[i], dims[i + 1], num_relations=self.NUM_RELATIONS, num_bases=num_bases
                )
                for i in range(num_layers)
            ]
        )

    def forward(
        self,
        gene_x: torch.Tensor,
        disease_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert edge_type is not None, "R-GCN requires edge_type for relation-specific weights"
        h = self.input_proj(gene_x, disease_x)
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index, edge_type)
            if i < len(self.convs) - 1:
                h = F.relu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)
        return h


ENCODER_REGISTRY = {
    "gcn": GCNEncoder,
    "graphsage": GraphSAGEEncoder,
    "gat": GATEncoder,
    "rgcn": RGCNEncoder,
}


def build_encoder(name: str, **kwargs) -> nn.Module:
    """Factory: instantiate an encoder by name from ENCODER_REGISTRY."""
    if name not in ENCODER_REGISTRY:
        raise ValueError(f"Unknown encoder '{name}'. Choose from {list(ENCODER_REGISTRY)}.")
    cls = ENCODER_REGISTRY[name]
    if name != "gat":
        kwargs.pop("heads", None)
    if name != "rgcn":
        kwargs.pop("num_bases", None)
    return cls(**kwargs)
