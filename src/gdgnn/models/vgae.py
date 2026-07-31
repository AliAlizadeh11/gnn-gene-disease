"""Variational Graph Autoencoder (paper: "unsupervised learning of embeddings
with an inner-product decoder for link scores"), per Kipf & Welling (2016).
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, VGAE

from gdgnn.models.encoders import HeteroInputProjection


class VariationalGCNEncoder(nn.Module):
    """Shared GCN trunk followed by separate mu / log-std heads, as in the
    original VGAE formulation: q(z|X,A) = N(mu, diag(sigma^2))."""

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

        shared_layers = max(num_layers - 1, 1)
        self.shared_convs = nn.ModuleList(
            [GCNConv(hidden_channels, hidden_channels) for _ in range(shared_layers)]
        )
        self.conv_mu = GCNConv(hidden_channels, out_channels)
        self.conv_logstd = GCNConv(hidden_channels, out_channels)

    def forward(
        self,
        gene_x: torch.Tensor,
        disease_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.input_proj(gene_x, disease_x)
        for conv in self.shared_convs:
            h = F.relu(conv(h, edge_index))
            h = F.dropout(h, p=self.dropout, training=self.training)
        mu = self.conv_mu(h, edge_index)
        logstd = self.conv_logstd(h, edge_index)
        return mu, logstd


class GeneDiseaseVGAE(nn.Module):
    """Wraps torch_geometric.nn.VGAE for bipartite gene-disease link scoring."""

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
        encoder = VariationalGCNEncoder(
            gene_feat_dim, disease_feat_dim, hidden_channels, out_channels, num_layers, dropout
        )
        self.vgae = VGAE(encoder)

    def encode(
        self,
        gene_x: torch.Tensor,
        disease_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.vgae.encode(gene_x, disease_x, edge_index, edge_type)

    def decode(self, z: torch.Tensor, edge_label_index_global: torch.Tensor) -> torch.Tensor:
        """Inner-product decoder, returning raw (unbounded) logits for
        consistency with the BCEWithLogits-based evaluation pipeline."""
        src = z[edge_label_index_global[0]]
        dst = z[edge_label_index_global[1]]
        return (src * dst).sum(dim=-1)

    def kl_loss(self) -> torch.Tensor:
        return self.vgae.kl_loss()

    def forward(
        self,
        gene_x: torch.Tensor,
        disease_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index_global: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z = self.encode(gene_x, disease_x, edge_index, edge_type)
        return self.decode(z, edge_label_index_global)
