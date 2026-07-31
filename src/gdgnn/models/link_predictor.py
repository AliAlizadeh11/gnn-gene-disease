"""Supervised link-prediction wrapper: encoder -> node embeddings -> decoder -> score.

Used for GCN, GraphSAGE, GAT, and R-GCN (paper: models trained "to minimize
binary cross-entropy on link existence").
"""

from typing import Optional

import torch
import torch.nn as nn

from gdgnn.models.encoders import build_encoder
from gdgnn.models.decoders import build_decoder


class LinkPredictor(nn.Module):
    """Wraps a node encoder and a pairwise decoder for gene-disease link scoring."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def encode(
        self,
        gene_x: torch.Tensor,
        disease_x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.encoder(gene_x, disease_x, edge_index, edge_type)

    def decode(self, z: torch.Tensor, edge_label_index_global: torch.Tensor) -> torch.Tensor:
        """edge_label_index_global: [2, N] pairs already in the shared global
        node-index space (gene idx, disease idx + num_genes offset)."""
        src = z[edge_label_index_global[0]]
        dst = z[edge_label_index_global[1]]
        return self.decoder(src, dst)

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


def build_link_predictor(
    architecture: str,
    gene_feat_dim: int,
    disease_feat_dim: int,
    hidden_channels: int,
    out_channels: int,
    num_layers: int,
    dropout: float,
    decoder_name: str,
    gat_heads: int = 4,
) -> LinkPredictor:
    """Factory assembling an encoder + decoder pair for a given architecture name."""
    encoder = build_encoder(
        architecture,
        gene_feat_dim=gene_feat_dim,
        disease_feat_dim=disease_feat_dim,
        hidden_channels=hidden_channels,
        out_channels=out_channels,
        num_layers=num_layers,
        dropout=dropout,
        heads=gat_heads,
    )
    decoder = build_decoder(decoder_name, in_channels=out_channels, dropout=dropout)
    return LinkPredictor(encoder, decoder)
