"""Link-score decoders (paper: "a decoder e.g. inner product or a small
neural network to score a gene-disease pair from their final embeddings")."""

import torch
import torch.nn as nn


class InnerProductDecoder(nn.Module):
    """Score(g, d) = z_g . z_d (raw logit; apply sigmoid for a probability)."""

    def forward(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
        return (z_src * z_dst).sum(dim=-1)


class MLPDecoder(nn.Module):
    """Score(g, d) = MLP([z_g ; z_d]) -> raw logit."""

    def __init__(self, in_channels: int, hidden_channels: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, z_src: torch.Tensor, z_dst: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z_src, z_dst], dim=-1)
        return self.net(h).squeeze(-1)


def build_decoder(name: str, in_channels: int, dropout: float = 0.3) -> nn.Module:
    if name == "inner_product":
        return InnerProductDecoder()
    if name == "mlp":
        return MLPDecoder(in_channels, dropout=dropout)
    raise ValueError(f"Unknown decoder '{name}'. Choose 'inner_product' or 'mlp'.")
