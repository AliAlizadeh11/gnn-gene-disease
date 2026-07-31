"""Loss functions (paper: "trained to minimize binary cross-entropy on link
existence"; VGAE additionally minimizes a KL regularizer)."""

import torch
import torch.nn as nn


def link_prediction_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy on link existence, computed from raw logits."""
    return nn.functional.binary_cross_entropy_with_logits(logits, labels)


def vgae_loss(
    recon_logits: torch.Tensor,
    labels: torch.Tensor,
    kl: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """VGAE ELBO: reconstruction BCE + KL(q(z|X,A) || p(z)) / N, per Kipf & Welling (2016)."""
    recon = link_prediction_loss(recon_logits, labels)
    return recon + kl / num_nodes
