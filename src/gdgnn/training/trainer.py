"""Training loop shared by all supervised/unsupervised architectures.

Implements the paper's "Training and Evaluation Protocols": Adam optimizer,
binary cross-entropy on link existence, early stopping on validation loss
(configurable to validation AUC instead).
"""

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from gdgnn.data.graph_builder import GeneDiseaseGraph
from gdgnn.data.splits import LinkSplit
from gdgnn.training.losses import link_prediction_loss, vgae_loss
from gdgnn.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass
class EarlyStopping:
    patience: int
    mode: str = "min"  # "min" for loss, "max" for AUC
    best: float = field(init=False)
    counter: int = field(default=0, init=False)
    should_stop: bool = field(default=False, init=False)

    def __post_init__(self):
        self.best = np.inf if self.mode == "min" else -np.inf

    def step(self, value: float) -> bool:
        """Return True if `value` is the new best."""
        improved = value < self.best if self.mode == "min" else value > self.best
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return improved


def _phase_tensors(graph: GeneDiseaseGraph, split: LinkSplit, device: torch.device):
    edge_index, edge_type = graph.full_message_passing_edges(split.message_passing_gd_index)
    labels_global = graph.to_global_pairs(split.edge_label_index)
    return (
        edge_index.to(device),
        edge_type.to(device),
        labels_global.to(device),
        split.edge_label.to(device),
    )


def train_model(
    model: torch.nn.Module,
    graph: GeneDiseaseGraph,
    splits: Dict[str, LinkSplit],
    training_cfg: Dict[str, Any],
    device: torch.device,
    is_vgae: bool = False,
) -> Dict[str, Any]:
    """Train `model` with Adam + early stopping; returns the best state dict and history.

    `model` must implement forward(gene_x, disease_x, edge_index,
    edge_label_index_global, edge_type) -> logits, matching both
    LinkPredictor and GeneDiseaseVGAE.
    """
    model.to(device)
    gene_x = graph.gene_x.to(device)
    disease_x = graph.disease_x.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=training_cfg["lr"], weight_decay=training_cfg["weight_decay"]
    )

    mode = "max" if training_cfg["early_stopping_metric"] == "val_auc" else "min"
    stopper = EarlyStopping(patience=training_cfg["early_stopping_patience"], mode=mode)

    train_edge_index, train_edge_type, train_labels_idx, train_labels = _phase_tensors(
        graph, splits["train"], device
    )
    val_edge_index, val_edge_type, val_labels_idx, val_labels = _phase_tensors(
        graph, splits["val"], device
    )

    best_state = copy.deepcopy(model.state_dict())
    history: List[Dict[str, float]] = []

    num_nodes = graph.num_genes + graph.num_diseases

    for epoch in range(1, training_cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(gene_x, disease_x, train_edge_index, train_labels_idx, train_edge_type)
        if is_vgae:
            loss = vgae_loss(logits, train_labels, model.kl_loss(), num_nodes)
        else:
            loss = link_prediction_loss(logits, train_labels)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(
                gene_x, disease_x, val_edge_index, val_labels_idx, val_edge_type
            )
            if is_vgae:
                val_loss = vgae_loss(val_logits, val_labels, model.kl_loss(), num_nodes).item()
            else:
                val_loss = link_prediction_loss(val_logits, val_labels).item()
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
            val_auc = roc_auc_score(val_labels.cpu().numpy(), val_probs)

        history.append(
            {"epoch": epoch, "train_loss": loss.item(), "val_loss": val_loss, "val_auc": val_auc}
        )

        monitored = val_auc if mode == "max" else val_loss
        improved = stopper.step(monitored)
        if improved:
            best_state = copy.deepcopy(model.state_dict())

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "epoch %3d | train_loss %.4f | val_loss %.4f | val_auc %.4f",
                epoch,
                loss.item(),
                val_loss,
                val_auc,
            )

        if stopper.should_stop:
            logger.info("Early stopping at epoch %d (best %s=%.4f)", epoch, mode, stopper.best)
            break

    model.load_state_dict(best_state)
    return {"model": model, "history": history, "best_val_metric": stopper.best}


def evaluate_split(
    model: torch.nn.Module,
    graph: GeneDiseaseGraph,
    split: LinkSplit,
    device: torch.device,
):
    """Run the trained model on a split's message-passing graph + labeled
    query edges; returns (y_true, y_score, gene_idx, disease_idx) as numpy arrays."""
    model.eval()
    gene_x = graph.gene_x.to(device)
    disease_x = graph.disease_x.to(device)
    edge_index, edge_type, labels_idx, labels = _phase_tensors(graph, split, device)
    with torch.no_grad():
        logits = model(gene_x, disease_x, edge_index, labels_idx, edge_type)
        scores = torch.sigmoid(logits).cpu().numpy()
    y_true = labels.cpu().numpy()
    local_index = split.edge_label_index.numpy()
    return y_true, scores, local_index[0], local_index[1]
