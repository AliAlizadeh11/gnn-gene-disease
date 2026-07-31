"""Train/val/test splitting and negative sampling for the gene-disease link
prediction task (paper Section "Training and Evaluation Protocols").

Only gene-disease edges are split/predicted; gene-gene and disease-disease
edges are auxiliary relations that always remain available for message
passing (they are prior biological knowledge, not the prediction target).

Message-passing convention (standard transductive link-prediction setup,
matching PyG's RandomLinkSplit):
  - train phase: message-passing graph = train positive edges only
  - val phase:   message-passing graph = train positive edges only (no leakage)
  - test phase:  message-passing graph = train + val positive edges
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

from gdgnn.data.graph_builder import GeneDiseaseGraph


@dataclass
class LinkSplit:
    """Everything needed to run one phase (train/val/test) of link prediction."""

    message_passing_gd_index: torch.Tensor  # [2, E] local gene-disease edges for MP
    edge_label_index: torch.Tensor          # [2, N] local (gene_idx, disease_idx) queries
    edge_label: torch.Tensor                # [N] binary labels (1=known association)


def _sample_negatives(
    num_genes: int,
    num_diseases: int,
    known_positive_set: set,
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample `num_samples` (gene_idx, disease_idx) pairs that are not known
    positive associations, without replacement, via rejection sampling."""
    negatives = set()
    max_attempts = num_samples * 50 + 1000
    attempts = 0
    while len(negatives) < num_samples and attempts < max_attempts:
        g = rng.integers(0, num_genes, size=num_samples)
        d = rng.integers(0, num_diseases, size=num_samples)
        for gi, di in zip(g, d):
            pair = (int(gi), int(di))
            if pair not in known_positive_set and pair not in negatives:
                negatives.add(pair)
                if len(negatives) >= num_samples:
                    break
        attempts += num_samples
    if len(negatives) < num_samples:
        raise RuntimeError(
            "Could not sample enough negative gene-disease pairs; the graph "
            "may be too dense for the requested negative_sampling_ratio."
        )
    arr = np.array(list(negatives), dtype=np.int64).T  # [2, num_samples]
    return arr


def split_edges(
    graph: GeneDiseaseGraph,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    negative_sampling_ratio: float,
    seed: int,
) -> Dict[str, LinkSplit]:
    """Split gene-disease edges into train/val/test with balanced negative sampling."""
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, "fractions must sum to 1"

    rng = np.random.default_rng(seed)
    gd = graph.gene_disease_index.numpy()  # [2, E]
    num_edges = gd.shape[1]
    perm = rng.permutation(num_edges)

    n_train = int(round(train_frac * num_edges))
    n_val = int(round(val_frac * num_edges))
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    pos_pairs = {(int(gd[0, i]), int(gd[1, i])) for i in range(num_edges)}

    splits: Dict[str, LinkSplit] = {}
    train_pos = gd[:, train_idx]
    val_pos = gd[:, val_idx]
    test_pos = gd[:, test_idx]

    mp_edges = {
        "train": train_pos,
        "val": train_pos,
        "test": np.concatenate([train_pos, val_pos], axis=1),
    }
    pos_by_phase = {"train": train_pos, "val": val_pos, "test": test_pos}

    for phase in ("train", "val", "test"):
        pos = pos_by_phase[phase]
        n_pos = pos.shape[1]
        n_neg = int(round(n_pos * negative_sampling_ratio))
        neg = _sample_negatives(
            graph.num_genes, graph.num_diseases, pos_pairs, n_neg, rng
        )

        edge_label_index = np.concatenate([pos, neg], axis=1)
        edge_label = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])

        shuffle = rng.permutation(edge_label_index.shape[1])
        edge_label_index = edge_label_index[:, shuffle]
        edge_label = edge_label[shuffle]

        splits[phase] = LinkSplit(
            message_passing_gd_index=torch.tensor(mp_edges[phase], dtype=torch.long),
            edge_label_index=torch.tensor(edge_label_index, dtype=torch.long),
            edge_label=torch.tensor(edge_label, dtype=torch.float),
        )

    return splits
