"""Jaccard-similarity link-prediction baseline (paper: "classic graph methods
e.g. Jaccard similarity ... on adjacency").

score(g, d) = |N(g) ∩ N(d)| / |N(g) ∪ N(d)|, computed over the global-index
neighbor sets of the message-passing graph (train edges only -- no test leakage).
"""

from collections import defaultdict
from typing import Dict, Set

import numpy as np

from gdgnn.data.graph_builder import GeneDiseaseGraph


def build_neighbor_sets(
    graph: GeneDiseaseGraph, message_passing_gd_index_local: "np.ndarray | None" = None
) -> Dict[int, Set[int]]:
    """Build global-index adjacency sets from gene-gene + disease-disease
    edges (always known) plus the given gene-disease message-passing edges."""
    neighbors: Dict[int, Set[int]] = defaultdict(set)
    offset = graph.disease_global_offset()

    gg = graph.gene_gene_index.numpy()
    for i in range(gg.shape[1]):
        neighbors[int(gg[0, i])].add(int(gg[1, i]))

    dd = graph.disease_disease_index.numpy()
    for i in range(dd.shape[1]):
        neighbors[int(dd[0, i]) + offset].add(int(dd[1, i]) + offset)

    if message_passing_gd_index_local is not None:
        gd = message_passing_gd_index_local
        for i in range(gd.shape[1]):
            g, d = int(gd[0, i]), int(gd[1, i]) + offset
            neighbors[g].add(d)
            neighbors[d].add(g)

    return neighbors


def score_pairs_jaccard(
    neighbors: Dict[int, Set[int]], gene_idx: np.ndarray, disease_idx_global: np.ndarray
) -> np.ndarray:
    """Vectorized-over-python Jaccard scoring for a batch of (gene, disease) pairs."""
    scores = np.zeros(len(gene_idx), dtype=np.float64)
    for i, (g, d) in enumerate(zip(gene_idx, disease_idx_global)):
        a = neighbors.get(int(g), set())
        b = neighbors.get(int(d), set())
        union = a | b
        scores[i] = len(a & b) / len(union) if union else 0.0
    return scores
