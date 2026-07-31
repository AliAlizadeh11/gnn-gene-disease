"""Random-walk-with-restart (network propagation) baseline (paper: "classic
graph methods e.g. ... random-walk scores on adjacency"; related work also
cites DIAMOnD-style random-walk propagation for gene prioritization).

For a source gene g, we compute the stationary visiting probability of a
random walker that restarts at g with probability `restart_prob` at every
step; score(g, d) is the probability mass on disease node d.
"""

from typing import Dict

import numpy as np
import scipy.sparse as sp

from gdgnn.data.graph_builder import GeneDiseaseGraph


def build_transition_matrix(
    graph: GeneDiseaseGraph, message_passing_gd_index_local: np.ndarray
) -> sp.csr_matrix:
    """Row-normalized (right-stochastic) sparse transition matrix over the
    shared global node index space, built from the message-passing graph."""
    offset = graph.disease_global_offset()
    num_nodes = graph.num_genes + graph.num_diseases

    rows, cols = [], []

    gg = graph.gene_gene_index.numpy()
    rows.extend(gg[0].tolist())
    cols.extend(gg[1].tolist())

    dd = graph.disease_disease_index.numpy()
    rows.extend((dd[0] + offset).tolist())
    cols.extend((dd[1] + offset).tolist())

    gd = message_passing_gd_index_local
    g_glob = gd[0]
    d_glob = gd[1] + offset
    rows.extend(g_glob.tolist())
    cols.extend(d_glob.tolist())
    rows.extend(d_glob.tolist())
    cols.extend(g_glob.tolist())

    data = np.ones(len(rows), dtype=np.float64)
    adj = sp.csr_matrix((data, (rows, cols)), shape=(num_nodes, num_nodes))

    degree = np.asarray(adj.sum(axis=1)).flatten()
    degree[degree == 0] = 1.0  # isolated nodes: self-loop below handles restart mass
    inv_deg = sp.diags(1.0 / degree)
    transition = inv_deg @ adj
    return transition.tocsr()


def rwr_scores_from_sources(
    transition: sp.csr_matrix,
    source_indices: np.ndarray,
    restart_prob: float = 0.15,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> Dict[int, np.ndarray]:
    """Run RWR independently from each unique source node; return a dict
    mapping source_index -> stationary probability vector over all nodes."""
    num_nodes = transition.shape[0]
    results: Dict[int, np.ndarray] = {}
    transition_T = transition.T.tocsr()

    for s in np.unique(source_indices):
        s = int(s)
        e_s = np.zeros(num_nodes, dtype=np.float64)
        e_s[s] = 1.0
        p = e_s.copy()
        for _ in range(max_iter):
            p_next = (1 - restart_prob) * (transition_T @ p) + restart_prob * e_s
            if np.linalg.norm(p_next - p, ord=1) < tol:
                p = p_next
                break
            p = p_next
        results[s] = p
    return results


def score_pairs_rwr(
    transition: sp.csr_matrix,
    gene_idx: np.ndarray,
    disease_idx_global: np.ndarray,
    restart_prob: float = 0.15,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """Score(g, d) = stationary RWR probability of reaching disease d when
    restarting the walk at gene g."""
    stationary = rwr_scores_from_sources(
        transition, gene_idx, restart_prob=restart_prob, max_iter=max_iter, tol=tol
    )
    scores = np.zeros(len(gene_idx), dtype=np.float64)
    for i, (g, d) in enumerate(zip(gene_idx, disease_idx_global)):
        scores[i] = stationary[int(g)][int(d)]
    return scores
