"""Node2Vec + MLP baseline (paper Table 3: "Node2Vec+MLP"; paper text also
refers to "logistic regression on node2vec embeddings" -- we use a small MLP
classifier to match the Table 3 method name, which subsumes logistic
regression as a special case).

Node2Vec embeddings are learned unsupervised via biased second-order random
walks + skip-gram with negative sampling (Grover & Leskovec, 2016), on the
message-passing graph. This is a self-contained NumPy/PyTorch implementation
(no torch-cluster / pyg-lib dependency, which requires prebuilt wheels that
are not always available) -- it reproduces the same algorithm as
torch_geometric.nn.Node2Vec. A small MLP then classifies gene-disease pairs
from concatenated embeddings.
"""

from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.neural_network import MLPClassifier

from gdgnn.data.graph_builder import GeneDiseaseGraph


def _build_adjacency(edge_index: torch.Tensor, num_nodes: int) -> List[np.ndarray]:
    adj: List[list] = [[] for _ in range(num_nodes)]
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    for s, d in zip(src, dst):
        adj[s].append(d)
    return [np.array(neighbors, dtype=np.int64) if neighbors else np.empty(0, dtype=np.int64)
            for neighbors in adj]


def _node2vec_walk(
    adj: List[np.ndarray], start: int, walk_length: int, p: float, q: float, rng: np.random.Generator
) -> List[int]:
    """Second-order biased random walk (Grover & Leskovec, 2016)."""
    walk = [start]
    adj_sets = None  # lazily built membership sets only for visited t-nodes, cached by caller
    for _ in range(walk_length - 1):
        cur = walk[-1]
        neighbors = adj[cur]
        if len(neighbors) == 0:
            break
        if len(walk) == 1:
            nxt = neighbors[rng.integers(0, len(neighbors))]
        else:
            prev = walk[-2]
            prev_neighbors = set(adj[prev].tolist())
            weights = np.empty(len(neighbors), dtype=np.float64)
            for i, x in enumerate(neighbors):
                if x == prev:
                    weights[i] = 1.0 / p
                elif x in prev_neighbors:
                    weights[i] = 1.0
                else:
                    weights[i] = 1.0 / q
            weights /= weights.sum()
            nxt = neighbors[rng.choice(len(neighbors), p=weights)]
        walk.append(int(nxt))
    return walk


def _generate_walks(
    adj: List[np.ndarray], num_nodes: int, walk_length: int, walks_per_node: int,
    p: float, q: float, seed: int
) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    walks = []
    nodes = np.arange(num_nodes)
    for _ in range(walks_per_node):
        rng.shuffle(nodes)
        for n in nodes:
            if len(adj[n]) == 0:
                continue
            walks.append(_node2vec_walk(adj, int(n), walk_length, p, q, rng))
    return walks


def _skipgram_pairs(walks: List[List[int]], context_size: int) -> np.ndarray:
    pairs = []
    for walk in walks:
        L = len(walk)
        for i, center in enumerate(walk):
            lo = max(0, i - context_size)
            hi = min(L, i + context_size + 1)
            for j in range(lo, hi):
                if j != i:
                    pairs.append((center, walk[j]))
    return np.array(pairs, dtype=np.int64) if pairs else np.empty((0, 2), dtype=np.int64)


class _SkipGramNegativeSampling(nn.Module):
    def __init__(self, num_nodes: int, embedding_dim: int):
        super().__init__()
        self.center_emb = nn.Embedding(num_nodes, embedding_dim)
        self.context_emb = nn.Embedding(num_nodes, embedding_dim)
        nn.init.uniform_(self.center_emb.weight, -0.5 / embedding_dim, 0.5 / embedding_dim)
        nn.init.zeros_(self.context_emb.weight)

    def forward(self, centers, contexts, negatives):
        c = self.center_emb(centers)                 # [B, D]
        pos = self.context_emb(contexts)              # [B, D]
        neg = self.context_emb(negatives)              # [B, K, D]
        pos_score = (c * pos).sum(-1)
        neg_score = torch.bmm(neg, c.unsqueeze(-1)).squeeze(-1)  # [B, K]
        pos_loss = -torch.log(torch.sigmoid(pos_score) + 1e-10)
        neg_loss = -torch.log(torch.sigmoid(-neg_score) + 1e-10).sum(-1)
        return (pos_loss + neg_loss).mean()


def train_node2vec_embeddings(
    graph: GeneDiseaseGraph,
    message_passing_gd_index_local: torch.Tensor,
    cfg: Dict[str, Any],
    device: torch.device,
    seed: int,
) -> np.ndarray:
    """Train Node2Vec embeddings on the message-passing graph via biased
    random walks + skip-gram negative sampling; returns a
    [num_nodes, embedding_dim] numpy array."""
    edge_index, _ = graph.full_message_passing_edges(message_passing_gd_index_local)
    num_nodes = graph.num_genes + graph.num_diseases

    adj = _build_adjacency(edge_index, num_nodes)
    walks = _generate_walks(
        adj, num_nodes, cfg["walk_length"], cfg["walks_per_node"], cfg["p"], cfg["q"], seed
    )
    pairs = _skipgram_pairs(walks, cfg["context_size"])
    if len(pairs) == 0:
        # Degenerate graph (isolated nodes only): fall back to random init embeddings.
        rng = np.random.default_rng(seed)
        return rng.normal(size=(num_nodes, cfg["embedding_dim"])).astype(np.float32)

    model = _SkipGramNegativeSampling(num_nodes, cfg["embedding_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    centers = torch.tensor(pairs[:, 0], dtype=torch.long)
    contexts = torch.tensor(pairs[:, 1], dtype=torch.long)
    rng = np.random.default_rng(seed)
    num_neg = cfg["num_negative_samples"]

    batch_size = 512
    n = len(pairs)
    model.train()
    for _ in range(cfg["epochs"]):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            b_centers = centers[idx].to(device)
            b_contexts = contexts[idx].to(device)
            b_negs = torch.tensor(
                rng.integers(0, num_nodes, size=(len(idx), num_neg)), dtype=torch.long
            ).to(device)
            optimizer.zero_grad()
            loss = model(b_centers, b_contexts, b_negs)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        z = model.center_emb.weight.detach().cpu().numpy()
    return z


def train_mlp_classifier(
    embeddings: np.ndarray,
    gene_idx: np.ndarray,
    disease_idx_global: np.ndarray,
    labels: np.ndarray,
    seed: int,
) -> MLPClassifier:
    """Train an MLP link classifier on concatenated [z_gene ; z_disease] features."""
    X = np.concatenate([embeddings[gene_idx], embeddings[disease_idx_global]], axis=1)
    clf = MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="relu",
        max_iter=500,
        random_state=seed,
        early_stopping=True,
    )
    clf.fit(X, labels)
    return clf


def score_pairs_node2vec_mlp(
    clf: MLPClassifier,
    embeddings: np.ndarray,
    gene_idx: np.ndarray,
    disease_idx_global: np.ndarray,
) -> np.ndarray:
    X = np.concatenate([embeddings[gene_idx], embeddings[disease_idx_global]], axis=1)
    return clf.predict_proba(X)[:, 1]
