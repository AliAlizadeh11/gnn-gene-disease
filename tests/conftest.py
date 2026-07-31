import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gdgnn.data.graph_builder import GeneDiseaseGraph


@pytest.fixture
def small_graph() -> GeneDiseaseGraph:
    rng = np.random.default_rng(0)
    num_genes, num_diseases = 30, 15

    gene_x = torch.tensor(rng.uniform(size=(num_genes, 4)).astype(np.float32))
    disease_x = torch.tensor(rng.uniform(size=(num_diseases, 3)).astype(np.float32))

    gd_pairs = set()
    while len(gd_pairs) < 40:
        g = int(rng.integers(0, num_genes))
        d = int(rng.integers(0, num_diseases))
        gd_pairs.add((g, d))
    gd = np.array(list(gd_pairs)).T
    gene_disease_index = torch.tensor(gd, dtype=torch.long)
    gene_disease_weight = torch.tensor(rng.uniform(size=gd.shape[1]).astype(np.float32))

    gg_pairs = set()
    while len(gg_pairs) < 20:
        a, b = rng.integers(0, num_genes, size=2)
        if a != b:
            gg_pairs.add((int(a), int(b)))
    gg = np.array(list(gg_pairs)).T
    gg_full = np.concatenate([gg, gg[::-1]], axis=1)
    gene_gene_index = torch.tensor(gg_full, dtype=torch.long)
    gene_gene_weight = torch.tensor(rng.uniform(size=gg_full.shape[1]).astype(np.float32))

    dd_pairs = set()
    while len(dd_pairs) < 10:
        a, b = rng.integers(0, num_diseases, size=2)
        if a != b:
            dd_pairs.add((int(a), int(b)))
    dd = np.array(list(dd_pairs)).T
    dd_full = np.concatenate([dd, dd[::-1]], axis=1)
    disease_disease_index = torch.tensor(dd_full, dtype=torch.long)
    disease_disease_weight = torch.tensor(rng.uniform(size=dd_full.shape[1]).astype(np.float32))

    return GeneDiseaseGraph(
        num_genes=num_genes,
        num_diseases=num_diseases,
        gene_x=gene_x,
        disease_x=disease_x,
        gene_disease_index=gene_disease_index,
        gene_disease_weight=gene_disease_weight,
        gene_gene_index=gene_gene_index,
        gene_gene_weight=gene_gene_weight,
        disease_disease_index=disease_disease_index,
        disease_disease_weight=disease_disease_weight,
        gene_id_to_idx={f"HGNC:{i}": i for i in range(num_genes)},
        disease_id_to_idx={f"ORPHA:{i}": i for i in range(num_diseases)},
    )
