#!/usr/bin/env python
"""Load raw biomedical tables, preprocess them, build the heterogeneous
gene-disease graph, and cache it to data/processed/graph.pt.

Usage:
    python scripts/prepare_data.py --config configs/default.yaml
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gdgnn.data import build_graph, load_raw_data, preprocess
from gdgnn.utils import get_logger, load_config

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]

    logger.info("Loading raw tables from %s", data_cfg["raw_dir"])
    raw = load_raw_data(data_cfg)

    logger.info("Running preprocessing pipeline...")
    processed = preprocess(raw, high_confidence_threshold=data_cfg["high_confidence_threshold"])

    logger.info("Building heterogeneous graph...")
    graph = build_graph(processed)
    logger.info(
        "Graph built: %d genes, %d diseases, %d gene-disease edges, "
        "%d gene-gene edges, %d disease-disease edges",
        graph.num_genes,
        graph.num_diseases,
        graph.gene_disease_index.size(1),
        graph.gene_gene_index.size(1) // 2,
        graph.disease_disease_index.size(1) // 2,
    )

    out_dir = Path(data_cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(graph, out_dir / "graph.pt")

    rare_test_path = out_dir / "rare_disease_test.csv"
    processed.rare_disease_test.to_csv(rare_test_path, index=False)

    logger.info("Saved processed graph to %s", out_dir / "graph.pt")
    logger.info("Saved rare-disease ground-truth table to %s", rare_test_path)


if __name__ == "__main__":
    main()
