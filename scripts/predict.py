#!/usr/bin/env python
"""Score candidate gene-disease pairs with a trained model (inference).

Input CSV must have columns: hgnc_id, disease_id (candidate pairs to score;
they need not be known associations). Output CSV adds a `predicted_score`
column and is sorted descending by score.

Usage:
    python scripts/predict.py --config configs/default.yaml \\
        --architecture gcn --checkpoint results/gcn_seed0.pt \\
        --input candidates.csv --output predictions.csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gdgnn.data import split_edges
from gdgnn.models import GeneDiseaseVGAE, build_link_predictor
from gdgnn.utils import get_logger, load_config, resolve_device, set_seed

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--architecture", type=str, required=True, choices=["gcn", "graphsage", "gat", "rgcn", "vgae"]
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used to reconstruct the training split (for the message-passing graph).",
    )
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    device = resolve_device(cfg["device"])

    graph = torch.load(Path(cfg["data"]["processed_dir"]) / "graph.pt", weights_only=False)

    model_cfg = cfg["model"]
    if args.architecture == "vgae":
        model = GeneDiseaseVGAE(
            gene_feat_dim=graph.gene_feat_dim,
            disease_feat_dim=graph.disease_feat_dim,
            hidden_channels=model_cfg["hidden_channels"],
            out_channels=model_cfg["out_channels"],
            num_layers=model_cfg["num_layers"],
            dropout=model_cfg["dropout"],
        )
    else:
        model = build_link_predictor(
            architecture=args.architecture,
            gene_feat_dim=graph.gene_feat_dim,
            disease_feat_dim=graph.disease_feat_dim,
            hidden_channels=model_cfg["hidden_channels"],
            out_channels=model_cfg["out_channels"],
            num_layers=model_cfg["num_layers"],
            dropout=model_cfg["dropout"],
            decoder_name=model_cfg["decoder"],
            gat_heads=model_cfg["gat_heads"],
        )
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # Use the full known gene-disease graph (train+val+test positives) for
    # message passing, i.e. the richest available context at inference time.
    splits = split_edges(
        graph,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        test_frac=cfg["split"]["test_frac"],
        negative_sampling_ratio=cfg["split"]["negative_sampling_ratio"],
        seed=args.seed,
    )
    all_known_local = torch.cat(
        [
            splits["train"].message_passing_gd_index,
            splits["val"].edge_label_index[:, splits["val"].edge_label == 1],
            splits["test"].edge_label_index[:, splits["test"].edge_label == 1],
        ],
        dim=1,
    )
    edge_index, edge_type = graph.full_message_passing_edges(all_known_local)

    candidates = pd.read_csv(args.input, dtype=str)
    gene_idx = candidates["hgnc_id"].str.strip().str.upper().map(graph.gene_id_to_idx)
    disease_idx = candidates["disease_id"].str.strip().str.upper().map(graph.disease_id_to_idx)
    valid = gene_idx.notna() & disease_idx.notna()
    n_dropped = (~valid).sum()
    if n_dropped > 0:
        logger.warning(
            "%d / %d candidate pairs reference unknown gene/disease IDs and will be dropped.",
            n_dropped,
            len(candidates),
        )
    candidates = candidates[valid].copy()
    query_local = torch.tensor(
        np.stack([gene_idx[valid].values.astype(int), disease_idx[valid].values.astype(int)]),
        dtype=torch.long,
    )
    query_global = graph.to_global_pairs(query_local)

    with torch.no_grad():
        logits = model(
            graph.gene_x.to(device),
            graph.disease_x.to(device),
            edge_index.to(device),
            query_global.to(device),
            edge_type.to(device),
        )
        scores = torch.sigmoid(logits).cpu().numpy()

    candidates["predicted_score"] = scores
    candidates = candidates.sort_values("predicted_score", ascending=False)
    candidates.to_csv(args.output, index=False)
    logger.info("Wrote %d scored predictions to %s", len(candidates), args.output)


if __name__ == "__main__":
    main()
