#!/usr/bin/env python
"""Evaluate a trained checkpoint on (1) the held-out DisGeNET-style test
split and (2) the fully separate rare-disease ground-truth benchmark
(paper: the Ehrhart et al. rare-disease dataset "used as a test set for
rare-syndrome links").

Usage:
    python scripts/evaluate.py --config configs/default.yaml \\
        --architecture gcn --seed 0 --checkpoint results/gcn_seed0.pt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gdgnn.data import split_edges
from gdgnn.evaluation import compute_all_metrics, per_disease_precision_at_k
from gdgnn.models import GeneDiseaseVGAE, build_link_predictor
from gdgnn.utils import get_logger, load_config, resolve_device, set_seed

logger = get_logger(__name__)


def _sample_rare_negatives(graph, rare_pairs_idx, known_positive_set, ratio, seed):
    rng = np.random.default_rng(seed)
    diseases_in_rare = np.unique(rare_pairs_idx[1])
    n_neg = int(round(len(rare_pairs_idx[0]) * ratio))
    negatives = []
    attempts = 0
    max_attempts = n_neg * 100 + 2000
    seen = set()
    while len(negatives) < n_neg and attempts < max_attempts:
        d = rng.choice(diseases_in_rare)
        g = rng.integers(0, graph.num_genes)
        pair = (int(g), int(d))
        if pair not in known_positive_set and pair not in seen:
            seen.add(pair)
            negatives.append(pair)
        attempts += 1
    return np.array(negatives, dtype=np.int64).T if negatives else np.zeros((2, 0), dtype=np.int64)


def evaluate_rare_disease_benchmark(model, graph, all_known_gd_index_local, cfg, device, seed):
    """Score the fully held-out rare-disease ground-truth links plus sampled
    negatives, using the full known graph (train+val+test) for message
    passing, matching the paper's transductive rare-syndrome evaluation."""
    rare_path = Path(cfg["data"]["processed_dir"]) / "rare_disease_test.csv"
    rare_df = pd.read_csv(rare_path, dtype=str)

    rare_gene_idx = rare_df["hgnc_id"].map(graph.gene_id_to_idx)
    rare_dis_idx = rare_df["disease_id"].map(graph.disease_id_to_idx)
    valid = rare_gene_idx.notna() & rare_dis_idx.notna()
    if valid.sum() == 0:
        logger.warning("No rare-disease ground-truth pairs map onto the current graph; skipping.")
        return None

    rare_pairs_idx = np.stack(
        [rare_gene_idx[valid].values.astype(np.int64), rare_dis_idx[valid].values.astype(np.int64)]
    )

    known_positive_set = {
        (int(all_known_gd_index_local[0, i]), int(all_known_gd_index_local[1, i]))
        for i in range(all_known_gd_index_local.shape[1])
    }
    known_positive_set.update({(int(g), int(d)) for g, d in zip(*rare_pairs_idx)})

    neg_pairs_idx = _sample_rare_negatives(
        graph, rare_pairs_idx, known_positive_set, ratio=cfg["split"]["negative_sampling_ratio"], seed=seed
    )

    query_local = np.concatenate([rare_pairs_idx, neg_pairs_idx], axis=1)
    labels = np.concatenate([np.ones(rare_pairs_idx.shape[1]), np.zeros(neg_pairs_idx.shape[1])])

    edge_index, edge_type = graph.full_message_passing_edges(
        torch.tensor(all_known_gd_index_local, dtype=torch.long)
    )
    query_global = graph.to_global_pairs(torch.tensor(query_local, dtype=torch.long))

    model.eval()
    with torch.no_grad():
        logits = model(
            graph.gene_x.to(device),
            graph.disease_x.to(device),
            edge_index.to(device),
            query_global.to(device),
            edge_type.to(device),
        )
        scores = torch.sigmoid(logits).cpu().numpy()

    metrics = compute_all_metrics(labels, scores, k=cfg["evaluation"]["precision_at_k"])
    per_disease_p_at_k = per_disease_precision_at_k(
        query_local[0], query_local[1], labels, scores, k=cfg["evaluation"]["precision_at_k"]
    )
    return {
        "roc_auc": metrics.roc_auc,
        "pr_auc": metrics.pr_auc,
        "precision_at_k_global": metrics.precision_at_k,
        "precision_at_k_per_disease": per_disease_p_at_k,
        "num_positive_pairs": int(rare_pairs_idx.shape[1]),
        "num_negative_pairs": int(neg_pairs_idx.shape[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--architecture", type=str, required=True, choices=["gcn", "graphsage", "gat", "rgcn", "vgae"]
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    device = resolve_device(cfg["device"])

    graph = torch.load(Path(cfg["data"]["processed_dir"]) / "graph.pt", weights_only=False)
    splits = split_edges(
        graph,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        test_frac=cfg["split"]["test_frac"],
        negative_sampling_ratio=cfg["split"]["negative_sampling_ratio"],
        seed=args.seed,
    )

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

    from gdgnn.training import evaluate_split

    y_true, y_score, _, _ = evaluate_split(model, graph, splits["test"], device)
    test_metrics = compute_all_metrics(y_true, y_score, k=cfg["evaluation"]["precision_at_k"])
    logger.info(
        "TEST split -> ROC-AUC=%.4f  PR-AUC=%.4f  Precision@%d=%.4f",
        test_metrics.roc_auc,
        test_metrics.pr_auc,
        cfg["evaluation"]["precision_at_k"],
        test_metrics.precision_at_k,
    )

    all_known_local = torch.cat(
        [
            splits["train"].message_passing_gd_index,
            splits["val"].edge_label_index[:, splits["val"].edge_label == 1],
            splits["test"].edge_label_index[:, splits["test"].edge_label == 1],
        ],
        dim=1,
    ).numpy()
    rare_metrics = evaluate_rare_disease_benchmark(
        model, graph, all_known_local, cfg, device, args.seed
    )
    if rare_metrics is not None:
        logger.info(
            "RARE-DISEASE benchmark -> ROC-AUC=%.4f  PR-AUC=%.4f  "
            "Precision@%d (per-disease)=%.4f  [%d positives, %d negatives]",
            rare_metrics["roc_auc"],
            rare_metrics["pr_auc"],
            cfg["evaluation"]["precision_at_k"],
            rare_metrics["precision_at_k_per_disease"],
            rare_metrics["num_positive_pairs"],
            rare_metrics["num_negative_pairs"],
        )

    report = {
        "architecture": args.architecture,
        "seed": args.seed,
        "test": {
            "roc_auc": test_metrics.roc_auc,
            "pr_auc": test_metrics.pr_auc,
            "precision_at_k": test_metrics.precision_at_k,
        },
        "rare_disease_benchmark": rare_metrics,
    }
    out_path = Path(args.checkpoint).with_suffix("").with_name(
        Path(args.checkpoint).stem + "_eval_report.json"
    )
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved evaluation report to %s", out_path)


if __name__ == "__main__":
    main()
