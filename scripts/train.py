#!/usr/bin/env python
"""Train a single GNN architecture for gene-disease link prediction.

Usage:
    python scripts/train.py --config configs/default.yaml --architecture gcn --seed 0
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gdgnn.data import split_edges
from gdgnn.evaluation import compute_all_metrics
from gdgnn.models import GeneDiseaseVGAE, build_link_predictor
from gdgnn.training import evaluate_split, train_model
from gdgnn.utils import get_logger, load_config, resolve_device, set_seed

logger = get_logger(__name__)

VGAE_NAME = "vgae"


def build_model(architecture: str, graph, model_cfg):
    if architecture == VGAE_NAME:
        return GeneDiseaseVGAE(
            gene_feat_dim=graph.gene_feat_dim,
            disease_feat_dim=graph.disease_feat_dim,
            hidden_channels=model_cfg["hidden_channels"],
            out_channels=model_cfg["out_channels"],
            num_layers=model_cfg["num_layers"],
            dropout=model_cfg["dropout"],
        )
    return build_link_predictor(
        architecture=architecture,
        gene_feat_dim=graph.gene_feat_dim,
        disease_feat_dim=graph.disease_feat_dim,
        hidden_channels=model_cfg["hidden_channels"],
        out_channels=model_cfg["out_channels"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
        decoder_name=model_cfg["decoder"],
        gat_heads=model_cfg["gat_heads"],
    )


def run_training(cfg: dict, architecture: str, seed: int, graph=None):
    """Train one architecture with one seed; returns (model, splits, graph, test_metrics)."""
    set_seed(seed)
    device = resolve_device(cfg["device"])

    if graph is None:
        graph = torch.load(Path(cfg["data"]["processed_dir"]) / "graph.pt", weights_only=False)

    splits = split_edges(
        graph,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        test_frac=cfg["split"]["test_frac"],
        negative_sampling_ratio=cfg["split"]["negative_sampling_ratio"],
        seed=seed,
    )

    model = build_model(architecture, graph, cfg["model"])
    is_vgae = architecture == VGAE_NAME

    result = train_model(
        model=model,
        graph=graph,
        splits=splits,
        training_cfg=cfg["training"],
        device=device,
        is_vgae=is_vgae,
    )
    trained_model = result["model"]

    y_true, y_score, gene_idx, disease_idx = evaluate_split(
        trained_model, graph, splits["test"], device
    )
    metrics = compute_all_metrics(y_true, y_score, k=cfg["evaluation"]["precision_at_k"])

    return trained_model, splits, graph, metrics, result["history"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--architecture", type=str, default="gcn", choices=["gcn", "graphsage", "gat", "rgcn", "vgae"]
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model, splits, graph, metrics, history = run_training(cfg, args.architecture, args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.architecture}_seed{args.seed}.pt"
    torch.save(model.state_dict(), ckpt_path)

    metrics_path = out_dir / f"{args.architecture}_seed{args.seed}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "architecture": args.architecture,
                "seed": args.seed,
                "roc_auc": metrics.roc_auc,
                "pr_auc": metrics.pr_auc,
                "precision_at_k": metrics.precision_at_k,
            },
            f,
            indent=2,
        )

    logger.info(
        "[%s | seed %d] TEST  ROC-AUC=%.4f  PR-AUC=%.4f  Precision@%d=%.4f",
        args.architecture,
        args.seed,
        metrics.roc_auc,
        metrics.pr_auc,
        cfg["evaluation"]["precision_at_k"],
        metrics.precision_at_k,
    )
    logger.info("Saved checkpoint to %s", ckpt_path)
    logger.info("Saved metrics to %s", metrics_path)


if __name__ == "__main__":
    main()
