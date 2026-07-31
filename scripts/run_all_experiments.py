#!/usr/bin/env python
"""Reproduce Table 3 of the paper: train every GNN architecture and every
baseline for `training.num_seeds` random seeds, then report mean +/- std of
ROC-AUC, PR-AUC, and Precision@k, plus paired t-tests of each GNN against
the strongest baseline.

Usage:
    python scripts/run_all_experiments.py --config configs/default.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gdgnn.baselines import (
    build_neighbor_sets,
    build_transition_matrix,
    score_pairs_jaccard,
    score_pairs_node2vec_mlp,
    score_pairs_rwr,
    score_random,
    train_mlp_classifier,
    train_node2vec_embeddings,
)
from gdgnn.data import split_edges
from gdgnn.evaluation import LinkPredictionMetrics, compute_all_metrics, paired_ttest, summarize_runs
from gdgnn.utils import get_logger, load_config, resolve_device, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import run_training  # noqa: E402

logger = get_logger(__name__)

GNN_ARCHITECTURES = ["graphsage", "gat", "gcn", "rgcn", "vgae"]
BASELINES = ["node2vec_mlp", "random_walk", "jaccard", "random"]
DISPLAY_NAMES = {
    "graphsage": "GraphSAGE",
    "gat": "GAT",
    "gcn": "GCN",
    "rgcn": "R-GCN",
    "vgae": "VGAE",
    "node2vec_mlp": "Node2Vec+MLP",
    "random_walk": "Random-Walk (RWR)",
    "jaccard": "Jaccard",
    "random": "Random (chance)",
}


def run_baseline(name: str, graph, splits, cfg, seed: int, device) -> LinkPredictionMetrics:
    test_split = splits["test"]
    gene_idx, disease_idx_local = test_split.edge_label_index.numpy()
    disease_idx_global = disease_idx_local + graph.disease_global_offset()
    y_true = test_split.edge_label.numpy()
    k = cfg["evaluation"]["precision_at_k"]

    if name == "random":
        y_score = score_random(len(y_true), seed)

    elif name == "jaccard":
        neighbors = build_neighbor_sets(
            graph, splits["test"].message_passing_gd_index.numpy()
        )
        y_score = score_pairs_jaccard(neighbors, gene_idx, disease_idx_global)

    elif name == "random_walk":
        transition = build_transition_matrix(
            graph, splits["test"].message_passing_gd_index.numpy()
        )
        rw_cfg = cfg["baselines"]["random_walk_restart"]
        y_score = score_pairs_rwr(transition, gene_idx, disease_idx_global, **rw_cfg)

    elif name == "node2vec_mlp":
        n2v_cfg = cfg["baselines"]["node2vec"]
        embeddings = train_node2vec_embeddings(
            graph, splits["train"].message_passing_gd_index, n2v_cfg, device, seed
        )
        train_gene_idx, train_disease_local = splits["train"].edge_label_index.numpy()
        train_disease_global = train_disease_local + graph.disease_global_offset()
        clf = train_mlp_classifier(
            embeddings, train_gene_idx, train_disease_global, splits["train"].edge_label.numpy(), seed
        )
        y_score = score_pairs_node2vec_mlp(clf, embeddings, gene_idx, disease_idx_global)

    else:
        raise ValueError(f"Unknown baseline '{name}'")

    return compute_all_metrics(y_true, y_score, k=k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument(
        "--methods",
        type=str,
        nargs="*",
        default=GNN_ARCHITECTURES + BASELINES,
        help="Subset of methods to run (default: all).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = resolve_device(cfg["device"])
    num_seeds = cfg["training"]["num_seeds"]

    graph = torch.load(Path(cfg["data"]["processed_dir"]) / "graph.pt", weights_only=False)

    all_runs = {}  # method -> list[LinkPredictionMetrics]

    for method in args.methods:
        logger.info("=== Running %s over %d seeds ===", DISPLAY_NAMES.get(method, method), num_seeds)
        runs = []
        for seed in range(num_seeds):
            set_seed(seed)
            if method in GNN_ARCHITECTURES:
                _, _, _, metrics, _ = run_training(cfg, method, seed, graph=graph)
            else:
                splits = split_edges(
                    graph,
                    train_frac=cfg["split"]["train_frac"],
                    val_frac=cfg["split"]["val_frac"],
                    test_frac=cfg["split"]["test_frac"],
                    negative_sampling_ratio=cfg["split"]["negative_sampling_ratio"],
                    seed=seed,
                )
                metrics = run_baseline(method, graph, splits, cfg, seed, device)
            logger.info(
                "  seed %d -> ROC-AUC=%.4f PR-AUC=%.4f Prec@%d=%.4f",
                seed,
                metrics.roc_auc,
                metrics.pr_auc,
                cfg["evaluation"]["precision_at_k"],
                metrics.precision_at_k,
            )
            runs.append(metrics)
        all_runs[method] = runs

    summary = {method: summarize_runs(runs) for method, runs in all_runs.items()}

    # Significance: best GNN (by mean ROC-AUC) vs. best baseline, per metric.
    gnn_methods = [m for m in args.methods if m in GNN_ARCHITECTURES]
    baseline_methods = [m for m in args.methods if m in BASELINES]
    significance = {}
    if gnn_methods and baseline_methods:
        best_gnn = max(gnn_methods, key=lambda m: summary[m]["roc_auc"]["mean"])
        best_baseline = max(baseline_methods, key=lambda m: summary[m]["roc_auc"]["mean"])
        for metric in ("roc_auc", "pr_auc", "precision_at_k"):
            a = [getattr(r, metric) for r in all_runs[best_gnn]]
            b = [getattr(r, metric) for r in all_runs[best_baseline]]
            significance[metric] = {
                "gnn": best_gnn,
                "baseline": best_baseline,
                **paired_ttest(a, b),
            }

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "table3_summary.json", "w") as f:
        json.dump({"summary": summary, "significance": significance}, f, indent=2)

    md_lines = [
        "| Method | ROC-AUC (mean+/-std) | PR-AUC (mean+/-std) | Precision@k (mean+/-std) |",
        "|---|---|---|---|",
    ]
    for method in GNN_ARCHITECTURES + BASELINES:
        if method not in summary:
            continue
        s = summary[method]
        md_lines.append(
            f"| {DISPLAY_NAMES[method]} "
            f"| {s['roc_auc']['mean']:.2f} +/- {s['roc_auc']['std']:.2f} "
            f"| {s['pr_auc']['mean']:.2f} +/- {s['pr_auc']['std']:.2f} "
            f"| {s['precision_at_k']['mean']:.2f} +/- {s['precision_at_k']['std']:.2f} |"
        )
    (out_dir / "table3_summary.md").write_text("\n".join(md_lines) + "\n")

    logger.info("Saved Table 3-style summary to %s", out_dir / "table3_summary.md")
    print("\n".join(md_lines))
    if significance:
        print("\nPaired t-test (best GNN vs. best baseline):")
        print(json.dumps(significance, indent=2))


if __name__ == "__main__":
    main()
