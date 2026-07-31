"""Evaluation metrics (paper Section "Training and Evaluation Protocols" / "Evaluation
Metrics"): ROC-AUC, PR-AUC, Precision@k, and paired t-tests across seeds."""

from dataclasses import dataclass
from typing import Dict, List, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class LinkPredictionMetrics:
    roc_auc: float
    pr_auc: float
    precision_at_k: float


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the ROC curve -- overall discriminative power."""
    return float(roc_auc_score(y_true, y_score))


def pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Area under the precision-recall curve -- informative under label
    imbalance (rare positive class), per the paper."""
    return float(average_precision_score(y_true, y_score))


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 15) -> float:
    """Global Precision@k: fraction of true links among the top-k highest
    scored candidate pairs in the evaluation set (paper: "top-15")."""
    k = min(k, len(y_score))
    if k == 0:
        return 0.0
    top_k_idx = np.argsort(-y_score)[:k]
    return float(y_true[top_k_idx].sum() / k)


def per_disease_precision_at_k(
    gene_idx: np.ndarray,
    disease_idx: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int = 15,
) -> float:
    """Gene-prioritization-style Precision@k: for each disease with at least
    one candidate, rank its candidate genes by predicted score and compute
    the fraction of true associations among the top-k, then average across
    diseases. This mirrors classic gene-prioritization evaluation (e.g.
    DIAMOnD-style) and is the metric used for the rare-disease ranking
    results described in the paper ("GraphSAGE correctly rank true causal
    genes at the top... Precision@15 ~0.90")."""
    precisions = []
    diseases = np.unique(disease_idx)
    for d in diseases:
        mask = disease_idx == d
        scores_d = y_score[mask]
        labels_d = y_true[mask]
        if labels_d.sum() == 0:
            continue
        precisions.append(precision_at_k(labels_d, scores_d, k=k))
    return float(np.mean(precisions)) if precisions else 0.0


def compute_all_metrics(
    y_true: np.ndarray, y_score: np.ndarray, k: int = 15
) -> LinkPredictionMetrics:
    return LinkPredictionMetrics(
        roc_auc=roc_auc(y_true, y_score),
        pr_auc=pr_auc(y_true, y_score),
        precision_at_k=precision_at_k(y_true, y_score, k=k),
    )


def aggregate_over_seeds(metric_values: Sequence[float]) -> Dict[str, float]:
    """Mean +/- std over multiple random seeds (paper: "report mean+/-std of metrics")."""
    arr = np.asarray(metric_values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def paired_ttest(metric_a: Sequence[float], metric_b: Sequence[float]) -> Dict[str, float]:
    """Paired t-test comparing per-seed metric values of two methods (paper:
    "Significance of differences is assessed via paired t-tests across runs")."""
    t_stat, p_value = stats.ttest_rel(np.asarray(metric_a), np.asarray(metric_b))
    return {"t_statistic": float(t_stat), "p_value": float(p_value)}


def summarize_runs(runs: List[LinkPredictionMetrics]) -> Dict[str, Dict[str, float]]:
    """Aggregate a list of per-seed LinkPredictionMetrics into mean+/-std per metric,
    matching the format of Table 3 in the paper."""
    return {
        "roc_auc": aggregate_over_seeds([r.roc_auc for r in runs]),
        "pr_auc": aggregate_over_seeds([r.pr_auc for r in runs]),
        "precision_at_k": aggregate_over_seeds([r.precision_at_k for r in runs]),
    }
