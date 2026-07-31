import numpy as np

from gdgnn.evaluation.metrics import (
    paired_ttest,
    per_disease_precision_at_k,
    pr_auc,
    precision_at_k,
    roc_auc,
)


def test_roc_auc_perfect_separation():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc(y_true, y_score) == 1.0


def test_roc_auc_random_chance():
    y_true = np.array([0, 1, 0, 1])
    y_score = np.array([0.5, 0.5, 0.5, 0.5])
    assert roc_auc(y_true, y_score) == 0.5


def test_precision_at_k_all_correct():
    y_true = np.array([1, 1, 1, 0, 0])
    y_score = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert precision_at_k(y_true, y_score, k=3) == 1.0


def test_precision_at_k_partial():
    y_true = np.array([0, 1, 0, 1])
    y_score = np.array([0.9, 0.8, 0.7, 0.6])
    # top-2 by score: idx0 (label 0), idx1 (label 1) -> 1/2
    assert precision_at_k(y_true, y_score, k=2) == 0.5


def test_per_disease_precision_at_k():
    gene_idx = np.array([0, 1, 2, 3])
    disease_idx = np.array([0, 0, 1, 1])
    y_true = np.array([1, 0, 0, 1])
    y_score = np.array([0.9, 0.1, 0.2, 0.8])
    result = per_disease_precision_at_k(gene_idx, disease_idx, y_true, y_score, k=1)
    # disease 0: top-1 is gene0 (label1) -> precision 1.0
    # disease 1: top-1 is gene3 (label1) -> precision 1.0
    assert result == 1.0


def test_pr_auc_bounds():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.4, 0.35, 0.8])
    value = pr_auc(y_true, y_score)
    assert 0.0 <= value <= 1.0


def test_paired_ttest_identical_arrays_gives_zero_stat():
    a = [0.9, 0.91, 0.89, 0.92]
    result = paired_ttest(a, a)
    assert np.isnan(result["t_statistic"]) or abs(result["t_statistic"]) < 1e-6
