"""Evaluation metrics: discrimination, calibration, OOD detection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    log_loss,
)


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Equal-width ECE (Guo et al., 2017)."""
    y_true = np.asarray(y_true).astype(float)
    p = np.asarray(p).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(p)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            sel = (p >= lo) & (p <= hi)
        else:
            sel = (p >= lo) & (p < hi)
        m = sel.sum()
        if m == 0:
            continue
        conf = p[sel].mean()
        acc = y_true[sel].mean()
        ece += (m / n) * abs(conf - acc)
    return float(ece)


def reliability_curve(y_true: np.ndarray, p: np.ndarray, n_bins: int = 15):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    centres, confs, accs, counts = [], [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            sel = (p >= lo) & (p <= hi)
        else:
            sel = (p >= lo) & (p < hi)
        if sel.sum() == 0:
            continue
        centres.append((lo + hi) / 2)
        confs.append(float(p[sel].mean()))
        accs.append(float(y_true[sel].mean()))
        counts.append(int(sel.sum()))
    return np.array(centres), np.array(confs), np.array(accs), np.array(counts)


def compute_metrics(y_true: np.ndarray, p: np.ndarray) -> dict:
    return {
        "auroc": float(roc_auc_score(y_true, p)),
        "auprc": float(average_precision_score(y_true, p)),
        "brier": float(brier_score_loss(y_true, p)),
        "nll":   float(log_loss(y_true, np.clip(p, 1e-7, 1 - 1e-7))),
        "ece":   expected_calibration_error(y_true, p),
        "prev":  float(np.mean(y_true)),
    }


def bootstrap_ci(y_true: np.ndarray, p: np.ndarray, metric_fn,
                 n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(metric_fn(y_true, p))
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            boots[b] = np.nan
        else:
            boots[b] = float(metric_fn(y_true[idx], p[idx]))
    valid = boots[~np.isnan(boots)]
    lo = float(np.percentile(valid, 2.5))
    hi = float(np.percentile(valid, 97.5))
    return point, lo, hi


def metrics_with_ci(y_true: np.ndarray, p: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    out = {}
    for name, fn in [
        ("auroc", roc_auc_score),
        ("auprc", average_precision_score),
        ("brier", brier_score_loss),
        ("ece",   expected_calibration_error),
    ]:
        pt, lo, hi = bootstrap_ci(y_true, p, fn, n_boot=n_boot, seed=seed)
        out[name] = pt
        out[f"{name}_lo"] = lo
        out[f"{name}_hi"] = hi
    out["prev"] = float(np.mean(y_true))
    out["n"] = int(len(y_true))
    return out


def ood_detection_auroc(score_id: np.ndarray, score_ood: np.ndarray) -> float:
    """AUROC of an OOD score distinguishing in-distribution from OOD samples.

    By convention here, a *higher* score means *more OOD*. We construct a
    binary problem (1=ood, 0=id) and report AUROC of the score.
    """
    score_id = np.asarray(score_id)
    score_ood = np.asarray(score_ood)
    y = np.concatenate([np.zeros(len(score_id)), np.ones(len(score_ood))])
    s = np.concatenate([score_id, score_ood])
    return float(roc_auc_score(y, s))


def selective_accuracy(y_true: np.ndarray, p: np.ndarray, score: np.ndarray,
                        coverages=(1.0, 0.9, 0.8, 0.7, 0.5)) -> dict:
    """Accuracy / AUROC after abstaining on the highest-score (least confident) fraction.

    `score` should be a *risk-of-error* / uncertainty score (higher = abstain).
    """
    out = {}
    n = len(y_true)
    order = np.argsort(score)  # ascending: keep the most confident first
    for c in coverages:
        keep = max(1, int(round(c * n)))
        idx = order[:keep]
        yk = y_true[idx]
        pk = p[idx]
        if len(np.unique(yk)) < 2:
            au = float("nan")
        else:
            au = float(roc_auc_score(yk, pk))
        out[f"auroc@cov={c:.2f}"] = au
        out[f"prev@cov={c:.2f}"] = float(np.mean(yk))
    return out
