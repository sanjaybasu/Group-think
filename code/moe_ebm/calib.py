"""Post-hoc temperature scaling on validation logits."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def fit_temperature(p_val: np.ndarray, y_val: np.ndarray) -> float:
    """Fit a scalar temperature by minimizing NLL on the validation set.

    p_val: P(y=1 | x_val) under the un-calibrated model, shape (n,).
    Returns the optimal temperature T*; calibrated probabilities are
        p_cal = sigmoid( T * logit(p_val) ),
    so T<1 cools the model (less confident), T>1 sharpens it.
    """
    p_val = np.clip(p_val, 1e-7, 1 - 1e-7)
    logit = np.log(p_val / (1 - p_val))

    def nll(T):
        z = T * logit
        # log-sigmoid trick
        log_p1 = -np.logaddexp(0, -z)
        log_p0 = -np.logaddexp(0,  z)
        ll = (y_val * log_p1 + (1 - y_val) * log_p0).sum()
        return -ll

    res = minimize_scalar(nll, bounds=(0.05, 5.0), method="bounded")
    return float(res.x)


def apply_temperature(p: np.ndarray, T: float) -> np.ndarray:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    z = T * np.log(p / (1 - p))
    return 1.0 / (1.0 + np.exp(-z))
