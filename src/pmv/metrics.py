"""Regression metrics, all computed on values in euros."""

from __future__ import annotations

import numpy as np


def regression_metrics(y_true_eur: np.ndarray, y_pred_eur: np.ndarray) -> dict[str, float]:
    """MAE / median AE in millions of euros, RMSLE, R2 (euros and log) and MAPE (in %).

    MAPE is divided by the TRUE value (the original notebook divides by the prediction).
    Predictions are clipped at 0 for the log-based metrics.
    """
    y = np.asarray(y_true_eur, dtype=float)
    p = np.asarray(y_pred_eur, dtype=float)
    if np.any(y <= 0):
        raise ValueError("market values must be strictly positive")
    err = p - y
    log_y, log_p = np.log1p(y), np.log1p(np.clip(p, 0, None))
    ss_tot = np.sum((y - y.mean()) ** 2)
    ss_tot_log = np.sum((log_y - log_y.mean()) ** 2)
    return {
        "mae_meur": float(np.mean(np.abs(err)) / 1e6),
        "medae_meur": float(np.median(np.abs(err)) / 1e6),
        "rmsle": float(np.sqrt(np.mean((log_p - log_y) ** 2))),
        "r2": float(1 - np.sum(err**2) / ss_tot),
        "r2_log": float(1 - np.sum((log_p - log_y) ** 2) / ss_tot_log),
        "mape": float(np.mean(np.abs(err) / y) * 100),
        "n": int(len(y)),
    }
