from __future__ import annotations

import numpy as np

from src.modeling.metrics import rmse


def optimize_weights(xgb_preds, lstm_preds, y_actual):
    best_w1 = 0.5
    best_w2 = 0.5
    best_rmse = float("inf")
    for w1 in np.arange(0.0, 1.01, 0.05):
        w2 = 1.0 - w1
        combined = (w1 * np.asarray(xgb_preds)) + (w2 * np.asarray(lstm_preds))
        score = rmse(y_actual, combined)
        if score < best_rmse:
            best_rmse = score
            best_w1 = float(w1)
            best_w2 = float(w2)
    return best_w1, best_w2, best_rmse


def ensemble_predict(xgb_preds, lstm_preds, weights):
    w1, w2 = weights
    return (w1 * np.asarray(xgb_preds)) + (w2 * np.asarray(lstm_preds))