from __future__ import annotations

import numpy as np


def create_sequences(X, y, window_size: int = 60):
    X_seq = []
    y_seq = []
    for i in range(window_size, len(X)):
        X_seq.append(X[i - window_size : i])
        y_seq.append(y[i])
    return np.asarray(X_seq), np.asarray(y_seq)
