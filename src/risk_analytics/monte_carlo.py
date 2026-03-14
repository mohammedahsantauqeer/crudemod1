from __future__ import annotations

import numpy as np


def simulate_paths(
    current_price: float,
    predicted_return: float,
    garch_volatility: float,
    n_simulations: int = 10000,
    n_days: int = 30,
    random_seed: int = 42,
    historical_avg_return: float = 0.0002,
    long_run_vol: float = 0.019,
    vol_decay: float = 0.95,
    shock_day1: float | None = None,
) -> np.ndarray:
    if current_price <= 0:
        raise ValueError("current_price must be > 0")
    if garch_volatility <= 0:
        raise ValueError("garch_volatility must be > 0")
    if n_simulations < 1000:
        raise ValueError("n_simulations must be >= 1000")
    if n_days < 1:
        raise ValueError("n_days must be >= 1")

    rng = np.random.default_rng(random_seed)
    paths = np.zeros((n_simulations, n_days + 1), dtype=float)
    paths[:, 0] = current_price
    epsilon = rng.normal(0.0, 1.0, size=(n_simulations, n_days))

    for day in range(n_days):
        if day == 0:
            mu = shock_day1 if shock_day1 is not None else predicted_return
        else:
            weight = vol_decay**day
            mu = weight * predicted_return + (1.0 - weight) * historical_avg_return

        sigma = long_run_vol + (vol_decay**day) * (garch_volatility - long_run_vol)
        paths[:, day + 1] = paths[:, day] * np.exp(mu - 0.5 * sigma**2 + sigma * epsilon[:, day])

    return paths


def get_simulation_returns(paths: np.ndarray) -> np.ndarray:
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise ValueError("paths must be a 2D array with at least 2 columns")
    initial_prices = paths[:, [0]]
    return (paths[:, 1:] - initial_prices) / initial_prices