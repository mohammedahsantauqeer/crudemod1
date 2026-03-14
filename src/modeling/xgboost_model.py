from __future__ import annotations

from itertools import product

import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from src.modeling.metrics import rmse
from src.utils.logger import get_logger


logger = get_logger("xgboost_model")


def train_xgboost_regressor(X_train, y_train, X_val, y_val, params=None):
    base_params = {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_weight": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 1.5,
        "random_state": 42,
        "n_jobs": -1,
        "objective": "reg:squarederror",
    }
    if params:
        base_params.update(params)
    model = XGBRegressor(**base_params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return model


def train_xgboost_classifier(X_train, y_train_cls, X_val, y_val_cls):
    model = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.5,
        random_state=42,
        n_jobs=-1,
        objective="binary:logistic",
        eval_metric="logloss",
    )
    model.fit(X_train, y_train_cls, eval_set=[(X_val, y_val_cls)], verbose=False)
    return model


def tune_xgboost(X_train, y_train, X_val, y_val):
    best_params = None
    best_score = float("inf")
    for max_depth, min_child_weight in product([3, 4, 5], [3, 5, 10]):
        params = {"max_depth": max_depth, "min_child_weight": min_child_weight, "learning_rate": 0.1}
        model = train_xgboost_regressor(X_train, y_train, X_val, y_val, params)
        score = rmse(y_val, model.predict(X_val))
        if score < best_score:
            best_score = score
            best_params = params
    logger.info("XGBoost tuning round 1 best RMSE=%.6f", best_score)
    for subsample, colsample_bytree in product([0.6, 0.7, 0.8], [0.4, 0.5, 0.6, 0.7]):
        params = {**(best_params or {}), "subsample": subsample, "colsample_bytree": colsample_bytree}
        model = train_xgboost_regressor(X_train, y_train, X_val, y_val, params)
        score = rmse(y_val, model.predict(X_val))
        if score < best_score:
            best_score = score
            best_params = params
    logger.info("XGBoost tuning round 2 best RMSE=%.6f", best_score)
    for reg_alpha, reg_lambda in product([0.01, 0.1, 0.5, 1.0], [1.0, 2.0, 5.0]):
        params = {**(best_params or {}), "reg_alpha": reg_alpha, "reg_lambda": reg_lambda}
        model = train_xgboost_regressor(X_train, y_train, X_val, y_val, params)
        score = rmse(y_val, model.predict(X_val))
        if score < best_score:
            best_score = score
            best_params = params
    logger.info("XGBoost tuning round 3 best RMSE=%.6f", best_score)
    round4 = {**(best_params or {}), "learning_rate": 0.01, "n_estimators": 3000}
    model = train_xgboost_regressor(X_train, y_train, X_val, y_val, round4)
    score = rmse(y_val, model.predict(X_val))
    if score < best_score:
        best_score = score
        best_params = round4
    logger.info("XGBoost tuning round 4 best RMSE=%.6f", best_score)
    return best_params or {}


def get_feature_importance(model, feature_names):
    importance = pd.DataFrame({"feature_name": list(feature_names), "importance": model.feature_importances_})
    total = float(importance["importance"].sum()) or 1.0
    importance["importance_pct"] = importance["importance"] / total
    return importance.sort_values("importance", ascending=False).reset_index(drop=True)