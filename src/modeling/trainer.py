from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing.splitter import TARGET_COLUMNS
from src.database.data_access import insert_model_performance, insert_prediction, update_actual_price
from src.modeling.artifacts import (
    BACKTEST_PREDICTIONS_PATH,
    FEATURE_IMPORTANCE_PATH,
    LSTM_HISTORY_PATH,
    MODELS_PATH,
    SELECTED_FEATURES_PATH,
    TRAINING_SUMMARY_PATH,
    ensure_module3_dirs,
)
from src.modeling.dataset import load_or_build_feature_frame, load_split_result
from src.modeling.ensemble_model import ensemble_predict, optimize_weights
from src.modeling.evaluator import (
    build_ablation_table,
    build_comparison_table,
    compute_metrics,
    compute_rolling_metrics,
    plot_feature_importance,
    plot_model_comparison_bar,
    plot_predictions_vs_actual,
    plot_residuals,
    plot_rolling_rmse,
    plot_training_curves,
)
from src.modeling.garch_model import fit_garch, generate_volatility_features, predict_returns_garch
from src.modeling.lstm_model import LSTMForecaster, _build_sequences, predict_lstm, prepare_lstm_data, set_random_seeds, train_lstm
from src.modeling.xgboost_model import get_feature_importance, train_xgboost_classifier, train_xgboost_regressor, tune_xgboost
from src.utils.logger import get_logger


logger = get_logger("module3_trainer")

LSTM_CONFIG = {
    "window_size": 30,
    "hidden_size_1": 64,
    "hidden_size_2": 32,
    "dropout": 0.4,
    "learning_rate": 0.0005,
    "batch_size": 32,
    "epochs": 200,
    "patience": 25,
    "random_seed": 42,
}

FEATURE_SUBSETS = {
    "price_only": lambda cols: [c for c in cols if c.startswith("wti") or c.startswith("brent") or c.startswith("usd") or c.startswith("treasury")],
    "price_plus_supply": lambda cols: [c for c in cols if c.startswith("wti") or c.startswith("brent") or c.startswith("usd") or c.startswith("treasury") or any(k in c for k in ["inventory", "production", "refinery", "import", "export"])],
    "price_plus_macro": lambda cols: [c for c in cols if c.startswith("wti") or c.startswith("brent") or c.startswith("usd") or c.startswith("treasury") or any(k in c for k in ["fed", "cpi", "industrial", "opec"])],
    "price_supply_macro": lambda cols: [c for c in cols if c.startswith("wti") or c.startswith("brent") or c.startswith("usd") or c.startswith("treasury") or any(k in c for k in ["inventory", "production", "refinery", "import", "export", "fed", "cpi", "industrial", "opec"])],
    "selected_plus_garch": lambda cols: cols,
    "selected_minus_supply": lambda cols: [c for c in cols if not any(k in c for k in ["inventory", "production", "refinery", "import", "export"])],
}


@dataclass
class BasicModelResult:
    name: str
    model: object
    val_pred: pd.Series
    test_pred: pd.Series
    metrics: dict[str, float]


def _prepare_enhanced_dataset() -> tuple[pd.DataFrame, pd.Series]:
    df = load_or_build_feature_frame().copy()
    returns = df["wti_return_1d"].dropna()
    garch_fit = fit_garch(returns, "2020-12-31")
    garch_vol = generate_volatility_features(returns, garch_fit, "2020-12-31")
    df["garch_volatility"] = garch_vol.reindex(df.index).ffill().bfill()
    garch_return_pred = predict_returns_garch(returns, garch_fit, "2020-12-31").reindex(df.index).fillna(0.0)
    return df, garch_return_pred


def _split_with_garch(df: pd.DataFrame):
    modeling_df = df[df["target_return_1d"].notna()].copy()
    raw_columns = [
        "wti_close", "wti_open", "wti_high", "wti_low", "wti_volume", "brent_close", "usd_index", "treasury_10y",
        "crude_inventories", "cushing_inventories", "production", "refinery_utilization", "crude_imports", "crude_exports",
        "gasoline_inventories", "distillate_inventories", "fed_funds_rate", "cpi", "industrial_production", "opec_production",
    ]
    feature_columns = [c for c in modeling_df.columns if c not in TARGET_COLUMNS + raw_columns]
    train = modeling_df.loc[(modeling_df.index >= "2011-01-01") & (modeling_df.index <= "2020-12-31")]
    val = modeling_df.loc[(modeling_df.index >= "2021-01-01") & (modeling_df.index <= "2022-12-31")]
    test = modeling_df.loc[modeling_df.index >= "2023-01-01"]
    return train, val, test, feature_columns


def _evaluate_basic_model(name, model, X_train, y_train, X_val, y_val, X_test, y_test) -> BasicModelResult:
    model.fit(X_train, y_train)
    val_pred = pd.Series(model.predict(X_val), index=X_val.index)
    test_pred = pd.Series(model.predict(X_test), index=X_test.index)
    metrics = compute_metrics(y_test, test_pred, name)
    return BasicModelResult(name=name, model=model, val_pred=val_pred, test_pred=test_pred, metrics=metrics)


def _log_phase1_diagnostics(
    history,
    X_train_scaled,
    y_train,
    y_val,
    y_test_aligned,
    test_df,
    lstm_test_predictions,
    xgb_test_predictions,
):
    print("=== LSTM DIAGNOSTICS ===")
    print(f"LSTM prediction std:  {np.std(lstm_test_predictions):.6f}")
    print(f"LSTM prediction mean: {np.mean(lstm_test_predictions):.6f}")
    print(f"LSTM prediction min:  {np.min(lstm_test_predictions):.6f}")
    print(f"LSTM prediction max:  {np.max(lstm_test_predictions):.6f}")

    print("\n=== LSTM TRAINING HISTORY ===")
    print("First 5 epochs:")
    for entry in history[:5]:
        print(f"  Epoch {entry['epoch']}: train_loss={entry['train_loss']:.6f}, val_loss={entry['val_loss']:.6f}")
    print("Last 5 epochs:")
    for entry in history[-5:]:
        print(f"  Epoch {entry['epoch']}: train_loss={entry['train_loss']:.6f}, val_loss={entry['val_loss']:.6f}")
    print(f"Total epochs run: {len(history)}")
    print(f"Best epoch: {min(history, key=lambda x: x['val_loss'])['epoch']}")

    print("\n=== SCALING CHECK ===")
    print(f"Scaled train mean (first 5 features): {X_train_scaled[:, :5].mean(axis=0)}")
    print(f"Scaled train std (first 5 features):  {X_train_scaled[:, :5].std(axis=0)}")

    print("\n=== TARGET DISTRIBUTION ===")
    print(f"Train target — mean: {y_train.mean():.6f}, std: {y_train.std():.6f}, count: {len(y_train)}")
    print(f"Val target   — mean: {y_val.mean():.6f}, std: {y_val.std():.6f}, count: {len(y_val)}")
    print(f"Test target  — mean: {y_test_aligned.mean():.6f}, std: {y_test_aligned.std():.6f}, count: {len(y_test_aligned)}")

    print("\n=== NAIVE BASELINE (predict zero) ===")
    naive_preds = np.zeros(len(y_test_aligned))
    naive_rmse = np.sqrt(np.mean((y_test_aligned.to_numpy() - naive_preds) ** 2))
    naive_da = np.mean((np.sign(naive_preds) == np.sign(y_test_aligned.to_numpy()))) * 100
    print(f"Naive RMSE: {naive_rmse:.5f}")
    print(f"Naive DA:   {naive_da:.1f}%")

    print("\n=== TARGET ALIGNMENT CHECK ===")
    for i in [0, 100, 200, 300, 400]:
        if i < len(test_df) - 1:
            date = test_df.index[i]
            target = test_df["target_return_1d"].iloc[i]
            wti_today = test_df["wti_close"].iloc[i]
            wti_tomorrow = test_df["wti_close"].iloc[i + 1]
            actual_return = (wti_tomorrow - wti_today) / wti_today
            match = abs(target - actual_return) < 0.0001
            print(f"  Date: {date}, Target: {target:.6f}, Manual: {actual_return:.6f}, Match: {match}")

    print("\n=== XGBOOST DIAGNOSTICS ===")
    print(f"XGBoost prediction std:  {np.std(xgb_test_predictions):.6f}")
    print(f"XGBoost prediction mean: {np.mean(xgb_test_predictions):.6f}")
    print(f"XGBoost prediction min:  {np.min(xgb_test_predictions):.6f}")
    print(f"XGBoost prediction max:  {np.max(xgb_test_predictions):.6f}")
    print(f"Actual target std:       {np.std(y_test_aligned.to_numpy()):.6f}")
    print(f"Actual target mean:      {np.mean(y_test_aligned.to_numpy()):.6f}")


def _select_features(X_train, y_train, X_val, y_val, feature_columns):
    quick_xgb = train_xgboost_regressor(X_train, y_train, X_val, y_val, {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03})
    importances = get_feature_importance(quick_xgb, feature_columns)
    selected_mask = importances["importance_pct"] > 0.01
    selected_features = importances.loc[selected_mask, "feature_name"].tolist()
    if len(selected_features) < 5:
        selected_mask = importances["importance_pct"] > 0.005
        selected_features = importances.loc[selected_mask, "feature_name"].tolist()
    if "garch_volatility" not in selected_features and "garch_volatility" in feature_columns:
        selected_features.append("garch_volatility")
    top5_features = importances.head(5)["feature_name"].tolist()
    print(f"Feature selection: {len(selected_features)} features kept out of {len(feature_columns)}")
    print(f"Selected features: {selected_features}")
    joblib.dump(selected_features, SELECTED_FEATURES_PATH)
    return importances, selected_features, top5_features


def _model_score(metrics: dict[str, float]) -> float:
    da_pct = float(metrics["directional_accuracy"] * 100.0)
    rmse_value = float(metrics["rmse"])
    if da_pct <= 50.0:
        return -999.0
    return da_pct - (rmse_value * 100.0)


def _train_xgb_variants(train_df, val_df, test_df, y_train, y_val, y_test, all_features, selected_features, top5_features):
    variants = {
        "xgboost_all": all_features,
        "xgboost_selected": selected_features,
        "xgboost_top5": top5_features,
    }
    results = {}
    for name, columns in variants.items():
        X_train = train_df[columns]
        X_val = val_df[columns]
        X_test = test_df[columns]
        params = tune_xgboost(X_train, y_train, X_val, y_val) if name == "xgboost_selected" else None
        model = train_xgboost_regressor(X_train, y_train, X_val, y_val, params)
        val_pred = pd.Series(model.predict(X_val), index=X_val.index)
        test_pred = pd.Series(model.predict(X_test), index=X_test.index)
        pred_std = float(np.std(test_pred.to_numpy()))
        print(f"{name} prediction std: {pred_std:.6f}")
        if pred_std < 0.001:
            print("WARNING: XGBoost collapsed to constant prediction")
            print("Falling back to default params instead of tuned params")
            fallback_params = {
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
            }
            model = train_xgboost_regressor(X_train, y_train, X_val, y_val, fallback_params)
            val_pred = pd.Series(model.predict(X_val), index=X_val.index)
            test_pred = pd.Series(model.predict(X_test), index=X_test.index)
            pred_std = float(np.std(test_pred.to_numpy()))
            print(f"{name} fallback prediction std: {pred_std:.6f}")
        results[name] = {
            "model": model,
            "columns": columns,
            "val_pred": val_pred,
            "test_pred": test_pred,
            "val_metrics": compute_metrics(y_val, val_pred, name),
            "test_metrics": compute_metrics(y_test, test_pred, name),
        }
    return results


def _train_lstm_variant(train_df, val_df, test_df, y_train, y_val, y_test, feature_columns, config):
    scaler = StandardScaler()
    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]
    X_test = test_df[feature_columns]
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    train_loader, val_loader = prepare_lstm_data(
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
        window_size=config["window_size"],
        batch_size=config["batch_size"],
    )
    test_context_X = np.concatenate([X_val_scaled[-config["window_size"] :], X_test_scaled], axis=0)
    test_context_y = np.concatenate([y_val.to_numpy()[-config["window_size"] :], y_test.to_numpy()], axis=0)
    test_X_seq, test_y_seq = _build_sequences(test_context_X, test_context_y, config["window_size"])
    test_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(test_X_seq), torch.from_numpy(test_y_seq)),
        batch_size=config["batch_size"],
        shuffle=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMForecaster(input_size=X_train.shape[1], hidden_size_1=config["hidden_size_1"], hidden_size_2=config["hidden_size_2"], dropout=config["dropout"])
    model, history = train_lstm(model, train_loader, val_loader, config, device)
    val_pred = pd.Series(predict_lstm(model, val_loader, device), index=X_val.index)
    test_pred = pd.Series(predict_lstm(model, test_loader, device), index=X_test.index)
    return {
        "model": model,
        "history": history,
        "scaler": scaler,
        "val_pred": val_pred,
        "test_pred": test_pred,
        "device": device,
        "X_train_scaled": X_train_scaled,
    }


def _train_xgb_direction_classifier(train_df, val_df, test_df, y_train, y_val, y_test, feature_columns):
    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]
    X_test = test_df[feature_columns]
    y_train_dir = (y_train > 0).astype(int)
    y_val_dir = (y_val > 0).astype(int)
    y_test_dir = (y_test > 0).astype(int)
    model = train_xgboost_classifier(X_train, y_train_dir, X_val, y_val_dir)
    cls_predictions = pd.Series(model.predict(X_test), index=X_test.index)
    mean_up = float(y_train[y_train > 0].mean()) if (y_train > 0).any() else 0.003
    mean_down = float(y_train[y_train < 0].mean()) if (y_train < 0).any() else -0.003
    cls_return_predictions = pd.Series(np.where(cls_predictions == 1, mean_up, mean_down), index=X_test.index)
    metrics = compute_metrics(y_test, cls_return_predictions, "xgboost_classifier")
    metrics["directional_accuracy"] = float((cls_predictions.to_numpy() == y_test_dir.to_numpy()).mean())
    return {"model": model, "direction_pred": cls_predictions, "return_pred": cls_return_predictions, "metrics": metrics}


def _train_lstm_direction_classifier(train_df, val_df, test_df, y_train, y_val, y_test, feature_columns, config):
    scaler = StandardScaler()
    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]
    X_test = test_df[feature_columns]
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    y_train_dir = (y_train > 0).astype(float)
    y_val_dir = (y_val > 0).astype(float)
    y_test_dir = (y_test > 0).astype(int)
    train_loader, val_loader = prepare_lstm_data(X_train_scaled, y_train_dir, X_val_scaled, y_val_dir, window_size=config["window_size"], batch_size=config["batch_size"])
    test_context_X = np.concatenate([X_val_scaled[-config["window_size"] :], X_test_scaled], axis=0)
    test_context_y = np.concatenate([y_val_dir.to_numpy()[-config["window_size"] :], y_test_dir.to_numpy()], axis=0)
    test_X_seq, test_y_seq = _build_sequences(test_context_X, test_context_y, config["window_size"])
    test_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(test_X_seq), torch.from_numpy(test_y_seq.astype(np.float32))), batch_size=config["batch_size"], shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMForecaster(input_size=X_train.shape[1], hidden_size_1=config["hidden_size_1"], hidden_size_2=config["hidden_size_2"], dropout=config["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = torch.nn.BCEWithLogitsLoss()
    model.to(device)
    best_state = None
    best_val = float("inf")
    patience_counter = 0
    for _epoch in range(40):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        model.eval()
        losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                losses.append(float(criterion(model(X_batch), y_batch).item()))
        val_loss = float(np.mean(losses))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= 10:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = []
        for X_batch, _ in test_loader:
            X_batch = X_batch.to(device)
            probs.extend(torch.sigmoid(model(X_batch)).detach().cpu().numpy().tolist())
    probs = np.asarray(probs)
    direction_pred = pd.Series((probs > 0.5).astype(int), index=X_test.index)
    mean_up = float(y_train[y_train > 0].mean()) if (y_train > 0).any() else 0.003
    mean_down = float(y_train[y_train < 0].mean()) if (y_train < 0).any() else -0.003
    return_pred = pd.Series(np.where(direction_pred == 1, mean_up, mean_down), index=X_test.index)
    metrics = compute_metrics(y_test, return_pred, "lstm_classifier")
    metrics["directional_accuracy"] = float((direction_pred.to_numpy() == y_test_dir.to_numpy()).mean())
    return {"model": model, "direction_pred": direction_pred, "return_pred": return_pred, "metrics": metrics, "scaler": scaler}


def _run_ablation(train_df, val_df, feature_columns):
    results = []
    y_train = train_df["target_return_1d"]
    y_val = val_df["target_return_1d"]
    for subset_name, selector in FEATURE_SUBSETS.items():
        selected = feature_columns if selector is None else [c for c in selector(feature_columns) if c in feature_columns]
        if len(selected) < 3:
            continue
        X_train = train_df[selected]
        X_val = val_df[selected]
        xgb = train_xgboost_regressor(X_train, y_train, X_val, y_val)
        results.append({"model_name": "xgboost", "feature_subset": subset_name, **compute_metrics(y_val, xgb.predict(X_val), f"xgboost_{subset_name}")})

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        train_loader, val_loader = prepare_lstm_data(
            X_train_scaled,
            y_train,
            X_val_scaled,
            y_val,
            window_size=LSTM_CONFIG["window_size"],
            batch_size=LSTM_CONFIG["batch_size"],
        )
        model = LSTMForecaster(input_size=X_train.shape[1], hidden_size_1=32, hidden_size_2=16, dropout=0.2)
        device = torch.device("cpu")
        model, _ = train_lstm(model, train_loader, val_loader, {**LSTM_CONFIG, "epochs": 8, "patience": 4}, device)
        lstm_val = predict_lstm(model, val_loader, device)
        aligned_actual = y_val.to_numpy()
        results.append({"model_name": "lstm", "feature_subset": subset_name, **compute_metrics(aligned_actual, lstm_val, f"lstm_{subset_name}")})
    return build_ablation_table(results)


def train_and_compare_models() -> dict[str, object]:
    ensure_module3_dirs()
    set_random_seeds(LSTM_CONFIG["random_seed"])

    enhanced_df, garch_return_pred = _prepare_enhanced_dataset()
    train_df, val_df, test_df, feature_columns = _split_with_garch(enhanced_df)
    base_split = load_split_result()

    X_train = train_df[feature_columns]
    X_val = val_df[feature_columns]
    X_test = test_df[feature_columns]
    y_train = train_df["target_return_1d"]
    y_val = val_df["target_return_1d"]
    y_test = test_df["target_return_1d"]

    feature_importance, selected_features, top5_features = _select_features(X_train, y_train, X_val, y_val, feature_columns)
    feature_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)
    plot_feature_importance(feature_importance)

    xgb_variants = _train_xgb_variants(train_df, val_df, test_df, y_train, y_val, y_test, feature_columns, selected_features, top5_features)
    xgb_variant_scores = {name: _model_score(result["val_metrics"]) for name, result in xgb_variants.items()}
    best_xgb_variant = max(xgb_variant_scores, key=xgb_variant_scores.get)
    xgb_reg = xgb_variants[best_xgb_variant]["model"]
    xgb_val_pred = xgb_variants[best_xgb_variant]["val_pred"]
    xgb_test_pred = xgb_variants[best_xgb_variant]["test_pred"]
    xgb_cls_bundle = _train_xgb_direction_classifier(train_df, val_df, test_df, y_train, y_val, y_test, selected_features)
    xgb_cls = xgb_cls_bundle["model"]

    lstm_variants = {
        "lstm_all": _train_lstm_variant(train_df, val_df, test_df, y_train, y_val, y_test, feature_columns, LSTM_CONFIG),
        "lstm_selected": _train_lstm_variant(train_df, val_df, test_df, y_train, y_val, y_test, selected_features, LSTM_CONFIG),
        "lstm_top5": _train_lstm_variant(train_df, val_df, test_df, y_train, y_val, y_test, top5_features, LSTM_CONFIG),
    }
    lstm_variant_scores = {name: _model_score(compute_metrics(y_val, result["val_pred"], name)) for name, result in lstm_variants.items()}
    best_lstm_variant = max(lstm_variant_scores, key=lstm_variant_scores.get)
    lstm_bundle = lstm_variants[best_lstm_variant]
    lstm_model = lstm_bundle["model"]
    lstm_history = lstm_bundle["history"]
    scaler = lstm_bundle["scaler"]
    lstm_val_pred = lstm_bundle["val_pred"]
    lstm_test_pred = lstm_bundle["test_pred"]
    X_train_scaled = lstm_bundle["X_train_scaled"]
    lstm_feature_columns = feature_columns if best_lstm_variant == "lstm_all" else selected_features if best_lstm_variant == "lstm_selected" else top5_features
    lstm_cls_bundle = _train_lstm_direction_classifier(train_df, val_df, test_df, y_train, y_val, y_test, lstm_feature_columns, LSTM_CONFIG)

    pd.DataFrame(lstm_history).to_csv(LSTM_HISTORY_PATH, index=False)
    plot_training_curves(lstm_history, "lstm")

    common_val_dates = xgb_val_pred.index.intersection(lstm_val_pred.index)
    common_test_dates = xgb_test_pred.index.intersection(lstm_test_pred.index)
    ensemble_w1, ensemble_w2, _ = optimize_weights(
        xgb_val_pred.loc[common_val_dates],
        lstm_val_pred.loc[common_val_dates],
        y_val.loc[common_val_dates],
    )
    ensemble_test_pred = pd.Series(
        ensemble_predict(xgb_test_pred.loc[common_test_dates], lstm_test_pred.loc[common_test_dates], (ensemble_w1, ensemble_w2)),
        index=common_test_dates,
    )

    elastic = _evaluate_basic_model(
        "elastic_net",
        ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000, random_state=42),
        base_split.X_train,
        base_split.y_train,
        base_split.X_val,
        base_split.y_val,
        base_split.X_test,
        base_split.y_test,
    )
    forest = _evaluate_basic_model(
        "random_forest",
        RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1),
        base_split.X_train,
        base_split.y_train,
        base_split.X_val,
        base_split.y_val,
        base_split.X_test,
        base_split.y_test,
    )

    y_test_common = y_test.loc[common_test_dates]
    garch_test_pred = garch_return_pred.reindex(common_test_dates).fillna(0.0)
    xgb_test_common = xgb_test_pred.loc[common_test_dates]
    lstm_test_common = lstm_test_pred.loc[common_test_dates]
    xgb_cls_return = xgb_cls_bundle["return_pred"].loc[common_test_dates]
    lstm_cls_return = lstm_cls_bundle["return_pred"].loc[common_test_dates]
    xgb_cls_direction = xgb_cls_bundle["direction_pred"].loc[common_test_dates]
    lstm_cls_direction = lstm_cls_bundle["direction_pred"].loc[common_test_dates]

    _log_phase1_diagnostics(
        lstm_history,
        X_train_scaled,
        y_train,
        y_val,
        y_test_common,
        test_df,
        lstm_test_common.to_numpy(),
        xgb_test_common.to_numpy(),
    )
    if np.std(lstm_test_common.to_numpy()) < 0.001:
        print("WARNING: LSTM collapsed — predictions are near-constant")
        print(f"  Mean: {np.mean(lstm_test_common.to_numpy()):.6f}")
        print(f"  Std:  {np.std(lstm_test_common.to_numpy()):.6f}")
    else:
        print(f"LSTM predictions look healthy — std: {np.std(lstm_test_common.to_numpy()):.6f}")

    all_results = [
        compute_metrics(y_test_common, np.zeros(len(y_test_common)), "naive_zero"),
        compute_metrics(y_test_common, garch_test_pred, "garch"),
        compute_metrics(y_test_common, xgb_test_common, f"{best_xgb_variant}"),
        xgb_cls_bundle["metrics"],
        compute_metrics(y_test_common, lstm_test_common, f"{best_lstm_variant}"),
        lstm_cls_bundle["metrics"],
        compute_metrics(y_test_common, ensemble_test_pred, "ensemble"),
        {
            **compute_metrics(y_test_common, 0.5 * (xgb_test_common + lstm_test_common), "ensemble_vote"),
            "directional_accuracy": float(
                ((
                    np.column_stack([
                        xgb_cls_direction.to_numpy(),
                        lstm_cls_direction.to_numpy(),
                        (xgb_test_common.to_numpy() > 0).astype(int),
                        (lstm_test_common.to_numpy() > 0).astype(int),
                    ]).mean(axis=1)
                    >= 0.5
                ) == (y_test_common.to_numpy() > 0).astype(int)).mean()
            ),
        },
        elastic.metrics,
        forest.metrics,
    ]
    comparison = build_comparison_table(all_results)
    plot_model_comparison_bar(comparison)
    print("\n=== FEATURE VARIANT COMPARISON ===")
    print({name: result["val_metrics"]["rmse"] for name, result in xgb_variants.items()})
    print({name: compute_metrics(y_val, result["val_pred"], name)["rmse"] for name, result in lstm_variants.items()})
    print(f"Ensemble weights: XGBoost={ensemble_w1}, LSTM={ensemble_w2}, Val RMSE={compute_metrics(y_val.loc[common_val_dates], ensemble_predict(xgb_val_pred.loc[common_val_dates], lstm_val_pred.loc[common_val_dates], (ensemble_w1, ensemble_w2)), 'ensemble_val')['rmse']:.6f}")

    backtest = pd.DataFrame(index=common_test_dates)
    backtest["actual_return"] = y_test_common
    backtest["predicted_return_garch"] = garch_test_pred
    backtest[f"predicted_return_{best_xgb_variant}"] = xgb_test_common
    backtest[f"predicted_return_{best_lstm_variant}"] = lstm_test_common
    backtest["predicted_return_ensemble"] = ensemble_test_pred
    backtest["predicted_return_xgboost_classifier"] = xgb_cls_return
    backtest["predicted_return_lstm_classifier"] = lstm_cls_return
    backtest["predicted_return_ensemble_vote"] = 0.5 * (xgb_test_common + lstm_test_common)
    backtest["predicted_return_elastic_net"] = elastic.test_pred.reindex(common_test_dates)
    backtest["predicted_return_random_forest"] = forest.test_pred.reindex(common_test_dates)

    actual_prices = test_df.loc[common_test_dates, "wti_close"] * (1.0 + y_test_common)
    for model_name in ["garch", best_xgb_variant, "xgboost_classifier", best_lstm_variant, "lstm_classifier", "ensemble", "ensemble_vote", "elastic_net", "random_forest"]:
        pred_returns = backtest[f"predicted_return_{model_name}"]
        plot_predictions_vs_actual(common_test_dates, y_test_common, pred_returns, model_name)
        plot_residuals(y_test_common, pred_returns, model_name)
        plot_rolling_rmse(common_test_dates, y_test_common, pred_returns, model_name)
        rolling = compute_rolling_metrics(common_test_dates, y_test_common, pred_returns, model_name)
        for row in rolling.itertuples(index=False):
            insert_model_performance(row.evaluation_date, row.model_name, row.rolling_rmse_30d, row.rolling_mae_30d, row.directional_accuracy_30d)

        predicted_prices = test_df.loc[common_test_dates, "wti_close"] * (1.0 + pred_returns)
        for date in common_test_dates:
            predicted_price = float(predicted_prices.loc[date])
            actual_price = float(actual_prices.loc[date])
            insert_prediction(
                prediction_date=(pd.Timestamp(date) - pd.offsets.BDay(1)).date().isoformat(),
                target_date=pd.Timestamp(date).date().isoformat(),
                model_name=model_name,
                predicted_price=predicted_price,
                predicted_direction="up" if float(pred_returns.loc[date]) >= 0 else "down",
                ci_low=float(predicted_price * 0.98),
                ci_high=float(predicted_price * 1.02),
            )
            update_actual_price(pd.Timestamp(date).date().isoformat(), model_name, actual_price)

    backtest.reset_index(names="date").to_csv(BACKTEST_PREDICTIONS_PATH, index=False)
    ablation = _run_ablation(train_df, val_df, selected_features)

    best_model_name = str(comparison.iloc[0]["model_name"])
    models_bundle = {
        "best_model_name": best_model_name,
        "comparison": comparison,
        "ensemble_weights": (ensemble_w1, ensemble_w2),
        "xgb_regressor": xgb_reg,
        "xgb_classifier": xgb_cls,
        "lstm_state_dict": lstm_model.state_dict(),
        "lstm_classifier_state_dict": lstm_cls_bundle["model"].state_dict(),
        "lstm_input_size": len(lstm_feature_columns),
        "lstm_config": LSTM_CONFIG,
        "feature_columns": xgb_variants[best_xgb_variant]["columns"],
        "lstm_feature_columns": lstm_feature_columns,
        "lstm_scaler": scaler,
        "lstm_classifier_scaler": lstm_cls_bundle["scaler"],
        "selected_features": selected_features,
        "best_xgb_variant": best_xgb_variant,
        "best_lstm_variant": best_lstm_variant,
        "baseline_models": {"elastic_net": elastic.model, "random_forest": forest.model},
    }
    joblib.dump(models_bundle, MODELS_PATH)
    summary = {
        "best_model_name": best_model_name,
        "comparison": comparison,
        "ensemble_weights": (ensemble_w1, ensemble_w2),
        "test_index_start": str(common_test_dates.min().date()),
        "test_index_end": str(common_test_dates.max().date()),
        "ablation_rows": int(ablation.shape[0]),
        "selected_features": selected_features,
        "best_xgb_variant": best_xgb_variant,
        "best_lstm_variant": best_lstm_variant,
    }
    joblib.dump(summary, TRAINING_SUMMARY_PATH)
    logger.info("Saved extended Module 3 artifacts to %s", MODELS_PATH.parent)
    return summary