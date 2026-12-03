"""
Modul Pelatihan, Benchmark Multi-Model, Validasi TimeSeriesSplit, & Explainable AI (TreeSHAP).
Melatih 3 model LightGBM multi-step (t+1, t+3, t+6 jam) dengan:
1. Pemisahan kronologis ketat (Train -> Val untuk early stopping -> Hold-out Test 20% tak tersentuh).
2. Pembandingan objektif terhadap baseline (Persistence, Ridge Regression, Random Forest).
3. Validasi silang runtun waktu (5-Fold Expanding Window TimeSeriesSplit).
4. Interpretabilitas TreeSHAP & visualisasi episode puncak banjir.
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Import LightGBM terlebih dahulu untuk menghindari konflik runtime DLL OpenMP/Numba pada Windows
import lightgbm as lgb

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BASELINE_METRICS_FILE,
    FIGURE_DIR,
    HORIZONS,
    LGB_PARAMS,
    METRICS_FILE,
    MODEL_DIR,
    PROCESSED_DATA_FILE,
    TRAIN_SPLIT_RATIO,
    TUNING_METRICS_FILE,
    VAL_SPLIT_RATIO,
    get_logger,
    map_alert_status_array,
)
from src.features.lag_builder import build_spatio_temporal_features, get_feature_columns

logger = get_logger(__name__)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Menghitung metrik regresi (MAE, RMSE, R2) dan klasifikasi siaga (Macro-F1)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    status_actual = map_alert_status_array(y_true)
    status_pred = map_alert_status_array(y_pred)
    f1_macro = float(f1_score(status_actual, status_pred, average="macro", zero_division=0))
    return {
        "mae_cm": round(mae, 2),
        "rmse_cm": round(rmse, 2),
        "r2_score": round(r2, 4),
        "macro_f1": round(f1_macro, 4),
    }


def evaluate_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    manggarai_col_idx: int,
) -> dict:
    """Melatih dan mengevaluasi 3 model pembanding (Persistence, Ridge, RandomForest)."""
    results = {}

    # 1. Persistence Baseline: y_hat(t+k) = H_manggarai(t)
    y_pred_persist = X_test[:, manggarai_col_idx]
    results["persistence"] = evaluate_predictions(y_test, y_pred_persist)

    # 2. Ridge Regression Baseline (dengan StandardScaler)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(X_train, y_train)
    results["ridge_regression"] = evaluate_predictions(y_test, ridge.predict(X_test))

    # 3. Random Forest Baseline
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=1)
    rf.fit(X_train, y_train)
    results["random_forest"] = evaluate_predictions(y_test, rf.predict(X_test))

    return results


def run_expanding_window_cv(
    X: np.ndarray, y: np.ndarray, feature_cols: list[str], n_splits: int = 5
) -> tuple[dict, np.ndarray, np.ndarray]:
    """
    Menjalankan 5-Fold Expanding Window TimeSeriesSplit untuk menguji kestabilan
    lintas musim dan menangkap episode Siaga 2/3 di berbagai lipatan waktu.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_metrics = []
    oof_indices = []
    oof_preds = []

    for train_idx, val_idx in tscv.split(X):
        dtrain = lgb.Dataset(X[train_idx], label=y[train_idx], feature_name=feature_cols)
        booster = lgb.train(LGB_PARAMS, dtrain, num_boost_round=250)
        preds = booster.predict(X[val_idx])
        fold_metrics.append(evaluate_predictions(y[val_idx], preds))
        oof_indices.append(val_idx)
        oof_preds.append(preds)

    summary = {
        "n_splits": n_splits,
        "mean_mae_cm": round(float(np.mean([m["mae_cm"] for m in fold_metrics])), 2),
        "mean_rmse_cm": round(float(np.mean([m["rmse_cm"] for m in fold_metrics])), 2),
        "mean_r2_score": round(float(np.mean([m["r2_score"] for m in fold_metrics])), 4),
        "mean_macro_f1": round(float(np.mean([m["macro_f1"] for m in fold_metrics])), 4),
        "folds": fold_metrics,
    }
    return summary, np.concatenate(oof_indices), np.concatenate(oof_preds)


def plot_evaluation_windows(
    timestamps: np.ndarray,
    y_actual_mgg: np.ndarray,
    split_idx: int,
    X_test: np.ndarray,
    trained_models: dict,
    oof_t6_idx: np.ndarray,
    oof_t6_preds: np.ndarray,
    y_t6_all: np.ndarray,
) -> None:
    """
    Memvisualisasikan 2 jendela evaluasi:
    1) Puncak tertinggi di Hold-Out Test Set (20% akhir).
    2) Episode banjir tertinggi pada Out-of-Fold Expanding Window CV (t+6).
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    # Panel 1: Jendela puncak di Hold-Out Test Set
    mgg_test = y_actual_mgg[split_idx:]
    peak_local = int(np.argmax(mgg_test))
    start_w = max(0, peak_local - 100)
    end_w = min(len(mgg_test), start_w + 200)
    t_test_axis = pd.to_datetime(timestamps[split_idx + start_w : split_idx + end_w])

    axes[0].plot(t_test_axis, mgg_test[start_w:end_w], label="Aktual Manggarai (cm)", color="black", linewidth=2.0)
    axes[0].plot(t_test_axis, trained_models["t+1"].predict(X_test[start_w:end_w]), label="Prediksi t+1 Jam", color="#1f77b4", linestyle="--", linewidth=1.5)
    axes[0].plot(t_test_axis, trained_models["t+3"].predict(X_test[start_w:end_w]), label="Prediksi t+3 Jam", color="#ff7f0e", linestyle="-.", linewidth=1.5)
    axes[0].plot(t_test_axis, trained_models["t+6"].predict(X_test[start_w:end_w]), label="Prediksi t+6 Jam", color="#d62728", linestyle=":", linewidth=1.8)
    axes[0].axhline(750, color="#f1c40f", linestyle="--", alpha=0.75, label="Siaga 3 (750 cm)")
    axes[0].axhline(850, color="#e67e22", linestyle="--", alpha=0.75, label="Siaga 2 (850 cm)")
    axes[0].set_title("Evaluasi Hold-Out Test Set (Jendela Puncak Pengujian 20% Akhir)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("TMA (cm)")
    axes[0].legend(loc="upper right", ncol=3, fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Episode banjir tertinggi pada Out-of-Fold CV (Model t+6)
    peak_oof_pos = int(np.argmax(y_t6_all[oof_t6_idx]))
    s_oof = max(0, peak_oof_pos - 100)
    e_oof = min(len(oof_t6_idx), s_oof + 200)
    sel_idx = oof_t6_idx[s_oof:e_oof]
    t_oof_axis = pd.to_datetime(timestamps[sel_idx])

    axes[1].plot(t_oof_axis, y_t6_all[sel_idx], label="Target Aktual Manggarai (t+6)", color="black", linewidth=2.0)
    axes[1].plot(t_oof_axis, oof_t6_preds[s_oof:e_oof], label="Prediksi Out-of-Fold CV (t+6)", color="#d62728", linestyle="--", linewidth=1.8)
    axes[1].axhline(750, color="#f1c40f", linestyle="--", alpha=0.75, label="Siaga 3 (750 cm)")
    axes[1].axhline(850, color="#e67e22", linestyle="--", alpha=0.75, label="Siaga 2 (850 cm)")
    axes[1].set_title("Evaluasi Out-of-Fold TimeSeriesSplit pada Episode Banjir Tertinggi (Horizon +6 Jam)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Waktu Pemantauan")
    axes[1].set_ylabel("TMA (cm)")
    axes[1].legend(loc="upper right", ncol=2, fontsize=9)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    forecast_plot_path = FIGURE_DIR / "multistep_forecast_evaluation.png"
    plt.savefig(forecast_plot_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info("Grafik evaluasi tersimpan di: %s", forecast_plot_path)


def tune_lightgbm_params(
    X_sub_train: np.ndarray,
    y_sub_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_cols: list[str],
) -> tuple[dict, int, list[dict]]:
    """
    Pencarian grid ringan pada irisan validasi kronologis (terpisah dari test set)
    untuk memilih kombinasi learning_rate, max_depth, dan num_leaves terbaik.
    """
    dsub_train = lgb.Dataset(X_sub_train, label=y_sub_train, feature_name=feature_cols)
    dval = lgb.Dataset(X_val, label=y_val, feature_name=feature_cols, reference=dsub_train)

    trials = []
    best_rmse = float("inf")
    best_params = dict(LGB_PARAMS)
    best_rounds = 200

    for lr in (0.03, 0.05):
        for depth in (4, 6):
            for leaves in (15, 31):
                candidate = {**LGB_PARAMS, "learning_rate": lr, "max_depth": depth, "num_leaves": leaves}
                booster = lgb.train(
                    candidate,
                    dsub_train,
                    num_boost_round=500,
                    valid_sets=[dval],
                    callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
                )
                preds = booster.predict(X_val)
                val_rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
                val_mae = float(mean_absolute_error(y_val, preds))
                iters = max(50, int(booster.best_iteration or 200))
                trials.append({
                    "learning_rate": lr,
                    "max_depth": depth,
                    "num_leaves": leaves,
                    "best_iterations": iters,
                    "val_rmse_cm": round(val_rmse, 3),
                    "val_mae_cm": round(val_mae, 3),
                })
                if val_rmse < best_rmse:
                    best_rmse = val_rmse
                    best_params = candidate
                    best_rounds = iters

    trials.sort(key=lambda item: item["val_rmse_cm"])
    return best_params, best_rounds, trials


def train_and_evaluate():
    """Menjalankan tuning, pelatihan LightGBM multi-step, benchmark baseline, CV 5-fold, dan TreeSHAP."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df_clean = pd.read_csv(PROCESSED_DATA_FILE, parse_dates=["timestamp"])
    df_feat = build_spatio_temporal_features(df_clean, is_training=True)

    feature_cols = get_feature_columns()
    X = df_feat[feature_cols].values
    timestamps = df_feat["timestamp"].values
    manggarai_col_idx = feature_cols.index("manggarai_cm")

    logger.info("Matriks fitur siap: %s baris, %d fitur input.", f"{X.shape[0]:,}", X.shape[1])

    # Split Kronologis: 80% Train-Pool (dipecah lagi 85% sub-train / 15% val tuning) | 20% Test
    split_idx = int(len(df_feat) * TRAIN_SPLIT_RATIO)
    val_split_idx = int(split_idx * (1.0 - VAL_SPLIT_RATIO))

    X_train_pool, X_test = X[:split_idx], X[split_idx:]
    X_sub_train, X_val = X[:val_split_idx], X[val_split_idx:split_idx]

    metrics_summary = {}
    baseline_comparison = {}
    tuning_summary = {}
    trained_models = {}
    oof_t6_idx, oof_t6_preds, y_t6_all = np.array([]), np.array([]), np.array([])

    for h_name, hours in HORIZONS.items():
        target_col = f"target_mgg_t{hours}"
        y = df_feat[target_col].values
        y_train_pool, y_test = y[:split_idx], y[split_idx:]
        y_sub_train, y_val = y[:val_split_idx], y[val_split_idx:split_idx]

        # 1. Hyperparameter tuning + early stopping pada validation slice terpisah
        best_params, best_rounds, trials = tune_lightgbm_params(
            X_sub_train, y_sub_train, X_val, y_val, feature_cols
        )
        tuning_summary[h_name] = {
            "best_params": {k: best_params[k] for k in ("learning_rate", "max_depth", "num_leaves")},
            "best_iterations": best_rounds,
            "trials": trials,
        }

        # 2. Refit model final pada seluruh 80% train-pool memakai parameter & iterasi optimal
        dfull_train = lgb.Dataset(X_train_pool, label=y_train_pool, feature_name=feature_cols)
        booster = lgb.train(best_params, dfull_train, num_boost_round=best_rounds)

        model_path = MODEL_DIR / f"lightgbm_{h_name.replace('+', '')}.txt"
        booster.save_model(str(model_path))
        trained_models[h_name] = booster

        # 3. Evaluasi Hold-out Test Set & Benchmark Baselines
        y_pred = booster.predict(X_test)
        holdout_metrics = evaluate_predictions(y_test, y_pred)
        baselines = evaluate_baselines(X_train_pool, y_train_pool, X_test, y_test, manggarai_col_idx)
        baselines["lightgbm"] = holdout_metrics
        baseline_comparison[h_name] = baselines

        # 4. Validasi Expanding-Window 5-Fold TimeSeriesSplit
        cv_summary, oof_idx, oof_pred = run_expanding_window_cv(X, y, feature_cols, n_splits=5)
        if h_name == "t+6":
            oof_t6_idx, oof_t6_preds, y_t6_all = oof_idx, oof_pred, y

        logger.info(
            "Model %s (lr=%.2f, depth=%d, leaves=%d, %d rounds) -> Test MAE=%.2f cm, RMSE=%.2f cm, R2=%.4f, F1=%.4f | 5-Fold CV MAE=%.2f cm, R2=%.4f",
            h_name,
            best_params["learning_rate"],
            best_params["max_depth"],
            best_params["num_leaves"],
            best_rounds,
            holdout_metrics["mae_cm"],
            holdout_metrics["rmse_cm"],
            holdout_metrics["r2_score"],
            holdout_metrics["macro_f1"],
            cv_summary["mean_mae_cm"],
            cv_summary["mean_r2_score"],
        )

        metrics_summary[h_name] = {
            "horizon_hours": hours,
            "best_iterations": best_rounds,
            "best_params": {k: best_params[k] for k in ("learning_rate", "max_depth", "num_leaves")},
            **holdout_metrics,
            "cv_5fold": cv_summary,
        }

    with open(MODEL_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    with open(BASELINE_METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(baseline_comparison, f, indent=2)

    with open(TUNING_METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(tuning_summary, f, indent=2)

    plot_evaluation_windows(
        timestamps=timestamps,
        y_actual_mgg=df_feat["manggarai_cm"].values,
        split_idx=split_idx,
        X_test=X_test,
        trained_models=trained_models,
        oof_t6_idx=oof_t6_idx,
        oof_t6_preds=oof_t6_preds,
        y_t6_all=y_t6_all,
    )

    # Explainable AI (TreeSHAP) diimpor setelah pelatihan LightGBM selesai
    import shap

    explainer = shap.TreeExplainer(trained_models["t+6"])
    sample_X_test = X_test[:300]
    shap_values = explainer(sample_X_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, sample_X_test, feature_names=feature_cols, show=False, max_display=12)
    plt.title("TreeSHAP Summary Plot: Faktor Penentu Ramalan Manggarai (t+6 Jam)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    shap_fig_path = FIGURE_DIR / "shap_summary_t6.png"
    plt.savefig(shap_fig_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close()
    logger.info("Visualisasi TreeSHAP tersimpan di: %s", shap_fig_path)


if __name__ == "__main__":
    train_and_evaluate()
