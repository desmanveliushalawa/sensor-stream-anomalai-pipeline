"""
Pipeline Pelatihan, Penyetelan Hiperparameter, dan Evaluasi Multi-Step LightGBM.

Perbaikan metodologi pasca-audit:
1. Masking target observasi asli (``raw_mgg.notna()``) pada evaluasi validasi,
   CV, dan hold-out agar target hasil imputasi tidak pernah dinilai sebagai ground truth.
2. Enforced purge/gap sebesar MAX_HORIZON (6 jam) antara sub_train/val,
   train_pool/test, serta seluruh lipatan ``TimeSeriesSplit(n_splits=5, gap=6)``.
3. Perbandingan adil mencakup Persistence, Seasonal Naive (24 jam), Physical Proxy
   (Ridge pada lag fisik saja), Tuned Ridge, Tuned Random Forest, Direct LightGBM,
   Residual/Delta LightGBM, Hybrid Ridge+LightGBM, serta Quantile LightGBM (P10/P50/P90).
4. Penyelarasan grafik prediksi hold-out tepat pada stempel waktu target (t+k).
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import lightgbm as lgb  # noqa: E402 - Wajib sebelum numpy/sklearn pada Windows

import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    FIGURE_DIR,
    HORIZONS,
    LGB_PARAMS,
    MODEL_DIR,
    PROCESSED_DATA_FILE,
    RAW_DATA_FILE,
    RESULTS_DIR,
    SIAGA_3_THRESHOLD_CM,
    TRAIN_SPLIT_RATIO,
    VAL_SPLIT_RATIO,
    map_alert_status_array,
)
from src.features.lag_builder import (
    build_spatio_temporal_features,
    get_feature_columns,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

MAX_HORIZON = max(HORIZONS.values())  # 6 jam
PURGE_GAP = MAX_HORIZON


def compute_kge(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Menghitung Kling-Gupta Efficiency (Gupta et al., 2009)."""
    if len(y_true) < 2 or np.std(y_true) < 1e-9 or np.std(y_pred) < 1e-9:
        return 0.0
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    alpha = float(np.std(y_pred) / np.std(y_true))
    beta = float(np.mean(y_pred) / np.mean(y_true))
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """
    Menghitung metrik regresi, efisiensi hidrologi, dan verifikasi peringatan banjir.

    Klasifikasi 4 kelas BPBD dilaporkan bersama jumlah sampel per kelas agar skor
    Macro-F1 pada kelas langka dapat ditafsirkan secara transparan, serta dilengkapi
    metrik biner deteksi pelanggaran Siaga 3+ (>= 750 cm): POD, FAR, CSI, MCC, PR-AUC.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mbe = float(np.mean(y_pred - y_true))
    max_abs_err = float(np.max(np.abs(y_true - y_pred)))

    # NSE (Nash & Sutcliffe, 1970) identik dengan R^2 berbasis mean observasi sampel uji
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    nse = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 0 else 0.0
    kge = compute_kge(y_true, y_pred)

    true_status = map_alert_status_array(y_true)
    pred_status = map_alert_status_array(y_pred)
    present_labels = sorted(set(true_status.tolist()) | set(pred_status.tolist()))

    f1_macro_present = float(
        f1_score(true_status, pred_status, labels=present_labels, average="macro", zero_division=0)
    )
    f1_macro_4class = float(
        f1_score(true_status, pred_status, labels=[1, 2, 3, 4], average="macro", zero_division=0)
    )

    # Biner peringatan banjir: Siaga 3+ (>= 750 cm)
    obs_exceed = (y_true >= SIAGA_3_THRESHOLD_CM).astype(int)
    pred_exceed = (y_pred >= SIAGA_3_THRESHOLD_CM).astype(int)
    tn, fp, fn, tp = confusion_matrix(obs_exceed, pred_exceed, labels=[0, 1]).ravel()

    pod = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    far = float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0
    pofd = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    csi = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    bal_acc = float(balanced_accuracy_score(obs_exceed, pred_exceed)) if len(np.unique(obs_exceed)) > 1 else pod
    mcc = float(matthews_corrcoef(obs_exceed, pred_exceed)) if len(np.unique(obs_exceed)) > 1 and len(np.unique(pred_exceed)) > 1 else 0.0
    pr_auc = float(average_precision_score(obs_exceed, y_pred - SIAGA_3_THRESHOLD_CM)) if obs_exceed.sum() > 0 else 0.0

    class_support = {int(c): int(np.sum(true_status == c)) for c in [4, 3, 2, 1]}

    return {
        "n_eval": int(len(y_true)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "nse": round(nse, 4),
        "kge": round(kge, 4),
        "mbe": round(mbe, 4),
        "max_abs_err": round(max_abs_err, 4),
        "f1_macro": round(f1_macro_present, 4),
        "f1_macro_4class": round(f1_macro_4class, 4),
        "present_classes": present_labels,
        "class_support": class_support,
        "binary_warning_750": {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "pod": round(pod, 4),
            "far": round(far, 4),
            "pofd": round(pofd, 4),
            "csi": round(csi, 4),
            "balanced_accuracy": round(bal_acc, 4),
            "mcc": round(mcc, 4),
            "pr_auc": round(pr_auc, 4),
        },
    }


def load_and_prepare(
    processed_path: Path = PROCESSED_DATA_FILE,
    raw_path: Path = RAW_DATA_FILE,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Memuat data bersih, menyusun 31 fitur lag, serta menyisipkan mask ``obs_mgg_t{k}``
    agar evaluasi tidak pernah menilai target yang berasal dari imputasi.
    """
    df_clean = pd.read_csv(processed_path, parse_dates=["timestamp"])
    df_feat = build_spatio_temporal_features(df_clean, is_training=True)

    # Bangun flag observasi asli target manggarai pada timestamp t+k
    if raw_path.exists():
        df_raw = pd.read_csv(raw_path, parse_dates=["timestamp"])
        obs_series = pd.Series(df_raw["manggarai_cm"].notna().values, index=df_raw["timestamp"])
        for h_name, h_steps in HORIZONS.items():
            target_ts = df_feat["timestamp"] + pd.to_timedelta(h_steps, unit="h")
            df_feat[f"obs_mgg_{h_name.replace('+', '')}"] = (
                target_ts.map(obs_series).fillna(False).astype(bool).values
            )
    else:
        for h_name in HORIZONS:
            df_feat[f"obs_mgg_{h_name.replace('+', '')}"] = True

    feature_cols = get_feature_columns()
    logger.info("Dataset siap latih: %d baris valid x %d fitur.", len(df_feat), len(feature_cols))
    return df_feat, feature_cols


def _get_physical_lag_cols(feature_cols: list[str]) -> list[str]:
    """Memilih subset fitur lag mentah hulu-tengah-hilir tanpa fitur kinematik/diurnal."""
    return [c for c in feature_cols if "_lag_" in c]


def tune_ridge_and_rf(
    X_sub_train: np.ndarray,
    y_sub_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_cols: list[str],
) -> dict[str, Any]:
    """Menyetel hiperparameter Ridge (alpha) dan Random Forest secara adil di set validasi."""
    best_alpha = 10.0
    best_ridge_rmse = float("inf")
    for alpha in [0.01, 0.1, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0]:
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=alpha))])
        pipe.fit(X_sub_train, y_sub_train)
        pred = pipe.predict(X_val)
        rmse = float(np.sqrt(mean_squared_error(y_val, pred)))
        if rmse < best_ridge_rmse:
            best_ridge_rmse = rmse
            best_alpha = alpha

    best_rf_cfg = {"max_depth": 10, "min_samples_leaf": 2}
    best_rf_rmse = float("inf")
    for max_depth in [6, 10, 15]:
        for min_leaf in [2, 5]:
            rf = RandomForestRegressor(
                n_estimators=150,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                random_state=42,
                n_jobs=1,
            )
            rf.fit(X_sub_train, y_sub_train)
            pred = rf.predict(X_val)
            rmse = float(np.sqrt(mean_squared_error(y_val, pred)))
            if rmse < best_rf_rmse:
                best_rf_rmse = rmse
                best_rf_cfg = {"max_depth": max_depth, "min_samples_leaf": min_leaf}

    return {
        "best_ridge_alpha": best_alpha,
        "best_ridge_val_rmse": round(best_ridge_rmse, 4),
        "best_rf_cfg": best_rf_cfg,
        "best_rf_val_rmse": round(best_rf_rmse, 4),
    }


def tune_lightgbm_params(
    X_sub_train: np.ndarray,
    y_sub_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """
    Menyetel grid hiperparameter LightGBM secara kronologis (sub_train -> purged val)
    sekaligus mencatat riwayat iterasi validasi untuk kurva pembelajaran.
    """
    grid = [
        {"learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 15},
        {"learning_rate": 0.03, "num_leaves": 31, "max_depth": 6, "min_child_samples": 20},
        {"learning_rate": 0.05, "num_leaves": 31, "max_depth": 6, "min_child_samples": 20},
        {"learning_rate": 0.03, "num_leaves": 63, "max_depth": 8, "min_child_samples": 30},
    ]

    best_rmse = float("inf")
    best_params = dict(LGB_PARAMS)
    best_evals: dict[str, Any] = {}
    trials = []

    dtrain = lgb.Dataset(X_sub_train, label=y_sub_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    for cfg in grid:
        params = dict(LGB_PARAMS)
        params.update(cfg)
        evals_result: dict[str, Any] = {}
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=600,
            valid_sets=[dtrain, dval],
            valid_names=["train", "val"],
            callbacks=[
                lgb.early_stopping(stopping_rounds=40, verbose=False),
                lgb.record_evaluation(evals_result),
            ],
        )
        preds = model.predict(X_val)
        rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
        mae = float(mean_absolute_error(y_val, preds))
        trials.append({
            **cfg,
            "best_iteration": int(model.best_iteration),
            "val_rmse": round(rmse, 4),
            "val_mae": round(mae, 4),
        })
        if rmse < best_rmse:
            best_rmse = rmse
            best_params = params
            best_evals = evals_result

    return best_params, trials, best_evals


def _fit_and_predict_model_family(
    family_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    feature_cols: list[str],
    h_steps: int,
    ridge_alpha: float = 10.0,
    rf_cfg: dict[str, Any] | None = None,
    lgb_params: dict[str, Any] | None = None,
    num_boost_round: int = 250,
) -> np.ndarray:
    """Helper terpadu untuk melatih dan memprediksi satu keluarga model pada satu lipatan."""
    mgg_tr = df_tr["manggarai_cm"].values
    mgg_te = df_te["manggarai_cm"].values

    if family_name == "Persistence":
        return mgg_te.copy()

    if family_name == "Physical_Proxy_Ridge":
        phys_idx = [feature_cols.index(c) for c in _get_physical_lag_cols(feature_cols)]
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=ridge_alpha))])
        pipe.fit(X_tr[:, phys_idx], y_tr)
        return pipe.predict(X_te[:, phys_idx])

    if family_name == "Tuned_Ridge":
        pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=ridge_alpha))])
        pipe.fit(X_tr, y_tr)
        return pipe.predict(X_te)

    if family_name == "Tuned_RF":
        cfg = rf_cfg or {"max_depth": 10, "min_samples_leaf": 2}
        rf = RandomForestRegressor(
            n_estimators=150,
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            random_state=42,
            n_jobs=1,
        )
        rf.fit(X_tr, y_tr)
        return rf.predict(X_te)

    params = dict(lgb_params or LGB_PARAMS)

    if family_name == "Direct_LightGBM":
        booster = lgb.train(params, lgb.Dataset(X_tr, label=y_tr), num_boost_round=num_boost_round)
        return booster.predict(X_te)

    if family_name == "Delta_LightGBM":
        delta_tr = y_tr - mgg_tr
        booster = lgb.train(params, lgb.Dataset(X_tr, label=delta_tr), num_boost_round=num_boost_round)
        return mgg_te + booster.predict(X_te)

    if family_name == "Hybrid_Ridge_LightGBM":
        # Gunakan split kronologis internal pada X_tr untuk melatih Ridge residu bebas overfit in-sample
        inner_cut = int(len(X_tr) * 0.65)
        if inner_cut > 50 and (len(X_tr) - inner_cut - PURGE_GAP) > 50:
            pipe_inner = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=ridge_alpha))])
            pipe_inner.fit(X_tr[:inner_cut], y_tr[:inner_cut])
            oof_start = inner_cut + PURGE_GAP
            res_y = y_tr[oof_start:] - pipe_inner.predict(X_tr[oof_start:])
            res_X = X_tr[oof_start:]
        else:
            pipe_inner = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=ridge_alpha))])
            pipe_inner.fit(X_tr, y_tr)
            res_y = y_tr - pipe_inner.predict(X_tr)
            res_X = X_tr

        pipe_full = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=ridge_alpha))])
        pipe_full.fit(X_tr, y_tr)
        res_params = dict(params)
        res_params["learning_rate"] = min(float(res_params.get("learning_rate", 0.03)), 0.02)
        booster_res = lgb.train(res_params, lgb.Dataset(res_X, label=res_y), num_boost_round=120)
        return pipe_full.predict(X_te) + booster_res.predict(X_te)

    raise ValueError(f"Keluarga model tidak dikenal: {family_name}")


def run_expanding_window_cv(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    n_splits: int = 5,
    lgb_params: dict[str, Any] | None = None,
    ridge_alpha: float = 10.0,
    rf_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Expanding-Window Cross-Validation (TimeSeriesSplit n_splits=5, gap=6)
    untuk SEMUA keluarga model utama dan seluruh horizon (t+1, t+3, t+6),
    dengan masking target observasi asli pada setiap lipatan validasi.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=PURGE_GAP)
    X_all = df_feat[feature_cols].values
    families = [
        "Persistence",
        "Tuned_Ridge",
        "Tuned_RF",
        "Direct_LightGBM",
        "Delta_LightGBM",
        "Hybrid_Ridge_LightGBM",
    ]
    cv_summary: dict[str, Any] = {}

    for h_name, h_steps in HORIZONS.items():
        h_clean = h_name.replace("+", "")
        y_all = df_feat[f"target_mgg_{h_clean}"].values
        obs_all = df_feat[f"obs_mgg_{h_clean}"].values.astype(bool)

        cv_summary[h_name] = {fam: {"folds": [], "mean": {}, "std": {}} for fam in families}

        for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(X_all), start=1):
            # Pastikan tidak ada target latih yang berasal dari imputasi jika diperlukan;
            # untuk validasi WAJIB hanya observasi asli (non-imputed target).
            tr_obs_mask = obs_all[tr_idx]
            va_obs_mask = obs_all[va_idx]
            df_tr = df_feat.iloc[tr_idx].reset_index(drop=True)
            df_va = df_feat.iloc[va_idx].reset_index(drop=True)
            X_tr_raw, y_tr_raw = X_all[tr_idx], y_all[tr_idx]
            X_va_raw, y_va_raw = X_all[va_idx], y_all[va_idx]

            for fam in families:
                preds_va = _fit_and_predict_model_family(
                    fam,
                    X_tr_raw[tr_obs_mask],
                    y_tr_raw[tr_obs_mask],
                    X_va_raw,
                    df_tr.iloc[tr_obs_mask],
                    df_va,
                    feature_cols,
                    h_steps,
                    ridge_alpha=ridge_alpha,
                    rf_cfg=rf_cfg,
                    lgb_params=lgb_params,
                    num_boost_round=220,
                )
                metrics = evaluate_predictions(y_va_raw[va_obs_mask], preds_va[va_obs_mask])
                metrics["fold"] = fold_idx
                metrics["val_max_true"] = round(float(np.max(y_va_raw[va_obs_mask])), 2)
                metrics["val_max_pred"] = round(float(np.max(preds_va[va_obs_mask])), 2)
                cv_summary[h_name][fam]["folds"].append(metrics)

        for fam in families:
            folds = cv_summary[h_name][fam]["folds"]
            for key in ["mae", "rmse", "r2", "nse", "kge", "f1_macro"]:
                vals = [f[key] for f in folds]
                cv_summary[h_name][fam]["mean"][key] = round(float(np.mean(vals)), 4)
                cv_summary[h_name][fam]["std"][key] = round(float(np.std(vals, ddof=1)), 4)
            pod_vals = [f["binary_warning_750"]["pod"] for f in folds]
            csi_vals = [f["binary_warning_750"]["csi"] for f in folds]
            cv_summary[h_name][fam]["mean"]["pod_750"] = round(float(np.mean(pod_vals)), 4)
            cv_summary[h_name][fam]["mean"]["csi_750"] = round(float(np.mean(csi_vals)), 4)

    return cv_summary


def plot_holdout_aligned_hydrograph(
    test_df: pd.DataFrame,
    preds_dict: dict[str, np.ndarray],
    quantiles_t6: dict[str, np.ndarray],
    horizon_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """
    Memplot hidrograf hold-out yang diselaraskan TEPAT pada stempel waktu target (t+k)
    agar puncak prediksi t+1 dan t+6 tidak bergeser fase ke kiri secara artifisial.
    """
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#333333"})
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.5, 6.8), gridspec_kw={"height_ratios": [2.4, 1.0]}, sharex=False
    )

    # Panel 1: Banjir puncak hold-out sejajar waktu target (t+k)
    base_ts = pd.to_datetime(test_df["timestamp"])
    target_ts_t1 = base_ts + pd.to_timedelta(1, unit="h")
    target_ts_t6 = base_ts + pd.to_timedelta(6, unit="h")
    y_true_t6 = test_df["target_mgg_t6"].values

    # Pilih jendela fokus di sekitar peristiwa banjir hold-out terparah (Juni 2024)
    peak_idx = int(np.argmax(y_true_t6))
    win_start = max(0, peak_idx - 42)
    win_end = min(len(test_df), peak_idx + 42)

    t_axis = target_ts_t6.iloc[win_start:win_end]
    ax1.plot(t_axis, y_true_t6[win_start:win_end], color="#0F172A", lw=2.2, label="Observasi Manggarai (t+6)")

    # Untuk t+1, cocokkan ke stempel waktu target yang sama agar adil secara fase
    pred_t1_series = pd.Series(preds_dict["t+1"], index=target_ts_t1)
    pred_t1_aligned = pred_t1_series.reindex(t_axis).values
    ax1.plot(t_axis, pred_t1_aligned, color="#0284C7", lw=1.6, ls="--", label="Prediksi Direct LGBM (t+1)")

    ax1.plot(
        t_axis,
        preds_dict["t+6"][win_start:win_end],
        color="#DC2626",
        lw=1.7,
        ls="-.",
        label="Prediksi Direct LGBM (t+6)",
    )
    ax1.fill_between(
        t_axis,
        quantiles_t6["p10"][win_start:win_end],
        quantiles_t6["p90"][win_start:win_end],
        color="#DC2626",
        alpha=0.14,
        label="Interval Kuantil 80% t+6 (P10-P90)",
    )
    ax1.axhline(SIAGA_3_THRESHOLD_CM, color="#B45309", ls=":", lw=1.3, label="Batas Siaga 3 (750 cm)")

    ax1.set_title(
        "Evaluasi Hidrograf Puncak Hold-Out Selaras Stempel Waktu Target ($t+k$)",
        fontweight="bold",
        pad=8,
    )
    ax1.set_ylabel("Tinggi Muka Air (cm)")
    ax1.grid(True, alpha=0.28, ls="--")
    ax1.legend(loc="upper right", fontsize=8.3, ncol=2, frameon=True)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))

    # Panel 2: Galat residual e(tau) = y_true - y_pred untuk t+6 pada jendela yang sama
    err_t6 = y_true_t6[win_start:win_end] - preds_dict["t+6"][win_start:win_end]
    ax2.bar(t_axis, err_t6, width=0.032, color=np.where(err_t6 >= 0, "#334155", "#94A3B8"), alpha=0.85)
    ax2.axhline(0.0, color="#0F172A", lw=1.0)
    ax2.axhline(13.06, color="#64748B", lw=0.9, ls="--", label="Batas +/-2 SD Derau Teoritis (13,1 cm)")
    ax2.axhline(-13.06, color="#64748B", lw=0.9, ls="--")
    ax2.set_ylabel("Residual t+6 (cm)")
    ax2.set_xlabel("Stempel Waktu Target Aktual (WIB)")
    ax2.grid(True, alpha=0.25, ls="--")
    ax2.legend(loc="upper right", fontsize=8.2)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_shap_analysis(
    model_t6: lgb.Booster,
    X_test: pd.DataFrame,
    out_path: Path,
) -> list[dict[str, Any]]:
    """Membuat SHAP summary beeswarm serta mengekstrak Top-10 fitur beserta nilainya."""
    explainer = shap.TreeExplainer(model_t6)
    shap_vals = explainer.shap_values(X_test)
    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    order = np.argsort(mean_abs)[::-1]
    top10 = [
        {"feature": str(X_test.columns[idx]), "mean_abs_shap_cm": round(float(mean_abs[idx]), 4)}
        for idx in order[:10]
    ]

    plt.figure(figsize=(9.5, 5.8))
    shap.summary_plot(shap_vals, X_test, max_display=12, show=False)
    plt.title("Atribusi Global TreeSHAP pada Horizon t+6 Jam (Hold-Out Test)", fontsize=11, pad=10)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close()
    return top10


def train_and_evaluate() -> dict[str, Any]:
    """Orkestrasi lengkap pelatihan, evaluasi bebas-kebocoran, kuantil, dan penyimpan model."""
    df_feat, feature_cols = load_and_prepare()

    n_total = len(df_feat)
    test_split_idx = int(n_total * TRAIN_SPLIT_RATIO)
    train_pool_end = test_split_idx - PURGE_GAP  # Purge 6 jam sebelum test
    train_pool_df = df_feat.iloc[:train_pool_end].reset_index(drop=True)
    test_df = df_feat.iloc[test_split_idx:].reset_index(drop=True)

    val_size = int(len(train_pool_df) * VAL_SPLIT_RATIO)
    val_start_idx = len(train_pool_df) - val_size
    sub_train_end = val_start_idx - PURGE_GAP  # Purge 6 jam sebelum val
    sub_train_df = train_pool_df.iloc[:sub_train_end].reset_index(drop=True)
    val_df = train_pool_df.iloc[val_start_idx:].reset_index(drop=True)

    X_train_pool = train_pool_df[feature_cols].values
    X_sub_train = sub_train_df[feature_cols].values
    X_val = val_df[feature_cols].values
    X_test = test_df[feature_cols].values

    logger.info(
        "Split Kronologis Purged (gap=%dh): Total=%d | SubTrain=%d | Val=%d | TrainPool=%d | Test=%d",
        PURGE_GAP,
        n_total,
        len(sub_train_df),
        len(val_df),
        len(train_pool_df),
        len(test_df),
    )

    # 1. Tuning Hiperparameter (horizon t+6 dengan mask target observasi asli)
    sub_obs_t6 = sub_train_df["obs_mgg_t6"].values.astype(bool)
    val_obs_t6 = val_df["obs_mgg_t6"].values.astype(bool)
    best_params, tuning_trials, best_evals = tune_lightgbm_params(
        X_sub_train[sub_obs_t6],
        sub_train_df["target_mgg_t6"].values[sub_obs_t6],
        X_val[val_obs_t6],
        val_df["target_mgg_t6"].values[val_obs_t6],
    )
    baseline_tuning = tune_ridge_and_rf(
        X_sub_train[sub_obs_t6],
        sub_train_df["target_mgg_t6"].values[sub_obs_t6],
        X_val[val_obs_t6],
        val_df["target_mgg_t6"].values[val_obs_t6],
        feature_cols,
    )
    best_rounds = int(max(t["best_iteration"] for t in tuning_trials if t["val_rmse"] == min(x["val_rmse"] for x in tuning_trials)))

    tuning_summary = {
        "purge_gap_hours": PURGE_GAP,
        "split_sizes": {
            "total_feature_rows": int(n_total),
            "sub_train": int(len(sub_train_df)),
            "val": int(len(val_df)),
            "train_pool_purged": int(len(train_pool_df)),
            "test_holdout": int(len(test_df)),
        },
        "best_lightgbm_params": {k: v for k, v in best_params.items() if k not in ("verbose", "n_jobs")},
        "best_num_boost_round": best_rounds,
        "lightgbm_trials": tuning_trials,
        "baseline_tuning": baseline_tuning,
        "learning_curve_history": {
            "train_rmse": [round(float(v), 4) for v in best_evals.get("train", {}).get("rmse", [])],
            "val_rmse": [round(float(v), 4) for v in best_evals.get("val", {}).get("rmse", [])],
        },
    }

    # 2. Cross-Validation Expanding Window (5-Fold, gap=6) untuk seluruh keluarga model
    cv_results = run_expanding_window_cv(
        df_feat,
        feature_cols,
        n_splits=5,
        lgb_params=best_params,
        ridge_alpha=baseline_tuning["best_ridge_alpha"],
        rf_cfg=baseline_tuning["best_rf_cfg"],
    )

    # 3. Pelatihan Model Final pada TrainPool Purged & Evaluasi Hold-Out Test
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    trained_direct_models: dict[str, lgb.Booster] = {}
    preds_direct_test: dict[str, np.ndarray] = {}
    preds_all_models: dict[str, dict[str, np.ndarray]] = {}
    holdout_metrics: dict[str, Any] = {}
    baseline_comparison: dict[str, Any] = {}
    quantile_metrics: dict[str, Any] = {}
    quantiles_t6_test: dict[str, np.ndarray] = {}

    families = [
        "Persistence",
        "Physical_Proxy_Ridge",
        "Tuned_Ridge",
        "Tuned_RF",
        "Direct_LightGBM",
        "Delta_LightGBM",
        "Hybrid_Ridge_LightGBM",
    ]

    for h_name, h_steps in HORIZONS.items():
        h_clean = h_name.replace("+", "")
        y_pool = train_pool_df[f"target_mgg_{h_clean}"].values
        obs_pool = train_pool_df[f"obs_mgg_{h_clean}"].values.astype(bool)
        y_test = test_df[f"target_mgg_{h_clean}"].values
        obs_test = test_df[f"obs_mgg_{h_clean}"].values.astype(bool)

        # Seasonal Naive (H(t - (24 - k))) via pencocokan stempel waktu langsung dari df_clean
        df_clean_idx = pd.read_csv(PROCESSED_DATA_FILE, parse_dates=["timestamp"]).set_index("timestamp")["manggarai_cm"]
        seasonal_ts = test_df["timestamp"] - pd.to_timedelta(24 - h_steps, unit="h")
        pred_seasonal = seasonal_ts.map(df_clean_idx).bfill().values

        preds_all_models[h_name] = {"Seasonal_24h": pred_seasonal}
        baseline_comparison[h_name] = {
            "Seasonal_24h": evaluate_predictions(y_test[obs_test], pred_seasonal[obs_test])
        }

        # Latih & simpan model produksi Direct LightGBM menggunakan Early Stopping kronologis di val
        obs_sub = sub_train_df["obs_mgg_" + h_clean].values.astype(bool)
        obs_val = val_df["obs_mgg_" + h_clean].values.astype(bool)
        dsub = lgb.Dataset(X_sub_train[obs_sub], label=sub_train_df[f"target_mgg_{h_clean}"].values[obs_sub])
        dval_h = lgb.Dataset(X_val[obs_val], label=val_df[f"target_mgg_{h_clean}"].values[obs_val], reference=dsub)
        tmp_model = lgb.train(
            best_params,
            dsub,
            num_boost_round=600,
            valid_sets=[dval_h],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        n_trees_h = max(int(tmp_model.best_iteration), 80)

        direct_booster = lgb.train(
            best_params,
            lgb.Dataset(X_train_pool[obs_pool], label=y_pool[obs_pool]),
            num_boost_round=n_trees_h,
        )
        direct_booster.save_model(str(MODEL_DIR / f"lightgbm_{h_clean}.txt"))
        trained_direct_models[h_name] = direct_booster

        # Prediksi seluruh keluarga model
        for fam in families:
            if fam == "Direct_LightGBM":
                p = direct_booster.predict(X_test)
                preds_direct_test[h_name] = p
            else:
                p = _fit_and_predict_model_family(
                    fam,
                    X_train_pool[obs_pool],
                    y_pool[obs_pool],
                    X_test,
                    train_pool_df.iloc[obs_pool],
                    test_df,
                    feature_cols,
                    h_steps,
                    ridge_alpha=baseline_tuning["best_ridge_alpha"],
                    rf_cfg=baseline_tuning["best_rf_cfg"],
                    lgb_params=best_params,
                    num_boost_round=n_trees_h,
                )
            preds_all_models[h_name][fam] = p
            baseline_comparison[h_name][fam] = evaluate_predictions(y_test[obs_test], p[obs_test])

        holdout_metrics[h_name] = baseline_comparison[h_name]["Direct_LightGBM"]
        holdout_metrics[h_name]["num_trees_trained"] = n_trees_h

        # Quantile Regression (P10, P50, P90) untuk interval ketidakpastian 80%
        q_preds = {}
        for alpha in (0.10, 0.50, 0.90):
            q_params = dict(best_params)
            q_params["objective"] = "quantile"
            q_params["metric"] = "quantile"
            q_params["alpha"] = alpha
            q_mod = lgb.train(q_params, lgb.Dataset(X_train_pool[obs_pool], label=y_pool[obs_pool]), num_boost_round=n_trees_h)
            q_preds[f"p{int(alpha * 100)}"] = q_mod.predict(X_test)

        # Jamin monotonisitas kuantil (P10 <= P50 <= P90)
        q_p10 = np.minimum(q_preds["p10"], q_preds["p50"])
        q_p90 = np.maximum(q_preds["p90"], q_preds["p50"])
        if h_name == "t+6":
            quantiles_t6_test = {"p10": q_p10, "p50": q_preds["p50"], "p90": q_p90}

        y_obs_eval = y_test[obs_test]
        picp_80 = float(np.mean((y_obs_eval >= q_p10[obs_test]) & (y_obs_eval <= q_p90[obs_test])))
        mpiw_80 = float(np.mean(q_p90[obs_test] - q_p10[obs_test]))
        quantile_metrics[h_name] = {
            "nominal_coverage": 0.80,
            "picp_80": round(picp_80, 4),
            "mpiw_80_cm": round(mpiw_80, 4),
            "pinball_p50_mae": round(float(mean_absolute_error(y_obs_eval, q_preds["p50"][obs_test])), 4),
        }

    # 4. SHAP & Grafik Hold-Out Selaras Waktu Target
    top10_shap = plot_shap_analysis(
        trained_direct_models["t+6"],
        test_df[feature_cols],
        FIGURE_DIR / "fig09_shap_beeswarm.png",
    )
    plot_shap_analysis(
        trained_direct_models["t+6"],
        test_df[feature_cols],
        RESULTS_DIR / "shap_summary_t6.png",
    )
    plot_holdout_aligned_hydrograph(
        test_df,
        preds_direct_test,
        quantiles_t6_test,
        holdout_metrics,
        FIGURE_DIR / "fig05_holdout_hydrograph_fixed.png",
    )
    # Juga perbarui path warisan evaluasi agar sinkron
    plot_holdout_aligned_hydrograph(
        test_df,
        preds_direct_test,
        quantiles_t6_test,
        holdout_metrics,
        RESULTS_DIR / "evaluation_results.png",
    )

    metrics_payload = {
        "holdout": holdout_metrics,
        "cv_5fold": cv_results,
        "quantile_80": quantile_metrics,
        "top10_shap_t6": top10_shap,
        "theoretical_noise_floor": {
            "t+1": {"sigma_cm": 5.0, "mae_gaussian_cm": round(5.0 * np.sqrt(2 / np.pi), 4)},
            "t+3": {"sigma_cm": 5.0, "mae_gaussian_cm": round(5.0 * np.sqrt(2 / np.pi), 4)},
            "t+6": {
                "sigma_cm": round(float(np.sqrt(5.0**2 + (1.05 * 4.0) ** 2)), 4),
                "mae_gaussian_cm": round(float(np.sqrt(5.0**2 + (1.05 * 4.0) ** 2) * np.sqrt(2 / np.pi)), 4),
            },
        },
    }

    (RESULTS_DIR / "metrics_summary.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (RESULTS_DIR / "baseline_comparison.json").write_text(json.dumps(baseline_comparison, indent=2), encoding="utf-8")
    (RESULTS_DIR / "tuning_summary.json").write_text(json.dumps(tuning_summary, indent=2), encoding="utf-8")

    return {
        "df_feat": df_feat,
        "feature_cols": feature_cols,
        "train_pool_df": train_pool_df,
        "sub_train_df": sub_train_df,
        "val_df": val_df,
        "test_df": test_df,
        "best_params": best_params,
        "tuning_summary": tuning_summary,
        "baseline_tuning": baseline_tuning,
        "trained_direct_models": trained_direct_models,
        "preds_all_models": preds_all_models,
        "quantiles_t6_test": quantiles_t6_test,
        "metrics_payload": metrics_payload,
        "baseline_comparison": baseline_comparison,
    }


if __name__ == "__main__":
    train_and_evaluate()
