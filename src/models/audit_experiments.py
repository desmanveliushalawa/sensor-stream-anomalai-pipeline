"""
Rangkaian Eksperimen Audit Ilmiah, Uji Signifikansi Statistik, Simulasi Non-Linear,
Pengujian Ketahanan (Stress Test), dan Pembangkitan Grafik Publikasi.
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import lightgbm as lgb  # noqa: E402 - Harus dimuat sebelum sklearn/numpy di Windows

import json
import platform
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import src.pipeline.streamer as streamer_module
from src.config import (
    FIGURE_DIR,
    HORIZONS,
    LGB_PARAMS,
    PROCESSED_DATA_FILE,
    RAW_DATA_FILE,
    RESULTS_DIR,
    SIAGA_1_THRESHOLD_CM,
    SIAGA_2_THRESHOLD_CM,
    SIAGA_3_THRESHOLD_CM,
    TRAIN_SPLIT_RATIO,
    map_alert_status_array,
)
from src.data.clean_data import compute_cross_correlation
from src.database.models import Base
from src.features.lag_builder import build_spatio_temporal_features, get_feature_columns
from src.models.train_lightgbm import (
    PURGE_GAP,
    _fit_and_predict_model_family,
    evaluate_predictions,
    train_and_evaluate,
)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
})


def compute_prewhitened_ccf_suite() -> dict[str, Any]:
    """Membandingkan CCF mentah vs CCF pre-whitened (first-difference) dengan pita Bartlett."""
    df_clean = pd.read_csv(PROCESSED_DATA_FILE, parse_dates=["timestamp"])
    df_diff = df_clean[["katulampa_cm", "depok_cm", "manggarai_cm"]].diff().dropna().reset_index(drop=True)
    n_obs = len(df_diff)
    bartlett_95 = float(1.96 / np.sqrt(n_obs))

    pairs = [
        ("Katulampa -> Depok", "katulampa_cm", "depok_cm", 12),
        ("Depok -> Manggarai", "depok_cm", "manggarai_cm", 12),
        ("Katulampa -> Manggarai", "katulampa_cm", "manggarai_cm", 16),
    ]
    summary: dict[str, Any] = {"bartlett_95_band": round(bartlett_95, 4), "n_diff_obs": int(n_obs), "pairs": {}}

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=False)
    for ax, (title, src_col, dst_col, max_lag) in zip(axes, pairs):
        raw_lags, raw_corrs = compute_cross_correlation(df_clean[src_col], df_clean[dst_col], max_lag=max_lag)
        diff_lags, diff_corrs = compute_cross_correlation(df_diff[src_col], df_diff[dst_col], max_lag=max_lag)
        raw_ccf = {int(k): float(v) for k, v in zip(raw_lags, raw_corrs)}
        diff_ccf = {int(k): float(v) for k, v in zip(diff_lags, diff_corrs)}

        raw_peak_lag = max(raw_ccf, key=lambda k: raw_ccf[k])
        diff_peak_lag = max(diff_ccf, key=lambda k: diff_ccf[k])

        summary["pairs"][title] = {
            "raw_peak_lag_h": int(raw_peak_lag),
            "raw_peak_r": round(float(raw_ccf[raw_peak_lag]), 4),
            "prewhitened_peak_lag_h": int(diff_peak_lag),
            "prewhitened_peak_r": round(float(diff_ccf[diff_peak_lag]), 4),
            "raw_series": {str(k): round(float(v), 4) for k, v in raw_ccf.items()},
            "prewhitened_series": {str(k): round(float(v), 4) for k, v in diff_ccf.items()},
        }

        lags = list(raw_ccf.keys())
        ax.plot(lags, [raw_ccf[l] for l in lags], marker="o", ms=4, lw=1.6, color="#475569", label="CCF Mentah")
        ax.bar(lags, [diff_ccf[l] for l in lags], width=0.55, color="#0F172A", alpha=0.82, label=r"Pre-whitened ($\Delta H$)")
        ax.axhline(bartlett_95, color="#DC2626", ls="--", lw=1.0, label=f"Pita 95% (+-{bartlett_95:.3f})")
        ax.axhline(-bartlett_95, color="#DC2626", ls="--", lw=1.0)
        ax.axhline(0.0, color="#64748B", lw=0.7)
        ax.axvline(diff_peak_lag, color="#0284C7", ls=":", lw=1.3)
        ax.set_title(f"{title}\nPuncak $\\Delta H$: Lag +{diff_peak_lag}j (r={diff_ccf[diff_peak_lag]:.3f})", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Lag Jeda Waktu $k$ (Jam)")
        ax.set_ylabel("Koefisien Korelasi ($r_k$)")
        ax.grid(True, alpha=0.25, ls="--")
        if title == "Katulampa -> Depok":
            ax.legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / "fig02_ccf_prewhitened.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    (RESULTS_DIR / "ccf_diagnostics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def hln_diebold_mariano_test(e1: np.ndarray, e2: np.ndarray, h: int, loss: str = "se") -> dict[str, float]:
    """
    Harvey-Leybourne-Newbold (1997) Modified Diebold-Mariano Test untuk horizon h >= 1.
    d_t = loss(e1_t) - loss(e2_t); d_bar < 0 berarti model 1 lebih akurat daripada model 2.
    """
    e1 = np.asarray(e1, dtype=float)
    e2 = np.asarray(e2, dtype=float)
    T = len(e1)
    if loss == "se":
        d = e1**2 - e2**2
    else:
        d = np.abs(e1) - np.abs(e2)

    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    # Newey-West / Bartlet autocovariance up to lag h - 1
    gamma0 = float(np.dot(d_centered, d_centered) / T)
    var_d_bar = gamma0
    for lag in range(1, h):
        gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / T)
        var_d_bar += 2.0 * (1.0 - lag / h) * gamma_k

    # Fallback jika estimasi variansi negatif pada h > 1
    if var_d_bar <= 1e-12:
        var_d_bar = float(np.var(d, ddof=1)) if np.var(d, ddof=1) > 1e-12 else 1e-12

    dm_raw = d_mean / np.sqrt(var_d_bar / T)
    # Koreksi sampel kecil HLN (1997)
    hln_factor = np.sqrt((T + 1.0 - 2.0 * h + h * (h - 1.0) / T) / T)
    dm_hln = float(dm_raw * hln_factor)
    p_val = float(2.0 * stats.t.sf(np.abs(dm_hln), df=T - 1))

    return {
        "mean_loss_diff": round(d_mean, 4),
        "dm_hln_stat": round(dm_hln, 4),
        "p_value": round(p_val, 6),
    }


def stationary_block_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = 1000,
    mean_block_len: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Stationary Block Bootstrap (Politis & Romano, 1994) untuk CI 95% MAE, RMSE, dan selisihnya."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    p = 1.0 / mean_block_len

    mae_a_list, mae_b_list, diff_mae_list = [], [], []
    rmse_a_list, rmse_b_list, diff_rmse_list = [], [], []

    for _ in range(n_boot):
        idx = np.empty(n, dtype=int)
        pos = int(rng.integers(0, n))
        for t in range(n):
            idx[t] = pos
            if rng.random() < p:
                pos = int(rng.integers(0, n))
            else:
                pos = (pos + 1) % n

        yt = y_true[idx]
        pa = pred_a[idx]
        pb = pred_b[idx]
        ma = float(np.mean(np.abs(yt - pa)))
        mb = float(np.mean(np.abs(yt - pb)))
        ra = float(np.sqrt(np.mean((yt - pa) ** 2)))
        rb = float(np.sqrt(np.mean((yt - pb) ** 2)))

        mae_a_list.append(ma)
        mae_b_list.append(mb)
        diff_mae_list.append(ma - mb)
        rmse_a_list.append(ra)
        rmse_b_list.append(rb)
        diff_rmse_list.append(ra - rb)

    def _ci(arr: list[float]) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "model_a_mae_ci95": _ci(mae_a_list),
        "model_a_rmse_ci95": _ci(rmse_a_list),
        "model_b_mae_ci95": _ci(mae_b_list),
        "model_b_rmse_ci95": _ci(rmse_b_list),
        "diff_mae_a_minus_b_ci95": _ci(diff_mae_list),
        "diff_rmse_a_minus_b_ci95": _ci(diff_rmse_list),
    }


def run_statistical_tests(train_out: dict[str, Any]) -> dict[str, Any]:
    """Menjalankan HLN Diebold-Mariano & Stationary Block Bootstrap pada hold-out test."""
    test_df = train_out["test_df"]
    preds = train_out["preds_all_models"]
    stat_res: dict[str, Any] = {}

    for h_name, h_steps in HORIZONS.items():
        h_clean = h_name.replace("+", "")
        obs_mask = test_df[f"obs_mgg_{h_clean}"].values.astype(bool)
        y_true = test_df[f"target_mgg_{h_clean}"].values[obs_mask]

        p_pers = preds[h_name]["Persistence"][obs_mask]
        p_ridge = preds[h_name]["Tuned_Ridge"][obs_mask]
        p_lgbm = preds[h_name]["Direct_LightGBM"][obs_mask]
        p_hyb = preds[h_name]["Hybrid_Ridge_LightGBM"][obs_mask]

        stat_res[h_name] = {
            "n_observed_eval": int(len(y_true)),
            "dm_lgbm_vs_persistence_se": hln_diebold_mariano_test(y_true - p_lgbm, y_true - p_pers, h=h_steps, loss="se"),
            "dm_lgbm_vs_ridge_se": hln_diebold_mariano_test(y_true - p_lgbm, y_true - p_ridge, h=h_steps, loss="se"),
            "dm_hybrid_vs_lgbm_se": hln_diebold_mariano_test(y_true - p_hyb, y_true - p_lgbm, h=h_steps, loss="se"),
            "dm_hybrid_vs_ridge_se": hln_diebold_mariano_test(y_true - p_hyb, y_true - p_ridge, h=h_steps, loss="se"),
            "bootstrap_lgbm_vs_ridge": stationary_block_bootstrap_ci(y_true, p_lgbm, p_ridge),
            "bootstrap_hybrid_vs_ridge": stationary_block_bootstrap_ci(y_true, p_hyb, p_ridge),
        }

    (RESULTS_DIR / "statistical_tests.json").write_text(json.dumps(stat_res, indent=2), encoding="utf-8")
    return stat_res


def run_event_and_leadtime_analysis(train_out: dict[str, Any]) -> dict[str, Any]:
    """Mengukur galat magnitudo puncak, timing puncak, serta effective operational lead time."""
    test_df = train_out["test_df"].copy()
    preds_t6 = train_out["preds_all_models"]["t+6"]["Direct_LightGBM"]
    preds_t6_hyb = train_out["preds_all_models"]["t+6"]["Hybrid_Ridge_LightGBM"]
    preds_t3 = train_out["preds_all_models"]["t+3"]["Direct_LightGBM"]

    target_ts_t6 = pd.to_datetime(test_df["timestamp"]) + pd.to_timedelta(6, unit="h")
    target_ts_t3 = pd.to_datetime(test_df["timestamp"]) + pd.to_timedelta(3, unit="h")

    s_obs = pd.Series(test_df["target_mgg_t6"].values, index=target_ts_t6)
    s_lgb6 = pd.Series(preds_t6, index=target_ts_t6)
    s_hyb6 = pd.Series(preds_t6_hyb, index=target_ts_t6)
    s_lgb3 = pd.Series(preds_t3, index=target_ts_t3).reindex(target_ts_t6)

    # Identifikasi episode kontinu >= 750 cm pada observasi target hold-out
    above = s_obs >= SIAGA_3_THRESHOLD_CM
    episodes = []
    in_ep = False
    ep_start = None
    for ts, flag in above.items():
        if flag and not in_ep:
            in_ep = True
            ep_start = ts
        elif not flag and in_ep:
            in_ep = False
            episodes.append((ep_start, prev_ts))
        prev_ts = ts
    if in_ep:
        episodes.append((ep_start, prev_ts))

    event_rows = []
    for idx, (ep_s, ep_e) in enumerate(episodes, start=1):
        win_s = ep_s - pd.to_timedelta(12, unit="h")
        win_e = ep_e + pd.to_timedelta(6, unit="h")
        seg_obs = s_obs.loc[win_s:win_e]
        seg_lgb6 = s_lgb6.loc[win_s:win_e]
        seg_hyb6 = s_hyb6.loc[win_s:win_e]
        seg_lgb3 = s_lgb3.loc[win_s:win_e]

        ts_obs_peak = seg_obs.idxmax()
        ts_lgb6_peak = seg_lgb6.idxmax()
        ts_hyb6_peak = seg_hyb6.idxmax()

        # Effective Lead Time: waktu antara alarm >=750 pertama oleh model t+6
        # (diterbitkan pada tau - 6j) terhadap waktu observasi menyentuh 750 cm (ep_s).
        issued_alarm_times = []
        for tau, val in seg_lgb6.items():
            if val >= SIAGA_3_THRESHOLD_CM:
                issued_alarm_times.append(tau - pd.to_timedelta(6, unit="h"))
        lead_hours = float((ep_s - min(issued_alarm_times)).total_seconds() / 3600.0) if issued_alarm_times else 0.0

        event_rows.append({
            "event_id": idx,
            "exceedance_start_wib": ep_s.strftime("%Y-%m-%d %H:%M"),
            "exceedance_end_wib": ep_e.strftime("%Y-%m-%d %H:%M"),
            "duration_hours": int((ep_e - ep_s).total_seconds() // 3600) + 1,
            "obs_peak_cm": round(float(seg_obs.max()), 2),
            "obs_peak_time_wib": ts_obs_peak.strftime("%Y-%m-%d %H:%M"),
            "lgbm_t6_peak_cm": round(float(seg_lgb6.max()), 2),
            "lgbm_t6_peak_err_cm": round(float(seg_lgb6.max() - seg_obs.max()), 2),
            "lgbm_t6_timing_err_h": int((ts_lgb6_peak - ts_obs_peak).total_seconds() // 3600),
            "hyb_t6_peak_cm": round(float(seg_hyb6.max()), 2),
            "hyb_t6_peak_err_cm": round(float(seg_hyb6.max() - seg_obs.max()), 2),
            "lgbm_t3_peak_cm": round(float(seg_lgb3.max()), 2),
            "effective_lead_time_h": round(lead_hours, 2),
        })

    out_payload = {"holdout_events": event_rows}
    (RESULTS_DIR / "warning_skill.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


def run_outage_stress_test(train_out: dict[str, Any]) -> dict[str, Any]:
    """Menguji ketahanan imputasi kausal (ffill) saat pemadaman telemetri blok 3 jam berturut-turut."""
    df_clean = pd.read_csv(PROCESSED_DATA_FILE, parse_dates=["timestamp"])
    test_start_ts = pd.to_datetime(train_out["test_df"]["timestamp"].iloc[0])

    # Cari puncak banjir pada periode hold-out dan matikan sensor hulu-tengah 3 jam sebelum puncak
    test_slice = df_clean[df_clean["timestamp"] >= test_start_ts].copy()
    peak_idx = int(test_slice["manggarai_cm"].idxmax())
    outage_indices = [peak_idx - 5, peak_idx - 4, peak_idx - 3]

    df_outage = df_clean.copy()
    df_outage.loc[outage_indices, ["katulampa_cm", "depok_cm"]] = np.nan
    # Imputasi kausal murni (hanya observasi masa lalu)
    df_outage[["katulampa_cm", "depok_cm"]] = df_outage[["katulampa_cm", "depok_cm"]].ffill()

    df_feat_outage = build_spatio_temporal_features(df_outage, is_training=True)
    df_feat_base = train_out["df_feat"]
    feature_cols = train_out["feature_cols"]

    # Evaluasi tepat pada jendela terdampak (24 jam sekitar outage) pada horizon t+1..t+6
    outage_ts = df_clean.loc[outage_indices[0], "timestamp"]
    win_mask = (df_feat_outage["timestamp"] >= outage_ts) & (
        df_feat_outage["timestamp"] <= outage_ts + pd.to_timedelta(12, unit="h")
    )

    out_res: dict[str, Any] = {
        "outage_window_wib": [
            df_clean.loc[outage_indices[0], "timestamp"].strftime("%Y-%m-%d %H:%M"),
            df_clean.loc[outage_indices[-1], "timestamp"].strftime("%Y-%m-%d %H:%M"),
        ],
        "affected_rows": int(win_mask.sum()),
        "horizons": {},
    }
    for h_name in HORIZONS:
        h_clean = h_name.replace("+", "")
        model = train_out["trained_direct_models"][h_name]
        y_true = df_feat_base.loc[win_mask, f"target_mgg_{h_clean}"].values
        pred_normal = model.predict(df_feat_base.loc[win_mask, feature_cols].values)
        pred_outage = model.predict(df_feat_outage.loc[win_mask, feature_cols].values)
        mae_norm = float(mean_absolute_error(y_true, pred_normal))
        mae_out = float(mean_absolute_error(y_true, pred_outage))
        out_res["horizons"][h_name] = {
            "normal_window_mae_cm": round(mae_norm, 4),
            "outage_3h_mae_cm": round(mae_out, 4),
            "mae_degradation_cm": round(mae_out - mae_norm, 4),
        }
    return out_res


def run_ablation_and_permutation(train_out: dict[str, Any]) -> dict[str, Any]:
    """Menjalankan studi ablasi grup fitur, permutation importance, dan sanity check label acak."""
    train_pool_df = train_out["train_pool_df"]
    test_df = train_out["test_df"]
    feature_cols = train_out["feature_cols"]
    best_params = train_out["best_params"]
    n_trees = train_out["tuning_summary"]["best_num_boost_round"]

    groups = {
        "G1_Auto_Manggarai_Diurnal": [
            c for c in feature_cols if c.startswith("manggarai_") or c.startswith("hour_")
        ],
        "G2_Lag_Fisik_Saja": [c for c in feature_cols if "_lag_" in c],
        "G3_Tanpa_Diurnal_29": [c for c in feature_cols if not c.startswith("hour_")],
        "G4_Lengkap_31_Fitur": feature_cols,
    }

    ablation_res: dict[str, Any] = {g: {} for g in groups}
    for g_name, g_cols in groups.items():
        for h_name in HORIZONS:
            h_clean = h_name.replace("+", "")
            obs_tr = train_pool_df[f"obs_mgg_{h_clean}"].values.astype(bool)
            obs_te = test_df[f"obs_mgg_{h_clean}"].values.astype(bool)
            booster = lgb.train(
                best_params,
                lgb.Dataset(train_pool_df.loc[obs_tr, g_cols].values, label=train_pool_df.loc[obs_tr, f"target_mgg_{h_clean}"].values),
                num_boost_round=n_trees,
            )
            preds = booster.predict(test_df.loc[obs_te, g_cols].values)
            y_te = test_df.loc[obs_te, f"target_mgg_{h_clean}"].values
            ablation_res[g_name][h_name] = {
                "n_features": len(g_cols),
                "mae": round(float(mean_absolute_error(y_te, preds)), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_te, preds))), 4),
            }

    # Permutation Importance via sklearn Wrapper ringan pada t+6 hold-out
    obs_tr6 = train_pool_df["obs_mgg_t6"].values.astype(bool)
    obs_te6 = test_df["obs_mgg_t6"].values.astype(bool)
    sk_lgb = lgb.LGBMRegressor(**{**best_params, "n_estimators": n_trees})
    sk_lgb.fit(train_pool_df.loc[obs_tr6, feature_cols], train_pool_df.loc[obs_tr6, "target_mgg_t6"])
    perm = permutation_importance(
        sk_lgb,
        test_df.loc[obs_te6, feature_cols],
        test_df.loc[obs_te6, "target_mgg_t6"],
        n_repeats=10,
        random_state=42,
        scoring="neg_root_mean_squared_error",
    )
    order = np.argsort(perm.importances_mean)[::-1]
    top_perm = [
        {
            "feature": feature_cols[i],
            "rmse_increase_mean": round(float(perm.importances_mean[i]), 4),
            "rmse_increase_std": round(float(perm.importances_std[i]), 4),
        }
        for i in order[:10]
    ]

    # Sanity check: acak target y_train -> pastikan model tidak menghafal noise
    rng = np.random.default_rng(123)
    y_perm_train = rng.permutation(train_pool_df.loc[obs_tr6, "target_mgg_t6"].values)
    rand_mod = lgb.train(
        best_params,
        lgb.Dataset(train_pool_df.loc[obs_tr6, feature_cols].values, label=y_perm_train),
        num_boost_round=n_trees,
    )
    rand_pred = rand_mod.predict(test_df.loc[obs_te6, feature_cols].values)
    y_te6 = test_df.loc[obs_te6, "target_mgg_t6"].values
    rand_eval = evaluate_predictions(y_te6, rand_pred)
    expl_rand = shap.TreeExplainer(rand_mod)
    rand_shap_max = float(np.max(np.mean(np.abs(expl_rand.shap_values(test_df[feature_cols])), axis=0)))

    payload = {
        "ablation": ablation_res,
        "top10_permutation_importance_t6": top_perm,
        "random_label_sanity_check_t6": {
            "rmse": rand_eval["rmse"],
            "r2": rand_eval["r2"],
            "max_mean_abs_shap_cm": round(rand_shap_max, 4),
        },
    }
    (RESULTS_DIR / "ablation_and_importance.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Grafik fig08_ablation_permutation.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    horizons = ["t+1", "t+3", "t+6"]
    x = np.arange(len(horizons))
    w = 0.2
    colors = ["#94A3B8", "#64748B", "#334155", "#0F172A"]
    short_labels = ["G1: Auto+Diurnal", "G2: Lag Fisik", "G3: Tanpa Diurnal", "G4: Lengkap (31)"]
    for idx, (g_key, lbl) in enumerate(zip(groups.keys(), short_labels)):
        rmses = [ablation_res[g_key][h]["rmse"] for h in horizons]
        ax1.bar(x + (idx - 1.5) * w, rmses, width=w, color=colors[idx], label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(horizons)
    ax1.set_ylabel("RMSE Hold-Out (cm)")
    ax1.set_title("Studi Ablasi Grup Fitur per Horizon", fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.28, ls="--")
    ax1.legend(fontsize=8.0, loc="upper left")

    top_feats = [d["feature"] for d in top_perm[:10]][::-1]
    top_vals = [d["rmse_increase_mean"] for d in top_perm[:10]][::-1]
    top_errs = [d["rmse_increase_std"] for d in top_perm[:10]][::-1]
    ax2.barh(top_feats, top_vals, xerr=top_errs, color="#0F172A", alpha=0.85, capsize=3)
    ax2.set_xlabel("Kenaikan RMSE Saat Fitur Diacak (cm)")
    ax2.set_title("Permutation Importance Top-10 (Horizon t+6)", fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.28, ls="--")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig08_ablation_permutation.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return payload


def run_nonlinear_stress_test(train_out: dict[str, Any]) -> dict[str, Any]:
    """
    Simulasi Varian Hidrologi Non-Linear + Ekstrem Siaga 1 (>= 950 cm):
    - Hubungan stage-discharge non-linear (h_dep ~ (h_kat_excess)^0.82 + saturasi ambang)
    - Overbank floodplain attenuation saat air meluap di atas 830 cm (kurva cekung)
    - Puncak badai ekstrem mencapai >970 cm sehingga keempat kelas BPBD (Siaga 1..4) teruji.
    """
    rng = np.random.default_rng(99)
    n_hours = 24 * 182
    start_dt = datetime(2024, 1, 1, 0, 0)
    timestamps = [start_dt + timedelta(hours=i) for i in range(n_hours)]
    t_arr = np.arange(n_hours, dtype=float)

    kat = 28.0 + 5.0 * np.sin(2.0 * np.pi * t_arr / 24.0) + rng.normal(0.0, 2.0, n_hours)
    storm_peaks = [
        (300, 140), (650, 175), (960, 235), (1250, 210),
        (1600, 160), (2000, 250), (2420, 190), (2880, 265),
        (3250, 180), (3620, 230), (3920, 275), (4160, 255),
    ]
    for p_t, amp in storm_peaks:
        dur = 18
        for dt in range(dur):
            if 0 <= p_t + dt < n_hours:
                kat[p_t + dt] += amp * (np.sin(np.pi * dt / dur) ** 2)
    kat = np.clip(kat, 15.0, 320.0)

    # Non-linear hydraulic routing Katulampa -> Depok
    dep = np.zeros(n_hours)
    for i in range(n_hours):
        if i >= 3:
            k_lag3 = kat[i - 3]
            k_lag2 = kat[i - 2]
            # Percepatan rambat gelombang (celerity) pada debit tinggi + pangkat non-linear
            eff_k = np.where(k_lag3 > 160.0, 0.55 * k_lag2 + 0.45 * k_lag3, k_lag3)
            dep[i] = 85.0 + 3.2 * (max(eff_k - 15.0, 0.0) ** 0.78) + 8.0 * np.sin(2.0 * np.pi * i / 24.0) + rng.normal(0.0, 4.0)
        else:
            dep[i] = 115.0
    dep = np.clip(dep, 80.0, 420.0)

    # Non-linear routing Depok -> Manggarai dengan redaman bantaran (floodplain attenuation) & pasang tinggi
    mgg = np.zeros(n_hours)
    for i in range(n_hours):
        if i >= 4:
            d_lag4 = dep[i - 4]
            d_lag3 = dep[i - 3]
            raw_stage = 470.0 + 1.55 * d_lag4 + 0.0012 * ((max(d_lag4 - 160.0, 0.0)) ** 1.55)
            # Redaman bantaran lunak jika melampaui 850 cm + percepatan arus saat > 260 cm Depok
            if d_lag4 > 260.0:
                raw_stage += 0.25 * (d_lag3 - d_lag4)
            if raw_stage > 860.0:
                raw_stage = 860.0 + 0.78 * (raw_stage - 860.0) + 25.0 * np.tanh((raw_stage - 860.0) / 80.0)
            mgg[i] = raw_stage + 12.0 * np.sin(2.0 * np.pi * i / 24.0) + rng.normal(0.0, 5.0)
        else:
            mgg[i] = 635.0
    mgg = np.clip(mgg, 590.0, 1080.0)

    df_nl = pd.DataFrame({
        "timestamp": timestamps,
        "katulampa_cm": np.round(kat, 1),
        "depok_cm": np.round(dep, 1),
        "manggarai_cm": np.round(mgg, 1),
    })

    df_nl_feat = build_spatio_temporal_features(df_nl, is_training=True)
    feat_cols = get_feature_columns()
    split_idx = int(len(df_nl_feat) * TRAIN_SPLIT_RATIO)
    tr_df = df_nl_feat.iloc[: split_idx - PURGE_GAP].reset_index(drop=True)
    te_df = df_nl_feat.iloc[split_idx:].reset_index(drop=True)

    ridge_alpha = train_out["baseline_tuning"]["best_ridge_alpha"]
    best_params = train_out["best_params"]
    results: dict[str, Any] = {
        "class_distribution_full": {
            int(c): int(np.sum(map_alert_status_array(df_nl["manggarai_cm"].values) == c))
            for c in [4, 3, 2, 1]
        },
        "class_distribution_test": {
            int(c): int(np.sum(map_alert_status_array(te_df["target_mgg_t6"].values) == c))
            for c in [4, 3, 2, 1]
        },
        "holdout": {},
        "cv_5fold_t6": {},
    }

    preds_te_store: dict[str, np.ndarray] = {}
    for fam in ["Persistence", "Tuned_Ridge", "Direct_LightGBM", "Hybrid_Ridge_LightGBM"]:
        results["holdout"][fam] = {}
        for h_name, h_steps in HORIZONS.items():
            h_clean = h_name.replace("+", "")
            y_tr = tr_df[f"target_mgg_{h_clean}"].values
            y_te = te_df[f"target_mgg_{h_clean}"].values
            p = _fit_and_predict_model_family(
                fam,
                tr_df[feat_cols].values,
                y_tr,
                te_df[feat_cols].values,
                tr_df,
                te_df,
                feat_cols,
                h_steps,
                ridge_alpha=ridge_alpha,
                lgb_params=best_params,
                num_boost_round=250,
            )
            results["holdout"][fam][h_name] = evaluate_predictions(y_te, p)
            if h_name == "t+6":
                preds_te_store[fam] = p

    # 5-Fold CV t+6 pada skenario non-linear
    tscv = TimeSeriesSplit(n_splits=5, gap=PURGE_GAP)
    X_all = df_nl_feat[feat_cols].values
    y_all6 = df_nl_feat["target_mgg_t6"].values
    for fam in ["Tuned_Ridge", "Direct_LightGBM", "Hybrid_Ridge_LightGBM"]:
        fold_rmses, fold_maes = [], []
        for tr_i, va_i in tscv.split(X_all):
            p_va = _fit_and_predict_model_family(
                fam,
                X_all[tr_i],
                y_all6[tr_i],
                X_all[va_i],
                df_nl_feat.iloc[tr_i].reset_index(drop=True),
                df_nl_feat.iloc[va_i].reset_index(drop=True),
                feat_cols,
                6,
                ridge_alpha=ridge_alpha,
                lgb_params=best_params,
                num_boost_round=220,
            )
            fold_rmses.append(float(np.sqrt(mean_squared_error(y_all6[va_i], p_va))))
            fold_maes.append(float(mean_absolute_error(y_all6[va_i], p_va)))
        results["cv_5fold_t6"][fam] = {
            "rmse_mean": round(float(np.mean(fold_rmses)), 4),
            "rmse_std": round(float(np.std(fold_rmses, ddof=1)), 4),
            "mae_mean": round(float(np.mean(fold_maes)), 4),
            "mae_std": round(float(np.std(fold_maes, ddof=1)), 4),
        }

    results["cm_4class_hybrid_t6"] = confusion_matrix(
        map_alert_status_array(te_df["target_mgg_t6"].values),
        map_alert_status_array(preds_te_store["Hybrid_Ridge_LightGBM"]),
        labels=[4, 3, 2, 1],
    ).tolist()

    # Simpan ringkasan dan plot komparasi Linear vs Non-Linear (fig10)
    (RESULTS_DIR / "nonlinear_stress_test.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # fig10: Linear vs Non-Linear Benchmark & Stage-to-Stage Curve
    lin_base = train_out["baseline_comparison"]["t+6"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    models_lbl = ["Tuned Ridge", "Direct LGBM", "Hybrid Ridge+LGBM"]
    keys = ["Tuned_Ridge", "Direct_LightGBM", "Hybrid_Ridge_LightGBM"]
    x = np.arange(len(models_lbl))
    w = 0.34
    lin_rmses = [lin_base[k]["rmse"] for k in keys]
    nl_rmses = [results["holdout"][k]["t+6"]["rmse"] for k in keys]

    ax1.bar(x - w / 2, lin_rmses, width=w, color="#94A3B8", label="Simulator Linear (Batas Derau ~6,5 cm)")
    ax1.bar(x + w / 2, nl_rmses, width=w, color="#0F172A", label="Simulator Non-Linear Hidrologi + Ekstrem")
    for xi, (lr, nr) in enumerate(zip(lin_rmses, nl_rmses)):
        ax1.text(xi - w / 2, lr + 0.3, f"{lr:.2f}", ha="center", fontsize=8.5)
        ax1.text(xi + w / 2, nr + 0.3, f"{nr:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_lbl)
    ax1.set_ylim(0, 10.8)
    ax1.set_ylabel("RMSE Hold-Out Horizon t+6 (cm)")
    ax1.set_title("Perbandingan RMSE: Simulator Linear vs Non-Linear", fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25, ls="--")
    ax1.legend(fontsize=8.2, loc="upper left")

    # Panel 2: Puncak ekstrem non-linear (fokus peristiwa > 950 cm)
    y_nl6 = te_df["target_mgg_t6"].values
    peak_i = int(np.argmax(y_nl6))
    s_i, e_i = max(0, peak_i - 30), min(len(te_df), peak_i + 30)
    ts_nl = pd.to_datetime(te_df["timestamp"].iloc[s_i:e_i]) + pd.to_timedelta(6, unit="h")
    ax2.plot(ts_nl, y_nl6[s_i:e_i], color="#0F172A", lw=2.0, label="Observasi Non-Linear (Awas >950 cm)")
    ax2.plot(ts_nl, preds_te_store["Tuned_Ridge"][s_i:e_i], color="#64748B", lw=1.5, ls="--", label="Tuned Ridge")
    ax2.plot(ts_nl, preds_te_store["Hybrid_Ridge_LightGBM"][s_i:e_i], color="#DC2626", lw=1.6, ls="-.", label="Hybrid Ridge+LGBM")
    ax2.axhline(SIAGA_1_THRESHOLD_CM, color="#991B1B", ls=":", lw=1.2, label="Ambang Siaga 1 (950 cm)")
    ax2.set_ylabel("Tinggi Muka Air Manggarai (cm)")
    ax2.set_title("Ekstrapolasi Puncak Ekstrem Siaga 1 (t+6 Jam)", fontweight="bold")
    ax2.xaxis.set_major_locator(mdates.HourLocator(interval=12))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax2.grid(True, alpha=0.25, ls="--")
    ax2.legend(fontsize=8.0, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig10_nonlinear_benchmark.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return results


def run_latency_and_env_benchmark() -> dict[str, Any]:
    """Mengukur latensi nyata CPU (p50, p95, p99) untuk inferensi, SHAP, dan transaksi DB."""
    # Dapatkan nama CPU pemasaran melalui CIM/PowerShell
    cpu_name = platform.processor()
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            cpu_name = out
    except Exception:
        pass

    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "bench_telemetry.db"
        engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=engine)
        BenchSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)

        orig_session = streamer_module.SessionLocal
        streamer_module.SessionLocal = BenchSession
        try:
            st = streamer_module.TelemetryStreamer()
            feature_cols = st.feature_cols

            # Warm-up 15 iterasi
            for _ in range(15):
                st.step()

            inf_ms, shap_ms, e2e_ms = [], [], []
            for _ in range(300):
                if st.current_index >= st.total_rows:
                    st.current_index = 20
                end_pos = st.current_index
                buf = st.df_stream.iloc[end_pos - 12 : end_pos + 1].copy()

                t0 = time.perf_counter()
                from src.features.lag_builder import extract_online_feature_vector
                x_vec = extract_online_feature_vector(buf).values
                _ = float(st.model_t1.predict(x_vec)[0])
                _ = float(st.model_t3.predict(x_vec)[0])
                _ = float(st.model_t6.predict(x_vec)[0])
                t1 = time.perf_counter()
                _ = st.model_t6.predict(x_vec, pred_contrib=True)[0]
                t2 = time.perf_counter()
                inf_ms.append((t1 - t0) * 1000.0)
                shap_ms.append((t2 - t1) * 1000.0)

                t3 = time.perf_counter()
                st.step()
                t4 = time.perf_counter()
                e2e_ms.append((t4 - t3) * 1000.0)
        finally:
            streamer_module.SessionLocal = orig_session
            engine.dispose()

    def _stats(arr: list[float]) -> dict[str, float]:
        return {
            "mean_ms": round(float(np.mean(arr)), 3),
            "p50_ms": round(float(np.percentile(arr, 50)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
            "p99_ms": round(float(np.percentile(arr, 99)), 3),
        }

    payload = {
        "hardware": {
            "cpu_model": cpu_name,
            "logical_cores": os.cpu_count(),
            "os": platform.platform(),
            "python_version": platform.python_version(),
        },
        "n_iterations": 300,
        "feature_plus_3models_inference": _stats(inf_ms),
        "native_treeshap_t6": _stats(shap_ms),
        "end_to_end_step_with_sqlite": _stats(e2e_ms),
    }
    (RESULTS_DIR / "latency_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def generate_remaining_figures(train_out: dict[str, Any], nl_res: dict[str, Any]) -> None:
    """Menghasilkan figur diagnostik yang tersisa: EDA, tuning/learning curve, CV folds, scatter/residual ACF, PR+CM."""
    df_clean = pd.read_csv(PROCESSED_DATA_FILE, parse_dates=["timestamp"])
    test_df = train_out["test_df"]
    tuning = train_out["tuning_summary"]
    cv_res = train_out["metrics_payload"]["cv_5fold"]

    # fig01: EDA Hidrograf 182 hari dengan batas split, purge gap, dan ambang siaga
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})
    test_start_ts = pd.to_datetime(test_df["timestamp"].iloc[0])
    val_start_ts = pd.to_datetime(train_out["val_df"]["timestamp"].iloc[0])

    ax1.plot(df_clean["timestamp"], df_clean["manggarai_cm"], color="#0F172A", lw=1.0, label="Manggarai (Hilir)")
    ax1.axhline(SIAGA_3_THRESHOLD_CM, color="#D97706", ls="--", lw=1.0, label="Siaga 3 (750 cm)")
    ax1.axhline(SIAGA_2_THRESHOLD_CM, color="#DC2626", ls=":", lw=1.1, label="Siaga 2 (850 cm)")
    ax1.axvline(val_start_ts, color="#0284C7", ls="--", lw=1.1, label="Awal Validasi")
    ax1.axvline(test_start_ts, color="#15803D", ls="-.", lw=1.2, label="Awal Hold-Out Test (Purged 6j)")
    ax1.set_ylabel("TMA Manggarai (cm)")
    ax1.set_title("Profil Telemetri Sungai Ciliwung (1 Januari - 30 Juni 2024; 4.368 Jam / 182 Hari)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, ncol=3)
    ax1.grid(True, alpha=0.25, ls="--")

    ax2.plot(df_clean["timestamp"], df_clean["depok_cm"], color="#475569", lw=0.9, label="Depok (Tengah)")
    ax2.plot(df_clean["timestamp"], df_clean["katulampa_cm"], color="#0284C7", lw=0.9, label="Katulampa (Hulu)")
    ax2.axvline(val_start_ts, color="#0284C7", ls="--", lw=1.1)
    ax2.axvline(test_start_ts, color="#15803D", ls="-.", lw=1.2)
    ax2.set_ylabel("TMA Hulu-Tengah (cm)")
    ax2.set_xlabel("Tanggal Observasi (WIB)")
    ax2.legend(loc="upper right", fontsize=8.2)
    ax2.grid(True, alpha=0.25, ls="--")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig01_eda_hydrograph.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # fig03: Learning Curve (Train vs Val RMSE across boosting rounds) + Trial Grid
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    tr_hist = tuning["learning_curve_history"]["train_rmse"]
    va_hist = tuning["learning_curve_history"]["val_rmse"]
    iters = np.arange(1, len(tr_hist) + 1)
    ax1.plot(iters, tr_hist, color="#475569", lw=1.6, label="Training RMSE (Sub-Train Purged)")
    ax1.plot(iters, va_hist, color="#0F172A", lw=1.8, ls="--", label="Validation RMSE (Purged)")
    best_it = int(np.argmin(va_hist)) + 1
    ax1.axvline(best_it, color="#DC2626", ls=":", lw=1.2, label=f"Early Stopping (Iter={best_it})")
    ax1.set_xlabel("Jumlah Pohon (Boosting Iteration)")
    ax1.set_ylabel("RMSE (cm)")
    ax1.set_title("Kurva Pembelajaran LightGBM Horizon t+6", fontweight="bold")
    ax1.legend(fontsize=8.2)
    ax1.grid(True, alpha=0.25, ls="--")

    trials = tuning["lightgbm_trials"]
    trial_lbls = [f"lr={t['learning_rate']}\nL={t['num_leaves']}, d={t['max_depth']}" for t in trials]
    trial_rmses = [t["val_rmse"] for t in trials]
    ax2.bar(trial_lbls, trial_rmses, color=["#0F172A" if r == min(trial_rmses) else "#94A3B8" for r in trial_rmses], width=0.55)
    for i, r in enumerate(trial_rmses):
        ax2.text(i, r + 0.08, f"{r:.3f}", ha="center", fontsize=8.5)
    ax2.set_ylim(min(trial_rmses) - 0.8, max(trial_rmses) + 0.8)
    ax2.set_ylabel("Validation RMSE (cm)")
    ax2.set_title("Hasil Penyetelan Grid Hiperparameter t+6", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25, ls="--")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig03_tuning_and_learning_curve.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # fig04: Perbandingan RMSE per Lipatan (Fold 1..5 CV gap=6) membuktikan perbaikan Hybrid/Delta atas efek batas-pohon
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    folds = [1, 2, 3, 4, 5]
    for fam, lbl, col, ls in [
        ("Tuned_Ridge", "Tuned Ridge", "#64748B", "--"),
        ("Direct_LightGBM", "Direct LightGBM", "#DC2626", "-"),
        ("Delta_LightGBM", "Delta LightGBM", "#0284C7", "-."),
        ("Hybrid_Ridge_LightGBM", "Hybrid Ridge+LGBM", "#0F172A", "-"),
    ]:
        rmses = [f["rmse"] for f in cv_res["t+6"][fam]["folds"]]
        ax1.plot(folds, rmses, marker="o", ms=5, lw=1.7, ls=ls, color=col, label=lbl)
    ax1.set_xticks(folds)
    ax1.set_xlabel("Indeks Lipatan Expanding-Window CV (gap=6 jam)")
    ax1.set_ylabel("RMSE Validasi t+6 (cm)")
    ax1.set_title("Dinamika RMSE Antar-Lipatan (Ekstrapolasi Pohon vs Hybrid di Fold 1)", fontweight="bold")
    ax1.grid(True, alpha=0.25, ls="--")
    ax1.legend(fontsize=8.0)

    # Panel 2: Ringkasan mean RMSE 5-Fold CV antar horizon
    horizons = ["t+1", "t+3", "t+6"]
    xh = np.arange(len(horizons))
    w = 0.18
    for idx, (fam, lbl, col) in enumerate([
        ("Persistence", "Persistence", "#CBD5E1"),
        ("Tuned_Ridge", "Tuned Ridge", "#64748B"),
        ("Direct_LightGBM", "Direct LGBM", "#DC2626"),
        ("Hybrid_Ridge_LightGBM", "Hybrid Ridge+LGBM", "#0F172A"),
    ]):
        means = [cv_res[h][fam]["mean"]["rmse"] for h in horizons]
        stds = [cv_res[h][fam]["std"]["rmse"] for h in horizons]
        ax2.bar(xh + (idx - 1.5) * w, means, yerr=stds, capsize=3, width=w, color=col, label=lbl)
    ax2.set_xticks(xh)
    ax2.set_xticklabels(horizons)
    ax2.set_ylabel("Rata-rata RMSE 5-Fold CV (cm)")
    ax2.set_title("Rekapitulasi RMSE 5-Fold Cross-Validation (Mean +/- SD)", fontweight="bold")
    ax2.grid(True, axis="y", alpha=0.25, ls="--")
    ax2.legend(fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig04_cv_horizon_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # fig06: 1:1 Scatter Plot + Residual ACF pada Hold-Out Test (t+6 Direct LGBM)
    obs6 = test_df["obs_mgg_t6"].values.astype(bool)
    y6 = test_df["target_mgg_t6"].values[obs6]
    p6 = train_out["preds_all_models"]["t+6"]["Direct_LightGBM"][obs6]
    res6 = y6 - p6

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax1.scatter(y6, p6, s=11, alpha=0.55, color="#0F172A", edgecolors="none")
    lims = [min(y6.min(), p6.min()) - 5, max(y6.max(), p6.max()) + 5]
    ax1.plot(lims, lims, color="#DC2626", lw=1.4, ls="--", label="Garis Ideal 1:1")
    ax1.axvline(SIAGA_3_THRESHOLD_CM, color="#B45309", ls=":", lw=1.0)
    ax1.axhline(SIAGA_3_THRESHOLD_CM, color="#B45309", ls=":", lw=1.0, label="Ambang 750 cm")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("TMA Observasi Manggarai t+6 (cm)")
    ax1.set_ylabel("TMA Prediksi Direct LGBM t+6 (cm)")
    ax1.set_title("Diagram Sebar Prediksi vs Observasi (Hold-Out t+6)", fontweight="bold")
    ax1.legend(fontsize=8.2)
    ax1.grid(True, alpha=0.25, ls="--")

    # Residual Autocorrelation lags 1..24
    max_r_lag = 24
    r_lags = list(range(1, max_r_lag + 1))
    r_acf = [float(pd.Series(res6).autocorr(lag=l)) for l in r_lags]
    band = 1.96 / np.sqrt(len(res6))
    ax2.bar(r_lags, r_acf, width=0.6, color="#334155")
    ax2.axhline(band, color="#DC2626", ls="--", lw=1.0, label=f"Pita Signifikansi 95% (+-{band:.3f})")
    ax2.axhline(-band, color="#DC2626", ls="--", lw=1.0)
    ax2.axhline(0.0, color="#0F172A", lw=0.8)
    ax2.set_xlabel("Lag Autokorelasi Residual (Jam)")
    ax2.set_ylabel("Autokorelasi Residual (ACF)")
    ax2.set_title("Diagnostik Kebisingan Putih Residual t+6 (Hold-Out)", fontweight="bold")
    ax2.legend(fontsize=8.2)
    ax2.grid(True, alpha=0.25, ls="--")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig06_scatter_residuals.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # fig07: Kurva Precision-Recall Pelanggaran 750 cm + Matriks Konfusi Linear + 4-Kelas Non-Linear
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))
    y_bin6 = (y6 >= SIAGA_3_THRESHOLD_CM).astype(int)
    for fam, lbl, col, ls in [
        ("Persistence", "Persistence", "#94A3B8", ":"),
        ("Tuned_Ridge", "Tuned Ridge", "#475569", "--"),
        ("Direct_LightGBM", "Direct LightGBM", "#DC2626", "-"),
        ("Hybrid_Ridge_LightGBM", "Hybrid Ridge+LGBM", "#0F172A", "-."),
    ]:
        p_fam = train_out["preds_all_models"]["t+6"][fam][obs6]
        prec, rec, _ = precision_recall_curve(y_bin6, p_fam - SIAGA_3_THRESHOLD_CM)
        ax1.plot(rec, prec, lw=1.7, ls=ls, color=col, label=lbl)
    ax1.set_xlabel("Probability of Detection / Recall (POD)")
    ax1.set_ylabel("Precision (1 - FAR)")
    ax1.set_title("Kurva PR Siaga 3+ (>= 750 cm, t+6)", fontweight="bold")
    ax1.grid(True, alpha=0.25, ls="--")
    ax1.legend(fontsize=7.8, loc="lower left")

    cm_bin = confusion_matrix(y_bin6, (p6 >= SIAGA_3_THRESHOLD_CM).astype(int), labels=[0, 1])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_bin, display_labels=["Normal (<750)", "Siaga (>=750)"])
    disp.plot(ax=ax2, cmap="Greys", colorbar=False, values_format="d")
    ax2.set_title("Matriks Konfusi Linear (Direct LGBM t+6)", fontweight="bold")

    cm_nl4 = np.array(nl_res["cm_4class_hybrid_t6"])
    disp4 = ConfusionMatrixDisplay(confusion_matrix=cm_nl4, display_labels=["S4:Norm", "S3:Wasp", "S2:Kritis", "S1:Awas"])
    disp4.plot(ax=ax3, cmap="Greys", colorbar=False, values_format="d")
    ax3.set_title("Matriks 4-Kelas Non-Linear (Hybrid t+6)", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "fig07_warning_skill_pr_cm.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_all_audit_experiments() -> None:
    """Menjalankan seluruh rangkaian audit eksperimen secara terurut dan reproduksibel."""
    train_out = train_and_evaluate()
    ccf_res = compute_prewhitened_ccf_suite()
    stat_res = run_statistical_tests(train_out)
    event_res = run_event_and_leadtime_analysis(train_out)
    outage_res = run_outage_stress_test(train_out)
    ablation_res = run_ablation_and_permutation(train_out)
    nl_res = run_nonlinear_stress_test(train_out)
    lat_res = run_latency_and_env_benchmark()
    generate_remaining_figures(train_out, nl_res)

    # Simpan ringkasan lengkap outage ke warning_skill.json
    warn_file = RESULTS_DIR / "warning_skill.json"
    warn_data = json.loads(warn_file.read_text(encoding="utf-8"))
    warn_data["outage_3h_stress_test"] = outage_res
    warn_file.write_text(json.dumps(warn_data, indent=2), encoding="utf-8")

    print("[+] Seluruh eksperimen audit selesai.")
    print("    - CCF Pre-whitened puncak Katulampa->Depok:", ccf_res["pairs"]["Katulampa -> Depok"]["prewhitened_peak_lag_h"], "jam")
    print("    - Hold-out events terdeteksi:", len(event_res["holdout_events"]))
    print("    - Non-linear t+6 RMSE Ridge vs Hybrid:", nl_res["holdout"]["Tuned_Ridge"]["t+6"]["rmse"], "vs", nl_res["holdout"]["Hybrid_Ridge_LightGBM"]["t+6"]["rmse"])
    print("    - Latency E2E p50 / p95:", lat_res["end_to_end_step_with_sqlite"]["p50_ms"], "/", lat_res["end_to_end_step_with_sqlite"]["p95_ms"], "ms")


if __name__ == "__main__":
    run_all_audit_experiments()
