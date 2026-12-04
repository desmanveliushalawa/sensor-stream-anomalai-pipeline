"""Diagnostik statistik offline untuk komponen ML: Block Bootstrap CI, Regime Shift 180 hari, & Permutation Importance."""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import lightgbm as lgb  # noqa: E402

import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PURGE_GAP_MINUTES,
    RESULTS_DIR,
    SPIKE_QUANTILE,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
    VOL_HORIZON_MINUTES,
)
from src.features.microstructure_features import build_features, get_feature_columns
from src.ml.targets import compute_future_rvar_5m, fit_spike_threshold, label_volatility_spike


def moving_block_bootstrap_ci(
    y_true: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    block_size: int = 60,
    n_boot: int = 500,
    seed: int = 42,
) -> dict:
    """Menghitung 95% CI via Moving Block Bootstrap untuk menjaga autokorelasi temporal."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size

    metrics_boot = {name: {"pr_auc": [], "roc_auc": [], "brier": []} for name in probs_dict}
    diff_lr_lgb = []
    diff_lr_pers = []

    for _ in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        yb = y_true[idx]
        if yb.sum() == 0 or yb.sum() == n:
            continue
        pr_scores = {}
        for name, p in probs_dict.items():
            pb = p[idx]
            pr = float(average_precision_score(yb, pb))
            roc = float(roc_auc_score(yb, pb))
            brier = float(brier_score_loss(yb, np.clip(pb, 0.0, 1.0)))
            metrics_boot[name]["pr_auc"].append(pr)
            metrics_boot[name]["roc_auc"].append(roc)
            metrics_boot[name]["brier"].append(brier)
            pr_scores[name] = pr
        diff_lr_lgb.append(pr_scores["Logistic_Regression_L2"] - pr_scores["LightGBM_Classifier"])
        diff_lr_pers.append(pr_scores["Logistic_Regression_L2"] - pr_scores["Persistence_Rule"])

    def _ci(vals: list[float]) -> dict:
        arr = np.asarray(vals, dtype=float)
        return {
            "mean": round(float(arr.mean()), 4),
            "ci95_low": round(float(np.percentile(arr, 2.5)), 4),
            "ci95_high": round(float(np.percentile(arr, 97.5)), 4),
        }

    return {
        "block_size_minutes": block_size,
        "n_bootstrap": len(diff_lr_lgb),
        "models": {
            name: {m: _ci(vals) for m, vals in d.items()}
            for name, d in metrics_boot.items()
        },
        "diff_pr_auc_logreg_minus_lgbm": _ci(diff_lr_lgb),
        "diff_pr_auc_logreg_minus_persistence": _ci(diff_lr_pers),
    }


def run_ml_audit_diagnostics() -> dict:
    """Menjalankan diagnostik CI, statistik partisi, plot regime shift, dan permutation importance."""
    df_raw = pd.read_parquet(PROCESSED_DIR / "crypto_1m_aligned.parquet")
    df_feat = build_features(df_raw)
    df_feat["future_rvar_5m"] = compute_future_rvar_5m(df_feat, horizon=VOL_HORIZON_MINUTES)
    feat_cols = get_feature_columns()
    df_model = df_feat.dropna(subset=feat_cols + ["future_rvar_5m"]).reset_index(drop=True)

    n = len(df_model)
    tr_end = int(n * TRAIN_RATIO)
    val_start = tr_end + PURGE_GAP_MINUTES
    val_end = val_start + int(n * VAL_RATIO)
    te_start = val_end + PURGE_GAP_MINUTES

    train_df = df_model.iloc[:tr_end].reset_index(drop=True)
    val_df = df_model.iloc[val_start:val_end].reset_index(drop=True)
    test_df = df_model.iloc[te_start:].reset_index(drop=True)

    q95_thresh = fit_spike_threshold(train_df["future_rvar_5m"], quantile=SPIKE_QUANTILE)
    y_train = label_volatility_spike(train_df["future_rvar_5m"], q95_thresh).values
    y_val = label_volatility_spike(val_df["future_rvar_5m"], q95_thresh).values
    y_test = label_volatility_spike(test_df["future_rvar_5m"], q95_thresh).values

    # Partition metadata table
    partitions = []
    for name, part_df, y_part in [
        ("Train", train_df, y_train),
        ("Validation", val_df, y_val),
        ("Test", test_df, y_test),
    ]:
        partitions.append({
            "partition": name,
            "start_utc": part_df["open_time_utc"].iloc[0].strftime("%Y-%m-%d %H:%M"),
            "end_utc": part_df["open_time_utc"].iloc[-1].strftime("%Y-%m-%d %H:%M"),
            "n_bars": int(len(part_df)),
            "n_positive": int(y_part.sum()),
            "positive_rate_pct": round(100.0 * float(y_part.mean()), 2),
        })

    # Load saved frozen models
    scale_denom = float(np.quantile(train_df["rvar_roll_mean_5m"].values, 0.99)) + 1e-12
    pers_prob_te = np.clip(test_df["rvar_roll_mean_5m"].values / scale_denom, 0.0, 1.0)

    scaler = joblib.load(MODELS_DIR / "logreg_scaler.joblib")
    lr = joblib.load(MODELS_DIR / "logreg_baseline.joblib")
    X_test = test_df[feat_cols].values
    lr_prob_te = lr.predict_proba(scaler.transform(X_test))[:, 1]

    booster = lgb.Booster(model_file=str(MODELS_DIR / "lgbm_vol_spike_5m.txt"))
    lgb_prob_te = booster.predict(X_test)

    bootstrap = moving_block_bootstrap_ci(
        y_test,
        {
            "Persistence_Rule": pers_prob_te,
            "Logistic_Regression_L2": lr_prob_te,
            "LightGBM_Classifier": lgb_prob_te,
        },
        block_size=60,
        n_boot=500,
        seed=42,
    )

    # Permutation Importance on Test Set (using ClassifierMixin wrapper for LightGBM Booster)
    from sklearn.base import BaseEstimator, ClassifierMixin

    class _BoosterEstimator(BaseEstimator, ClassifierMixin):
        classes_ = np.array([0, 1])

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            p = booster.predict(X)
            return np.column_stack([1.0 - p, p])

    perm = permutation_importance(
        _BoosterEstimator(),
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=4,
    )
    order = np.argsort(perm.importances_mean)[::-1]
    top_perm = [
        {
            "feature": feat_cols[i],
            "mean_drop_prauc": round(float(perm.importances_mean[i]), 4),
            "std_drop_prauc": round(float(perm.importances_std[i]), 4),
        }
        for i in order[:8]
    ]

    # Plot 180-day regime shift figure
    df_plot = df_model[["open_time_utc", "rvar_1m", "future_rvar_5m"]].copy()
    df_plot["is_spike"] = label_volatility_spike(df_plot["future_rvar_5m"], q95_thresh).astype(float)
    df_plot = df_plot.set_index("open_time_utc")
    hourly_rvar = df_plot["rvar_1m"].resample("1h").mean()
    rolling_7d_spike = df_plot["is_spike"].resample("1h").mean().rolling(24 * 7, min_periods=24).mean() * 100.0

    val_dt = val_df["open_time_utc"].iloc[0]
    te_dt = test_df["open_time_utc"].iloc[0]

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 5.8), sharex=True)
    axes[0].plot(hourly_rvar.index, hourly_rvar.values, color="#334155", lw=0.8, label="Rata-rata 1-Jam RVAR 1m")
    axes[0].axhline(q95_thresh / 5.0, color="#DC2626", ls="--", lw=1.0, label="Skala Ambang Q95/5 (1m eq.)")
    axes[0].axvline(val_dt, color="#0F172A", ls=":", lw=1.3)
    axes[0].axvline(te_dt, color="#0F172A", ls=":", lw=1.3)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("RVAR 1-Menit (Log)")
    axes[0].set_title("Dinamika Realized Variance 180 Hari dan Pergeseran Rezim Antarpartisi (BTCUSDT)", fontweight="bold")
    axes[0].grid(True, alpha=0.25, ls="--")
    axes[0].legend(fontsize=8.5, loc="upper left")

    axes[1].plot(rolling_7d_spike.index, rolling_7d_spike.values, color="#0284C7", lw=1.4, label="Laju Spike Rolling 7-Hari (%)")
    axes[1].axvline(val_dt, color="#0F172A", ls=":", lw=1.3)
    axes[1].axvline(te_dt, color="#0F172A", ls=":", lw=1.3)
    axes[1].text(train_df["open_time_utc"].iloc[len(train_df)//2], 21, "Train (5,00%)", ha="center", fontsize=9, fontweight="bold")
    axes[1].text(val_df["open_time_utc"].iloc[len(val_df)//2], 21, "Val (2,96%)", ha="center", fontsize=9, fontweight="bold")
    axes[1].text(test_df["open_time_utc"].iloc[len(test_df)//2], 21, "Test (14,11%)", ha="center", fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, 25)
    axes[1].set_ylabel("Proporsi Positif (%)")
    axes[1].set_xlabel("Waktu UTC")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    axes[1].grid(True, alpha=0.25, ls="--")
    axes[1].legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "fig05_ml_regime_shift_180d.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    out = {
        "partitions": partitions,
        "block_bootstrap_95ci": bootstrap,
        "permutation_importance_test_top8": top_perm,
    }
    (RESULTS_DIR / "ml_audit_diagnostics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run_ml_audit_diagnostics()
