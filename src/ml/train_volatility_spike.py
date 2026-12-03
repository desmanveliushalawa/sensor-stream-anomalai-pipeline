"""
Satu Komponen Machine Learning (15% Porsi Sains Data):
Deteksi Dini Lonjakan Volatilitas 5-Menit ke Depan (Future Volatility Spike) pada BTCUSDT.
Protokol Anti-Kebocoran:
- Split kronologis 60% Train / 20% Validation / 20% Test dengan PURGE_GAP = 5 menit.
- Ambang Q_0.95^train dan scaler di-fit EKSKLUSIF di himpunan train.
- Model pembanding: Persistence Rule, Logistic Regression (L2), dan LightGBM Classifier.
- Metrik utama: PR-AUC, ROC-AUC, F1, POD, FAR, CSI, Brier Score + Random-Label Sanity Check.
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import lightgbm as lgb  # noqa: E402

import json
import logging
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.config import (
    FEATURE_VERSION,
    FIGURES_DIR,
    MODEL_VERSION,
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def evaluate_binary_classifier(y_true: np.ndarray, y_prob: np.ndarray, cutoff: float = 0.5) -> dict[str, Any]:
    """Menghitung metrik klasifikasi kelas langka tanpa mengandalkan accuracy mentah."""
    y_pred = (y_prob >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    pod = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    far = float(fp / (tp + fp)) if (tp + fp) > 0 else 0.0
    csi = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))
    return {
        "n_samples": int(len(y_true)),
        "positive_rate": round(float(np.mean(y_true)), 4),
        "cutoff": round(float(cutoff), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "pod_recall": round(pod, 4),
        "far": round(far, 4),
        "csi": round(csi, 4),
        "brier_score": round(brier, 4),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def find_optimal_f1_cutoff(y_val: np.ndarray, val_prob: np.ndarray) -> float:
    """Memilih ambang probabilitas optimal di himpunan validasi saja (bukan test)."""
    precs, recs, thresholds = precision_recall_curve(y_val, val_prob)
    if len(thresholds) == 0:
        return 0.5
    f1s = 2 * precs[:-1] * recs[:-1] / np.maximum(precs[:-1] + recs[:-1], 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx])


def train_and_evaluate_ml() -> dict[str, Any]:
    """Melatih model deteksi lonjakan volatilitas 5m serta menghasilkan metrik & figur."""
    aligned_path = PROCESSED_DIR / "crypto_1m_aligned.parquet"
    df_raw = pd.read_parquet(aligned_path)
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

    # Ambang spike dihitung HANYA pada data train
    q95_thresh = fit_spike_threshold(train_df["future_rvar_5m"], quantile=SPIKE_QUANTILE)
    y_train = label_volatility_spike(train_df["future_rvar_5m"], q95_thresh).values
    y_val = label_volatility_spike(val_df["future_rvar_5m"], q95_thresh).values
    y_test = label_volatility_spike(test_df["future_rvar_5m"], q95_thresh).values

    X_train = train_df[feat_cols].values
    X_val = val_df[feat_cols].values
    X_test = test_df[feat_cols].values

    logger.info(
        "Split 60/20/20 (purge=%dm): Train=%d (pos=%.2f%%) | Val=%d (pos=%.2f%%) | Test=%d (pos=%.2f%%)",
        PURGE_GAP_MINUTES, len(train_df), 100 * y_train.mean(),
        len(val_df), 100 * y_val.mean(), len(test_df), 100 * y_test.mean(),
    )

    # 1. Baseline 1: Persistence Rule berbasis rvar_roll_mean_5m
    rvar_now_tr = train_df["rvar_roll_mean_5m"].values
    rvar_now_val = val_df["rvar_roll_mean_5m"].values
    rvar_now_te = test_df["rvar_roll_mean_5m"].values
    scale_denom = float(np.quantile(rvar_now_tr, 0.99)) + 1e-12
    pers_prob_val = np.clip(rvar_now_val / scale_denom, 0.0, 1.0)
    pers_prob_te = np.clip(rvar_now_te / scale_denom, 0.0, 1.0)
    pers_cutoff = find_optimal_f1_cutoff(y_val, pers_prob_val)
    pers_test_res = evaluate_binary_classifier(y_test, pers_prob_te, cutoff=pers_cutoff)

    # 2. Baseline 2: Logistic Regression L2 (scaler di-fit hanya di Train)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_te_s = scaler.transform(X_test)

    best_c, best_lr_prauc, best_lr = 0.1, -1.0, None
    for c_val in (0.01, 0.1, 1.0):
        lr = LogisticRegression(C=c_val, max_iter=500, random_state=42)
        lr.fit(X_tr_s, y_train)
        pr = float(average_precision_score(y_val, lr.predict_proba(X_val_s)[:, 1]))
        if pr > best_lr_prauc:
            best_lr_prauc, best_c, best_lr = pr, c_val, lr

    lr_prob_val = best_lr.predict_proba(X_val_s)[:, 1]
    lr_prob_te = best_lr.predict_proba(X_te_s)[:, 1]
    lr_cutoff = find_optimal_f1_cutoff(y_val, lr_prob_val)
    lr_test_res = evaluate_binary_classifier(y_test, lr_prob_te, cutoff=lr_cutoff)

    # 3. Model Utama: LightGBM Classifier (early stopping di set validasi kronologis)
    best_lgb_prauc, best_lgb_model, best_cfg, best_evals = -1.0, None, {}, {}
    for cfg in [
        {"learning_rate": 0.03, "num_leaves": 15, "max_depth": 4, "min_child_samples": 60},
        {"learning_rate": 0.05, "num_leaves": 31, "max_depth": 6, "min_child_samples": 80},
    ]:
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=500,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=4,
            verbose=-1,
            **cfg,
        )
        clf.fit(
            X_train,
            y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            eval_names=["train", "val"],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        vp = clf.predict_proba(X_val)[:, 1]
        pr = float(average_precision_score(y_val, vp))
        if pr > best_lgb_prauc:
            best_lgb_prauc = pr
            best_lgb_model = clf
            best_cfg = {**cfg, "best_iteration": int(clf.best_iteration_)}
            best_evals = clf.evals_result_

    lgb_prob_val = best_lgb_model.predict_proba(X_val)[:, 1]
    lgb_prob_te = best_lgb_model.predict_proba(X_test)[:, 1]
    lgb_cutoff = find_optimal_f1_cutoff(y_val, lgb_prob_val)
    lgb_test_res = evaluate_binary_classifier(y_test, lgb_prob_te, cutoff=lgb_cutoff)

    # 4. Random-Label Sanity Check (acak target hanya di train)
    rng = np.random.default_rng(42)
    y_train_shuffled = rng.permutation(y_train)
    sanity_clf = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=100,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=4,
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    sanity_clf.fit(X_train, y_train_shuffled)
    sanity_prob_val = sanity_clf.predict_proba(X_val)[:, 1]
    sanity_pr_auc = float(average_precision_score(y_val, sanity_prob_val))
    sanity_roc_auc = float(roc_auc_score(y_val, sanity_prob_val))

    # Simpan artefak model & metadata versi
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    best_lgb_model.booster_.save_model(str(MODELS_DIR / "lgbm_vol_spike_5m.txt"))
    joblib.dump(best_lr, MODELS_DIR / "logreg_baseline.joblib")
    joblib.dump(scaler, MODELS_DIR / "logreg_scaler.joblib")

    # Ekstrak Top-10 Gain Importance untuk interpretasi ringkas
    gains = best_lgb_model.booster_.feature_importance(importance_type="gain")
    gain_order = np.argsort(gains)[::-1]
    top_gain = [
        {"feature": feat_cols[i], "gain": round(float(gains[i]), 2)}
        for i in gain_order[:10]
    ]

    summary = {
        "feature_version": FEATURE_VERSION,
        "model_version": MODEL_VERSION,
        "purge_gap_minutes": PURGE_GAP_MINUTES,
        "train_q95_rvar_threshold": q95_thresh,
        "split_counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "positive_rates": {
            "train": round(float(y_train.mean()), 4),
            "val": round(float(y_val.mean()), 4),
            "test": round(float(y_test.mean()), 4),
        },
        "best_lgbm_config": best_cfg,
        "best_logreg_c": best_c,
        "test_metrics": {
            "Persistence_Rule": pers_test_res,
            "Logistic_Regression_L2": lr_test_res,
            "LightGBM_Classifier": lgb_test_res,
        },
        "random_label_sanity_check": {
            "val_pr_auc": round(sanity_pr_auc, 4),
            "val_roc_auc": round(sanity_roc_auc, 4),
            "val_positive_rate": round(float(y_val.mean()), 4),
        },
        "top10_gain_features": top_gain,
    }
    (RESULTS_DIR / "ml_evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plot Evaluasi ML: Precision-Recall Curve, Calibration Curve, & Learning Curve
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    for lbl, probs, col, ls in [
        (f"Persistence (PR-AUC={pers_test_res['pr_auc']:.3f})", pers_prob_te, "#94A3B8", ":"),
        (f"LogReg L2 (PR-AUC={lr_test_res['pr_auc']:.3f})", lr_prob_te, "#475569", "--"),
        (f"LightGBM (PR-AUC={lgb_test_res['pr_auc']:.3f})", lgb_prob_te, "#0F172A", "-"),
    ]:
        p, r, _ = precision_recall_curve(y_test, probs)
        axes[0].plot(r, p, lw=1.8, ls=ls, color=col, label=lbl)
    axes[0].axhline(y_test.mean(), color="#DC2626", ls=":", lw=1.1, label=f"No-Skill ({y_test.mean():.3f})")
    axes[0].set_title("Kurva Precision-Recall (Test Set Terkunci)", fontweight="bold")
    axes[0].set_xlabel("Recall / POD")
    axes[0].set_ylabel("Precision")
    axes[0].grid(True, alpha=0.25, ls="--")
    axes[0].legend(fontsize=8.0, loc="upper right")

    prob_true_lr, prob_pred_lr = calibration_curve(y_test, lr_prob_te, n_bins=10, strategy="quantile")
    prob_true_lgb, prob_pred_lgb = calibration_curve(y_test, lgb_prob_te, n_bins=10, strategy="quantile")
    axes[1].plot([0, 1], [0, 1], color="#DC2626", ls="--", lw=1.2, label="Kalibrasi Sempurna")
    axes[1].plot(prob_pred_lr, prob_true_lr, marker="s", color="#64748B", lw=1.5, label=f"LogReg (Brier={lr_test_res['brier_score']:.4f})")
    axes[1].plot(prob_pred_lgb, prob_true_lgb, marker="o", color="#0F172A", lw=1.7, label=f"LightGBM (Brier={lgb_test_res['brier_score']:.4f})")
    axes[1].set_title("Kurva Kalibrasi Probabilitas Spike", fontweight="bold")
    axes[1].set_xlabel("Probabilitas Terprediksi")
    axes[1].set_ylabel("Frekuensi Aktual Kejadian")
    axes[1].grid(True, alpha=0.25, ls="--")
    axes[1].legend(fontsize=8.0)

    tr_curve = best_evals.get("train", {}).get("average_precision", [])
    va_curve = best_evals.get("val", {}).get("average_precision", [])
    axes[2].plot(range(1, len(tr_curve) + 1), tr_curve, color="#64748B", lw=1.6, label="Train PR-AUC")
    axes[2].plot(range(1, len(va_curve) + 1), va_curve, color="#0F172A", lw=1.8, ls="--", label="Val PR-AUC")
    axes[2].axvline(best_cfg["best_iteration"], color="#DC2626", ls=":", lw=1.2, label=f"Early Stop ({best_cfg['best_iteration']})")
    axes[2].set_title("Learning Curve LightGBM (PR-AUC)", fontweight="bold")
    axes[2].set_xlabel("Iterasi Boosting")
    axes[2].set_ylabel("Average Precision (PR-AUC)")
    axes[2].grid(True, alpha=0.25, ls="--")
    axes[2].legend(fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig01_ml_volatility_spike_eval.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    logger.info("Evaluasi ML selesai: PR-AUC Test LightGBM=%.4f vs LogReg=%.4f vs Persistence=%.4f",
                lgb_test_res["pr_auc"], lr_test_res["pr_auc"], pers_test_res["pr_auc"])
    return summary


if __name__ == "__main__":
    train_and_evaluate_ml()
