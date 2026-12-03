"""
Konfigurasi Terpusat & Utilitas Bersama untuk Pipeline Banjir DAS Ciliwung.
Menyatukan jalur berkas, ambang batas resmi BPBD DKI, logging standar, dan parameter model.
"""

import logging
import os
from pathlib import Path
import numpy as np

# 1. Direktori & Jalur Berkas
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_FILE = DATA_DIR / "raw" / "ciliwung_water_levels_raw.csv"
PROCESSED_DATA_FILE = DATA_DIR / "processed" / "ciliwung_clean.csv"

RESULTS_DIR = ROOT_DIR / "results"
MODEL_DIR = RESULTS_DIR / "models"
FIGURE_DIR = RESULTS_DIR / "figures"
METRICS_FILE = RESULTS_DIR / "metrics_summary.json"
BASELINE_METRICS_FILE = RESULTS_DIR / "baseline_comparison.json"
TUNING_METRICS_FILE = RESULTS_DIR / "tuning_summary.json"

DEFAULT_DB_PATH = ROOT_DIR / "telemetry.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

# 2. Ambang Batas Resmi Status Siaga Pintu Air Manggarai (BPBD DKI Jakarta)
SIAGA_3_THRESHOLD_CM = 750.0  # Waspada: 750 - <850 cm
SIAGA_2_THRESHOLD_CM = 850.0  # Kritis:  850 - <950 cm
SIAGA_1_THRESHOLD_CM = 950.0  # Bencana: >= 950 cm

STATUS_LABELS = {
    1: "Siaga 1 (Bencana)",
    2: "Siaga 2 (Kritis)",
    3: "Siaga 3 (Waspada)",
    4: "Siaga 4 (Normal)",
}

# 3. Parameter Pelatihan & Streaming
TRAIN_SPLIT_RATIO = 0.80
VAL_SPLIT_RATIO = 0.15  # Validasi kronologis untuk early stopping sebelum pengujian final
TEST_SPLIT_RATIO = 0.20
HORIZONS = {"t+1": 1, "t+3": 3, "t+6": 6}

LGB_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": 6,
    "subsample": 0.85,
    "subsample_freq": 1,
    "colsample_bytree": 0.85,
    "random_state": 42,
    "verbose": -1,
    "n_jobs": 1,
}

STREAM_INTERVAL_SECONDS = float(os.getenv("STREAM_INTERVAL_SECONDS", "2.0"))


def get_logger(name: str) -> logging.Logger:
    """Mengembalikan logger Python terstandar dengan format seragam."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger(name)


def get_alert_status(cm: float) -> tuple[int, str]:
    """Memetakan 1 nilai TMA Manggarai (cm) ke kode dan label status siaga BPBD."""
    if cm >= SIAGA_1_THRESHOLD_CM:
        code = 1
    elif cm >= SIAGA_2_THRESHOLD_CM:
        code = 2
    elif cm >= SIAGA_3_THRESHOLD_CM:
        code = 3
    else:
        code = 4
    return code, STATUS_LABELS[code]


def map_alert_status_array(cm_series) -> np.ndarray:
    """Memetakan array/Series TMA Manggarai (cm) ke kode status siaga BPBD (1 s/d 4)."""
    cm = np.asarray(cm_series)
    conditions = [
        cm >= SIAGA_1_THRESHOLD_CM,
        (cm >= SIAGA_2_THRESHOLD_CM) & (cm < SIAGA_1_THRESHOLD_CM),
        (cm >= SIAGA_3_THRESHOLD_CM) & (cm < SIAGA_2_THRESHOLD_CM),
        cm < SIAGA_3_THRESHOLD_CM,
    ]
    return np.select(conditions, [1, 2, 3, 4], default=4)
