"""
Modul Pembersihan Data & Ekstraksi Awal.
Melakukan interpolasi linier deret waktu untuk menangani missing values pada sensor,
menghitung korelasi silang (CCF) secara posisional, memetakan status siaga BPBD,
dan menyimpan data bersih ke data/processed/ciliwung_clean.csv.
"""

import numpy as np
import pandas as pd

from src.config import (
    PROCESSED_DATA_FILE,
    RAW_DATA_FILE,
    get_logger,
    map_alert_status_array,
)

logger = get_logger(__name__)


def compute_cross_correlation(
    series_x: pd.Series, series_y: pd.Series, max_lag: int = 15
) -> tuple[np.ndarray, np.ndarray]:
    """
    Menghitung Cross-Correlation Function (CCF) antara series_x(t - lag) dan series_y(t).
    Menggunakan .shift(lag) agar korelasi dihitung berbasis pergeseran waktu posisional,
    bukan penyelarasan indeks bawaan Pandas.
    """
    lags = np.arange(0, max_lag + 1)
    correlations = np.array([series_x.shift(lag).corr(series_y) for lag in lags], dtype=float)
    return lags, correlations


def find_peak_lag(series_x: pd.Series, series_y: pd.Series, max_lag: int = 15) -> tuple[int, float]:
    """Mengembalikan (lag_puncak, nilai_korelasi_R) dari CCF."""
    lags, corrs = compute_cross_correlation(series_x, series_y, max_lag=max_lag)
    peak_idx = int(np.nanargmax(corrs))
    return int(lags[peak_idx]), float(corrs[peak_idx])


def clean_and_impute_ciliwung_data() -> pd.DataFrame | None:
    """Membersihkan data mentah Ciliwung, menghitung CCF, dan menyimpan hasil ke CSV bersih."""
    if not RAW_DATA_FILE.exists():
        logger.error("File data mentah tidak ditemukan di: %s", RAW_DATA_FILE)
        return None

    df_raw = pd.read_csv(RAW_DATA_FILE, parse_dates=["timestamp"])
    null_counts = df_raw[["katulampa_cm", "depok_cm", "manggarai_cm"]].isna().sum().to_dict()
    logger.info("Memuat data mentah (%s baris). Missing values awal: %s", f"{len(df_raw):,}", null_counts)

    # 1. Imputasi kausal berbasis forward-fill (nol lookahead masa depan)
    df_clean = df_raw.copy().set_index("timestamp")
    # Imputasi kausal: hanya gunakan observasi masa lalu (ffill) agar nol kebocoran
    # informasi masa depan; bfill() hanya berlaku bila indeks awal (t=0) bernilai NaN.
    df_clean = df_clean.ffill().bfill().reset_index()
    logger.info("Imputasi kausal (ffill) selesai: %d missing values tersisa.", int(df_clean.isna().sum().sum()))

    # 2. Analisis Korelasi Silang (Cross-Correlation Function - CCF)
    lag_kd, r_kd = find_peak_lag(df_clean["katulampa_cm"], df_clean["depok_cm"], max_lag=12)
    lag_dm, r_dm = find_peak_lag(df_clean["depok_cm"], df_clean["manggarai_cm"], max_lag=12)
    lag_km, r_km = find_peak_lag(df_clean["katulampa_cm"], df_clean["manggarai_cm"], max_lag=16)

    logger.info("CCF Katulampa -> Depok     : Puncak Lag +%d jam (R = %.4f)", lag_kd, r_kd)
    logger.info("CCF Depok     -> Manggarai : Puncak Lag +%d jam (R = %.4f)", lag_dm, r_dm)
    logger.info("CCF Katulampa -> Manggarai : Puncak Lag +%d jam (R = %.4f)", lag_km, r_km)

    # 3. Pemetaan Status Siaga resmi BPBD DKI di Manggarai
    df_clean["status_siaga"] = map_alert_status_array(df_clean["manggarai_cm"])

    # 4. Simpan ke data/processed/
    PROCESSED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(PROCESSED_DATA_FILE, index=False)
    logger.info("Data bersih berhasil disimpan ke: %s", PROCESSED_DATA_FILE)
    return df_clean


if __name__ == "__main__":
    clean_and_impute_ciliwung_data()
