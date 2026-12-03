"""
Modul Kontrak Fitur Tunggal (microstructure_features.py, versi de_vol_v1.0.0).
Menjamin kesetaraan numerik antara pelatihan offline dan inferensi micro-batch 1 menit.
Seluruh fitur murni kausal (hanya memakai candle tertutup <= t; fitur cross-asset
opsional dibatasi hingga t-1 agar aman saat pemrosesan sinkron).
"""

import numpy as np
import pandas as pd

from src.config import EPSILON, FEATURE_VERSION

MINIMUM_HISTORY_BARS = 35  # Membutuhkan >= 30 bar untuk rolling 30m + log return awal


def get_feature_columns() -> list[str]:
    """Daftar tetap urutan kolom fitur v1.0.0 untuk menjamin schema & column-order equality."""
    return [
        "log_rvar_1m",
        "rvar_lag_1m",
        "rvar_lag_2m",
        "rvar_lag_5m",
        "rvar_roll_mean_5m",
        "rvar_roll_max_5m",
        "rvar_roll_mean_15m",
        "rvar_roll_mean_30m",
        "parkinson_var_1m",
        "volume_ratio_30m",
        "log_volume",
        "trade_count",
        "avg_trade_size",
        "tfi_1m",
        "abs_tfi_1m",
        "tfi_roll_mean_5m",
        "vwap_spread_bps",
        "hour_sin",
        "hour_cos",
        "eth_rvar_lag1",
        "sol_rvar_lag1",
    ]


def build_features(
    closed_bars: pd.DataFrame,
    as_of_timestamp: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Menghitung matriks fitur kausal dari DataFrame candle 1-menit UTC tertutup.
    Jika ``as_of_timestamp`` diberikan, hanya bar dengan ``open_time_utc <= as_of_timestamp``
    yang diproses sehingga bebas kebocoran masa depan secara konstruktif.
    """
    df = closed_bars.copy()
    df["open_time_utc"] = pd.to_datetime(df["open_time_utc"], utc=True)
    if as_of_timestamp is not None:
        cutoff = pd.Timestamp(as_of_timestamp)
        if cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize("UTC")
        df = df[df["open_time_utc"] <= cutoff]

    df = df.sort_values("open_time_utc").reset_index(drop=True)

    # Return dan Realized Variance per menit
    log_ret = np.log(df["close"] / df["close"].shift(1)).fillna(0.0)
    rvar_1m = log_ret**2
    df["log_rvar_1m"] = np.log(EPSILON + rvar_1m)
    df["rvar_lag_1m"] = rvar_1m.shift(1)
    df["rvar_lag_2m"] = rvar_1m.shift(2)
    df["rvar_lag_5m"] = rvar_1m.shift(5)
    df["rvar_roll_mean_5m"] = rvar_1m.rolling(5, min_periods=5).mean()
    df["rvar_roll_max_5m"] = rvar_1m.rolling(5, min_periods=5).max()
    df["rvar_roll_mean_15m"] = rvar_1m.rolling(15, min_periods=15).mean()
    df["rvar_roll_mean_30m"] = rvar_1m.rolling(30, min_periods=30).mean()

    # Parkinson range variance 1m
    hl_ratio = np.log(np.maximum(df["high"], EPSILON) / np.maximum(df["low"], EPSILON))
    df["parkinson_var_1m"] = (hl_ratio**2) / (4.0 * np.log(2.0))

    # Aktivitas Volume, Trade Intensity, dan Taker Buy-Sell Imbalance (Opsi A)
    vol_med_30 = df["volume"].rolling(30, min_periods=30).median()
    df["volume_ratio_30m"] = df["volume"] / (vol_med_30 + EPSILON)
    df["log_volume"] = np.log1p(np.maximum(df["volume"], 0.0))
    df["avg_trade_size"] = df["volume"] / np.maximum(df["trade_count"].astype(float), 1.0)

    if "tfi" in df.columns:
        tfi = df["tfi"]
    else:
        sell_v = np.maximum(df["volume"] - df["taker_buy_base"], 0.0)
        tfi = (df["taker_buy_base"] - sell_v) / (df["volume"] + EPSILON)
    df["tfi_1m"] = tfi
    df["abs_tfi_1m"] = np.abs(tfi)
    df["tfi_roll_mean_5m"] = tfi.rolling(5, min_periods=5).mean()

    vwap = df["vwap"] if "vwap" in df.columns else df["close"]
    df["vwap_spread_bps"] = ((df["close"] - vwap) / np.maximum(vwap, EPSILON)) * 10000.0

    # Siklus waktu UTC (sesi pasar Asia / Eropa / AS)
    hour_frac = df["open_time_utc"].dt.hour + df["open_time_utc"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0)

    # Sinyal lintas aset hanya sampai t-1 agar kausal & aman dari candle belum final
    df["eth_rvar_lag1"] = df["eth_rvar_1m"].shift(1).fillna(0.0) if "eth_rvar_1m" in df.columns else 0.0
    df["sol_rvar_lag1"] = df["sol_rvar_1m"].shift(1).fillna(0.0) if "sol_rvar_1m" in df.columns else 0.0

    df["feature_version"] = FEATURE_VERSION
    return df


def extract_online_feature_vector(
    recent_closed_bars: pd.DataFrame,
    as_of_timestamp: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Mengekstrak tepat 1 vektor fitur siap-inferensi untuk candle tertutup terakhir."""
    if len(recent_closed_bars) < MINIMUM_HISTORY_BARS:
        raise ValueError(
            f"Diperlukan minimal {MINIMUM_HISTORY_BARS} candle tertutup untuk kalkulasi fitur rolling."
        )
    feat_df = build_features(recent_closed_bars, as_of_timestamp=as_of_timestamp)
    cols = get_feature_columns()
    row = feat_df.iloc[[-1]][cols]
    if row.isna().any().any():
        raise ValueError("Vektor fitur daring masih mengandung NaN pada baris terakhir.")
    return row
