"""
Pembentukan Target Klasifikasi Future Volatility Spike 5 Menit (Y_t,5^vol).
Threshold Q_0.95^train dihitung EKSKLUSIF pada himpunan latih untuk mencegah kebocoran.
"""

import numpy as np
import pandas as pd

from src.config import VOL_HORIZON_MINUTES


def compute_future_rvar_5m(df: pd.DataFrame, horizon: int = VOL_HORIZON_MINUTES) -> pd.Series:
    """
    Menghitung Realized Variance masa depan RVAR_{t,h} = sum_{i=1..h} r_{t+i}^2.
    Catatan: baris akhir sebanyak `horizon` bernilai NaN dan wajib di-dropna sebelum latih/uji.
    """
    r2 = df["rvar_1m"] if "rvar_1m" in df.columns else (np.log(df["close"] / df["close"].shift(1)).fillna(0.0) ** 2)
    future_sum = sum(r2.shift(-i) for i in range(1, horizon + 1))
    return future_sum


def fit_spike_threshold(train_future_rvar: pd.Series, quantile: float = 0.95) -> float:
    """Menentukan ambang lonjakan volatilitas hanya dari target train (anti-leakage)."""
    clean = train_future_rvar.dropna().values
    if len(clean) == 0:
        raise ValueError("Series target train kosong untuk menghitung threshold.")
    return float(np.quantile(clean, quantile))


def label_volatility_spike(future_rvar: pd.Series, threshold: float) -> pd.Series:
    """Melabeli kejadian lonjakan volatilitas masa depan berdasarkan ambang Q_0.95^train."""
    return (future_rvar > threshold).astype("int64")
