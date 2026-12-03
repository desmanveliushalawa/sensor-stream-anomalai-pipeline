"""
Modul Feature Engineering Spatio-Temporal Lag & Hidrologi Ciliwung.
Menghasilkan matriks fitur berbasis jeda waktu rambat air (Katulampa, Depok, Manggarai),
laju perubahan ketinggian (rate of rise), serta statistik rolling window.
Mendukung eksekusi offline (training batch) dan streaming inference online (1 record).
"""

import numpy as np
import pandas as pd


def build_spatio_temporal_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """
    Membangun fitur lag dan fitur turunan hidrologi dari DataFrame runtun waktu.
    Jika is_training=True, menghasilkan kolom target_mgg_t1, target_mgg_t3, target_mgg_t6.
    """
    df = df.copy()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)

    # 1. Fitur Lag Spatio-Temporal (Jeda Waktu Rambat Air)
    # Katulampa (Hulu): lag 1 s/d 8 jam
    for lag in [1, 2, 3, 4, 5, 6, 7, 8]:
        df[f"katulampa_lag_{lag}h"] = df["katulampa_cm"].shift(lag)

    # Depok (Tengah): lag 1 s/d 5 jam
    for lag in [1, 2, 3, 4, 5]:
        df[f"depok_lag_{lag}h"] = df["depok_cm"].shift(lag)

    # Manggarai (Hilir - Autoregressive): lag 1 s/d 3 jam
    for lag in [1, 2, 3]:
        df[f"manggarai_lag_{lag}h"] = df["manggarai_cm"].shift(lag)

    # 2. Fitur Laju Kenaikan Air (Rate of Rise / Delta H)
    df["katulampa_diff_1h"] = df["katulampa_cm"] - df["katulampa_lag_1h"]
    df["depok_diff_1h"] = df["depok_cm"] - df["depok_lag_1h"]
    df["manggarai_diff_1h"] = df["manggarai_cm"] - df["manggarai_lag_1h"]

    df["katulampa_diff_3h"] = df["katulampa_cm"] - df["katulampa_lag_3h"]
    df["depok_diff_3h"] = df["depok_cm"] - df["depok_lag_3h"]

    # 3. Fitur Statistik Bergerak (Rolling Window)
    df["katulampa_roll_mean_6h"] = df["katulampa_cm"].rolling(window=6).mean()
    df["katulampa_roll_max_6h"] = df["katulampa_cm"].rolling(window=6).max()
    df["depok_roll_mean_6h"] = df["depok_cm"].rolling(window=6).mean()
    df["depok_roll_max_6h"] = df["depok_cm"].rolling(window=6).max()
    df["manggarai_roll_mean_6h"] = df["manggarai_cm"].rolling(window=6).mean()

    # 4. Fitur Waktu Kalender / Siklus Diurnal
    if "timestamp" in df.columns:
        df["hour_sin"] = np.sin(2 * np.pi * df["timestamp"].dt.hour / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["timestamp"].dt.hour / 24.0)

    # 5. Kolom Target Masa Depan (Hanya saat proses Training)
    if is_training:
        df["target_mgg_t1"] = df["manggarai_cm"].shift(-1)
        df["target_mgg_t3"] = df["manggarai_cm"].shift(-3)
        df["target_mgg_t6"] = df["manggarai_cm"].shift(-6)
        # Hapus baris NaN di awal (akibat lag) dan di akhir (akibat shift target)
        df = df.dropna().reset_index(drop=True)

    return df


def get_feature_columns() -> list:
    """
    Mengembalikan daftar nama kolom fitur input yang digunakan model LightGBM.
    """
    features = [
        "katulampa_cm",
        "depok_cm",
        "manggarai_cm",
        # Katulampa lags
        "katulampa_lag_1h", "katulampa_lag_2h", "katulampa_lag_3h", "katulampa_lag_4h",
        "katulampa_lag_5h", "katulampa_lag_6h", "katulampa_lag_7h", "katulampa_lag_8h",
        # Depok lags
        "depok_lag_1h", "depok_lag_2h", "depok_lag_3h", "depok_lag_4h", "depok_lag_5h",
        # Manggarai lags
        "manggarai_lag_1h", "manggarai_lag_2h", "manggarai_lag_3h",
        # Rate of rise
        "katulampa_diff_1h", "depok_diff_1h", "manggarai_diff_1h",
        "katulampa_diff_3h", "depok_diff_3h",
        # Rolling stats
        "katulampa_roll_mean_6h", "katulampa_roll_max_6h",
        "depok_roll_mean_6h", "depok_roll_max_6h",
        "manggarai_roll_mean_6h",
        # Diurnal
        "hour_sin", "hour_cos",
    ]
    return features


def extract_online_feature_vector(recent_buffer_df: pd.DataFrame) -> pd.DataFrame:
    """
    Mengekstrak 1 baris vektor fitur siap-inferensi dari buffer telemetri terakhir (minimal 10 baris).
    Digunakan secara real-time pada pipeline streaming FastAPI / WebSocket.
    """
    if len(recent_buffer_df) < 9:
        raise ValueError("Buffer minimal 9 baris data historis diperlukan untuk kalkulasi lag.")

    df_feat = build_spatio_temporal_features(recent_buffer_df, is_training=False)
    feature_cols = get_feature_columns()
    latest_row = df_feat.iloc[[-1]][feature_cols]
    return latest_row

