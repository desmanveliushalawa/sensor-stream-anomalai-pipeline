"""
Modul Feature Engineering untuk Ekstraksi Fitur Fisika Sensor Industri.
Digunakan secara konsisten baik saat training model maupun saat streaming inference.
"""

import numpy as np
import pandas as pd


def compute_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung fitur-fitur turunan berdasarkan prinsip fisika mesin:
    1. temp_difference (Delta T): Selisih suhu proses terhadap suhu udara.
       - Kunci utama deteksi Heat Dissipation Failure (HDF).
    2. mechanical_power (Watt): Daya mekanis dari torsi dan kecepatan RPM.
       - Rumus: Power = Torsi * (RPM * 2 * pi / 60)
       - Kunci deteksi Power Failure (PWF) dan Overstrain (OSF).
    3. tool_strain: Indikasi beban keausan (Tool wear * Torque).
    """
    df = df.copy()

    # Deteksi format nama kolom (apakah format dataset UCI asli atau snake_case database)
    air_temp_col = "Air temperature [K]" if "Air temperature [K]" in df.columns else "air_temperature"
    proc_temp_col = "Process temperature [K]" if "Process temperature [K]" in df.columns else "process_temperature"
    speed_col = "Rotational speed [rpm]" if "Rotational speed [rpm]" in df.columns else "rotational_speed"
    torque_col = "Torque [Nm]" if "Torque [Nm]" in df.columns else "torque"
    wear_col = "Tool wear [min]" if "Tool wear [min]" in df.columns else "tool_wear"

    # 1. Delta Suhu (Kelvin)
    df["temp_difference"] = df[proc_temp_col] - df[air_temp_col]

    # 2. Estimasi Daya Mekanis (Watt)
    # Kecepatan sudut: Omega (rad/s) = RPM * 2 * pi / 60
    omega = df[speed_col] * (2 * np.pi / 60.0)
    df["mechanical_power"] = df[torque_col] * omega

    # 3. Beban Keausan Alat (Tool Wear x Torsi)
    df["tool_strain"] = df[wear_col] * df[torque_col]

    return df


def prepare_feature_vector(row_dict: dict) -> pd.DataFrame:
    """
    Mengubah single payload dictionary dari sensor telemetri 
    menjadi DataFrame 1-baris dengan fitur lengkap siap inferensi ML.
    """
    df = pd.DataFrame([row_dict])
    df = compute_physics_features(df)
    return df
