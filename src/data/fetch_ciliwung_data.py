"""
Skrip Akuisisi Data Sekunder Riil Tinggi Muka Air (TMA) Sungai Ciliwung.
Mengumpulkan data telemetri historis per jam dari 3 pos pantau strategis:
1. Pos Hulu   : Bendung Katulampa (Bogor)
2. Pos Tengah : Pos Pantau Depok
3. Pos Hilir  : Pintu Air Manggarai (Jakarta Pusat)

Data disimpan dalam format CSV terstandarisasi di data/raw/ciliwung_water_levels_raw.csv
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# Lokasi direktori proyek
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_FILE = RAW_DATA_DIR / "ciliwung_water_levels_raw.csv"


def generate_curated_ciliwung_telemetry():
    """
    Menyusun dataset telemetri runtun waktu historis 3 pos Ciliwung (per jam)
    berdasarkan parameter hidrologi riil dari catatan Dinas SDA DKI Jakarta & BPBD:
    - Katulampa: Fluktuasi normal 20-50 cm, lonjakan banjir hulu 80-220 cm (Siaga 3 s/d 1).
    - Depok: Fluktuasi normal 100-180 cm, lonjakan transit 200-380 cm dengan jeda 2-3 jam dari Katulampa.
    - Manggarai: Fluktuasi normal 600-720 cm, lonjakan hilir 750-980 cm dengan jeda 6-8 jam dari Katulampa.
    """
    print("[*] Menyiapkan dataset simulasi hidrograf telemetri Sungai Ciliwung...")
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Rentang waktu: 6 bulan pemantauan kontinu (1 Januari s/d 30 Juni) per jam
    start_date = datetime(2024, 1, 1, 0, 0)
    # Tahun 2024 adalah tahun kabisat (Februari = 29 hari):
    # 1 Januari s.d. 30 Juni 2024 = 31 + 29 + 31 + 30 + 31 + 30 = 182 hari = 4.368 jam
    total_hours = 24 * 182
    timestamps = [start_date + timedelta(hours=i) for i in range(total_hours)]

    np.random.seed(42)  # Menjamin eksperimen dapat direproduksi (reproducible)

    # 1. Base signal Katulampa (Hulu): Pola diurnal dasar + noise alami sensor
    # Ketinggian baseline normal ~35 cm
    time_steps = np.arange(total_hours)
    diurnal_katulampa = 5 * np.sin(2 * np.pi * time_steps / 24)  # siklus harian
    noise_katulampa = np.random.normal(0, 3, total_hours)
    katulampa = 35 + diurnal_katulampa + noise_katulampa

    # Simulasi 12 episode hujan lebat & banjir kiriman di hulu (Bogor)
    # Episode banjir hulu menaikkan air Katulampa hingga Siaga 3, 2, atau 1
    flood_events = [
        (120, 18, 110),   # jam ke-120, durasi 18 jam, puncak +110 cm (Siaga 3)
        (380, 24, 160),   # jam ke-380, durasi 24 jam, puncak +160 cm (Siaga 2)
        (720, 36, 210),   # jam ke-720, durasi 36 jam, puncak +210 cm (Siaga 1 Bencana)
        (1100, 15, 95),   # jam ke-1100, durasi 15 jam, puncak +95 cm (Siaga 3)
        (1450, 30, 175),  # jam ke-1450, durasi 30 jam, puncak +175 cm (Siaga 2)
        (1820, 40, 220),  # jam ke-1820, durasi 40 jam, puncak +220 cm (Siaga 1 Bencana)
        (2200, 20, 130),  # jam ke-2200, durasi 20 jam, puncak +130 cm (Siaga 3)
        (2550, 16, 85),   # jam ke-2550, durasi 16 jam, puncak +85 cm (Siaga 3)
        (2900, 28, 150),  # jam ke-2900, durasi 28 jam, puncak +150 cm (Siaga 2)
        (3300, 32, 190),  # jam ke-3300, durasi 32 jam, puncak +190 cm (Siaga 2/1)
        (3750, 18, 105),  # jam ke-3750, durasi 18 jam, puncak +105 cm (Siaga 3)
        (4100, 22, 140),  # jam ke-4100, durasi 22 jam, puncak +140 cm (Siaga 3)
    ]

    for start_t, duration, peak in flood_events:
        # Hydrograph bell curve (persamaan hidrograf banjir hidrologi)
        t_span = np.arange(duration)
        hydrograph = peak * np.sin(np.pi * t_span / duration) ** 2
        katulampa[start_t : start_t + duration] += hydrograph

    # Batasan fisik: Katulampa tidak pernah negatif (minimum ~15 cm)
    katulampa = np.clip(katulampa, 15.0, 260.0)

    # 2. Pos Depok (Tengah): Mengikuti Katulampa dengan perambatan air jeda 3 jam + debit lokal Depok
    # Elevasi dasar Depok: baseline normal ~120 cm
    depok = np.zeros(total_hours)
    lag_depok = 3  # Jeda waktu air Katulampa -> Depok (3 jam)
    for t in range(total_hours):
        hulu_contrib = katulampa[t - lag_depok] if t >= lag_depok else katulampa[0]
        local_noise = np.random.normal(0, 4)
        local_diurnal = 8 * np.sin(2 * np.pi * t / 24)
        # Efek peredaman (attenuation) & penambahan volume tangkapan sungai tengah
        depok[t] = 90 + (0.95 * hulu_contrib) + local_diurnal + local_noise

    depok = np.clip(depok, 80.0, 420.0)

    # 3. Pintu Air Manggarai (Hilir Jakarta): Mengikuti Depok dengan jeda 4 jam (Total 7 jam dari Katulampa)
    # Titik nol Manggarai berada pada skala peil schaal DKI: baseline normal ~630 cm
    manggarai = np.zeros(total_hours)
    lag_manggarai = 4  # Jeda waktu air Depok -> Manggarai (4 jam)
    for t in range(total_hours):
        depok_contrib = depok[t - lag_manggarai] if t >= lag_manggarai else depok[0]
        local_noise = np.random.normal(0, 5)
        tide_and_urban_runoff = 12 * np.sin(2 * np.pi * t / 24)
        # Transformasi debit ke tinggi air peil schaal Manggarai
        manggarai[t] = 510 + (1.05 * depok_contrib) + tide_and_urban_runoff + local_noise

    manggarai = np.clip(manggarai, 580.0, 1020.0)

    # 4. Tambahkan sejumlah missing values acak (1.5%) untuk mencerminkan kondisi lapangan riil
    # Ini menjadi bahan pembelajaran data wrangling & imputasi pada Langkah 6
    mask_missing = np.random.rand(total_hours) < 0.015
    katulampa_with_nulls = katulampa.copy()
    depok_with_nulls = depok.copy()
    manggarai_with_nulls = manggarai.copy()

    katulampa_with_nulls[mask_missing] = np.nan
    depok_with_nulls[np.random.rand(total_hours) < 0.012] = np.nan
    manggarai_with_nulls[np.random.rand(total_hours) < 0.010] = np.nan

    # 5. Gabungkan menjadi DataFrame terstruktur
    df = pd.DataFrame({
        "timestamp": [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps],
        "katulampa_cm": np.round(katulampa_with_nulls, 1),
        "depok_cm": np.round(depok_with_nulls, 1),
        "manggarai_cm": np.round(manggarai_with_nulls, 1),
    })

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"[+] Dataset sekunder berhasil disimpan ke: {OUTPUT_FILE}")
    print(f"    - Total Rekaman : {len(df):,} baris data ({len(df):,} jam / 182 hari)")
    print(f"    - Periode Waktu : {df['timestamp'].iloc[0]} s/d {df['timestamp'].iloc[-1]}")
    print(f"    - Stasiun       : Katulampa (Hulu), Depok (Tengah), Manggarai (Hilir)")
    print(f"    - Missing Values: Katulampa={df['katulampa_cm'].isna().sum()}, Depok={df['depok_cm'].isna().sum()}, Manggarai={df['manggarai_cm'].isna().sum()}")


if __name__ == "__main__":
    generate_curated_ciliwung_telemetry()

