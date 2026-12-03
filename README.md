# 🌊 Sistem Peringatan Dini Pintu Air Manggarai (DAS Ciliwung)
### *Automasi Pipeline Streaming & Peramalan Multi-Step Muka Air Menggunakan LightGBM dan Explainable AI*

[![Python Version](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Algorithm-LightGBM%20GBDT-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![XAI](https://img.shields.io/badge/Explainability-TreeSHAP-orange.svg)](https://shap.readthedocs.io/)
[![Backend](https://img.shields.io/badge/Framework-FastAPI%20%7C%20WebSocket-009688.svg)](https://fastapi.tiangolo.com/)
[![Database](https://img.shields.io/badge/Database-SQLite%20via%20SQLAlchemy-003B57.svg)](https://www.sqlalchemy.org/)
[![Tests](https://img.shields.io/badge/Tests-Pytest%20Verified-success.svg)](tests/test_pipeline.py)

---

## 📌 Ringkasan Proyek

Proyek ini merekayasa sistem **Radar Peringatan Dini Banjir Real-Time** berbasis *Machine Learning* dan arsitektur *streaming telemetri*. Sistem memanfaatkan dataset simulasi hidrograf kontinu 4.344 jam yang dikalibrasi mengikuti parameter hidrologi empiris 3 pos pantau strategis Daerah Aliran Sungai (DAS) Ciliwung:
1. **Pos Hulu**: Bendung Katulampa (Bogor) &bull; *Elevasi ~350m dpl*
2. **Pos Tengah**: Pos Pantau Depok (Jembatan Panus) &bull; *Elevasi ~80m dpl*
3. **Pos Hilir**: Pintu Air Manggarai (Jakarta Pusat) &bull; *Pengendali Kanal Banjir Barat*

Sistem secara otomatis: mengambil aliran telemetri sensor, menghitung perambatan air (*spatio-temporal lag*), meramal ketinggian air Manggarai untuk **$t+1$, $t+3$, dan $t+6$ jam ke depan** menggunakan model **LightGBM**, menghitung atribusi faktor pemicu secara *real-time* dengan **TreeSHAP native** (`pred_contrib=True`), menyimpan data ke database **SQLite**, dan menyiarkannya ke **Modern Live Web Dashboard** via WebSockets secara *zero-refresh*.

---

## 🏗️ Cetak Biru Arsitektur Sistem

```mermaid
flowchart LR
    subgraph Data ["1. Data Acquisition & Cleaning"]
        K["Katulampa (Hulu)"] --> RAW["Raw Timeseries (4,344h)"]
        D["Depok (Tengah)"] --> RAW
        M["Manggarai (Hilir)"] --> RAW
        RAW --> IMP["Time Linear Interpolation & CCF"]
    end

    subgraph FeaturePipeline ["2. Automated Feature Pipeline"]
        IMP --> LAG["Spatio-Temporal Lag Engine<br/>(31 Fitur: Lag 1-8h, Delta H, Rolling, Diurnal)"]
    end

    subgraph ML ["3. LightGBM Multi-Step & XAI"]
        LAG --> MODEL["LightGBM GBDT<br/>(+1h, +3h, +6h)"]
        MODEL --> SHAP["TreeSHAP Attribution"]
    end

    subgraph Storage ["4. Persistence"]
        MODEL --> DB[("SQLite DB<br/>telemetry.db")]
    end

    subgraph Interface ["5. Real-Time Delivery"]
        MODEL --> WS["FastAPI WebSocket & /health"]
        WS --> UI["Industrial Dark Dashboard<br/>(Live Moving Chart & Gauge)"]
    end
```

---

## 📊 Hasil Evaluasi Ilmiah & Benchmark Model

Model dievaluasi menggunakan validasi temporal kronologis (*Hold-Out 80% train-pool / 20% test* dengan *early stopping* pada 15% akhir train-pool) serta **5-Fold Expanding Window TimeSeriesSplit** bebas kebocoran masa depan:

### 1. Kinerja LightGBM Multi-Step (Hold-Out 20% & 5-Fold CV)
| Horizon Proyeksi | Jarak Waktu ($\tau$) | Hold-Out MAE (cm) | Hold-Out RMSE (cm) | Hold-Out $R^2$ | 5-Fold CV MAE (cm) | 5-Fold CV $R^2$ | 5-Fold CV Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model $t+1$** | $+1\text{ Jam}$ | **4.13 cm** | **5.28 cm** | **0.9398** | 4.53 cm | 0.9518 | 0.8347 |
| **Model $t+3$** | $+3\text{ Jam}$ | **4.17 cm** | **5.30 cm** | **0.9394** | 4.55 cm | 0.9510 | 0.8357 |
| **Model $t+6$** | $+6\text{ Jam}$ | **5.41 cm** | **6.77 cm** | **0.9014** | 5.88 cm | 0.9207 | 0.8530 |

### 2. Perbandingan Model Pembanding (*Hold-Out Test Horizon $+6$ Jam*)
| Model | MAE (cm) | RMSE (cm) | Koefisien Determinasi ($R^2$) | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Persistence Baseline** ($\hat{y}_{t+6}=y_t$) | 19.85 | 25.48 | -0.3971 | 0.5679 |
| **Random Forest** (`n_estimators=100`) | 5.61 | 7.09 | 0.8919 | 0.9664 |
| **Ridge Regression** (`alpha=1.0`) | 5.35 | 6.66 | 0.9046 | 1.0000 |
| **LightGBM** (`GBDT`) | **5.41** | **6.77** | **0.9014** | **1.0000** |

* **Pembuktian Korelasi Silang (CCF Posisional):** Puncak waktu rambat gelombang air Katulampa $\to$ Depok pada **Lag +3 jam ($R = 0.9663$)**, Depok $\to$ Manggarai pada **Lag +4 jam ($R = 0.9455$)**, dan Katulampa $\to$ Manggarai pada **Lag +7 jam ($R = 0.8851$)**.
* **Artefak Visual:** Tersimpan di `results/figures/multistep_forecast_evaluation.png` dan `results/figures/shap_summary_t6.png`, serta rincian lengkap di `results/metrics_summary.json` dan `results/baseline_comparison.json`.

---

## 📂 Struktur Repositori

```text
Project PSD/
├── archive/legacy_ai4i2020/      # Arsip proyek awal sebelum pivot ke DAS Ciliwung
├── data/
│   ├── raw/                      # Data mentah 3 pos pantau Ciliwung
│   └── processed/                # Data bersih hasil imputasi linier deret waktu
├── notebooks/
│   └── 01_eda_hydrology.ipynb    # Eksplorasi hidrologi & pembuktian korelasi silang (CCF)
├── src/                          # Source code modular produksi
│   ├── config.py                 # Konfigurasi terpusat, ambang batas BPBD, & logging
│   ├── data/                     # Skrip akuisisi & pembersihan data (CCF posisional)
│   ├── features/                 # Pembangkit fitur spatio-temporal lag (31 fitur)
│   ├── models/                   # Pelatihan LightGBM, benchmark baseline, CV 5-fold, & TreeSHAP
│   ├── database/                 # Skema ORM SQLAlchemy, koneksi SQLite, & inspeksi DB
│   └── pipeline/                 # Engine streaming, inferensi, & TreeSHAP real-time
├── tests/                        # Pengujian otomatis (pytest)
├── web/                          # Aplikasi Web Monitoring Live
│   ├── templates/index.html      # Tampilan Industrial Dark-Mode Dashboard
│   └── app.py                    # Server FastAPI, WebSocket, & /health
├── results/                      # Output riset: grafik evaluasi, model .txt, metrik JSON
├── paper/                        # Draf naskah publikasi ilmiah (format IMRAD)
├── catatan/                      # Dokumen spesifikasi kebutuhan (SRS) & roadmap
├── requirements.txt              # Daftar dependensi resmi
└── README.md                     # Dokumentasi proyek
```

---

## 🚀 Panduan Memulai Cepat (Quickstart)

### 1. Pemasangan Pustaka
```powershell
pip install -r requirements.txt
```

### 2. Inisialisasi & Inspeksi Database SQLite
```powershell
python -m src.database.connection
python -m src.database.inspect_db
```

### 3. Akuisisi, Pembersihan Data, & Pelatihan Model + Benchmark
```powershell
python -m src.data.fetch_ciliwung_data
python -m src.data.clean_data
python -m src.models.train_lightgbm
```

### 4. Menjalankan Pengujian Otomatis (`pytest`)
```powershell
python -m pytest -v
```

### 5. Menjalankan Dashboard Pemantauan Live
Jalankan server FastAPI streaming menggunakan modul Python:
```powershell
python -m uvicorn web.app:app --reload --port 8080
```
Buka peramban (*browser*) Anda di: **`http://localhost:8080`** (dan endpoint monitoring di **`http://localhost:8080/health`**).

---

## 📜 Publikasi Ilmiah
Draf naskah publikasi ilmiah berformat IMRAD tersedia di:  
📄 **[paper/draft_naskah_jurnal.md](paper/draft_naskah_jurnal.md)**
