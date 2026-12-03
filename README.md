# Sistem Peringatan Dini Pintu Air Manggarai (DAS Ciliwung)

**Automasi Pipeline Streaming & Peramalan Multi-Step Muka Air Menggunakan LightGBM dan Explainable AI**

[![Python Version](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Algorithm-LightGBM%20GBDT-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![XAI](https://img.shields.io/badge/Explainability-TreeSHAP-orange.svg)](https://shap.readthedocs.io/)
[![Backend](https://img.shields.io/badge/Framework-FastAPI%20%7C%20WebSocket-009688.svg)](https://fastapi.tiangolo.com/)
[![Database](https://img.shields.io/badge/Database-SQLite%20via%20SQLAlchemy-003B57.svg)](https://www.sqlalchemy.org/)
[![Tests](https://img.shields.io/badge/Tests-Pytest%20Verified-success.svg)](tests/test_pipeline.py)

---

## Ringkasan Proyek

Proyek ini membangun prototipe sistem peringatan dini banjir *real-time* untuk **Pintu Air Manggarai** menggunakan pendekatan pembelajaran mesin terintegrasi *streaming*. Data memanfaatkan simulasi hidrograf kontinu terkalibrasi sepanjang **4.344 jam (181 hari, 1 Jan--30 Jun 2024)** yang merepresentasikan tiga pos pantau strategis Daerah Aliran Sungai (DAS) Ciliwung:

1. **Pos Hulu:** Bendung Katulampa (Bogor), aliran dasar sekitar `35 cm` dengan 12 episode hujan lebat hulu.
2. **Pos Tengah:** Pos Pantau Depok (Jembatan Panus), jeda rambat `3 jam` dari Katulampa.
3. **Pos Hilir:** Pintu Air Manggarai (Jakarta Pusat), jeda rambat `4 jam` dari Depok (`7 jam` kumulatif dari Katulampa) dan pengendali Kanal Banjir Barat.

Setiap siklus streaming (`2 detik`), pipeline mengekstrak **31 fitur spatio-temporal** dari buffer historis, meramal tinggi muka air Manggarai untuk horizon **$t+1$, $t+3$, dan $t+6$ jam ke depan** menggunakan tiga model **LightGBM** terpisah (*Direct Multi-Step*), menghitung faktor pemicu dominan secara langsung via **TreeSHAP native** (`pred_contrib=True`), menyimpan telemetri serta log peringatan ke **SQLite**, lalu menyiarkannya ke dashboard web melalui **FastAPI WebSocket**.

---

## Tim Penyusun

**Program Studi Sains Data, Fakultas Sains, Institut Teknologi Sumatera (ITERA) -- 2026**

| Nama Anggota | NIM | Peran | Fokus Tanggung Jawab |
| :--- | :---: | :--- | :--- |
| **Desman Velius Halawa** | `123450114` | Lead / ML Engineer | Arsitektur pipeline, pemodelan LightGBM, FastAPI/WebSocket, dan pengujian otomatis |
| **Vania Claresta** | `123450029` | Data Engineering & EDA | Akuisisi/simulasi data, imputasi deret waktu, validasi CCF, dan skema basis data |
| **Zahra Putri Salsabilla** | `123450026` | UI & Dokumentasi | Visualisasi evaluasi, antarmuka dashboard minimalis, dan penyusunan laporan |

---

## Arsitektur Pipeline

```mermaid
flowchart LR
    subgraph Data ["1. Data Acquisition & Cleaning"]
        K["Katulampa (Hulu)"] --> RAW["Raw Timeseries (4.344 Jam)"]
        D["Depok (Tengah)"] --> RAW
        M["Manggarai (Hilir)"] --> RAW
        RAW --> IMP["Interpolasi Waktu & CCF Posisional"]
    end

    subgraph FeaturePipeline ["2. Spatio-Temporal Feature Engine"]
        IMP --> LAG["31 Fitur Tunggal (lag_builder.py)<br/>Lag 1-8h, Rate of Rise, Rolling 6h, Diurnal"]
    end

    subgraph ML ["3. Direct Multi-Step LightGBM & XAI"]
        LAG --> MODEL["LightGBM (.txt)<br/>t+1, t+3, t+6 Jam"]
        MODEL --> SHAP["TreeSHAP (pred_contrib=True)"]
    end

    subgraph Storage ["4. SQLite Persistence"]
        MODEL --> DB[("SQLite DB<br/>telemetry.db")]
    end

    subgraph Interface ["5. Streaming & Dashboard"]
        MODEL --> WS["FastAPI WebSocket (/ws & /health)"]
        WS --> UI["Dashboard Minimalis<br/>(Mode Terang/Gelap & Chart.js)"]
    end
```

---

## Hasil Evaluasi Ilmiah & Benchmark Model

Validasi dilakukan secara kronologis bebas kebocoran data (*train-pool* 80% awal = `3.464` baris yang dipecah menjadi `2.944` *sub-train* dan `520` irisan validasi *tuning/early stopping*, serta *Hold-Out Test* 20% akhir = `866` baris), dilengkapi **5-Fold Expanding Window `TimeSeriesSplit`** pada seluruh `4.330` baris bersih fitur.

### 1. Kinerja Final LightGBM Multi-Step (`results/metrics_summary.json`)

| Horizon | Best Iter (`LR` / `Depth` / `Leaves`) | Test MAE | Test RMSE | Test $R^2$ | Test Macro-F1 | CV MAE | CV RMSE | CV $R^2$ | CV Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$t+1$ Jam** | `177` (`0.05` / `4` / `15`) | 4,13 cm | 5,28 cm | 0,9398 | 1,0000 | 4,53 cm | 6,24 cm | 0,9518 | 0,8347 |
| **$t+3$ Jam** | `134` (`0.05` / `4` / `31`) | 4,17 cm | 5,30 cm | 0,9394 | 1,0000 | 4,55 cm | 6,26 cm | 0,9510 | 0,8357 |
| **$t+6$ Jam** | `116` (`0.05` / `6` / `15`) | 5,41 cm | 6,77 cm | 0,9014 | 1,0000 | 5,88 cm | 7,92 cm | 0,9207 | 0,8530 |

*Catatan interpretasi:* Skor `Test Macro-F1 = 1,0000` terjadi karena puncak tertinggi pada irisan *Hold-Out Test* mencapai `784,0 cm` (hanya kelas Normal dan Siaga 3 Waspada, tanpa Siaga 2). Saat diuji lintas seluruh musim pada 5-Fold CV yang mencakup puncak awal `855,0 cm` (Siaga 2), rerata `CV Macro-F1` tetap berada di `0,8347--0,8530` (di atas target proyek `>= 0,80`).

### 2. Perbandingan Model Pembanding pada Hold-Out Horizon $+6$ Jam (`results/baseline_comparison.json`)

| Algoritma | MAE (cm) | RMSE (cm) | $R^2$ | Macro-F1 | Catatan Teknis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Persistence Baseline** ($\hat{y}_{t+6}=y_t$) | 19,85 | 25,48 | -0,3971 | 0,5679 | Gagal menangkap gelombang kiriman hulu |
| **Random Forest** (`n_estimators=100, max_depth=10`) | 5,61 | 7,09 | 0,8919 | 0,9664 | Mengalami sedikit pergeseran kelas di batas siaga |
| **Ridge Regression** (`alpha=1.0` + `StandardScaler`) | 5,35 | 6,66 | 0,9046 | 1,0000 | Unggul tipis karena simulator pembangkit berpola linier |
| **LightGBM (Tuned)** | **5,41** | **6,77** | **0,9014** | **1,0000** | Menurunkan galat 72,7% vs Persistence & siap untuk interaksi non-linier nyata |

### 3. Temuan Tambahan & Performa Operasional

* **Korelasi Silang (CCF Posisional):** Puncak rambat gelombang Katulampa $\to$ Depok pada **Lag +3 jam ($R = 0,9663$)**, Depok $\to$ Manggarai pada **Lag +4 jam ($R = 0,9455$)**, dan Katulampa $\to$ Manggarai pada **Lag +7 jam ($R = 0,8851$)**.
* **Interpretabilitas TreeSHAP:** Pada kondisi normal (97,74% waktu), variasi dijelaskan siklus diurnal (`hour_cos`, `hour_sin`); saat banjir kiriman tiba, `katulampa_lag_1h` (dorongan $> +50\text{ cm}$) dan `katulampa_cm` (sekitar $+30\text{ cm}$) mendominasi prediksi $t+6$ jam.
* **Latensi Sistem & Pengujian:** Benchmark 100 iterasi inferensi 3 horizon beserta `pred_contrib=True` di CPU mencatat rata-rata **9,39 ms per sampel** (`< 50 ms`), dengan **6/6 kasus uji `pytest` lulus**.

---

## Struktur Repositori

```text
Project PSD/
├── catatan/
│   ├── road_map.md                         # Peta langkah pengerjaan proyek
│   └── spesifikasi_kebutuhan.md            # Dokumen kebutuhan fungsional & target metrik (SRS)
├── data/
│   ├── raw/ciliwung_water_levels_raw.csv   # Data mentah simulasi hidrograf (4.344 jam)
│   └── processed/ciliwung_clean.csv        # Data bersih pasca-interpolasi linier waktu
├── notebooks/
│   └── 01_eda_hydrology.ipynb              # Eksplorasi statistik, distribusi siaga, & grafik CCF
├── paper/
│   ├── laporan_proyek_sains_data.pdf       # Laporan resmi lengkap terkompilasi (35 halaman)
│   ├── laporan_proyek_sains_data.tex       # Sumber LaTeX laporan proyek
│   ├── laporan_proyek_sains_data.md        # Naskah Markdown laporan proyek
│   └── draft_naskah_jurnal.md              # Draf naskah publikasi ilmiah (IMRAD)
├── results/
│   ├── figures/                            # Grafik evaluasi multi-step & beeswarm TreeSHAP
│   ├── models/                             # Booster teks native LightGBM (.txt) & feature_columns.json
│   ├── baseline_comparison.json            # Skor komparatif Persistence, Ridge, RF, & LightGBM
│   ├── metrics_summary.json                # Ringkasan metrik final Hold-Out & 5-Fold CV
│   └── tuning_summary.json                 # Hasil lengkap 8 kombinasi tuning per horizon
├── src/
│   ├── config.py                           # Path terpusat, ambang BPBD DKI, parameter model, & logging
│   ├── data/                               # Pembangkit data hidrograf & pembersihan + CCF posisional
│   ├── database/                           # Skema ORM SQLAlchemy (3 tabel), koneksi SQLite, & inspeksi
│   ├── features/                           # Rekayasa 31 fitur offline/online tunggal (lag_builder.py)
│   ├── models/                             # Tuning, pelatihan multi-step, baseline, CV, & TreeSHAP
│   └── pipeline/                           # TelemetryStreamer (inferensi real-time & persistensi atomik)
├── Template/
│   ├── laporan_proyek_template.pdf         # Template resmi laporan proyek ITERA
│   └── poster_proyek_template.pdf          # Template resmi poster proyek ITERA
├── tests/
│   └── test_pipeline.py                    # 6 skenario unit & integration test (pytest)
├── web/
│   ├── app.py                              # Server FastAPI asinkron (REST API, WebSocket /ws, /health)
│   └── templates/index.html                # Dashboard pemantauan minimalis (Light/Dark + Chart.js)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Panduan Menjalankan Proyek

### 1. Pemasangan Dependensi

Disarankan menggunakan Python 3.12 pada lingkungan virtual (`venv`):

```powershell
pip install -r requirements.txt
```

### 2. Reproduksi Data, Model, & Visualisasi

Jalankan berurutan dari direktori utama proyek untuk membangkitkan ulang data, melakukan pembersihan, menyetel model, mengevaluasi baseline/CV, dan menyimpan grafik:

```powershell
python -m src.data.fetch_ciliwung_data
python -m src.data.clean_data
python -m src.models.train_lightgbm
```

### 3. Inisialisasi & Inspeksi Database SQLite

```powershell
python -m src.database.connection
python -m src.database.inspect_db
```

### 4. Menjalankan Pengujian Otomatis (`pytest`)

```powershell
python -m pytest -v
```

### 5. Menjalankan Dashboard Pemantauan Live

```powershell
python -m uvicorn web.app:app --reload --port 8080
```

Buka **`http://localhost:8080`** di peramban untuk memantau elevasi aktual, faktor pemicu TreeSHAP, proyeksi $+1/+3/+6$ jam, serta grafik bergerak Chart.js. Antarmuka mendukung kontrol aliran **Jeda / Lanjut**, langkah manual **+1 Jam**, dan pengalih tema **Mode Gelap / Mode Terang**.

**Endpoint API & WebSocket Utama:**
* `GET /`: Halaman dashboard pemantauan.
* `GET /health`: Status kesiapan 3 model `.txt`, konektivitas SQLite, status streaming, dan jumlah klien WebSocket aktif.
* `GET /api/latest`: Menjalankan satu langkah inferensi dan mengembalikan JSON hasil prediksi beserta atribusi TreeSHAP.
* `GET /api/history?limit=40`: Mengambil riwayat terbaru dari tabel `water_level_telemetry`.
* `POST /api/stream/toggle` & `POST /api/stream/step`: Menjeda/melanjutkan stream 2 detik atau memicu 1 langkah maju.
* `WS /ws`: Kanal WebSocket *real-time* yang mendorong payload tiap 2 detik dan menerima perintah teks `"step"`.

---

## Laporan Resmi & Dokumentasi Akademik

* **Laporan Proyek Sains Data (PDF Final, 35 Halaman):** [paper/laporan_proyek_sains_data.pdf](paper/laporan_proyek_sains_data.pdf)
* **Sumber LaTeX Laporan:** [paper/laporan_proyek_sains_data.tex](paper/laporan_proyek_sains_data.tex)
* **Draf Naskah Jurnal (IMRAD):** [paper/draft_naskah_jurnal.md](paper/draft_naskah_jurnal.md)
* **Spesifikasi Kebutuhan Sistem (SRS):** [catatan/spesifikasi_kebutuhan.md](catatan/spesifikasi_kebutuhan.md)
