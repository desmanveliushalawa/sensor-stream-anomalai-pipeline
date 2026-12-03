# Peringatan Dini Banjir DAS Ciliwung: Pipeline Streaming dan Peramalan Multi-Step Muka Air Pintu Air Manggarai

Sistem pemantauan *streaming* ujung ke ujung (*end-to-end*) untuk memproyeksikan tinggi muka air (TMA) Pintu Air Manggarai pada horizon **$t+1$, $t+3$, dan $t+6$ jam** menggunakan **LightGBM** dan **TreeSHAP**, terintegrasi dengan **FastAPI**, **WebSocket**, dan **SQLite**.

> **Catatan Kejujuran Ilmiah (Simulation Testbed):** Seluruh eksperimen utama pada repositori ini dijalankan pada **simulator hidrograf fisik DAS Ciliwung** selama 182 hari tahun kabisat 2024 (1 Januari--30 Juni 2024; 4.368 jam) dengan protokol evaluasi bebas kebocoran (*causal forward-fill*, *target observation masking*, dan *purge gap* 6 jam), serta dilengkapi **uji stres hidrologi non-linear dan kejadian ekstrem Siaga 1 ($>950\text{ cm}$)**.

## Tim Pengembang

Program Studi Sains Data, Fakultas Sains, Institut Teknologi Sumatera (ITERA):
- **Desman Velius Halawa** (`123450114`)
- **Vania Claresta** (`123450029`)
- **Zahra Putri Salsabilla** (`123450026`)

## Arsitektur Sistem

```text
[Simulator Hidrograf 182 Hari (4.368 jam)]
        │
        ▼ (Imputasi Kausal ffill + Pre-whitened CCF)
[Modul Fitur Tunggal: src/features/lag_builder.py (31 Fitur Spatio-Temporal)]
        │
        ├──► [Offline Audit & Pelatihan: train_lightgbm.py + audit_experiments.py]
        │       ├─► Purge gap 6 jam & Masking Target Asli (n=862 hold-out)
        │       ├─► 5-Fold TimeSeriesSplit (gap=6) & Hybrid Ridge+LightGBM
        │       └─► Model Native: results/models/lightgbm_t{1,3,6}.txt
        │
        └──► [Real-Time Streaming: src/pipeline/streamer.py]
                ├─► Ekstraksi Buffer 13 Baris + Inferensi + TreeSHAP (p50 = 25,46 ms E2E)
                ├─► Transaksi SQLite Atomik (telemetry.db via SQLAlchemy)
                └─► Siaran WebSocket (/ws) ──► Dashboard Web Minimalis (web/templates/index.html)
```

## Ringkasan Kinerja Model (Hold-Out Test Bebas Kebocoran, $n=862$)

Evaluasi mengecualikan titik target yang berasal dari imputasi dan menerapkan *purge gap* 6 jam antara set latih dan set uji.

| Model | Horizon $t+1$ RMSE | Horizon $t+3$ RMSE | Horizon $t+6$ RMSE | $R^2$ / NSE ($t+6$) | KGE ($t+6$) | POD / CSI ($\ge 750\text{ cm}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naive (24j) | $25{,}72\text{ cm}$ | $25{,}72\text{ cm}$ | $25{,}72\text{ cm}$ | $-0{,}3938$ | $0{,}3033$ | $0{,}000$ / $0{,}000$ |
| Persistence Baseline | $10{,}83\text{ cm}$ | $16{,}60\text{ cm}$ | $25{,}39\text{ cm}$ | $-0{,}3582$ | $0{,}3046$ | $0{,}250$ / $0{,}154$ |
| Physical Proxy Ridge | $6{,}78\text{ cm}$ | $6{,}96\text{ cm}$ | $9{,}66\text{ cm}$ | $0{,}8035$ | $0{,}8668$ | $1{,}000$ / $1{,}000$ |
| **Tuned Ridge ($\alpha=1$)** | **$5{,}09\text{ cm}$** | **$5{,}11\text{ cm}$** | **$6{,}52\text{ cm}$** | **$0{,}9105$** | **$0{,}9415$** | $0{,}875$ / $0{,}875$ |
| Tuned Random Forest | $5{,}54\text{ cm}$ | $5{,}57\text{ cm}$ | $6{,}96\text{ cm}$ | $0{,}8981$ | $0{,}9357$ | $0{,}875$ / $0{,}875$ |
| Direct LightGBM | $5{,}44\text{ cm}$ | $5{,}40\text{ cm}$ | $6{,}72\text{ cm}$ | $0{,}9048$ | $0{,}9380$ | $0{,}875$ / $0{,}875$ |
| Hybrid Ridge+LightGBM | $5{,}13\text{ cm}$ | $5{,}15\text{ cm}$ | $6{,}65\text{ cm}$ | $0{,}9069$ | $0{,}9470$ | $0{,}875$ / $0{,}875$ |

**Temuan Kunci Lanjutan:**
- **Batas Derau & Signifikansi Statistik:** Persamaan simulator utama bersifat aditif-linier dengan batas derau teoretis $\sigma_{t+6}=6{,}53\text{ cm}$. Uji Diebold--Mariano (HLN) mengonfirmasi Direct LightGBM unggul ekstrem atas *Persistence* ($p < 0{,}0001$), namun *Tuned Ridge* unggul tipis namun signifikan atas Direct LightGBM pada simulator linier ($p = 0{,}0001$).
- **Ekstrapolasi Pohon vs Hibrida (5-Fold CV):** Pada Lipatan-1 validasi silang ketika puncak banjir ($851{,}1\text{ cm}$) melampaui data latih sebelumnya, Direct LightGBM mengalami pemotongan puncak ($775{,}17\text{ cm}$, RMSE $11{,}07\text{ cm}$), sedangkan **Hybrid Ridge+LightGBM** memulihkan proyeksi menjadi $850{,}53\text{ cm}$ (RMSE $6{,}98\text{ cm}$).
- **Uji Stres Hidrologi Non-Linear & Ekstrem Siaga 1 ($>950\text{ cm}$):** Ketika dinamika atenuasi bantaran diaktifkan, **Direct LightGBM ($8{,}47\text{ cm}$)** dan **Hybrid ($8{,}49\text{ cm}$)** mengungguli Tuned Ridge ($8{,}58\text{ cm}$), dengan skor Macro-F1 4-kelas **$0{,}9395$** dan POD **$1{,}000$**.
- **Latensi Nyata CPU (`AMD Ryzen 5 6600H`):** Ekstraksi 31 fitur + 3 model + TreeSHAP $p_{50} = 10{,}20\text{ ms}$; latensi total termasuk transaksi SQLite atomik **$p_{50} = 25{,}46\text{ ms}$** ($p_{95} = 29{,}04\text{ ms} < 50\text{ ms}$).

## Struktur Direktori Utama

```text
├── data/
│   ├── raw/                   # Data simulasi mentah (dengan missing value)
│   └── processed/             # Data bersih hasil imputasi kausal ffill()
├── models/ & results/
│   ├── figures/               # 10+ figur diagnostik ilmiah & preview UI
│   ├── models/                # Artefak model native (.txt)
│   └── *.json                 # Rekapitulasi metrik, uji DM, ablasi, latensi, dan non-linear
├── notebooks/                 # Eksplorasi CCF dan hidrologi interaktif
├── paper/                     # Sumber LaTeX & laporan PDF lengkap
├── src/
│   ├── config.py              # Konfigurasi terpusat, ambang BPBD, dan hyperparameter
│   ├── data/                  # Generator hidrograf & pembersihan kausal + CCF
│   ├── database/              # Model ORM SQLAlchemy & manajemen koneksi SQLite
│   ├── features/              # Modul tunggal 31 fitur spatio-temporal (lag_builder.py)
│   ├── models/                # Pelatihan bebas kebocoran & rangkaian eksperimen audit
│   └── pipeline/              # TelemetryStreamer real-time + TreeSHAP
├── tests/                     # Pengujian unit dan integrasi WebSocket (6/6 passed)
└── web/                       # Server FastAPI + antarmuka dashboard operasional
```

## Cara Menjalankan dan Reproduksi

Pastikan menggunakan **Python 3.12+** dengan dependensi pada `requirements.txt`.

```bash
# 1. Instalasi dependensi
pip install -r requirements.txt

# 2. Bangkitkan data simulasi 182 hari & jalankan pembersihan kausal
python -m src.data.fetch_ciliwung_data
python -m src.data.clean_data

# 3. Jalankan pelatihan bebas-kebocoran, uji statistik, stress test, & figur diagnostik
python -m src.models.audit_experiments

# 4. Jalankan seluruh pengujian otomatis (unit + FastAPI + WebSocket /ws)
python -m pytest -v

# 5. Jalankan dashboard operasional secara lokal (akses di http://127.0.0.1:8000/)
python -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```
