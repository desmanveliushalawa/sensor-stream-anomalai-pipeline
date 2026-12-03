# 🗺️ ROADMAP PENELITIAN & REKAYASA SISTEM
*(Research & System Engineering Roadmap)*

> **Judul Proyek**:  
> **"Automasi Pipeline Streaming dan Peramalan Multi-Step Muka Air Pintu Air Manggarai Menggunakan LightGBM"**  
> *(English: "Automated Streaming Pipeline and Multi-Step Water Level Forecasting at Manggarai Water Gate Using LightGBM")*

---

## 📜 1. Aturan Kolaborasi, Prinsip Eksekusi, & Format Pembelajaran
*(Collaboration Rules, Execution Principles, & Learning Format)*

Dalam pelaksanaan proyek ini, berlaku aturan mutlak sebagai berikut:

1. **Peran AI: Penulis Kode & Pemandu Instruksi (Tanpa Eksekusi Langsung)**:
   * AI bertugas menyusun arsitektur, merancang file kode, menulis modul, dan memberikan instruksi terminal secara detail.
   * AI **tidak boleh menjalankan/mengeksekusi script implementasi secara langsung**. Setiap eksekusi, pengujian terminal, dan migrasi dilakukan oleh pengguna berdasarkan panduan langkah-demi-langkah dari AI.
2. **Pembelajaran Teori Mendalam & Detail (*Deep Theoretical Learning*)**:
   * Setiap modul dan tahapan kode tidak hanya disajikan langsung jadi, melainkan harus dibedah: konsep dasar hidrologi, dasar matematika algoritma (LightGBM, GOSS, EFB), perumusan fitur lag waktu, prinsip sistem terdistribusi/WebSocket, hingga interpretabilitas model (*TreeSHAP*).
3. **Protokol Komunikasi Bilingual Paragraf demi Paragraf**:
   * Setiap penjelasan, respon, dan diskusi disajikan dalam format bilingual:
     * Paragraf (Bahasa Indonesia)
     * *Paragraf Terjemahan (English)*
     * ...dan seterusnya secara konsisten.

---

## 🏗️ 2. Standar Metodologi 11 Langkah (CRISP-DM & Software Engineering)
*(The 11-Step Engineering & Research Methodology)*

Alur kerja proyek distandarisasi menggunakan 11 pilar rekayasa perangkat lunak dan sains data:

```text
[Langkah 1]  Identifikasi Masalah & Perumusan Tujuan (Termasuk Metrik Keberhasilan Terukur)
[Langkah 2]  Analisis Kebutuhan Sistem (Kebutuhan Fungsional & Non-Fungsional)
[Langkah 3]  Perencanaan Proyek (Kebutuhan Tools, Timeline Kerja, & Struktur Folder Bersih)
[Langkah 4]  Desain Sistem (Arsitektur End-to-End, Alur Data Streaming, Skema DB Relasional)
[Langkah 5]  Setup Lingkungan & Sanitasi Awal (Git, Virtual Environment, Dependencies, .gitignore)
[Langkah 6]  Pengumpulan Data Sekunder Riil & Eksplorasi (EDA, Validasi Kelayakan, & Uji Stasioneritas)
[Langkah 7]  Implementasi Bertahap + Unit Testing + Commit Rutin Terstruktur (Iteratif)
[Langkah 8]  Evaluasi Komprehensif (Metrik Regresi, Akurasi Siaga Banjir, & Validasi Bebas Leakage)
[Langkah 9]  Dokumentasi Lengkap (README Standar Industri, Buku Petunjuk, & Draf Paper Jurnal)
[Langkah 10] Deployment Prototipe & Simulasi Lingkungan Produksi (FastAPI + WebSocket)
[Langkah 11] Monitoring, Logging, & Pemeliharaan Sistem (Healthcheck & Error Handling)
```

---

## 📅 3. Rincian Pelaksanaan 11 Langkah Kerja

### **Langkah 1: Identifikasi Masalah & Perumusan Tujuan**
* **Latar Masalah**: Keterlambatan deteksi banjir kiriman Sungai Ciliwung dari wilayah hulu (Bogor/Katulampa) menuju hilir (Manggarai, Jakarta Pusat).
* **Tujuan**: Membangun sistem otomatis yang mampu meramal ketinggian air multi-step ($t+1, t+3, t+6$ jam) berbasis jeda waktu perambatan air (*lag time*).
* **Metrik Keberhasilan**:
  * Regresi: $R^2 > 0.85$, $MAE < 15\text{ cm}$, $RMSE < 25\text{ cm}$.
  * Klasifikasi Status: $F1\text{-Score} > 0.80$ pada deteksi kelas Siaga 1, 2, dan 3.

### **Langkah 2: Analisis Kebutuhan (Fungsional & Non-Fungsional)**
* **Kebutuhan Fungsional (FR)**:
  * FR-01: Sistem mampu menerima aliran data telemetri 3 pos (Katulampa, Depok, Manggarai).
  * FR-02: Sistem otomatis menghitung *lag features* ($t-1, t-3, t-6$) dan laju kenaikan air ($\Delta H/\Delta t$).
  * FR-03: Model LightGBM memprediksi nilai ketinggian air multi-step seketika.
  * FR-04: Sistem menghasilkan penjelasan faktor dominan menggunakan TreeSHAP.
  * FR-05: Sistem mem-broadcast data hasil inferensi ke dashboard via WebSocket secara *real-time*.
* **Kebutuhan Non-Fungsional (NFR)**:
  * NFR-01: Latensi inferensi per sampel $< 50\text{ ms}$.
  * NFR-02: 100% dapat dijalankan secara lokal (*offline-ready*) tanpa ketergantungan API berbayar.
  * NFR-03: Modularitas kode tinggi (mengikuti PEP 8 dan prinsip *clean code*).

### **Langkah 3: Perencanaan Proyek & Struktur Repositori**
Struktur folder ditata bersih memisahkan data mentah, data bersih, notebook riset, kode produksi, dan dokumen publikasi:
```text
Project PSD/
├── data/
│   ├── raw/                      # Data mentah asli (Katulampa, Depok, Manggarai)
│   └── processed/                # Data bersih hasil sinkronisasi & lag engineering
├── notebooks/                    # Eksperimen ilmiah bertahap
│   └── 01_eda_hydrology.ipynb    # Eksplorasi hidrologi & pembuktian korelasi silang (CCF)
├── src/                          # Modul kode produksi modular
│   ├── config.py                 # Konfigurasi terpusat, ambang batas BPBD, & logging
│   ├── data/                     # Skrip loader & pembersih data (CCF posisional)
│   ├── features/                 # Pembangkit fitur spatio-temporal lag
│   ├── models/                   # Skrip training LightGBM, baseline, CV 5-fold, & TreeSHAP
│   ├── database/                 # Skema ORM SQLAlchemy, koneksi SQLite, & inspeksi DB
│   └── pipeline/                 # Engine streaming & TreeSHAP real-time
├── web/                          # Antarmuka Dashboard Live
│   ├── static/                   # Aset statis opsional
│   ├── templates/                # File HTML dashboard
│   └── app.py                    # Server FastAPI, WebSocket, & /health
├── results/                      # Output riset (grafik, metrik JSON, model .txt)
├── paper/                        # Draf naskah publikasi jurnal (format IMRAD standar SINTA)
├── archive/                      # Arsip jejak proyek awal (AI4I 2020)
├── catatan/                      # Dokumen spesifikasi kebutuhan (SRS) & roadmap
├── tests/                        # Skrip pengujian otomatis (pytest)
├── requirements.txt              # Daftar pustaka Python terverifikasi
└── README.md                     # Ringkasan proyek standar industri
```

### **Langkah 4: Desain Sistem (Arsitektur & Skema Database)**
* **Alur Data Streaming**:
  $$\text{Sensor Streamer} \longrightarrow \text{Lag Feature Engine} \longrightarrow \text{LightGBM Ingestion} \longrightarrow \text{SQLite} \longrightarrow \text{WebSocket} \longrightarrow \text{Live Dashboard}$$
* **Desain Tabel Database Relasional (`telemetry.db`)**:
  * `water_level_telemetry`: Waktu, $TMA_{Katulampa}$, $TMA_{Depok}$, $TMA_{Manggarai}$.
  * `water_level_forecasts`: Waktu inferensi, Prediksi $t+1$, Prediksi $t+3$, Prediksi $t+6$, Status Siaga Terprediksi.
  * `system_alert_logs`: Waktu kejadian, Level Bahaya, Deskripsi Pemicu (berdasarkan SHAP).

### **Langkah 5: Setup Awal & Sanitasi Lingkungan**
* Konfigurasi `.gitignore` untuk mengecualikan virtual environment, file model biner, dan log database.
* Pembaruan `requirements.txt` (memasukkan `lightgbm`, `shap`, `fastapi`, `uvicorn`, `websockets`, `sqlalchemy`).
* Pembersihan berkas lama yang tidak lagi relevan.

### **Langkah 6: Pengumpulan Data Sekunder Riil & Eksplorasi (EDA)**
* Mengambil data telemetri historis per jam dari pos Ciliwung (Dinas SDA DKI Jakarta / BPBD).
* Penanganan *missing values* melalui interpolasi waktu linier/spline hidrologis.
* Analisis *Cross-Correlation* untuk memvalidasi secara empiris kecepatan rambat air dari Katulampa ke Manggarai.

### **Langkah 7: Implementasi Bertahap + Unit Test + Commit Rutin**
* Pembangunan bertahap modul per modul:
  1. Modul kalkulasi fitur lag (`src/features/lag_builder.py`).
  2. Modul pelatihan model (`src/models/train_lightgbm.py`).
  3. Modul koneksi database (`src/database/`).
  4. Modul streaming WebSocket (`src/pipeline/` & `web/`).
* Setiap penambahan fungsi diiringi pengujian unit (*unit test*) menggunakan `pytest` dan commit Git berstandar semantik (*Conventional Commits*).

### **Langkah 8: Evaluasi & Validasi Model**
* Pengujian runtun waktu bebas kebocoran data (*TimeSeriesSplit Walk-Forward Validation*).
* Analisis residu error (apakah model cenderung *under-predict* pada kondisi puncak banjir).
* Evaluasi explainability menggunakan *TreeSHAP summary plot* dan *force plot*.

### **Langkah 9: Dokumentasi Proyek & Penulisan Naskah Ilmiah**
* Dokumentasi repositori di [README.md](file:///d:/Project%20Desman/Project%20PSD/README.md) dengan panduan instalasi 1-perintah.
* Penulisan draf lengkap naskah publikasi ilmiah berbahasa Indonesia dan Inggris (Abstrak, Pendahuluan, Metodologi, Hasil Pembahasan, Kesimpulan).

### **Langkah 10: Deployment Prototipe & Simulasi Streaming Produksi**
* Menjalankan server streaming FastAPI dan simulator telemetri.
* Menampilkan dashboard web live (*zero-refresh*) yang menampilkan grafik air bergerak dan indikator siaga dinamis.

### **Langkah 11: Monitoring & Pemeliharaan Sistem**
* Penambahan mekanisme *healthcheck* API, log pencatatan error (*exception handling*), dan validasi schema payload menggunakan Pydantic.
