# Spesifikasi Sistem: Platform Streaming Data Kripto & Deteksi Lonjakan Volatilitas

> **Judul Akademis:** Pengembangan Pipeline Event-Driven Streaming untuk Akuisisi, Pemrosesan, Penyimpanan, Monitoring, dan Deteksi Dini Lonjakan Volatilitas Data Transaksi Kripto Real-Time  
> **Komposisi Proyek:** 85% Data Engineering (*Event-Driven Streaming, Data Lake, Batch Reconciliation, Data Quality, Observability*) + 15% Komponen ML Terukur (*Short-Term Volatility Spike Detection*)  
> **Tim Pengembang:** Desman Velius Halawa (123450114), Vania Claresta (123450029), Zahra Putri Salsabilla (123450026)

---

## 1. Sumber Data & Perhitungan Analitik Inti

- **Sumber Data:** Binance Spot Public (`wss://data-stream.binance.vision/stream` untuk aliran `@aggTrade` real-time; `https://data-api.binance.vision/api/v3/klines` untuk historis 180 hari = `259.200` bar 1-menit per aset; `777.600` bar total untuk `BTCUSDT`, `ETHUSDT`, `SOLUSDT`).
- **Agregasi Transaksi 1-Menit UTC:**
  - `VWAP`: $\text{VWAP}_t = \frac{\sum_i P_i Q_i}{\sum_i Q_i}$
  - `Taker Buy-Sell Imbalance`: $I_t = \frac{V_{\text{buy},t} - V_{\text{sell},t}}{V_{\text{buy},t} + V_{\text{sell},t} + \epsilon}$
  - `Realized Variance` 1-menit & 5-menit berbasis *log-return* $r_t = \ln(P_t/P_{t-1})$: $\text{RVAR}_{t,5} = \sum_{i=1}^{5} r_{t+i}^2$
- **Rule-Based Monitoring:**
  - Lonjakan volume: `volume > 3 × rolling_median_30m`
  - Tekanan aliran ekstrem: $|I_t| > 0{,}70$
  - Pemantauan antrean: metrik `crypto_consumer_lag_events` per *group/topic* via Redpanda *cached high-watermark* (`get_watermark_offsets(..., cached=True)`).

---

## 2. Satu Komponen Machine Learning (15% Porsi Sains Data)

- **Tugas Tunggal:** Klasifikasi prediktif **Future Volatility Spike ($h=5$ menit)** untuk `BTCUSDT`:
  $$Y_{t,5}^{\text{vol}} = \mathbf{1}\bigl(\text{RVAR}_{t,5} > Q_{0{,}95}^{\text{train}}(\text{RVAR}_{\cdot,5})\bigr)$$
- **Protokol Anti-Kebocoran:**
  - Pembagian kronologis **60% Train / 20% Validation / 20% Test** dengan **`PURGE_GAP = 5` menit** antar-set.
  - Ambang $Q_{0{,}95}^{\text{train}}$ dan *scaler* di-*fit* **hanya di set pelatihan**.
  - Fitur kausal (`feature_version = "de_vol_v1.0.0"`) diuji kesetaraannya antara modul *batch* dan *streaming aggregator* ($r_{\text{tol}} = 10^{-8}$).
- **Model & Metrik:** Membandingkan `Persistence Volatility Rule`, `Logistic Regression (L2)`, dan `LightGBM Classifier` menggunakan **PR-AUC (utama)**, ROC-AUC, F1-Score, POD, FAR, CSI, Brier Score, serta *Random-Label Sanity Check*.

---

## 3. Event-Time, Data Quality, & Protokol Eksperimen Sistem (85% Porsi DE)

- **Event-Time & Watermark:** Tumbling window `[mm:00, mm+1:00)` + grace period `5 detik` (`watermark = window_end + 5s`). Event melewati watermark ditulis ke tabel PostgreSQL `late_events` tanpa memodifikasi bar yang sudah final.
- **Aturan Data Quality (Target SLA Layanan):**
  `price > 0`, `quantity > 0`, `high >= open`, `high >= close`, `low <= open`, `low <= close`, `volume >= 0`, `trade_count >= 0`, `window_start < window_end`, `symbol IS NOT NULL`.  
  Target layanan: *Completeness* $\ge 99{,}9\%$, *Duplicate Rate* $= 0\%$, *Invalid Schema Rate* $< 0{,}1\%$.
- **Enam Skenario Eksperimen Rekayasa (A–F):**
  - **A:** 1 consumer, Replay `1×` (baseline throughput & latensi $p_{50}/p_{95}/p_{99}$)
  - **B:** 1 consumer, Replay `10×` (*consumer lag* dan kestabilan)
  - **C:** 2 consumer paralel, Replay `10×` (skalabilitas partisi)
  - **D:** 3 consumer paralel, Replay `50×` (batas kapasitas & buffered MinIO write)
  - **E:** Restart consumer di tengah Replay `10×` (nol duplikasi via `ON CONFLICT` + recovery time)
  - **F:** PostgreSQL down 12 detik (*container stop/start*) di tengah Replay `50×` (backoff tanpa membuang pesan valid ke DLQ + pemulihan lengkap)
