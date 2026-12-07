# Real-Time Crypto Streaming Data Platform & Short-Term Volatility Spike Detection

> **Judul Akademis:** *Pengembangan Platform Event-Driven Streaming untuk Pengolahan Data Transaksi Kripto Real-Time dan Deteksi Lonjakan Volatilitas*  
> **Fokus Arsitektur:** Berfokus utama pada rekayasa data (*Event-Driven Streaming, Data Lake, Idempotent Serving Store, Event-Time Watermark, Data Quality SLA, Batch Reconciliation, Observability*) dengan *Machine Learning* sebagai modul analitik pendukung (*5-Minute Future Volatility Spike Early Warning*)

**Tim Pengembang (Program Studi Sains Data, ITERA — 2026):**
- Desman Velius Halawa (`123450114`)
- Vania Claresta (`123450029`)
- Zahra Putri Salsabilla (`123450026`)

---

## Arsitektur Pipeline

```text
Binance Spot WebSocket (wss://data-stream.binance.vision/stream) / Replay MinIO (1x, 10x, 50x)
        │
        ▼
[Python Data Producer] ──(schema error)──► [Redpanda: crypto.trades.dlq.v1]
        │  (key=symbol, exponential backoff + jitter)
        ▼
[Redpanda: crypto.trades.raw.v1 (6 partisi)]
        ├──► [Consumer Group (1..3 worker)]
        │       ├──► [MinIO Data Lake (crypto-lake/bronze/trades/date=.../symbol=.../hour=...)]
        │       ├──► [Event-Time Tumbling Window 1m + 5s Grace] ──► [PostgreSQL: late_events]
        │       ├──► [Data Quality Validator + LightGBM Inference]
        │       └──► [PostgreSQL: raw_trade_index, minute_bars, stream_metrics, data_quality_results, pipeline_incidents]
        ├──► [Prometheus (:9090) & Grafana (:3000)]
        ├──► [Apache Airflow Daily Reconciliation DAG (00:15 UTC)]
        └──► [FastAPI + WebSocket (/ws) Dashboard (:8000)]
```

## Ringkasan Hasil Pengujian & Evaluasi Terukur

### 1. Audit Data Historis 180 Hari (Binance Spot Public REST `klines`)
- Aset: `BTCUSDT`, `ETHUSDT`, `SOLUSDT` — **`259.200 / 259.200` bar 1-menit UTC per aset** (`100,0000%` kelengkapan, `0` duplikat, `0` anomali OHLC, `0` volume negatif).

### 2. Eksperimen Rekayasa Data (Skenario A–F pada Docker Live)
| Skenario | Event Valid | DLQ / Dup | Completeness | Throughput | E2E p50 / p95 (ms) | Catatan |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **A** (`1 consumer`, Replay `1x`) | `240` | `0 / 0` | `100,00%` | `10,36 eps` | `430,5 / 1.032,3` | Baseline latensi rendah (`db p50 = 28,50 ms`) |
| **B** (`1 consumer`, Replay `10x`) | `1.200` | `0 / 0` | `100,00%` | `66,59 eps` | `699,0 / 1.197,0` | Stabil pada burst 10x (`db p50 = 341,88 ms`) |
| **C** (`2 consumers`, Replay `10x`) | `1.800` | `0 / 0` | `100,00%` | `74,13 eps` | `1.485,5 / 3.241,3` | Throughput +11,3%, `db p50 = 480,05 ms` |
| **D** (`3 consumers`, Replay `50x`) | `3.600` | `9 / 0` | `100,00%` | `114,65 eps` | `5.924,0 / 15.185,1` | `6` DLQ producer + `3` DLQ consumer terisolasi |
| **E** (*Consumer Restart*) | `1.200` | `0 / 0` | `100,00%` | — | Recov `7,035 s` | `500 + 700` event pulih tanpa duplikasi |
| **F** (*PostgreSQL Down 12s*) | `900` | `0 / 0` | `100,00%` | — | Total `23,282 s` | `4` retry backoff, `0` pesan hilang ke DLQ |

- **Uji Live Binance WebSocket:** `60/60` event `@aggTrade` nyata tersimpan end-to-end ke PostgreSQL & MinIO (`538` objek Parquet terpartisi Hive).

### 3. Modul Analitik ML Pendukung: Deteksi Lonjakan Volatilitas 5-Menit (`BTCUSDT`)
Split kronologis `60% / 20% / 20%` (`Train = 155.499`, `Val = 51.833`, `Test = 51.824`) dengan `PURGE_GAP = 5` menit dan kontrak 21 fitur kausal tunggal (`de_vol_v1.0.0`):

| Model | PR-AUC | ROC-AUC | F1 | POD (Recall) | CSI | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Persistence_Rule` | `0,5550` | `0,8490` | `0,5440` | `0,5487` | `0,3736` | `0,0912` |
| `Logistic_Regression_L2` | `0,6534` | `0,8833` | `0,6074` | `0,6086` | `0,4362` | `0,0787` |
| `LightGBM_Classifier` | `0,6519` | `0,8878` | `0,5958` | `0,6018` | `0,4243` | `0,0781` |

- `Logistic_Regression_L2` unggul pada `PR-AUC`, `F1`, `POD`, `FAR`, dan `CSI`, sedangkan `LightGBM_Classifier` unggul pada `ROC-AUC` dan `Brier Score`; selisih `PR-AUC` keduanya (`0,0015`, 95% CI *Moving Block Bootstrap* `[-0,0084; +0,0093]`) tidak berbeda signifikan secara statistik.
- *Random-Label Sanity Check:* `val PR-AUC = 0,0430` (vs base rate `0,0296`), `ROC-AUC = 0,4805` (tidak menunjukkan indikasi *data leakage*).

---

## Cara Menjalankan

```bash
# 1. Instal dependensi Python
pip install -r requirements.txt

# 2. Jalankan kontainer infrastruktur (PostgreSQL 5433, Redpanda 19092, MinIO 19000, Prometheus 9090, Grafana 3000)
docker compose up -d postgres redpanda minio prometheus grafana

# 3. Unduh & audit data historis 180 hari (atau gunakan data yang sudah terunduh)
python -m src.data.fetch_binance_klines --days 180
python -m src.data.audit_klines

# 4. Latih model komponen ML (menghasilkan lgbm_vol_spike_5m.txt serta baseline .joblib lokal)
python -m src.ml.train_volatility_spike

# 5. Jalankan eksperimen benchmarking A-F & rekonsiliasi
python -m src.experiments.run_benchmarks

# 6. Jalankan pipeline streaming live & buka Dashboard Web (:8000) + Grafana (:3000)
python -m src.streaming.run_pipeline --mode live --consumers 1
python -m uvicorn web.app:app --host 127.0.0.1 --port 8000

# 7. Jalankan suite pengujian otomatis & cakupan kode
python -m pytest -v --cov=src --cov-report=term-missing
```

## Dokumentasi & Laporan
- Spesifikasi Teknis: [docs/specification.md](docs/specification.md)
- Kontrak Skema & Kualitas: [docs/data_contract.md](docs/data_contract.md) & [docs/data_dictionary.md](docs/data_dictionary.md)
- Model Card ML: [docs/model_card.md](docs/model_card.md)
- Laporan Akademis (PDF): [paper/laporan_proyek_sains_data.pdf](paper/laporan_proyek_sains_data.pdf)
