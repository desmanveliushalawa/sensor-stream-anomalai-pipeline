# Real-Time Crypto Streaming Data Platform & Short-Term Volatility Spike Detection

> **Judul Akademis:** *Pengembangan Pipeline Event-Driven Streaming untuk Akuisisi, Pemrosesan, Penyimpanan, Monitoring, dan Deteksi Dini Lonjakan Volatilitas Data Transaksi Kripto Real-Time*  
> **Fokus Arsitektur:** **85% Data Engineering** (Event-Driven Streaming, Data Lake, Idempotent Serving Store, Event-Time Watermark, Data Quality SLA, Batch Reconciliation, Observability) + **15% Machine Learning Terukur** (*5-Minute Future Volatility Spike Early Warning*)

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
| **A** (`1 consumer`, Replay `1x`) | `240` | `0 / 0` | `100,00%` | `10,44 eps` | `375,0 / 976,2` | Baseline latensi rendah (`db p50 = 22,57 ms`) |
| **B** (`1 consumer`, Replay `10x`) | `1.200` | `0 / 0` | `100,00%` | `70,56 eps` | `521,5 / 803,0` | Stabil pada burst 10x |
| **C** (`2 consumers`, Replay `10x`) | `1.800` | `0 / 0` | `100,00%` | `80,16 eps` | `582,0 / 1.054,3` | `db p50` turun dari `297,08 ms` ke `146,47 ms` |
| **D** (`3 consumers`, Replay `50x`) | `3.600` | `9 / 0` | `100,00%` | `149,94 eps` | `3.448,0 / 8.993,0` | `6` DLQ producer + `3` DLQ consumer terisolasi |
| **E** (*Consumer Restart*) | `1.200` | `0 / 0` | `100,00%` | — | Recov `7,716 s` | `500 + 700` event pulih tanpa duplikasi |
| **F** (*PostgreSQL Down 12s*) | `900` | `0 / 0` | `100,00%` | — | Total `21,808 s` | `4` retry backoff, `0` pesan hilang ke DLQ |

- **Uji Live Binance WebSocket:** `60/60` event `@aggTrade` nyata tersimpan end-to-end ke PostgreSQL & MinIO (`538` objek Parquet terpartisi Hive).

### 3. Komponen ML (15%): Deteksi Dini Lonjakan Volatilitas 5-Menit (`BTCUSDT`)
Split kronologis `60% / 20% / 20%` (`Train = 155.499`, `Val = 51.833`, `Test = 51.824`) dengan `PURGE_GAP = 5` menit dan kontrak 21 fitur kausal tunggal (`de_vol_v1.0.0`):

| Model | PR-AUC | ROC-AUC | F1 | POD (Recall) | CSI | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Persistence_Rule` | `0,5403` | `0,8458` | `0,5318` | `0,5374` | `0,3622` | `0,0897` |
| `Logistic_Regression_L2` | `0,6428` | `0,8805` | `0,5953` | `0,5978` | `0,4238` | `0,0772` |
| `LightGBM_Classifier` | `0,6409` | `0,8859` | `0,5894` | `0,6371` | `0,4178` | `0,0763` |

- *Random-Label Sanity Check:* `val PR-AUC = 0,0280` (vs base rate `0,0293`), `ROC-AUC = 0,4670` (bebas *data leakage*).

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
