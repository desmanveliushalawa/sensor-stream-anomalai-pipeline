# Data Dictionary — Serving Store & Data Lake

Dokumen ini mendefinisikan struktur skema pada serving store PostgreSQL (`crypto_stream`) dan Data Lake MinIO (`crypto-lake`). Seluruh kolom sinkron dengan definisi ORM di `src/database/models.py` serta kontrak payload di `docs/data_contract.md`.

---

## 1. Tabel Serving Store PostgreSQL (`crypto_stream`)

### 1.1 `raw_trade_index`
Indeks deduplikasi dan audit ingesti transaksi mentah (`INSERT ... ON CONFLICT (symbol, trade_id) DO NOTHING`).
- `symbol` (`VARCHAR(16)`, PK): Simbol pasangan dagang (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`).
- `trade_id` (`BIGINT`, PK): ID transaksi agregat (`aggTrade ID` dari Binance atau ID deterministik pada Mode Replay).
- `price` (`FLOAT`, NOT NULL): Harga transaksi eksekusi (> 0).
- `quantity` (`FLOAT`, NOT NULL): Kuantitas aset dasar yang ditransaksikan (> 0).
- `is_buyer_maker` (`BOOLEAN`, NOT NULL): `True` bila agresor adalah penjual (*taker sell*), `False` bila agresor adalah pembeli (*taker buy*).
- `event_time_ms` (`BIGINT`, NOT NULL): Timestamp eksekusi event dalam epoch milidetik UTC.
- `ingestion_time_ms` (`BIGINT`, NOT NULL): Timestamp saat event diterima oleh producer dalam epoch milidetik UTC.
- `kafka_partition` (`INTEGER`, NULL): Nomor partisi Redpanda tempat pesan dikonsumsi.
- `kafka_offset` (`BIGINT`, NULL): Offset pesan pada partisi Redpanda.
- `created_at_utc` (`TIMESTAMPTZ`): Waktu penyisipan baris di PostgreSQL.

### 1.2 `minute_bars`
Candle 1-menit UTC hasil agregasi tumbling window berbasis event-time dengan kebijakan grace period 5 detik (`INSERT ... ON CONFLICT (symbol, window_start) DO UPDATE`).
- `symbol` (`VARCHAR(16)`, PK): Simbol aset (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`).
- `window_start` (`TIMESTAMPTZ`, PK): Batas awal jendela 1 menit UTC (`YYYY-MM-DD HH:MM:00+00`).
- `window_end` (`TIMESTAMPTZ`, NOT NULL): Batas akhir jendela 1 menit UTC (`window_start + 1 menit`).
- `open`, `high`, `low`, `close` (`FLOAT`, NOT NULL): Harga OHLC berbasis urutan `event_time_ms`.
- `volume` (`FLOAT`, NOT NULL): Total volume transaksi dasar dalam jendela 1 menit.
- `trade_count` (`INTEGER`, NOT NULL): Jumlah transaksi dalam jendela.
- `buy_volume` (`FLOAT`, NOT NULL): Total volume dari transaksi dengan `is_buyer_maker = False`.
- `sell_volume` (`FLOAT`, NOT NULL): Total volume dari transaksi dengan `is_buyer_maker = True`.
- `vwap` (`FLOAT`, NOT NULL): Volume-Weighted Average Price ($\sum P_i Q_i / \sum Q_i$).
- `imbalance` (`FLOAT`, NOT NULL): Taker Buy-Sell Imbalance $(V_{\text{buy}} - V_{\text{sell}}) / (V + \epsilon)$ pada rentang $[-1, 1]$.
- `realized_var_1m` (`FLOAT`, NOT NULL): Varians terealisasi 1 menit ($\ln(C_t / C_{t-1})^2$).
- `is_final` (`BOOLEAN`, NOT NULL): Status finalisasi jendela setelah melewati watermark.
- `late_event_count` (`INTEGER`, NOT NULL): Jumlah event terlambat yang masuk ke jendela setelah watermark lewat.
- `bar_revision` (`INTEGER`, NOT NULL): Nomor revisi bar.
- `source` (`VARCHAR(32)`, NOT NULL): Asal bar (`streaming` atau `airflow_backfill`).
- `bar_finalized_ms` (`BIGINT`, NULL): Waktu finalisasi bar dalam epoch ms.

### 1.3 `stream_metrics`
Metrik mikrostruktur, aturan monitoring berbasis ambang, skor probabilitas model ML 5-menit, dan latensi pemrosesan (`PK: symbol, window_start`).
- `symbol` (`VARCHAR(16)`, PK), `window_start` (`TIMESTAMPTZ`, PK)
- `close`, `vwap`, `volume`, `imbalance`, `realized_var_1m` (`FLOAT`, NOT NULL)
- `rolling_rvar_5m` (`FLOAT`, NOT NULL): Rata-rata `realized_var_1m` 5 menit terakhir.
- `rolling_vol_median_30m` (`FLOAT`, NOT NULL): Median volume 30 menit terakhir.
- `rule_volume_spike` (`BOOLEAN`, NOT NULL): `True` jika `volume > 3.0 * rolling_vol_median_30m`.
- `rule_flow_extreme` (`BOOLEAN`, NOT NULL): `True` jika `|imbalance| > 0.70`.
- `prob_vol_spike_5m` (`FLOAT`, NULL): Skor probabilitas model LightGBM terkalibrasi untuk lonjakan volatilitas 5 menit mendatang.
- `pred_vol_spike_5m` (`BOOLEAN`, NOT NULL): Flag peringatan ML berdasarkan cutoff validasi.
- `feature_version` (`VARCHAR(32)`, NOT NULL): `de_vol_v1.0.0`.
- `model_version` (`VARCHAR(32)`, NOT NULL): `lgbm_vol_spike_5m_v1.0.0`.
- `e2e_latency_ms` (`FLOAT`, NULL): Latensi end-to-end dari ingestion broker hingga komit PostgreSQL (ms).
- `db_write_latency_ms` (`FLOAT`, NULL): Durasi eksekusi query batch write PostgreSQL (ms).
- `computed_at_utc` (`TIMESTAMPTZ`): Waktu komputasi metrik.

### 1.4 `data_quality_results`
Laporan audit SLA kualitas data per window streaming maupun hasil rekonsiliasi harian Airflow.
- `id` (`SERIAL`, PK), `check_time_utc` (`TIMESTAMPTZ`), `symbol` (`VARCHAR(16)`), `scope` (`VARCHAR(32)`), `events_received`, `events_valid_stored`, `duplicate_count`, `invalid_schema_count`, `late_event_count` (`INTEGER`), `completeness_pct`, `duplicate_rate_pct` (`FLOAT`), `passed_sla` (`BOOLEAN`), `details_json` (`TEXT`).

### 1.5 `late_events`
Catatan eksplisit transaksi yang datang sesudah watermark (`window_end + 5s`) tanpa dibuang secara diam-diam.
- `id` (`SERIAL`, PK), `symbol`, `trade_id`, `event_time_ms`, `window_start`, `watermark_ms`, `lateness_ms`, `price`, `quantity`, `recorded_at_utc`.

### 1.6 `pipeline_incidents`
Log kejadian operasional: aturan lonjakan volume, flow ekstrem, peringatan ML, reconnect WebSocket, maupun hasil rekonsiliasi batch (`severity`: `INFO`, `WARN`, `CRITICAL`).

---

## 2. Partisi Data Lake MinIO (`crypto-lake`)

1. **Bronze Raw Trades (Buffered Snappy Parquet):**
   `s3://crypto-lake/bronze/trades/date=YYYY-MM-DD/symbol=<SYMBOL>/hour=HH/part-<uuid12>.parquet`
2. **Replay Reference Dataset:**
   `s3://crypto-lake/replay/btc_sample_24h.parquet` & `s3://crypto-lake/replay/multi_symbol_replay.parquet`
