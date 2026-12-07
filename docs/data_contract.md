# Kontrak Data Event-Driven, Data Lake, dan PostgreSQL

## 1. Topik Redpanda (Minimal 6 Partisi per Topik, Partition Key = `symbol`)

1. **`crypto.trades.raw.v1`** — Event transaksi `@aggTrade` valid terstandar:
   `schema_version`, `event_id` (`trade_id`), `symbol`, `price`, `quantity`, `is_buyer_maker`, `event_time_ms`, `ingestion_time_ms`.
2. **`crypto.trades.dlq.v1`** — *Dead-Letter Queue* khusus payload rusak/skema tidak valid (`price <= 0`, JSON malformed, field wajib hilang). Error koneksi infrastruktur (PostgreSQL down) **tidak** dibuang ke DLQ, melainkan ditahan via *pause + backoff* hingga pulih.
3. **`crypto.bars.1m.v1`** — Candle 1-menit UTC final pasca-grace period 5 detik (`symbol`, `window_start`, `window_end`, `open`, `high`, `low`, `close`, `volume`, `trade_count`, `buy_volume`, `sell_volume`, `vwap`, `imbalance`, `realized_var_1m`, `late_event_count`, `bar_finalized_ms`).
4. **`crypto.metrics.1m.v1`** — Hasil komputasi metrik per-menit, status validasi kualitas data, serta skor probabilitas lonjakan volatilitas 5 menit (`prob_vol_spike_5m`, `pred_vol_spike_5m`).
5. **`crypto.alerts.v1`** — Event alarm berbasis aturan (`volume > 3x median_30m`) dan peringatan ML (`prob_vol_spike_5m >= threshold`); metrik `consumer_lag` dipantau via Prometheus/Grafana (`crypto_consumer_lag_events > 5000`).

---

## 2. Penyimpanan Dua Jalur

### 2.1 MinIO Bronze Data Lake
Path partisi Hive-style dengan *micro-batch buffer flush* (mencegah *small-files problem*):
`s3://crypto-lake/bronze/trades/date=YYYY-MM-DD/symbol=<SYMBOL>/hour=HH/part-<uuid>.parquet`

### 2.2 PostgreSQL Serving Store (`INSERT ... ON CONFLICT`)
- `raw_trade_index`: `PRIMARY KEY (symbol, trade_id)` (`ON CONFLICT DO NOTHING`)
- `minute_bars`: `PRIMARY KEY (symbol, window_start)` (`ON CONFLICT DO UPDATE`)
- `stream_metrics`: `PRIMARY KEY (symbol, window_start)` (VWAP, TFI, RV, `prob_vol_spike_5m`, `pred_vol_spike_5m`, rule flags, latensi)
- `data_quality_results`: ringkasan validasi aturan kualitas per-batch / per-hari
- `late_events`: rekaman transaksi yang tiba melewati `watermark` (`window_end + 5s`)
- `pipeline_incidents`: insiden alarm operasional, *DLQ trigger*, dan *Airflow batch reconciliation log*
