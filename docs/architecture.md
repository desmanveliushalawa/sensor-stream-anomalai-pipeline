# Arsitektur Platform Streaming Data Kripto Real-Time

```text
Binance Spot Public WS (wss://data-stream.binance.vision) / Replay MinIO Parquet (1x/10x/50x)
        │
        ▼
[Python Data Producer] ──(malformed / schema error)──► [Redpanda: crypto.trades.dlq.v1]
        │  (key=symbol, reconnect exponential backoff + heartbeat)
        ▼
[Redpanda: crypto.trades.raw.v1 (6 partisi)]
        ├──────────────────────────────────────────────────────┐
        ▼                                                      ▼
[Raw Trade Consumer Group (1..3 workers)]             [Prometheus Metrics Exporter]
  ├──► PostgreSQL: raw_trade_index (idempotent)                │
  └──► MinIO Bronze Parquet (buffered flush)                   │
        │                                                      │
        ▼                                                      │
[Minute-Bar Aggregator + Event-Time Watermark (5s grace)]      │
  ├──► (late >5s) ──► PostgreSQL: late_events                  │
  └──► Redpanda: crypto.bars.1m.v1                             │
        │                                                      │
        ▼                                                      │
[Quality Validator + Rule Engine + 1-Component ML (LightGBM)]  │
  ├──► Redpanda: crypto.metrics.1m.v1 & crypto.alerts.v1       │
  └──► PostgreSQL: minute_bars, stream_metrics, dq_results     │
        │                                                      │
        ├──► [Apache Airflow 00:15 UTC] (Reconciliation & Backfill vs Binance REST)
        │                                                      │
        ▼                                                      ▼
[FastAPI + WebSocket /ws -> Web Dashboard]            [Grafana Observability UI]
```
