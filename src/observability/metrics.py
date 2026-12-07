"""
Eksposur Metrik Prometheus untuk Observabilitas Pipeline Streaming Kripto.
Menyediakan metrik events/sec, consumer lag, DLQ, late events, reconnect,
serta histogram latensi database write dan end-to-end (p50/p95/p99).
"""

import logging
from prometheus_client import Counter, Gauge, Histogram, start_http_server

logger = logging.getLogger(__name__)

EVENTS_PROCESSED = Counter(
    "crypto_events_processed_total",
    "Total event transaksi yang berhasil diproses per stage",
    ["symbol", "stage"],
)
DLQ_EVENTS = Counter(
    "crypto_dlq_events_total",
    "Total event yang dikirim ke Dead-Letter Queue",
    ["reason"],
)
DUPLICATE_EVENTS = Counter(
    "crypto_duplicate_events_total",
    "Total event duplikat yang terdeteksi dan ditolak idempotensi",
    ["symbol"],
)
LATE_EVENTS = Counter(
    "crypto_late_events_total",
    "Total event yang tiba melewati grace period watermark",
    ["symbol"],
)
WS_RECONNECTS = Counter(
    "crypto_ws_reconnects_total",
    "Total kejadian penyambungan ulang WebSocket Binance",
)
PRODUCER_ERRORS = Counter(
    "crypto_producer_errors_total",
    "Total kegagalan pengiriman pada sisi producer",
)
CONSUMER_LAG = Gauge(
    "crypto_consumer_lag_events",
    "Perkiraan consumer lag pada Redpanda consumer group",
    ["group", "topic"],
)
LATENCY_BUCKETS = (0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 25000.0, 60000.0)
E2E_LATENCY_MS = Histogram(
    "crypto_e2e_latency_ms",
    "Latensi end-to-end dari ingestion broker hingga komit database (ms)",
    ["symbol"],
    buckets=LATENCY_BUCKETS,
)
DB_WRITE_LATENCY_MS = Histogram(
    "crypto_db_write_latency_ms",
    "Latensi penulisan ke PostgreSQL (ms)",
    ["table"],
    buckets=LATENCY_BUCKETS,
)

_METRICS_STARTED = False


def start_metrics_server(port: int = 9108) -> None:
    """Menjalankan HTTP metrics endpoint untuk di-scrape oleh Prometheus."""
    global _METRICS_STARTED
    if not _METRICS_STARTED:
        try:
            start_http_server(port)
            _METRICS_STARTED = True
            logger.info("Prometheus metrics exporter aktif pada port %d", port)
        except OSError as exc:
            logger.warning("Port metrics %d sudah digunakan (%s), melanjutkan tanpa bind ulang.", port, exc)
