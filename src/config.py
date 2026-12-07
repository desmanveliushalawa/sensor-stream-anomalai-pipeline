"""Konfigurasi Terpusat Platform Streaming Kripto & Deteksi Volatilitas."""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Memuat pasangan KEY=VALUE dari file .env lokal tanpa menimpa env shell."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


_load_dotenv(ROOT_DIR / ".env")
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
FIGURES_DIR = RESULTS_DIR / "figures"

FEATURE_VERSION = os.getenv("FEATURE_VERSION", "de_vol_v1.0.0")
MODEL_VERSION = os.getenv("MODEL_VERSION", "lgbm_vol_spike_5m_v1.0.0")
SCHEMA_VERSION = "1.0.0"

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
PRIMARY_SYMBOL = "BTCUSDT"
HISTORY_DAYS = int(os.getenv("HISTORY_DAYS", "180"))

# Parameter 1 Komponen ML (Future Volatility Spike 5 menit)
VOL_HORIZON_MINUTES = 5
PURGE_GAP_MINUTES = 5
TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20
SPIKE_QUANTILE = 0.95
EPSILON = 1e-12

# Endpoints Publik Binance Market-Data-Only (Tanpa API Key)
BINANCE_REST_BASE = os.getenv("BINANCE_REST_BASE", "https://data-api.binance.vision")
BINANCE_WS_STREAM = os.getenv(
    "BINANCE_WS_STREAM",
    "wss://data-stream.binance.vision/stream?streams=btcusdt@aggTrade/ethusdt@aggTrade/solusdt@aggTrade",
)

# Redpanda / Kafka Broker Config (6 partisi per topik untuk paralelisme 1-3 consumer)
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:19092")
TOPIC_PARTITIONS = 6
TOPIC_TRADES_RAW = "crypto.trades.raw.v1"
TOPIC_TRADES_DLQ = "crypto.trades.dlq.v1"
TOPIC_BARS_1M = "crypto.bars.1m.v1"
TOPIC_METRICS_1M = "crypto.metrics.1m.v1"
TOPIC_ALERTS = "crypto.alerts.v1"

# PostgreSQL (Serving) & MinIO (Bronze Data Lake)
DEFAULT_SQLITE_URL = f"sqlite:///{(ROOT_DIR / 'crypto_dev.db').as_posix()}"
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://crypto_user:crypto_pass@127.0.0.1:5433/crypto_stream",
)
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "127.0.0.1:19000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin123")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "crypto-lake")
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() == "true"

# Watermark & Pipeline Mode
PIPELINE_MODE = os.getenv("PIPELINE_MODE", "replay").lower()
REPLAY_SPEED = float(os.getenv("REPLAY_SPEED", "10.0"))
WINDOW_GRACE_SECONDS = int(os.getenv("WINDOW_GRACE_SECONDS", "5"))
HEARTBEAT_TIMEOUT_SECONDS = int(os.getenv("HEARTBEAT_TIMEOUT_SECONDS", "30"))
MINIO_FLUSH_BATCH_SIZE = int(os.getenv("MINIO_FLUSH_BATCH_SIZE", "500"))
MINIO_FLUSH_INTERVAL_SEC = float(os.getenv("MINIO_FLUSH_INTERVAL_SEC", "10.0"))
