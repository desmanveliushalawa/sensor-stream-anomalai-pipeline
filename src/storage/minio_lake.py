"""
MinIO Bronze Data Lake Writer (Buffered Parquet) & Reader.
Menggunakan micro-batch buffering (flush per N event atau T detik) untuk
mencegah small-files problem saat replay 50x maupun streaming live.
"""

import io
import logging
import time
from typing import Any
import uuid

from minio import Minio
import pandas as pd

from src.config import (
    MINIO_ACCESS_KEY,
    MINIO_BUCKET,
    MINIO_ENDPOINT,
    MINIO_FLUSH_BATCH_SIZE,
    MINIO_FLUSH_INTERVAL_SEC,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
)

logger = logging.getLogger(__name__)


def get_minio_client() -> Minio:
    """Membuat instance klien MinIO S3."""
    return Minio(
        MINIO_ENDPOINT,
        access_key=MINIO_ACCESS_KEY,
        secret_key=MINIO_SECRET_KEY,
        secure=MINIO_SECURE,
    )


def ensure_bucket(client: Minio, bucket: str = MINIO_BUCKET) -> None:
    """Memastikan bucket Data Lake tersedia di MinIO."""
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)


class BronzeParquetWriter:
    """Penulis bertahap (buffered) transaksi mentah ke Parquet berpartisi Hive di MinIO."""

    def __init__(
        self,
        client: Minio | None = None,
        bucket: str = MINIO_BUCKET,
        flush_batch_size: int = MINIO_FLUSH_BATCH_SIZE,
        flush_interval_sec: float = MINIO_FLUSH_INTERVAL_SEC,
    ):
        self.client = client or get_minio_client()
        self.bucket = bucket
        self.flush_batch_size = flush_batch_size
        self.flush_interval_sec = flush_interval_sec
        self.buffer: list[dict[str, Any]] = []
        self.last_flush_ts = time.monotonic()
        ensure_bucket(self.client, self.bucket)

    def append(self, trade_event: dict[str, Any]) -> int:
        """Menambahkan 1 event ke buffer dan melakukan flush otomatis bila ambang tercapai."""
        self.buffer.append(trade_event)
        if (
            len(self.buffer) >= self.flush_batch_size
            or (time.monotonic() - self.last_flush_ts) >= self.flush_interval_sec
        ):
            return self.flush()
        return 0

    def flush(self) -> int:
        """Mengonversi buffer menjadi Parquet berpartisi date/symbol/hour lalu mengunggah ke MinIO."""
        if not self.buffer:
            self.last_flush_ts = time.monotonic()
            return 0

        df = pd.DataFrame(self.buffer)
        dt_series = pd.to_datetime(df["event_time_ms"], unit="ms", utc=True)
        df["part_date"] = dt_series.dt.strftime("%Y-%m-%d")
        df["part_hour"] = dt_series.dt.strftime("%H")

        written = 0
        for (p_date, sym, p_hour), grp in df.groupby(["part_date", "symbol", "part_hour"]):
            out_df = grp.drop(columns=["part_date", "part_hour"])
            buf = io.BytesIO()
            out_df.to_parquet(buf, index=False, compression="snappy")
            data_bytes = buf.getvalue()
            obj_name = f"bronze/trades/date={p_date}/symbol={sym}/hour={p_hour}/part-{uuid.uuid4().hex[:12]}.parquet"
            backoff = 0.25
            for attempt in range(3):
                try:
                    self.client.put_object(
                        self.bucket,
                        obj_name,
                        io.BytesIO(data_bytes),
                        length=len(data_bytes),
                        content_type="application/octet-stream",
                    )
                    break
                except Exception as exc:
                    if attempt == 2:
                        logger.error("MinIO flush gagal setelah 3 percobaan (%s): %s", obj_name, exc)
                        raise
                    logger.warning("MinIO put_object transien (%s), retry %.2fs...", type(exc).__name__, backoff)
                    time.sleep(backoff)
                    backoff *= 2.0
            written += len(out_df)

        self.buffer.clear()
        self.last_flush_ts = time.monotonic()
        return written


def seed_replay_sample_to_minio(local_parquet_path: str, object_name: str = "replay/btc_sample_24h.parquet") -> str:
    """Mengunggah dataset Parquet sampel historis ke MinIO agar Mode Replay membaca langsung dari Data Lake."""
    client = get_minio_client()
    ensure_bucket(client, MINIO_BUCKET)
    client.fput_object(MINIO_BUCKET, object_name, local_parquet_path)
    return f"s3://{MINIO_BUCKET}/{object_name}"


def load_replay_dataframe_from_minio(object_name: str = "replay/btc_sample_24h.parquet") -> pd.DataFrame:
    """Mengunduh data Parquet replay langsung dari MinIO ke memori."""
    client = get_minio_client()
    resp = client.get_object(MINIO_BUCKET, object_name)
    try:
        raw_bytes = resp.read()
    finally:
        resp.close()
        resp.release_conn()
    return pd.read_parquet(io.BytesIO(raw_bytes))
