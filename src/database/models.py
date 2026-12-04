"""
Skema Tabel Serving Store PostgreSQL / SQLite dan Fungsi Upsert Idempoten.
Menjamin semantik at-least-once delivery bebas duplikasi melalui INSERT ... ON CONFLICT.
"""

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import declarative_base

Base = declarative_base()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class RawTradeIndex(Base):
    """Indeks transaksi mentah untuk deduplikasi & audit ingesti (PK: symbol, trade_id)."""

    __tablename__ = "raw_trade_index"

    symbol = Column(String(16), primary_key=True)
    trade_id = Column(BigInteger, primary_key=True)
    price = Column(Float, nullable=False)
    quantity = Column(Float, nullable=False)
    is_buyer_maker = Column(Boolean, nullable=False)
    event_time_ms = Column(BigInteger, nullable=False)
    ingestion_time_ms = Column(BigInteger, nullable=False)
    kafka_partition = Column(Integer, nullable=True)
    kafka_offset = Column(BigInteger, nullable=True)
    created_at_utc = Column(DateTime(timezone=True), default=utcnow)


class MinuteBar(Base):
    """Candle 1-menit UTC hasil agregasi event-time window."""

    __tablename__ = "minute_bars"

    symbol = Column(String(16), primary_key=True)
    window_start = Column(DateTime(timezone=True), primary_key=True)
    window_end = Column(DateTime(timezone=True), nullable=False)
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)
    trade_count = Column(Integer, nullable=False)
    buy_volume = Column(Float, nullable=False)
    sell_volume = Column(Float, nullable=False)
    vwap = Column(Float, nullable=False)
    imbalance = Column(Float, nullable=False)
    realized_var_1m = Column(Float, nullable=False, default=0.0)
    is_final = Column(Boolean, nullable=False, default=True)
    late_event_count = Column(Integer, nullable=False, default=0)
    bar_revision = Column(Integer, nullable=False, default=1)
    source = Column(String(32), nullable=False, default="streaming")
    bar_finalized_ms = Column(BigInteger, nullable=True)


class StreamMetric(Base):
    """Metrik per-menit, aturan monitoring, skor prediksi ML 5-menit, dan latensi."""

    __tablename__ = "stream_metrics"

    symbol = Column(String(16), primary_key=True)
    window_start = Column(DateTime(timezone=True), primary_key=True)
    close = Column(Float, nullable=False)
    vwap = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)
    imbalance = Column(Float, nullable=False)
    realized_var_1m = Column(Float, nullable=False)
    rolling_rvar_5m = Column(Float, nullable=False)
    rolling_vol_median_30m = Column(Float, nullable=False)
    rule_volume_spike = Column(Boolean, nullable=False, default=False)
    rule_flow_extreme = Column(Boolean, nullable=False, default=False)
    prob_vol_spike_5m = Column(Float, nullable=True)
    pred_vol_spike_5m = Column(Boolean, nullable=False, default=False)
    feature_version = Column(String(32), nullable=False)
    model_version = Column(String(32), nullable=False)
    e2e_latency_ms = Column(Float, nullable=True)
    db_write_latency_ms = Column(Float, nullable=True)
    computed_at_utc = Column(DateTime(timezone=True), default=utcnow)


class DataQualityResult(Base):
    """Laporan metrik kualitas data berkala (completeness, duplikasi, invalid schema)."""

    __tablename__ = "data_quality_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    check_time_utc = Column(DateTime(timezone=True), default=utcnow, index=True)
    symbol = Column(String(16), nullable=False, index=True)
    scope = Column(String(32), nullable=False)  # streaming_window / batch_reconcile
    events_received = Column(Integer, nullable=False)
    events_valid_stored = Column(Integer, nullable=False)
    duplicate_count = Column(Integer, nullable=False)
    invalid_schema_count = Column(Integer, nullable=False)
    late_event_count = Column(Integer, nullable=False)
    completeness_pct = Column(Float, nullable=False)
    duplicate_rate_pct = Column(Float, nullable=False)
    passed_sla = Column(Boolean, nullable=False)
    details_json = Column(Text, nullable=True)


class LateEvent(Base):
    """Catatan transaksi yang datang melewati grace period watermark (tidak hilang diam-diam)."""

    __tablename__ = "late_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(16), nullable=False, index=True)
    trade_id = Column(BigInteger, nullable=False)
    event_time_ms = Column(BigInteger, nullable=False)
    window_start = Column(DateTime(timezone=True), nullable=False)
    watermark_ms = Column(BigInteger, nullable=False)
    lateness_ms = Column(BigInteger, nullable=False)
    price = Column(Float, nullable=False)
    quantity = Column(Float, nullable=False)
    recorded_at_utc = Column(DateTime(timezone=True), default=utcnow, index=True)


class PipelineIncident(Base):
    """Log insiden operasional (alarm aturan, DLQ trigger, reconnect, atau hasil rekonsiliasi)."""

    __tablename__ = "pipeline_incidents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    occurred_at_utc = Column(DateTime(timezone=True), default=utcnow, index=True)
    severity = Column(String(16), nullable=False)  # INFO / WARN / CRITICAL
    component = Column(String(32), nullable=False)
    symbol = Column(String(16), nullable=True)
    message = Column(Text, nullable=False)
    metadata_json = Column(Text, nullable=True)


def init_db(db_engine) -> None:
    """Membuat seluruh tabel apabila belum tersedia."""
    Base.metadata.create_all(bind=db_engine)


def _dialect_insert(db_session, model_cls, rows: list[dict[str, Any]]):
    dialect_name = db_session.bind.dialect.name
    if dialect_name == "postgresql":
        return pg_insert(model_cls).values(rows)
    return sqlite_insert(model_cls).values(rows)


def upsert_raw_trades(db_session, rows: list[dict[str, Any]]) -> int:
    """Menyisipkan index transaksi secara idempoten (ON CONFLICT DO NOTHING)."""
    if not rows:
        return 0
    stmt = _dialect_insert(db_session, RawTradeIndex, rows).on_conflict_do_nothing(
        index_elements=["symbol", "trade_id"]
    )
    res = db_session.execute(stmt)
    return int(res.rowcount or 0)


def upsert_minute_bar(db_session, row: dict[str, Any]) -> None:
    """Menyimpan atau memperbarui bar 1-menit secara idempoten (ON CONFLICT DO UPDATE)."""
    ins = _dialect_insert(db_session, MinuteBar, [row])
    stmt = ins.on_conflict_do_update(
        index_elements=["symbol", "window_start"],
        set_={
            "open": ins.excluded.open,
            "high": ins.excluded.high,
            "low": ins.excluded.low,
            "close": ins.excluded.close,
            "volume": ins.excluded.volume,
            "trade_count": ins.excluded.trade_count,
            "buy_volume": ins.excluded.buy_volume,
            "sell_volume": ins.excluded.sell_volume,
            "vwap": ins.excluded.vwap,
            "imbalance": ins.excluded.imbalance,
            "realized_var_1m": ins.excluded.realized_var_1m,
            "is_final": ins.excluded.is_final,
            "late_event_count": ins.excluded.late_event_count,
            "bar_revision": ins.excluded.bar_revision,
            "source": ins.excluded.source,
            "bar_finalized_ms": ins.excluded.bar_finalized_ms,
        },
    )
    db_session.execute(stmt)


def upsert_stream_metric(db_session, row: dict[str, Any]) -> None:
    """Menyimpan metrik & skor ML 1-menit secara idempoten (ON CONFLICT DO UPDATE)."""
    ins = _dialect_insert(db_session, StreamMetric, [row])
    stmt = ins.on_conflict_do_update(
        index_elements=["symbol", "window_start"],
        set_={
            "close": ins.excluded.close,
            "vwap": ins.excluded.vwap,
            "volume": ins.excluded.volume,
            "imbalance": ins.excluded.imbalance,
            "realized_var_1m": ins.excluded.realized_var_1m,
            "rolling_rvar_5m": ins.excluded.rolling_rvar_5m,
            "rolling_vol_median_30m": ins.excluded.rolling_vol_median_30m,
            "rule_volume_spike": ins.excluded.rule_volume_spike,
            "rule_flow_extreme": ins.excluded.rule_flow_extreme,
            "prob_vol_spike_5m": ins.excluded.prob_vol_spike_5m,
            "pred_vol_spike_5m": ins.excluded.pred_vol_spike_5m,
            "feature_version": ins.excluded.feature_version,
            "model_version": ins.excluded.model_version,
            "e2e_latency_ms": ins.excluded.e2e_latency_ms,
            "db_write_latency_ms": ins.excluded.db_write_latency_ms,
            "computed_at_utc": ins.excluded.computed_at_utc,
        },
    )
    db_session.execute(stmt)
