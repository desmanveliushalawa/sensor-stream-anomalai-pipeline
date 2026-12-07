"""
Consumer Group Event-Driven (Redpanda -> MinIO Bronze + PostgreSQL Serving + Rule/ML Engine).
Menjamin:
1. Pemisahan tegas error skema (-> DLQ + commit offset) vs error DB transien (pause & backoff).
2. Upsert idempoten (ON CONFLICT DO NOTHING / DO UPDATE) untuk zero duplicate rate pasca-restart.
3. Agregasi event-time 1-menit UTC dengan grace period 5 detik & pencatatan late_events.
4. Validasi Data Quality dan inferensi inline 1 komponen ML (LightGBM Volatility Spike 5m).
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import lightgbm as lgb  # noqa: E402

from collections import deque
from datetime import datetime, timezone
import json
import logging
import time
from typing import Any

from confluent_kafka import Consumer, KafkaError, Producer, TopicPartition
import numpy as np
import pandas as pd
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from src.config import (
    DATABASE_URL,
    FEATURE_VERSION,
    KAFKA_BOOTSTRAP_SERVERS,
    MODEL_VERSION,
    MODELS_DIR,
    RESULTS_DIR,
    TOPIC_ALERTS,
    TOPIC_BARS_1M,
    TOPIC_METRICS_1M,
    TOPIC_TRADES_DLQ,
    TOPIC_TRADES_RAW,
    WINDOW_GRACE_SECONDS,
)
from src.database.connection import create_db_engine
from src.database.models import (
    Base,
    DataQualityResult,
    LateEvent,
    MinuteBar,
    PipelineIncident,
    upsert_minute_bar,
    upsert_raw_trades,
    upsert_stream_metric,
)
from src.features.microstructure_features import (
    MINIMUM_HISTORY_BARS,
    extract_online_feature_vector,
)
from src.observability.metrics import (
    CONSUMER_LAG,
    DB_WRITE_LATENCY_MS,
    DLQ_EVENTS,
    DUPLICATE_EVENTS,
    E2E_LATENCY_MS,
    EVENTS_PROCESSED,
    LATE_EVENTS,
)
from src.quality.validator import compute_sla_metrics, validate_minute_bar, validate_trade_payload
from src.storage.minio_lake import BronzeParquetWriter
from src.streaming.aggregator import MinuteBarAggregator

from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)


class CryptoStreamConsumer:
    """Worker consumer paralel dalam satu Consumer Group Redpanda."""

    def __init__(
        self,
        worker_id: int = 1,
        group_id: str = "crypto-de-consumer-group",
        bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS,
        db_url: str = DATABASE_URL,
        enable_minio: bool = True,
    ):
        self.worker_id = worker_id
        self.group_id = group_id
        self.consumer = Consumer({
            "bootstrap.servers": bootstrap_servers,
            "group.id": group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        })
        self.consumer.subscribe([TOPIC_TRADES_RAW])
        self.producer = Producer({"bootstrap.servers": bootstrap_servers, "linger.ms": 5})

        self.db_engine = create_db_engine(db_url)
        Base.metadata.create_all(bind=self.db_engine)
        self.Session = sessionmaker(autocommit=False, autoflush=False, bind=self.db_engine)

        self.lake_writer = BronzeParquetWriter() if enable_minio else None
        self.aggregator = MinuteBarAggregator(grace_seconds=WINDOW_GRACE_SECONDS)
        self.bar_buffers: dict[str, deque] = {}
        self._hydrate_bar_buffers()

        # Muat 1 komponen ML ringan (jika artefak sudah terlatih)
        self.ml_booster = None
        self.ml_cutoff = 0.5
        model_path = MODELS_DIR / "lgbm_vol_spike_5m.txt"
        eval_path = RESULTS_DIR / "ml_evaluation_summary.json"
        if model_path.exists():
            self.ml_booster = lgb.Booster(model_file=str(model_path))
            if eval_path.exists():
                meta = json.loads(eval_path.read_text(encoding="utf-8"))
                self.ml_cutoff = float(meta["test_metrics"]["LightGBM_Classifier"]["cutoff"])

        self._running = True
        self.stats = {
            "events_received": 0,
            "events_valid_stored": 0,
            "duplicates_suppressed": 0,
            "dlq_routed": 0,
            "late_events": 0,
            "bars_finalized": 0,
            "db_retries": 0,
            "e2e_latencies_ms": deque(maxlen=5000),
            "db_latencies_ms": deque(maxlen=5000),
        }

    def stop(self) -> None:
        self._running = False

    def _hydrate_bar_buffers(self) -> None:
        """Memuat hingga 45 candle terakhir dari DB agar skor ML langsung siap pasca-restart."""
        sess = self.Session()
        try:
            for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
                rows = (
                    sess.query(MinuteBar)
                    .filter(MinuteBar.symbol == sym)
                    .order_by(MinuteBar.window_start.desc())
                    .limit(45)
                    .all()
                )
                if rows:
                    buf = self.bar_buffers.setdefault(sym, deque(maxlen=60))
                    for r in reversed(rows):
                        buf.append({
                            "open_time_utc": r.window_start,
                            "open": r.open,
                            "high": r.high,
                            "low": r.low,
                            "close": r.close,
                            "volume": r.volume,
                            "taker_buy_base": r.buy_volume,
                            "trade_count": r.trade_count,
                            "vwap": r.vwap,
                            "tfi": r.imbalance,
                            "rvar_1m": r.realized_var_1m,
                        })
        except Exception as exc:
            logger.debug("Hydration buffer awal dilewati: %s", exc)
        finally:
            sess.close()

    def _emit_to_dlq(self, raw_bytes: bytes, reason: str) -> None:
        self.producer.produce(
            TOPIC_TRADES_DLQ,
            value=json.dumps({"raw": raw_bytes.decode("utf-8", errors="replace"), "reason": reason}).encode("utf-8"),
        )
        self.producer.poll(0)
        self.stats["dlq_routed"] += 1
        DLQ_EVENTS.labels(reason=reason).inc()

    @staticmethod
    def _build_bar_buffer_entry(bar: dict[str, Any]) -> dict[str, Any]:
        return {
            "open_time_utc": bar["window_start"],
            "open": bar["open"],
            "high": bar["high"],
            "low": bar["low"],
            "close": bar["close"],
            "volume": bar["volume"],
            "taker_buy_base": bar["buy_volume"],
            "trade_count": bar["trade_count"],
            "vwap": bar["vwap"],
            "tfi": bar["imbalance"],
            "rvar_1m": bar["realized_var_1m"],
        }

    def _score_ml_and_rules(
        self,
        bar: dict[str, Any],
        staged_bars: dict[str, list[dict[str, Any]]] | None = None,
        session: Any = None,
        commit_to_buffer: bool = True,
    ) -> dict[str, Any]:
        sym = bar["symbol"]
        entry = self._build_bar_buffer_entry(bar)
        if commit_to_buffer:
            buf = self.bar_buffers.setdefault(sym, deque(maxlen=60))
            buf.append(entry)
            rows_for_sym = list(buf)
        else:
            existing = list(self.bar_buffers.get(sym, ()))
            staged = list((staged_bars or {}).get(sym, ()))
            rows_for_sym = (existing + staged + [entry])[-60:]

        hist_df = pd.DataFrame(rows_for_sym)
        if sym == "BTCUSDT" and len(hist_df) > 0:
            for aux_sym, col_name in (("ETHUSDT", "eth_rvar_1m"), ("SOLUSDT", "sol_rvar_1m")):
                aux_map: dict[Any, float] = {}
                for r in self.bar_buffers.get(aux_sym, ()):
                    aux_map[r["open_time_utc"]] = r["rvar_1m"]
                for r in (staged_bars or {}).get(aux_sym, ()):
                    aux_map[r["open_time_utc"]] = r["rvar_1m"]

                # Fallback query ke DB jika aset lintas-simbol diproses oleh worker consumer lain
                if session is not None:
                    missing_ts = [ts for ts in hist_df["open_time_utc"] if ts not in aux_map]
                    if missing_ts:
                        try:
                            db_aux = (
                                session.query(MinuteBar.window_start, MinuteBar.realized_var_1m)
                                .filter(MinuteBar.symbol == aux_sym, MinuteBar.window_start.in_(missing_ts))
                                .all()
                            )
                            for ws, rv in db_aux:
                                aux_map[ws] = float(rv)
                                if ws.tzinfo is None:
                                    aux_map[ws.replace(tzinfo=timezone.utc)] = float(rv)
                        except Exception as exc:
                            logger.debug("Fallback cross-asset DB untuk %s dilewati: %s", aux_sym, exc)

                if aux_map:
                    hist_df[col_name] = hist_df["open_time_utc"].map(aux_map).fillna(0.0)
                else:
                    hist_df[col_name] = 0.0

        vol_med_30 = float(hist_df["volume"].tail(30).median()) if len(hist_df) > 0 else 0.0
        rvar_5m = float(hist_df["rvar_1m"].tail(5).sum())
        rule_vol_spike = bool(len(hist_df) >= 5 and bar["volume"] > 3.0 * vol_med_30 and vol_med_30 > 0)
        rule_flow_extreme = bool(abs(bar["imbalance"]) > 0.70)

        prob_spike = None
        pred_spike = False
        if self.ml_booster is not None and sym == "BTCUSDT" and len(hist_df) >= MINIMUM_HISTORY_BARS:
            try:
                x_vec = extract_online_feature_vector(hist_df)
                prob_spike = float(self.ml_booster.predict(x_vec.values)[0])
                pred_spike = bool(prob_spike >= self.ml_cutoff)
            except Exception as exc:
                logger.warning("Worker-%d inferensi ML gagal (%s)", self.worker_id, exc)
                prob_spike = None

        return {
            "rolling_rvar_5m": rvar_5m,
            "rolling_vol_median_30m": vol_med_30,
            "rule_volume_spike": rule_vol_spike,
            "rule_flow_extreme": rule_flow_extreme,
            "prob_vol_spike_5m": prob_spike,
            "pred_vol_spike_5m": pred_spike,
        }

    def _persist_batch_with_retry(
        self,
        trade_rows: list[dict[str, Any]],
        bars: list[dict[str, Any]],
        late_recs: list[dict[str, Any]],
    ) -> None:
        """
        Menyimpan batch ke PostgreSQL dengan retry/backoff bila terjadi error infrastruktur transien.
        Tidak membuang pesan valid ke DLQ saat DB sedang down!
        Efek samping buffer lokal dan publish Kafka hilir hanya dieksekusi setelah commit DB berhasil.
        """
        backoff = 0.5
        while self._running:
            session = self.Session()
            t_db0 = time.perf_counter()
            staged_bars: dict[str, list[dict[str, Any]]] = {}
            pending_produces: list[tuple[str, bytes, bytes]] = []
            pending_bar_e2e: list[tuple[str, float]] = []
            try:
                inserted = upsert_raw_trades(session, trade_rows)
                dups = len(trade_rows) - inserted

                for lr in late_recs:
                    session.add(LateEvent(**lr))

                for bar in bars:
                    ok_bar, bar_errs = validate_minute_bar(bar)
                    if not ok_bar:
                        session.add(PipelineIncident(
                            severity="WARN",
                            component="dq_validator",
                            symbol=bar["symbol"],
                            message=f"Bar invalid DQ: {bar_errs}",
                        ))
                        continue

                    bar_db = {k: v for k, v in bar.items() if k != "last_ingestion_ms"}
                    upsert_minute_bar(session, bar_db)

                    analytics = self._score_ml_and_rules(
                        bar,
                        staged_bars=staged_bars,
                        session=session,
                        commit_to_buffer=False,
                    )
                    staged_bars.setdefault(bar["symbol"], []).append(self._build_bar_buffer_entry(bar))

                    now_ms = int(time.time() * 1000)
                    db_ms = (time.perf_counter() - t_db0) * 1000.0
                    e2e_ms = float(max(0, now_ms - int(bar.get("last_ingestion_ms", now_ms))))

                    metric_row = {
                        "symbol": bar["symbol"],
                        "window_start": bar["window_start"],
                        "close": bar["close"],
                        "vwap": bar["vwap"],
                        "volume": bar["volume"],
                        "imbalance": bar["imbalance"],
                        "realized_var_1m": bar["realized_var_1m"],
                        **analytics,
                        "feature_version": FEATURE_VERSION,
                        "model_version": MODEL_VERSION,
                        "e2e_latency_ms": e2e_ms,
                        "db_write_latency_ms": db_ms,
                    }
                    upsert_stream_metric(session, metric_row)

                    # Antrekan pesan topik hilir; baru dikirim ke Redpanda setelah commit DB sukses
                    bar_json = {
                        **{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in bar_db.items()}
                    }
                    sym_key = bar["symbol"].encode()
                    pending_produces.append((TOPIC_BARS_1M, sym_key, json.dumps(bar_json).encode()))
                    pending_produces.append((
                        TOPIC_METRICS_1M,
                        sym_key,
                        json.dumps({
                            "symbol": bar["symbol"],
                            "window_start": bar["window_start"].isoformat(),
                            "vwap": bar["vwap"],
                            "imbalance": bar["imbalance"],
                            **analytics,
                        }).encode(),
                    ))
                    if analytics["rule_volume_spike"] or analytics["pred_vol_spike_5m"]:
                        alert = {
                            "symbol": bar["symbol"],
                            "window_start": bar["window_start"].isoformat(),
                            "rule_volume_spike": analytics["rule_volume_spike"],
                            "pred_vol_spike_5m": analytics["pred_vol_spike_5m"],
                            "prob_vol_spike_5m": analytics["prob_vol_spike_5m"],
                        }
                        pending_produces.append((TOPIC_ALERTS, sym_key, json.dumps(alert).encode()))
                        session.add(PipelineIncident(
                            severity="WARN",
                            component="alert_engine",
                            symbol=bar["symbol"],
                            message="Lonjakan volume >3x median atau deteksi ML volatility spike",
                            metadata_json=json.dumps(alert),
                        ))

                    pending_bar_e2e.append((bar["symbol"], e2e_ms))

                session.commit()

                # Setelah commit DB sukses: sinkronkan buffer lokal, kirim pesan hilir, dan perbarui statistik
                for sym, entries in staged_bars.items():
                    buf = self.bar_buffers.setdefault(sym, deque(maxlen=60))
                    buf.extend(entries)
                for topic, key_b, val_b in pending_produces:
                    self.producer.produce(topic, key=key_b, value=val_b)

                if dups > 0:
                    self.stats["duplicates_suppressed"] += dups
                    DUPLICATE_EVENTS.labels(symbol=trade_rows[0]["symbol"]).inc(dups)
                self.stats["events_valid_stored"] += inserted
                self.stats["bars_finalized"] += len(pending_bar_e2e)
                for sym, e2e_ms in pending_bar_e2e:
                    self.stats["e2e_latencies_ms"].append(e2e_ms)
                    E2E_LATENCY_MS.labels(symbol=sym).observe(e2e_ms)

                db_total_ms = (time.perf_counter() - t_db0) * 1000.0
                self.stats["db_latencies_ms"].append(db_total_ms)
                DB_WRITE_LATENCY_MS.labels(table="batch_upsert").observe(db_total_ms)

                # Catat e2e per-trade batch untuk pemantauan halus
                now_ms_end = int(time.time() * 1000)
                for tr in trade_rows:
                    t_e2e = float(max(0, now_ms_end - int(tr["ingestion_time_ms"])))
                    self.stats["e2e_latencies_ms"].append(t_e2e)
                    E2E_LATENCY_MS.labels(symbol=tr["symbol"]).observe(t_e2e)
                return

            except (OperationalError, SQLAlchemyError) as exc:
                session.rollback()
                self.stats["db_retries"] += 1
                err_short = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
                logger.warning("Worker-%d DB tidak terjangkau (%s). Retry dalam %.1fs...", self.worker_id, err_short, backoff)
                time.sleep(backoff)
                backoff = min(5.0, backoff * 1.5)
            finally:
                session.close()

    def _update_consumer_lag(self, msgs: list[Any]) -> None:
        """Menghitung perkiraan consumer lag dari offset terakhir per partisi Redpanda."""
        if not msgs or not hasattr(self.consumer, "get_watermark_offsets"):
            return
        latest_offsets: dict[int, int] = {}
        for m in msgs:
            if m.error() is None:
                part = m.partition()
                off = m.offset()
                if part not in latest_offsets or off > latest_offsets[part]:
                    latest_offsets[part] = off
        total_lag = 0
        for part, cur_off in latest_offsets.items():
            try:
                _low, high = self.consumer.get_watermark_offsets(
                    TopicPartition(TOPIC_TRADES_RAW, part), cached=True
                )
                if high >= 0:
                    total_lag += max(0, high - (cur_off + 1))
            except Exception:
                continue
        CONSUMER_LAG.labels(group=self.group_id, topic=TOPIC_TRADES_RAW).set(total_lag)

    def run_for(
        self,
        max_idle_seconds: float = 8.0,
        max_messages: int | None = None,
        batch_size: int = 100,
    ) -> dict[str, Any]:
        """Menjalankan loop konsumsi Redpanda sampai batas pesan atau idle timeout."""
        idle_since = None
        processed_msgs = 0

        try:
            while self._running:
                msgs = self.consumer.consume(num_messages=batch_size, timeout=0.5)
                if not msgs:
                    if idle_since is None:
                        idle_since = time.monotonic()
                    elif (time.monotonic() - idle_since) >= max_idle_seconds:
                        break
                    continue

                idle_since = None
                trade_rows: list[dict[str, Any]] = []
                bars_batch: list[dict[str, Any]] = []
                late_batch: list[dict[str, Any]] = []

                for msg in msgs:
                    if msg.error():
                        if msg.error().code() != KafkaError._PARTITION_EOF:
                            logger.error("Kafka error: %s", msg.error())
                        continue

                    self.stats["events_received"] += 1
                    processed_msgs += 1
                    try:
                        payload = json.loads(msg.value().decode("utf-8"))
                    except Exception:
                        self._emit_to_dlq(msg.value() or b"", "json_decode_error")
                        continue

                    valid, parsed, err = validate_trade_payload(payload)
                    if not valid or parsed is None:
                        self._emit_to_dlq(msg.value(), f"invalid_schema:{err}")
                        continue

                    ev = parsed.model_dump()
                    trade_rows.append({
                        "symbol": ev["symbol"],
                        "trade_id": ev["event_id"],
                        "price": ev["price"],
                        "quantity": ev["quantity"],
                        "is_buyer_maker": ev["is_buyer_maker"],
                        "event_time_ms": ev["event_time_ms"],
                        "ingestion_time_ms": ev["ingestion_time_ms"],
                        "kafka_partition": msg.partition(),
                        "kafka_offset": msg.offset(),
                    })
                    if self.lake_writer is not None:
                        self.lake_writer.append(ev)

                    emitted, late_rec = self.aggregator.process_event(ev)
                    bars_batch.extend(emitted)
                    if late_rec is not None:
                        late_batch.append(late_rec)
                        self.stats["late_events"] += 1
                        LATE_EVENTS.labels(symbol=ev["symbol"]).inc()

                    EVENTS_PROCESSED.labels(symbol=ev["symbol"], stage="consumed").inc()

                if trade_rows or bars_batch or late_batch:
                    self._persist_batch_with_retry(trade_rows, bars_batch, late_batch)
                if processed_msgs > 0:
                    try:
                        self.consumer.commit(asynchronous=False)
                    except Exception as exc:
                        logger.debug("Commit offset dilewati: %s", exc)
                self._update_consumer_lag(msgs)
                self.producer.poll(0)

                if max_messages is not None and processed_msgs >= max_messages:
                    break

            # Finalisasi bar tersisa + flush MinIO + simpan laporan DQ akhir
            rem_bars = self.aggregator.flush_watermark(symbol=None)
            if rem_bars:
                self._persist_batch_with_retry([], rem_bars, [])
            if self.lake_writer is not None:
                self.lake_writer.flush()
            self.producer.flush(10)

            sla = compute_sla_metrics(
                events_received=self.stats["events_received"],
                events_valid_stored=self.stats["events_valid_stored"],
                duplicate_count=self.stats["duplicates_suppressed"],
                invalid_schema_count=self.stats["dlq_routed"],
                late_event_count=self.stats["late_events"],
            )
            sess = self.Session()
            try:
                sess.add(DataQualityResult(
                    symbol="ALL",
                    scope="streaming_session",
                    **{k: sla[k] for k in (
                        "events_received", "events_valid_stored", "duplicate_count",
                        "invalid_schema_count", "late_event_count", "completeness_pct",
                        "duplicate_rate_pct", "passed_sla",
                    )},
                    details_json=json.dumps(sla),
                ))
                sess.commit()
            finally:
                sess.close()
        finally:
            try:
                self.producer.flush(5)
            except Exception:
                pass
            self.consumer.close()
            self.db_engine.dispose()

        return self.stats
