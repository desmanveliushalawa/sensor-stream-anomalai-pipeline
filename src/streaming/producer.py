"""
Data Producer Event-Driven untuk Redpanda (`crypto.trades.raw.v1` & `crypto.trades.dlq.v1`).
Mendukung:
1. PIPELINE_MODE=live : Koneksi Binance Public WebSocket + reconnect exponential backoff,
   jitter, heartbeat/stall detection, validasi schema, serta routing event rusak ke DLQ.
2. PIPELINE_MODE=replay : Membaca Parquet dari MinIO Data Lake dan menerbitkannya kembali
   ke Redpanda dengan kecepatan 1x, 10x, atau 50x (atau burst tanpa sleep untuk uji batas).
"""

import asyncio
import json
import logging
import random
import time
from typing import Any

from confluent_kafka import Producer
import websockets

from src.config import (
    BINANCE_WS_STREAM,
    HEARTBEAT_TIMEOUT_SECONDS,
    KAFKA_BOOTSTRAP_SERVERS,
    SCHEMA_VERSION,
    TOPIC_TRADES_DLQ,
    TOPIC_TRADES_RAW,
)
from src.observability.metrics import DLQ_EVENTS, EVENTS_PROCESSED, PRODUCER_ERRORS, WS_RECONNECTS
from src.quality.validator import validate_trade_payload
from src.storage.minio_lake import load_replay_dataframe_from_minio

logger = logging.getLogger(__name__)


class TradeStreamProducer:
    """Producer event-driven dengan dukungan partisi berbasis symbol dan DLQ."""

    def __init__(self, bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS):
        self.producer = Producer({
            "bootstrap.servers": bootstrap_servers,
            "acks": "all",
            "linger.ms": 5,
            "batch.num.messages": 500,
        })
        self._running = True

    def stop(self) -> None:
        self._running = False

    def _publish_raw_or_dlq(self, raw_payload: dict[str, Any]) -> bool:
        valid, parsed, err = validate_trade_payload(raw_payload)
        sym = str(raw_payload.get("symbol", "UNKNOWN"))
        if not valid or parsed is None:
            dlq_msg = {"raw_payload": raw_payload, "error": err, "dlq_time_ms": int(time.time() * 1000)}
            self.producer.produce(
                TOPIC_TRADES_DLQ,
                key=sym.encode("utf-8"),
                value=json.dumps(dlq_msg).encode("utf-8"),
            )
            DLQ_EVENTS.labels(reason="schema_validation").inc()
            self.producer.poll(0)
            return False

        msg_dict = parsed.model_dump()
        self.producer.produce(
            TOPIC_TRADES_RAW,
            key=parsed.symbol.encode("utf-8"),
            value=json.dumps(msg_dict).encode("utf-8"),
        )
        EVENTS_PROCESSED.labels(symbol=parsed.symbol, stage="produced").inc()
        self.producer.poll(0)
        return True

    async def run_live(self, max_events: int | None = None) -> int:
        """Streaming live langsung dari Binance Spot WebSocket dengan backoff reconnect."""
        sent_count = 0
        backoff = 1.0
        while self._running:
            try:
                async with websockets.connect(
                    BINANCE_WS_STREAM, ping_interval=20, ping_timeout=10, open_timeout=15
                ) as ws:
                    logger.info("Terhubung ke Binance Public WebSocket (%s)", BINANCE_WS_STREAM)
                    backoff = 1.0
                    while self._running:
                        raw_txt = await asyncio.wait_for(ws.recv(), timeout=HEARTBEAT_TIMEOUT_SECONDS)
                        now_ms = int(time.time() * 1000)
                        try:
                            wrapper = json.loads(raw_txt)
                            d = wrapper.get("data", wrapper) if isinstance(wrapper, dict) else {}
                            payload = {
                                "schema_version": SCHEMA_VERSION,
                                "event_id": int(d["a"]),
                                "symbol": str(d["s"]).upper(),
                                "price": float(d["p"]),
                                "quantity": float(d["q"]),
                                "is_buyer_maker": bool(d["m"]),
                                "event_time_ms": int(d["T"]),
                                "ingestion_time_ms": now_ms,
                            }
                        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as parse_exc:
                            dlq_msg = {
                                "raw_message": str(raw_txt)[:512],
                                "error": f"ws_payload_error:{parse_exc}",
                                "dlq_time_ms": now_ms,
                            }
                            self.producer.produce(
                                TOPIC_TRADES_DLQ,
                                key=b"UNKNOWN",
                                value=json.dumps(dlq_msg).encode("utf-8"),
                            )
                            DLQ_EVENTS.labels(reason="ws_payload_error").inc()
                            self.producer.poll(0)
                            continue
                        if self._publish_raw_or_dlq(payload):
                            sent_count += 1
                        if max_events is not None and sent_count >= max_events:
                            self._running = False
                            break
            except Exception as exc:
                if not self._running:
                    break
                WS_RECONNECTS.inc()
                PRODUCER_ERRORS.inc()
                sleep_s = min(30.0, backoff) + random.uniform(0.0, 0.5)
                logger.warning("WebSocket terputus (%s). Reconnect dalam %.2f detik...", exc, sleep_s)
                await asyncio.sleep(sleep_s)
                backoff = min(30.0, backoff * 2.0)

        self.producer.flush(10)
        return sent_count

    def run_replay_from_minio(
        self,
        object_name: str = "replay/crypto_replay_sample.parquet",
        speed: float = 10.0,
        max_events: int | None = None,
        inject_invalid_every: int | None = None,
    ) -> dict[str, Any]:
        """
        Membaca bar historis Parquet dari MinIO lalu membangkitkan event transaksi sintetis
        deterministik (4 sub-trade per candle 1-menit: O->L->H->C + buy/sell sesuai taker_buy)
        ke topik Redpanda `crypto.trades.raw.v1` untuk simulasi replay 1x, 10x, 50x.
        """
        df = load_replay_dataframe_from_minio(object_name)
        df = df.sort_values("open_time_ms").reset_index(drop=True)

        total_published = 0
        dlq_injected = 0
        start_wall = time.perf_counter()

        # Pacing deterministik berbasis wall-clock (~20 eps pada 1x, ~200 eps pada 10x, burst pada >=50x)
        target_eps = (20.0 * speed) if (0.0 < speed < 50.0) else None

        base_trade_id = 900_000_000
        for row_idx, row in df.iterrows():
            if not self._running:
                break
            if max_events is not None and total_published >= max_events:
                break

            sym = str(row["symbol"])
            t0_ms = int(row["open_time_ms"])
            vol = max(float(row["volume"]), 1e-6)
            t_buy = max(float(row["taker_buy_base"]), 0.0)
            t_sell = max(vol - t_buy, 0.0)

            sub_ticks = [
                (t0_ms + 1_000, float(row["open"]), max(t_buy * 0.4, 1e-6), False),
                (t0_ms + 15_000, float(row["low"]), max(t_sell * 0.5, 1e-6), True),
                (t0_ms + 35_000, float(row["high"]), max(t_buy * 0.6, 1e-6), False),
                (t0_ms + 55_000, float(row["close"]), max(t_sell * 0.5, 1e-6), True),
            ]
            for s_idx, (ev_ms, pr, qt, is_bm) in enumerate(sub_ticks):
                base_trade_id += 1
                now_ms = int(time.time() * 1000)
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "event_id": base_trade_id,
                    "symbol": sym,
                    "price": pr,
                    "quantity": qt,
                    "is_buyer_maker": is_bm,
                    "event_time_ms": ev_ms,
                    "ingestion_time_ms": now_ms,
                }
                if inject_invalid_every and (total_published + 1) % inject_invalid_every == 0:
                    bad = dict(payload)
                    bad["price"] = -1.0
                    self._publish_raw_or_dlq(bad)
                    dlq_injected += 1

                if self._publish_raw_or_dlq(payload):
                    total_published += 1
                if target_eps is not None:
                    expected_t = start_wall + (total_published / target_eps)
                    lag_s = expected_t - time.perf_counter()
                    if lag_s >= 0.015:
                        time.sleep(lag_s)
                if max_events is not None and total_published >= max_events:
                    break

        self.producer.flush(15)
        elapsed = time.perf_counter() - start_wall
        return {
            "mode": "replay",
            "speed": speed,
            "published_valid": total_published,
            "dlq_injected": dlq_injected,
            "elapsed_sec": round(elapsed, 3),
            "publish_rate_eps": round(total_published / max(elapsed, 1e-6), 2),
        }
