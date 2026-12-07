"""
Pengujian Otomatis Komprehensif:
- Unit & Contract Test (Skema Payload, Aturan Kualitas Data, SLA)
- Replay Parity Test (Batch vs Streaming Aggregator dengan rtol=1e-8)
- Anti-Leakage Suite (Future-Feature Test, Threshold Isolation Test)
- Event-Time Watermark, Out-of-Order Ordering, & Late-Event Recording Test
- Database Idempotency Test (ON CONFLICT DO NOTHING / DO UPDATE)
- FastAPI & WebSocket /ws Integration Test pada SQLite Terisolasi
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import lightgbm as lgb  # noqa: F401,E402

from datetime import datetime, timedelta, timezone
import io
import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import web.app as web_app_module
import src.data.audit_klines as audit_module
import src.data.fetch_binance_klines as fetch_module
import src.experiments.run_benchmarks as bench_module
import src.ml.train_volatility_spike as train_ml_module
import src.observability.metrics as metrics_module
import src.reconciliation.daily_reconcile as reconcile_module
import src.streaming.admin as admin_module
import src.streaming.consumer as consumer_module
import src.streaming.producer as producer_module
import src.streaming.run_pipeline as pipeline_module
from src.config import EPSILON, TOPIC_TRADES_DLQ, TOPIC_TRADES_RAW
from sqlalchemy.exc import OperationalError
from src.database.models import (
    Base,
    MinuteBar,
    RawTradeIndex,
    upsert_minute_bar,
    upsert_raw_trades,
)
from src.features.microstructure_features import (
    build_features,
    extract_online_feature_vector,
    get_feature_columns,
)
from src.ml.targets import compute_future_rvar_5m, fit_spike_threshold, label_volatility_spike
from src.quality.validator import compute_sla_metrics, validate_minute_bar, validate_trade_payload
from src.storage.minio_lake import BronzeParquetWriter
from src.streaming.aggregator import MinuteBarAggregator
from src.streaming.producer import TradeStreamProducer


def _sample_closed_bars(n: int = 50) -> pd.DataFrame:
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    rng = np.random.default_rng(7)
    closes = 95000.0 + np.cumsum(rng.normal(0.0, 25.0, size=n))
    vols = rng.uniform(5.0, 25.0, size=n)
    t_buy = vols * rng.uniform(0.3, 0.7, size=n)
    return pd.DataFrame({
        "open_time_utc": [t0 + timedelta(minutes=i) for i in range(n)],
        "open": closes - 5.0,
        "high": closes + 12.0,
        "low": closes - 12.0,
        "close": closes,
        "volume": vols,
        "taker_buy_base": t_buy,
        "trade_count": rng.integers(50, 300, size=n),
        "vwap": closes,
        "eth_rvar_1m": rng.uniform(0.0, 1e-6, size=n),
        "sol_rvar_1m": rng.uniform(0.0, 2e-6, size=n),
    })


def test_schema_contract_and_data_quality_rules():
    ok, parsed, err = validate_trade_payload({
        "event_id": 1001, "symbol": "btcusdt", "price": 97250.25,
        "quantity": 0.0021, "is_buyer_maker": False,
        "event_time_ms": 1735689601234, "ingestion_time_ms": 1735689601300,
    })
    assert ok and parsed is not None and parsed.symbol == "BTCUSDT" and err is None

    bad_ok, _, bad_err = validate_trade_payload({
        "event_id": 1002, "symbol": "BTCUSDT", "price": -5.0,
        "quantity": 0.0021, "is_buyer_maker": False,
        "event_time_ms": 1735689601234, "ingestion_time_ms": 1735689601300,
    })
    assert not bad_ok and bad_err is not None

    inf_ok, _, _ = validate_trade_payload({
        "event_id": 1003, "symbol": "BTCUSDT", "price": float("inf"),
        "quantity": 0.0021, "is_buyer_maker": False,
        "event_time_ms": 1735689601234, "ingestion_time_ms": 1735689601300,
    })
    assert not inf_ok

    nan_ok, _, _ = validate_trade_payload({
        "event_id": 1004, "symbol": "BTCUSDT", "price": 95000.0,
        "quantity": float("nan"), "is_buyer_maker": False,
        "event_time_ms": 1735689601234, "ingestion_time_ms": 1735689601300,
    })
    assert not nan_ok

    bar_ok, errs = validate_minute_bar({
        "symbol": "BTCUSDT", "open": 100.0, "high": 105.0, "low": 98.0, "close": 102.0,
        "volume": 10.0, "trade_count": 5,
        "window_start": datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        "window_end": datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc),
    })
    assert bar_ok and errs == []

    bad_bar, bar_errs = validate_minute_bar({
        "symbol": "BTCUSDT", "open": 100.0, "high": 99.0, "low": 101.0, "close": 102.0,
        "volume": -1.0, "trade_count": 5,
        "window_start": datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc),
        "window_end": datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
    })
    assert not bad_bar and len(bar_errs) >= 4

    sla = compute_sla_metrics(1000, 1000, 0, 0, 2)
    assert sla["passed_sla"] is True and sla["completeness_pct"] == 100.0


def test_feature_parity_offline_vs_online_exact():
    """Memastikan batch feature engineering & online extraction identik dengan rtol=1e-8."""
    df = _sample_closed_bars(50)
    cols = get_feature_columns()
    batch_df = build_features(df)
    online_vec = extract_online_feature_vector(df.iloc[-40:])

    assert list(online_vec.columns) == cols
    assert batch_df["feature_version"].iloc[-1] == "de_vol_v1.0.0"
    np.testing.assert_allclose(
        batch_df[cols].iloc[-1].values,
        online_vec[cols].iloc[0].values,
        rtol=1e-8,
        atol=1e-10,
    )


def test_anti_leakage_future_bars_and_threshold_isolation():
    """Memastikan modifikasi bar masa depan (> as_of_timestamp) tidak mengubah fitur pada t."""
    df = _sample_closed_bars(55)
    t_cutoff = df["open_time_utc"].iloc[45]
    cols = get_feature_columns()

    clean_row = extract_online_feature_vector(df.iloc[:46], as_of_timestamp=t_cutoff)
    df_corrupted_future = df.copy()
    df_corrupted_future.loc[46:, ["close", "high", "low", "volume", "eth_rvar_1m", "sol_rvar_1m"]] = 999999.0
    masked_row = build_features(df_corrupted_future, as_of_timestamp=t_cutoff).iloc[[-1]][cols]

    np.testing.assert_allclose(clean_row.values, masked_row.values, rtol=1e-12, atol=1e-12)

    # Uji isolasi threshold target (hanya dari train)
    df["rvar_1m"] = (np.log(df["close"] / df["close"].shift(1)).fillna(0.0)) ** 2
    fut = compute_future_rvar_5m(df, horizon=5)
    q95_train = fit_spike_threshold(fut.iloc[:35], quantile=0.95)
    labels = label_volatility_spike(fut.dropna(), q95_train)
    assert set(labels.unique()).issubset({0, 1})


def test_event_time_aggregator_out_of_order_and_late_events():
    """Menguji event-time tumbling window, out-of-order open/close, grace period 5s, dan late events."""
    agg = MinuteBarAggregator(grace_seconds=5)
    base_ms = int(datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

    # Event tiba tidak berurutan (detik 50 lalu detik 10)
    emitted1, late1 = agg.process_event({
        "event_id": 1, "symbol": "BTCUSDT", "price": 105.0, "quantity": 2.0,
        "is_buyer_maker": False, "event_time_ms": base_ms + 50_000, "ingestion_time_ms": base_ms + 50_100,
    })
    assert emitted1 == [] and late1 is None

    emitted2, late2 = agg.process_event({
        "event_id": 2, "symbol": "BTCUSDT", "price": 100.0, "quantity": 1.0,
        "is_buyer_maker": True, "event_time_ms": base_ms + 10_000, "ingestion_time_ms": base_ms + 50_200,
    })
    assert emitted2 == [] and late2 is None

    # Event pada 12:01:02 (masih dalam grace period 5 detik -> bar 12:00 belum tutup)
    emitted3, _ = agg.process_event({
        "event_id": 3, "symbol": "BTCUSDT", "price": 108.0, "quantity": 1.0,
        "is_buyer_maker": False, "event_time_ms": base_ms + 62_000, "ingestion_time_ms": base_ms + 62_100,
    })
    assert emitted3 == []

    # Event pada 12:01:06 melewati grace period (12:01:05) -> bar 12:00 final dengan open=100, close=105!
    emitted4, _ = agg.process_event({
        "event_id": 4, "symbol": "BTCUSDT", "price": 109.0, "quantity": 1.0,
        "is_buyer_maker": False, "event_time_ms": base_ms + 66_000, "ingestion_time_ms": base_ms + 66_100,
    })
    assert len(emitted4) == 1
    b = emitted4[0]
    assert b["open"] == 100.0 and b["close"] == 105.0 and b["trade_count"] == 2
    expected_vwap = (105.0 * 2.0 + 100.0 * 1.0) / 3.0
    assert pytest.approx(b["vwap"], rel=1e-6) == expected_vwap

    # Event terlambat datang untuk jendela 12:00 -> tercatat eksplisit sebagai LateEvent
    emitted5, late5 = agg.process_event({
        "event_id": 5, "symbol": "BTCUSDT", "price": 102.0, "quantity": 0.5,
        "is_buyer_maker": False, "event_time_ms": base_ms + 40_000, "ingestion_time_ms": base_ms + 67_000,
    })
    assert emitted5 == [] and late5 is not None and late5["trade_id"] == 5


def test_db_idempotency_and_fastapi_websocket(tmp_path, monkeypatch):
    """Menguji idempotensi ON CONFLICT serta endpoint FastAPI + WebSocket /ws pada SQLite terisolasi."""
    db_file = tmp_path / "test_crypto.db"
    test_engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    sess = TestSession()
    trade = {
        "symbol": "BTCUSDT", "trade_id": 777, "price": 95000.0, "quantity": 0.1,
        "is_buyer_maker": False, "event_time_ms": 1735689600000, "ingestion_time_ms": 1735689600100,
    }
    assert upsert_raw_trades(sess, [trade]) == 1
    assert upsert_raw_trades(sess, [trade]) == 0  # Duplikat diabaikan idempoten

    win_s = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    bar_row = {
        "symbol": "BTCUSDT", "window_start": win_s, "window_end": win_s + timedelta(minutes=1),
        "open": 95000.0, "high": 95100.0, "low": 94950.0, "close": 95050.0,
        "volume": 12.0, "trade_count": 40, "buy_volume": 7.0, "sell_volume": 5.0,
        "vwap": 95030.0, "imbalance": (7.0 - 5.0) / (12.0 + EPSILON), "realized_var_1m": 1e-7,
    }
    upsert_minute_bar(sess, bar_row)
    upsert_minute_bar(sess, bar_row)
    sess.commit()
    assert sess.query(RawTradeIndex).count() == 1
    assert sess.query(MinuteBar).count() == 1
    sess.close()

    monkeypatch.setattr(web_app_module, "engine", test_engine)
    monkeypatch.setattr(web_app_module, "SessionLocal", TestSession)
    with TestClient(web_app_module.app) as client:
        home_resp = client.get("/")
        assert home_resp.status_code == 200
        assert home_resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert home_resp.headers.get("X-Frame-Options") == "DENY"
        assert "Crypto Streaming Data Platform & Volatility Monitor" in home_resp.text
        assert client.get("/health").json()["minute_bars_count"] == 1
        snap = client.get("/api/snapshot?symbol=BTCUSDT").json()
        assert snap["latest"]["close"] == 95050.0
        assert isinstance(snap["latest"]["ml_cutoff"], float) and 0.0 < snap["latest"]["ml_cutoff"] < 1.0
        assert client.get("/api/snapshot?symbol=DOGEUSDT").status_code == 400
        assert client.get("/api/snapshot?symbol=BTCUSDT&limit=9999").status_code == 422
        with client.websocket_connect("/ws") as ws:
            ws_payload = ws.receive_json()
            assert ws_payload["symbol"] == "BTCUSDT" and len(ws_payload["history"]) == 1

    # Simulasikan kegagalan koneksi DB pada /health agar merespons 503 tanpa leak stack trace
    class _BrokenSession:
        def query(self, *_a):
            raise OperationalError("SELECT 1", {}, Exception("down"))

        def close(self):
            pass

    monkeypatch.setattr(web_app_module, "SessionLocal", lambda: _BrokenSession())
    with TestClient(web_app_module.app) as client:
        h503 = client.get("/health")
        assert h503.status_code == 503 and h503.json()["database_connected"] is False
        s503 = client.get("/api/snapshot?symbol=BTCUSDT")
        assert s503.status_code == 503 and "error" in s503.json()

    test_engine.dispose()


def test_bronze_parquet_writer_buffering_and_hive_partitioning():
    """Menguji micro-batch buffering & penulisan partisi Hive Parquet ke Data Lake MinIO."""
    stored_objects: dict[str, bytes] = {}
    buckets: set[str] = set()

    class _FakeMinio:
        def bucket_exists(self, b: str) -> bool:
            return b in buckets

        def make_bucket(self, b: str) -> None:
            buckets.add(b)

        def put_object(self, b: str, key: str, data: io.BytesIO, length: int, content_type: str = "") -> None:
            stored_objects[f"{b}/{key}"] = data.read(length)

    writer = BronzeParquetWriter(client=_FakeMinio(), bucket="crypto-lake", flush_batch_size=3, flush_interval_sec=60.0)
    t0 = int(datetime(2026, 2, 1, 14, 5, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert writer.append({"symbol": "BTCUSDT", "event_time_ms": t0, "price": 95000.0, "quantity": 0.1}) == 0
    assert writer.append({"symbol": "ETHUSDT", "event_time_ms": t0 + 1000, "price": 2700.0, "quantity": 1.0}) == 0
    assert len(stored_objects) == 0  # Belum flush sebelum mencapai batch=3

    flushed = writer.append({"symbol": "BTCUSDT", "event_time_ms": t0 + 2000, "price": 95010.0, "quantity": 0.2})
    assert flushed == 3
    assert any("date=2026-02-01/symbol=BTCUSDT/hour=14/" in k for k in stored_objects)
    assert any("date=2026-02-01/symbol=ETHUSDT/hour=14/" in k for k in stored_objects)

    btc_key = [k for k in stored_objects if "symbol=BTCUSDT" in k][0]
    df_read = pd.read_parquet(io.BytesIO(stored_objects[btc_key]))
    assert len(df_read) == 2
    assert writer.flush() == 0


def test_producer_dlq_routing_and_replay_determinism(monkeypatch):
    """Menguji routing valid->RAW / invalid->DLQ serta determinisme Replay ke Aggregator."""
    published: list[tuple[str, bytes, bytes]] = []

    class _FakeKafkaProducer:
        def __init__(self, cfg):
            self.cfg = cfg

        def produce(self, topic: str, key: bytes, value: bytes):
            published.append((topic, key, value))

        def poll(self, _timeout: float):
            return 0

        def flush(self, _timeout: float):
            return 0

    t_base = int(datetime(2026, 2, 1, 10, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    replay_df = pd.DataFrame([
        {
            "symbol": "BTCUSDT",
            "open_time_ms": t_base,
            "open": 95000.0,
            "high": 95150.0,
            "low": 94900.0,
            "close": 95100.0,
            "volume": 10.0,
            "taker_buy_base": 6.0,
        },
        {
            "symbol": "BTCUSDT",
            "open_time_ms": t_base + 120_000,
            "open": 95100.0,
            "high": 95200.0,
            "low": 95050.0,
            "close": 95180.0,
            "volume": 8.0,
            "taker_buy_base": 4.0,
        },
    ])

    monkeypatch.setattr(producer_module, "Producer", _FakeKafkaProducer)
    monkeypatch.setattr(producer_module, "load_replay_dataframe_from_minio", lambda _obj: replay_df.copy())

    prod = TradeStreamProducer(bootstrap_servers="127.0.0.1:19092")
    stats = prod.run_replay_from_minio(speed=100.0, inject_invalid_every=2)
    assert stats["published_valid"] == 8
    assert stats["dlq_injected"] >= 1

    raw_msgs = [json.loads(val.decode("utf-8")) for top, _k, val in published if top == TOPIC_TRADES_RAW]
    dlq_msgs = [json.loads(val.decode("utf-8")) for top, _k, val in published if top == TOPIC_TRADES_DLQ]
    assert len(raw_msgs) == 8 and len(dlq_msgs) >= 1
    assert all(k == b"BTCUSDT" for top, k, _v in published if top == TOPIC_TRADES_RAW)

    # Determinisme: replay event identik dua kali menghasilkan bar OHLC identik
    def _replay_to_bars(events):
        agg = MinuteBarAggregator(grace_seconds=5)
        bars = []
        for ev in events:
            emitted, _ = agg.process_event(ev)
            bars.extend(emitted)
        bars.extend(agg.flush_watermark(symbol=None))
        return bars

    bars_run1 = _replay_to_bars(raw_msgs)
    bars_run2 = _replay_to_bars(raw_msgs)
    assert len(bars_run1) == 2
    assert bars_run1[0]["open"] == 95000.0 and bars_run1[0]["high"] == 95150.0
    assert bars_run1[0]["low"] == 94900.0 and bars_run1[0]["close"] == 95100.0
    assert bars_run1[0]["vwap"] == bars_run2[0]["vwap"]


def test_reconcile_day_backfill_and_sla_edge_cases(tmp_path, monkeypatch):
    """Menguji deteksi gap & backfill Airflow harian pada SQLite + SLA failure thresholds."""
    db_path = tmp_path / "reconcile_test.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    eng = create_engine(db_url, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    Sess = sessionmaker(autocommit=False, autoflush=False, bind=eng)

    now_floor = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    bar_times = [now_floor - timedelta(minutes=3), now_floor - timedelta(minutes=2), now_floor - timedelta(minutes=1)]

    # Pre-isi 1 bar untuk BTCUSDT agar 2 bar tersisa terdeteksi sebagai missing & di-backfill
    s = Sess()
    upsert_minute_bar(s, {
        "symbol": "BTCUSDT", "window_start": bar_times[0], "window_end": bar_times[0] + timedelta(minutes=1),
        "open": 95000.0, "high": 95050.0, "low": 94980.0, "close": 95020.0,
        "volume": 5.0, "trade_count": 20, "buy_volume": 3.0, "sell_volume": 2.0,
        "vwap": 95010.0, "imbalance": 0.2, "realized_var_1m": 1e-7,
    })
    s.commit()
    s.close()
    eng.dispose()

    def _fake_fetch(symbol: str, days: int = 1, end_dt_utc=None):
        return pd.DataFrame([
            {
                "open_time_utc": ts, "open": 100.0, "high": 105.0, "low": 99.0, "close": 102.0,
                "volume": 5.0, "quote_volume": 505.0, "taker_buy_base": 3.0, "trade_count": 20,
            }
            for ts in bar_times
        ])

    monkeypatch.setattr(reconcile_module, "fetch_symbol_klines", _fake_fetch)
    monkeypatch.setattr(reconcile_module, "RESULTS_DIR", tmp_path)

    rep = reconcile_module.reconcile_day(db_url=db_url, hours_back=1)
    assert rep["symbols"]["BTCUSDT"]["missing_bars_detected"] == 2
    assert rep["symbols"]["BTCUSDT"]["backfilled_bars"] == 2
    assert (tmp_path / "reconciliation_report.json").exists()

    fail_sla = compute_sla_metrics(events_received=1000, events_valid_stored=990, duplicate_count=5, invalid_schema_count=0, late_event_count=1)
    assert fail_sla["passed_sla"] is False and fail_sla["completeness_pct"] == 99.0


def test_consumer_processing_dlq_ml_scoring_and_db_retry(tmp_path, monkeypatch):
    """Menguji CryptoStreamConsumer pada mocked Kafka + SQLite (valid, duplikat, DLQ, ML, DB retry)."""
    db_path = tmp_path / "consumer_test.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    class _FakeMsg:
        def __init__(self, raw_bytes: bytes, partition: int = 0, offset: int = 0):
            self._val = raw_bytes
            self._part = partition
            self._off = offset

        def error(self):
            return None

        def value(self):
            return self._val

        def partition(self):
            return self._part

        def offset(self):
            return self._off

    t0 = int(datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ev1 = {"event_id": 101, "symbol": "BTCUSDT", "price": 95000.0, "quantity": 0.5, "is_buyer_maker": False, "event_time_ms": t0, "ingestion_time_ms": t0 + 10}
    ev2_next = {"event_id": 102, "symbol": "BTCUSDT", "price": 95100.0, "quantity": 0.4, "is_buyer_maker": True, "event_time_ms": t0 + 70_000, "ingestion_time_ms": t0 + 70_010}

    batches = [
        [
            _FakeMsg(b"{bad_json", 0, 0),
            _FakeMsg(json.dumps({"event_id": 99, "symbol": "BTCUSDT", "price": -1.0, "quantity": 0.1, "is_buyer_maker": False, "event_time_ms": t0, "ingestion_time_ms": t0}).encode(), 0, 1),
            _FakeMsg(json.dumps(ev1).encode(), 0, 2),
            _FakeMsg(json.dumps(ev1).encode(), 0, 3),  # Duplikat pada batch yang sama
            _FakeMsg(json.dumps(ev2_next).encode(), 0, 4),
        ]
    ]
    dlq_produced = []

    class _FakeConsumer:
        def __init__(self, _cfg):
            pass

        def subscribe(self, _topics):
            pass

        def consume(self, num_messages=100, timeout=0.5):
            return batches.pop(0) if batches else []

        def commit(self, asynchronous=False):
            pass

        def close(self):
            pass

    class _FakeProducer:
        def __init__(self, _cfg):
            pass

        def produce(self, topic, key=None, value=None):
            if topic == TOPIC_TRADES_DLQ:
                dlq_produced.append(value)

        def poll(self, _t):
            return 0

        def flush(self, _t):
            return 0

    monkeypatch.setattr(consumer_module, "Consumer", _FakeConsumer)
    monkeypatch.setattr(consumer_module, "Producer", _FakeProducer)

    c = consumer_module.CryptoStreamConsumer(worker_id=1, db_url=db_url, enable_minio=False)
    # Uji ketahanan retry saat DB memicu OperationalError sesaat
    orig_upsert = consumer_module.upsert_raw_trades
    calls = {"n": 0}

    def _flaky_upsert(sess, rows):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OperationalError("stmt", {}, Exception("simulated transient outage"))
        return orig_upsert(sess, rows)

    monkeypatch.setattr(consumer_module, "upsert_raw_trades", _flaky_upsert)
    stats = c.run_for(max_idle_seconds=0.05, batch_size=50)
    assert stats["dlq_routed"] == 2
    assert stats["events_valid_stored"] == 2
    assert stats["duplicates_suppressed"] >= 1
    assert stats["bars_finalized"] == 2
    assert stats["db_retries"] == 1
    assert len(dlq_produced) == 2

    # Uji hidrasi cold-start & cross-asset scoring pada consumer baru
    c2 = consumer_module.CryptoStreamConsumer(worker_id=2, db_url=db_url, enable_minio=False)
    assert len(c2.bar_buffers.get("BTCUSDT", [])) == 2
    c2.consumer = _FakeConsumer({})
    c2.consumer.get_watermark_offsets = lambda tp, timeout=0.2, cached=False: (0, 10)
    c2._update_consumer_lag([_FakeMsg(b"{}", 0, 4)])
    c2.db_engine.dispose()


def test_admin_audit_and_ml_metric_helpers():
    """Menguji helper Redpanda admin, audit DataFrame historis, dan metrik klasifikasi biner."""
    created_topics = []

    class _FakeFuture:
        def result(self):
            return None

    class _FakeAdmin:
        def __init__(self, _cfg):
            pass

        def list_topics(self, timeout=10):
            return type("MD", (), {"topics": {"crypto.trades.raw.v1": object()}})()

        def create_topics(self, new_topics):
            for nt in new_topics:
                created_topics.append(nt.topic)
            return {nt.topic: _FakeFuture() for nt in new_topics}

    orig_admin = admin_module.AdminClient
    try:
        admin_module.AdminClient = _FakeAdmin
        admin_module.ensure_topics("127.0.0.1:19092", num_partitions=6)
    finally:
        admin_module.AdminClient = orig_admin
    assert "crypto.bars.1m.v1" in created_topics

    df = _sample_closed_bars(10)
    df["open_time_ms"] = (df["open_time_utc"].astype("int64") // 10**6)
    rep = audit_module.audit_symbol_dataframe(df, "BTCUSDT")
    assert rep["completeness_pct"] == 100.0 and rep["ohlc_inconsistency_rows"] == 0

    m = train_ml_module.evaluate_binary_classifier(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), cutoff=0.5)
    assert m["pr_auc"] == 1.0 and m["csi"] == 1.0


def test_fetch_audit_ml_training_and_pipeline_orchestrator(tmp_path, monkeypatch):
    """Menguji fetch_symbol_klines, run_audit_and_prepare, train_and_evaluate_ml, & run_pipeline terisolasi."""
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    res_dir = tmp_path / "results"
    mod_dir = res_dir / "models"
    fig_dir = res_dir / "figures"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mock Binance REST /api/v3/klines untuk fetch_symbol_klines
    t0_ms = int(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

    class _FakeResp:
        status_code = 200

        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def _fake_get(self, url, params=None, timeout=15):
        s_ms = int(params["startTime"])
        return _FakeResp([
            [s_ms, "95000", "95050", "94950", "95010", "10.0", s_ms + 59999, "950100.0", 25, "6.0", "570060.0", "0"],
            [s_ms + 60000, "95010", "95080", "94990", "95040", "12.0", s_ms + 119999, "1140480.0", 30, "7.0", "665280.0", "0"],
        ])

    monkeypatch.setattr(fetch_module.requests.Session, "get", _fake_get)
    end_dt = datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc)
    fetched = fetch_module.fetch_symbol_klines("BTCUSDT", days=1, end_dt_utc=end_dt)
    assert len(fetched) >= 2 and fetched["symbol"].iloc[0] == "BTCUSDT"

    # 2. Uji run_audit_and_prepare pada 600 bar sintetis 3 aset dengan klaster volatilitas di train/val/test
    rng = np.random.default_rng(123)
    n_bars = 600
    ts_list = [t0_ms + i * 60_000 for i in range(n_bars)]
    vol_regime = np.where((np.arange(n_bars) % 25) < 4, 0.009, 0.0004)
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        base_p = 95000.0 if sym == "BTCUSDT" else (2700.0 if sym == "ETHUSDT" else 180.0)
        closes = base_p + np.cumsum(rng.normal(0.0, base_p * vol_regime, size=n_bars))
        closes = np.maximum(closes, base_p * 0.5)
        vols = rng.uniform(5.0, 40.0, size=n_bars)
        df_sym = pd.DataFrame({
            "open_time_ms": ts_list,
            "open": closes * 0.999,
            "high": closes * 1.002,
            "low": closes * 0.998,
            "close": closes,
            "volume": vols,
            "close_time_ms": [t + 59_999 for t in ts_list],
            "quote_volume": vols * closes,
            "trade_count": rng.integers(30, 300, size=n_bars),
            "taker_buy_base": vols * rng.uniform(0.3, 0.7, size=n_bars),
            "taker_buy_quote": vols * closes * 0.5,
            "symbol": sym,
        })
        df_sym.to_parquet(raw_dir / f"{sym}_1m_180d.parquet", index=False)

    monkeypatch.setattr(audit_module, "RAW_DIR", raw_dir)
    monkeypatch.setattr(audit_module, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(audit_module, "RESULTS_DIR", res_dir)
    audit_rep = audit_module.run_audit_and_prepare(days=180)
    assert audit_rep["cross_asset_rows"] == n_bars
    assert (proc_dir / "crypto_1m_aligned.parquet").exists()

    # 3. Uji train_and_evaluate_ml terisolasi pada dataset sintetis di tmp_path
    monkeypatch.setattr(train_ml_module, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(train_ml_module, "RESULTS_DIR", res_dir)
    monkeypatch.setattr(train_ml_module, "MODELS_DIR", mod_dir)
    monkeypatch.setattr(train_ml_module, "FIGURES_DIR", fig_dir)
    ml_summary = train_ml_module.train_and_evaluate_ml()
    assert "LightGBM_Classifier" in ml_summary["test_metrics"]
    assert (mod_dir / "lgbm_vol_spike_5m.txt").exists()
    assert (fig_dir / "fig01_ml_volatility_spike_eval.png").exists()

    # 4. Uji orkestrator run_pipeline replay mode dengan dependensi eksternal ter-mock
    monkeypatch.setattr(pipeline_module, "PROCESSED_DIR", proc_dir)
    monkeypatch.setattr(pipeline_module, "start_metrics_server", lambda _p: None)
    monkeypatch.setattr(pipeline_module, "ensure_topics", lambda _b: None)
    monkeypatch.setattr(pipeline_module, "seed_replay_sample_to_minio", lambda *_a, **_k: "s3://mock")

    class _DummyCons:
        def __init__(self, **_k):
            pass

        def run_for(self, *_a):
            return {"events_valid_stored": 4}

    class _DummyProd:
        def run_replay_from_minio(self, **_k):
            return {"published_valid": 4}

    monkeypatch.setattr(pipeline_module, "CryptoStreamConsumer", _DummyCons)
    monkeypatch.setattr(pipeline_module, "TradeStreamProducer", _DummyProd)
    pipeline_module.run_pipeline(mode="replay", speed=10.0, consumers=1, max_events=4)

    # 5. Uji summarize_latency, metrics server fallback, & reset_topic
    lat = bench_module._summarize_latency([1.0, 2.0, 3.0, 4.0, 10.0])
    assert lat["p50_ms"] == 3.0 and lat["max_ms"] == 10.0
    assert bench_module._summarize_latency([])["p99_ms"] == 0.0
    monkeypatch.setattr(metrics_module, "_METRICS_STARTED", False)
    monkeypatch.setattr(metrics_module, "start_http_server", lambda _p: None)
    metrics_module.start_metrics_server(9199)
    assert metrics_module._METRICS_STARTED is True

    deleted_topics = []

    class _FakeAdminReset:
        def __init__(self, _cfg):
            pass

        def list_topics(self, timeout=10):
            return type("MD", (), {"topics": {"crypto.trades.raw.v1": object(), "crypto.trades.dlq.v1": object(), "crypto.bars.1m.v1": object(), "crypto.metrics.1m.v1": object(), "crypto.alerts.v1": object()}})()

        def delete_topics(self, topics, operation_timeout=15):
            deleted_topics.extend(topics)
            return {t: type("F", (), {"result": lambda self: None})() for t in topics}

    monkeypatch.setattr(admin_module, "AdminClient", _FakeAdminReset)
    admin_module.reset_topic("crypto.trades.raw.v1", "127.0.0.1:19092")
    assert deleted_topics == ["crypto.trades.raw.v1"]


def test_aggregator_empty_past_window_late_and_bounded_history():
    """Memastikan late event pada jendela kosong lampau tidak merusak last_close dan histori terbatas."""
    agg = MinuteBarAggregator(grace_seconds=5, max_finalized_history=3)
    base_ms = int(datetime(2026, 2, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

    # Dorong watermark melewati 5 menit sehingga jendela menit-0 (yang kosong) telah lewat
    for m in range(1, 6):
        agg.process_event({
            "event_id": m, "symbol": "BTCUSDT", "price": 95000.0 + m * 10.0, "quantity": 0.5,
            "is_buyer_maker": False, "event_time_ms": base_ms + m * 60_000 + 10_000,
            "ingestion_time_ms": base_ms + m * 60_000 + 10_100,
        })

    assert len(agg.finalized_bars) <= 3
    prev_close = agg.last_close_by_symbol["BTCUSDT"]

    # Event terlambat datang untuk menit-0 yang sebelumnya kosong -> harus ditandai late tanpa ubah last_close
    emitted, late = agg.process_event({
        "event_id": 999, "symbol": "BTCUSDT", "price": 80000.0, "quantity": 1.0,
        "is_buyer_maker": True, "event_time_ms": base_ms + 5_000, "ingestion_time_ms": base_ms + 310_000,
    })
    assert emitted == []
    assert late is not None and late["trade_id"] == 999 and late["lateness_ms"] >= 0
    assert agg.last_close_by_symbol["BTCUSDT"] == prev_close


def test_validator_nonfinite_bar_minio_retry_and_dotenv(tmp_path, monkeypatch):
    """Menguji penolakan NaN/Inf pada bar, retry upload MinIO, serta pemuatan .env tanpa menimpa env shell."""
    ok_nan, errs_nan = validate_minute_bar({
        "symbol": "BTCUSDT", "open": float("nan"), "high": 105.0, "low": 98.0, "close": 102.0,
        "volume": float("inf"), "trade_count": 5,
        "window_start": datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc),
        "window_end": datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc),
    })
    assert not ok_nan and "open_nonpositive" in errs_nan and "volume_negative" in errs_nan

    attempts = {"n": 0}
    stored: dict[str, bytes] = {}

    class _FlakyMinio:
        def bucket_exists(self, _b: str) -> bool:
            return True

        def put_object(self, b: str, key: str, data: io.BytesIO, length: int, content_type: str = "") -> None:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient network reset")
            stored[f"{b}/{key}"] = data.read(length)

    monkeypatch.setattr("src.storage.minio_lake.time.sleep", lambda _s: None)
    writer = BronzeParquetWriter(client=_FlakyMinio(), bucket="crypto-lake", flush_batch_size=1, flush_interval_sec=60.0)
    t0 = int(datetime(2026, 2, 1, 15, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    assert writer.append({"symbol": "BTCUSDT", "event_time_ms": t0, "price": 95000.0, "quantity": 0.1}) == 1
    assert attempts["n"] == 2 and len(stored) == 1

    # Uji pemuatan .env tanpa menimpa variabel lingkungan yang sudah ditetapkan
    from src.config import _load_dotenv
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nPSD_TEST_NEW=alpha\nPSD_TEST_KEEP=from_file\n", encoding="utf-8")
    monkeypatch.delenv("PSD_TEST_NEW", raising=False)
    monkeypatch.setenv("PSD_TEST_KEEP", "from_shell")
    _load_dotenv(env_file)
    assert os.environ["PSD_TEST_NEW"] == "alpha"
    assert os.environ["PSD_TEST_KEEP"] == "from_shell"


def test_consumer_commit_retry_atomicity_and_cross_asset_db_fallback(tmp_path, monkeypatch):
    """Memastikan retry pasca-gagal commit tidak menggandakan buffer/Kafka hilir & fallback cross-asset DB bekerja."""
    db_path = tmp_path / "retry_atomic.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    produced_topics: list[str] = []

    class _NoopConsumer:
        def __init__(self, _cfg):
            pass

        def subscribe(self, _t):
            pass

        def close(self):
            pass

    class _RecProducer:
        def __init__(self, _cfg):
            pass

        def produce(self, topic, key=None, value=None):
            produced_topics.append(topic)

        def poll(self, _t):
            return 0

        def flush(self, _t):
            return 0

    monkeypatch.setattr(consumer_module, "Consumer", _NoopConsumer)
    monkeypatch.setattr(consumer_module, "Producer", _RecProducer)
    monkeypatch.setattr(consumer_module.time, "sleep", lambda _s: None)

    c = consumer_module.CryptoStreamConsumer(worker_id=1, db_url=db_url, enable_minio=False)

    # Pre-simpan bar ETHUSDT di DB (simulasi diproses oleh worker consumer lain)
    win_s = datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc)
    sess_seed = c.Session()
    upsert_minute_bar(sess_seed, {
        "symbol": "ETHUSDT", "window_start": win_s, "window_end": win_s + timedelta(minutes=1),
        "open": 2700.0, "high": 2710.0, "low": 2690.0, "close": 2705.0,
        "volume": 50.0, "trade_count": 20, "buy_volume": 30.0, "sell_volume": 20.0,
        "vwap": 2702.0, "imbalance": 0.2, "realized_var_1m": 4.2e-6,
    })
    sess_seed.commit()
    sess_seed.close()

    # Bungkus Session agar commit() pertama gagal sekali (simulasi koneksi terputus saat commit)
    real_session_factory = c.Session
    commit_calls = {"n": 0}

    def _flaky_commit_session():
        sess = real_session_factory()
        orig_commit = sess.commit

        def _commit_once_fail():
            commit_calls["n"] += 1
            if commit_calls["n"] == 1:
                raise OperationalError("COMMIT", {}, Exception("commit dropped"))
            return orig_commit()

        sess.commit = _commit_once_fail
        return sess

    c.Session = _flaky_commit_session
    btc_bar = {
        "symbol": "BTCUSDT", "window_start": win_s, "window_end": win_s + timedelta(minutes=1),
        "open": 95000.0, "high": 95100.0, "low": 94950.0, "close": 95050.0,
        "volume": 10.0, "trade_count": 15, "buy_volume": 6.0, "sell_volume": 4.0,
        "vwap": 95020.0, "imbalance": 0.2, "realized_var_1m": 1.1e-6,
        "last_ingestion_ms": int(win_s.timestamp() * 1000) + 1000,
    }
    c._persist_batch_with_retry([], [btc_bar], [])

    assert commit_calls["n"] == 2
    assert c.stats["db_retries"] == 1
    assert c.stats["bars_finalized"] == 1
    assert len(c.bar_buffers["BTCUSDT"]) == 1
    assert produced_topics.count(consumer_module.TOPIC_BARS_1M) == 1
    assert produced_topics.count(consumer_module.TOPIC_METRICS_1M) == 1
    c.db_engine.dispose()


def test_producer_live_malformed_ws_routes_to_dlq_without_disconnect(monkeypatch):
    """Memastikan pesan WebSocket rusak dikirim ke DLQ tanpa memutus koneksi live."""
    import asyncio

    produced: list[tuple[str, bytes, bytes]] = []
    connect_calls = {"n": 0}

    class _FakeProd:
        def __init__(self, _cfg):
            pass

        def produce(self, topic, key=None, value=None):
            produced.append((topic, key, value))

        def poll(self, _t):
            return 0

        def flush(self, _t):
            return 0

    t0_ms = int(datetime(2026, 2, 1, 10, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ws_frames = [
        "{not-valid-json",
        json.dumps({"data": {"a": 5001, "s": "BTCUSDT", "p": "96000.5", "q": "0.15", "m": False, "T": t0_ms}}),
    ]

    class _FakeWS:
        async def __aenter__(self):
            connect_calls["n"] += 1
            return self

        async def __aexit__(self, *_a):
            return False

        async def recv(self):
            return ws_frames.pop(0)

    monkeypatch.setattr(producer_module, "Producer", _FakeProd)
    monkeypatch.setattr(producer_module.websockets, "connect", lambda *_a, **_k: _FakeWS())

    prod = TradeStreamProducer(bootstrap_servers="127.0.0.1:19092")
    sent = asyncio.run(prod.run_live(max_events=1))
    assert sent == 1
    assert connect_calls["n"] == 1  # Tidak reconnect meski ada frame rusak
    assert any(t == TOPIC_TRADES_DLQ for t, _k, _v in produced)
    assert any(t == TOPIC_TRADES_RAW for t, _k, _v in produced)
