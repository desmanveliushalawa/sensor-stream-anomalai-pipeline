"""Eksperimen DE terukur untuk audit:
1. Benchmark skalabilitas terkendali (input konstan 3.600 event, N=3 pengulangan per konfigurasi).
2. Eksperimen rekonsiliasi berbasis bar hasil streaming nyata (pre-delete match rate, delete 6 bar/simbol, backfill, & idempotensi pass ke-2).
"""

from datetime import datetime, timedelta, timezone
import json
import logging
import time
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import sessionmaker

from src.config import DATABASE_URL, EPSILON, KAFKA_BOOTSTRAP_SERVERS, PROCESSED_DIR, RESULTS_DIR, SYMBOLS, TOPIC_TRADES_RAW
from src.data.fetch_binance_klines import fetch_symbol_klines
from src.database.connection import create_db_engine
from src.database.models import Base, MinuteBar, upsert_minute_bar
from src.experiments.run_benchmarks import _prepare_multi_symbol_replay, _reset_test_tables, run_single_scenario
from src.storage.minio_lake import seed_replay_sample_to_minio
from src.streaming.admin import ensure_topics, reset_topic
from src.streaming.consumer import CryptoStreamConsumer
from src.streaming.producer import TradeStreamProducer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _agg_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "mean": round(float(np.mean(arr)), 3),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
        "median": round(float(q50), 3),
        "iqr": round(float(q75 - q25), 3),
        "runs": [round(float(v), 3) for v in values],
    }


def run_controlled_scalability(db_engine, replay_obj: str, repeats: int = 3, fixed_events: int = 3600) -> list[dict[str, Any]]:
    """Mengukur throughput & latensi pada jumlah event konstan dengan N=3 pengulangan."""
    configs = [
        ("Ctrl_1c_10x", 1, 10.0),
        ("Ctrl_2c_10x", 2, 10.0),
        ("Ctrl_3c_10x", 3, 10.0),
        ("Ctrl_3c_50x", 3, 50.0),
    ]
    # Warm-up singkat (dibuang dari metrik) agar koneksi & JVM/C++ cache broker stabil
    logger.info("Menjalankan warm-up benchmark terkendali (300 event)...")
    _ = run_single_scenario("Warmup", n_consumers=1, speed=50.0, max_events=300, replay_obj=replay_obj, db_engine=db_engine)

    results = []
    for name, n_cons, speed in configs:
        run_items = []
        for r in range(1, repeats + 1):
            logger.info("Menjalankan %s ulangan %d/%d (events=%d)...", name, r, repeats, fixed_events)
            res = run_single_scenario(
                f"{name}_r{r}",
                n_consumers=n_cons,
                speed=speed,
                max_events=fixed_events,
                replay_obj=replay_obj,
                db_engine=db_engine,
            )
            run_items.append(res)
        results.append({
            "config": name,
            "consumers": n_cons,
            "replay_speed": speed,
            "fixed_events": fixed_events,
            "repeats": repeats,
            "completeness_pct": _agg_stats([x["completeness_pct"] for x in run_items]),
            "throughput_eps": _agg_stats([x["throughput_eps"] for x in run_items]),
            "e2e_p50_ms": _agg_stats([x["e2e_latency"]["p50_ms"] for x in run_items]),
            "e2e_p95_ms": _agg_stats([x["e2e_latency"]["p95_ms"] for x in run_items]),
            "db_p50_ms": _agg_stats([x["db_latency"]["p50_ms"] for x in run_items]),
            "last_worker_split": run_items[-1]["per_worker_received"],
        })
    return results


def run_streaming_reconciliation_audit(db_engine) -> dict[str, Any]:
    """Menguji rekonsiliasi nyata: stream 120 bar/simbol, cocokkan ke Binance REST, hapus 6 bar/simbol, backfill, lalu pass ke-2."""
    _reset_test_tables(db_engine)
    reset_topic(TOPIC_TRADES_RAW, KAFKA_BOOTSTRAP_SERVERS)

    # Ambil 120 menit terakhir lengkap yang tersedia di Binance REST (2 jam penuh hingga 5 menit lalu)
    end_utc = (datetime.now(timezone.utc) - timedelta(minutes=5)).replace(second=0, microsecond=0)
    start_utc = end_utc - timedelta(hours=2)

    ref_frames = {}
    stream_rows = []
    for sym in SYMBOLS:
        df_ref = fetch_symbol_klines(sym, days=1, end_dt_utc=end_utc)
        df_win = df_ref[(df_ref["open_time_utc"] >= start_utc) & (df_ref["open_time_utc"] < end_utc)].reset_index(drop=True)
        ref_frames[sym] = df_win
        stream_rows.append(df_win)

    stream_df = pd.concat(stream_rows, ignore_index=True).sort_values("open_time_ms").reset_index(drop=True)
    local_pq = PROCESSED_DIR / "recon_streaming_120m.parquet"
    stream_df.to_parquet(local_pq, index=False)
    obj_name = "replay/recon_streaming_120m.parquet"
    seed_replay_sample_to_minio(str(local_pq), object_name=obj_name)

    # Alirkan seluruh bar (120 bar x 3 simbol x 4 sub-trade = 1.440 event) melalui Redpanda -> Consumer -> PostgreSQL
    group_id = f"recon-audit-{int(time.time() * 1000)}"
    consumer = CryptoStreamConsumer(worker_id=1, group_id=group_id)
    producer = TradeStreamProducer()

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_cons = pool.submit(consumer.run_for, 8.0, None)
        time.sleep(2.0)
        prod_res = producer.run_replay_from_minio(object_name=obj_name, speed=50.0, max_events=len(stream_df) * 4)
        cons_res = f_cons.result()

    Session = sessionmaker(autocommit=False, autoflush=False, bind=db_engine)
    session = Session()
    try:
        # 1. Pre-deletion match rate: bandingkan bar hasil streaming vs Binance REST
        pre_delete_report = {}
        delete_targets: dict[str, list[datetime]] = {}
        for sym in SYMBOLS:
            df_win = ref_frames[sym]
            rows = (
                session.query(MinuteBar)
                .filter(MinuteBar.symbol == sym, MinuteBar.window_start >= start_utc, MinuteBar.window_start < end_utc)
                .order_by(MinuteBar.window_start.asc())
                .all()
            )
            ex_map = {r.window_start.replace(tzinfo=timezone.utc): r for r in rows}
            matched = 0
            compared = 0
            close_diffs = []
            vol_diffs = []
            for _, row in df_win.iterrows():
                ts = row["open_time_utc"].to_pydatetime().replace(tzinfo=timezone.utc)
                if ts in ex_map:
                    compared += 1
                    ex = ex_map[ts]
                    cd = abs(float(ex.close) - float(row["close"]))
                    vd = abs(float(ex.volume) - float(row["volume"]))
                    close_diffs.append(cd)
                    vol_diffs.append(vd)
                    if cd < 1e-8 and vd < 1e-8:
                        matched += 1
            pre_delete_report[sym] = {
                "expected_bars": int(len(df_win)),
                "streamed_bars": int(len(rows)),
                "compared_bars": compared,
                "matched_within_1e_8": matched,
                "match_rate_pct": round(100.0 * matched / max(compared, 1), 4),
                "max_abs_close_diff": float(max(close_diffs)) if close_diffs else None,
                "max_abs_vol_diff": float(max(vol_diffs)) if vol_diffs else None,
            }
            # Pilih 6 bar di tengah untuk dihapus sengaja
            mid_start = max(10, len(rows) // 2 - 3)
            delete_targets[sym] = [r.window_start for r in rows[mid_start : mid_start + 6]]

        # 2. Hapus sengaja 6 bar per simbol (18 bar total)
        deleted_total = 0
        for sym, ts_list in delete_targets.items():
            for ts in ts_list:
                res_del = session.execute(
                    text("DELETE FROM minute_bars WHERE symbol = :sym AND window_start = :ws"),
                    {"sym": sym, "ws": ts},
                )
                deleted_total += int(res_del.rowcount or 0)
        session.commit()

        # 3. Fungsi rekonsiliasi pada jendela identik (Pass 1 & Pass 2 idempotensi)
        def _run_window_reconcile() -> dict[str, Any]:
            pass_rep = {}
            for sym in SYMBOLS:
                df_win = ref_frames[sym]
                rows = (
                    session.query(MinuteBar)
                    .filter(MinuteBar.symbol == sym, MinuteBar.window_start >= start_utc, MinuteBar.window_start < end_utc)
                    .all()
                )
                ex_map = {r.window_start.replace(tzinfo=timezone.utc): r for r in rows}
                missing = 0
                backfilled = 0
                for _, row in df_win.iterrows():
                    ts = row["open_time_utc"].to_pydatetime().replace(tzinfo=timezone.utc)
                    if ts not in ex_map:
                        missing += 1
                        buy_v = float(row["taker_buy_base"])
                        vol = float(row["volume"])
                        sell_v = max(vol - buy_v, 0.0)
                        vwap = float(row["quote_volume"] / max(vol, EPSILON)) if vol > 0 else float(row["close"])
                        upsert_minute_bar(session, {
                            "symbol": sym,
                            "window_start": ts,
                            "window_end": ts + timedelta(minutes=1),
                            "open": float(row["open"]),
                            "high": float(row["high"]),
                            "low": float(row["low"]),
                            "close": float(row["close"]),
                            "volume": vol,
                            "trade_count": int(row["trade_count"]),
                            "buy_volume": buy_v,
                            "sell_volume": sell_v,
                            "vwap": vwap,
                            "imbalance": float((buy_v - sell_v) / (vol + EPSILON)),
                            "realized_var_1m": 0.0,
                            "is_final": True,
                            "late_event_count": 0,
                            "bar_revision": 1,
                            "source": "airflow_backfill",
                            "bar_finalized_ms": int(datetime.now(timezone.utc).timestamp() * 1000),
                        })
                        backfilled += 1
                session.commit()
                final_n = (
                    session.query(MinuteBar)
                    .filter(MinuteBar.symbol == sym, MinuteBar.window_start >= start_utc, MinuteBar.window_start < end_utc)
                    .count()
                )
                pass_rep[sym] = {
                    "streamed_present": int(len(rows)),
                    "missing_detected": missing,
                    "backfilled": backfilled,
                    "post_reconcile_bars": int(final_n),
                }
            return pass_rep

        pass1 = _run_window_reconcile()
        pass2 = _run_window_reconcile()
    finally:
        session.close()

    return {
        "window_start_utc": start_utc.isoformat(),
        "window_end_utc": end_utc.isoformat(),
        "stream_published": prod_res["published_valid"],
        "stream_stored": cons_res["events_valid_stored"],
        "pre_delete_streaming_vs_rest": pre_delete_report,
        "deliberately_deleted_bars": deleted_total,
        "reconcile_pass1": pass1,
        "reconcile_pass2_idempotency": pass2,
    }


def main() -> None:
    ensure_topics(KAFKA_BOOTSTRAP_SERVERS)
    replay_obj = _prepare_multi_symbol_replay()
    db_engine = create_db_engine(DATABASE_URL)
    Base.metadata.create_all(bind=db_engine)
    try:
        ctrl = run_controlled_scalability(db_engine, replay_obj, repeats=3, fixed_events=3600)
        recon_audit = run_streaming_reconciliation_audit(db_engine)
        out = {
            "controlled_scalability_3600_events_3runs": ctrl,
            "streaming_reconciliation_audit": recon_audit,
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "de_audit_experiments.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))
    finally:
        db_engine.dispose()


if __name__ == "__main__":
    main()
