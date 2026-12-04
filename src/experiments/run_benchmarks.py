"""
Orkestrator Eksperimen Sistem Data Engineering (Skenario A s.d. F):
- A: 1 consumer, Replay 1x (baseline throughput & p50/p95/p99 latensi)
- B: 1 consumer, Replay 10x (consumer lag & kestabilan)
- C: 2 consumer paralel, Replay 10x (skalabilitas partisi)
- D: 3 consumer paralel, Replay 50x + injeksi event rusak DLQ (kapasitas & MinIO flush)
- E: Restart consumer di tengah Replay 10x (recovery & zero duplicate rate)
- F: PostgreSQL down (docker pause -> retry/backoff -> unpause) (ketahanan tanpa DLQ drop)
"""

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import subprocess
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import text

from src.config import (
    DATABASE_URL,
    FIGURES_DIR,
    KAFKA_BOOTSTRAP_SERVERS,
    PROCESSED_DIR,
    RESULTS_DIR,
    SYMBOLS,
    TOPIC_TRADES_RAW,
)
from src.database.connection import create_db_engine
from src.database.models import Base, DataQualityResult, MinuteBar, RawTradeIndex
from src.observability.metrics import start_metrics_server
from src.reconciliation.daily_reconcile import reconcile_day
from src.storage.minio_lake import seed_replay_sample_to_minio
from src.streaming.admin import ensure_topics, reset_topic
from src.streaming.consumer import CryptoStreamConsumer
from src.streaming.producer import TradeStreamProducer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)


def _prepare_multi_symbol_replay() -> str:
    """Menyiapkan sample Parquet multi-simbol (BTC/ETH/SOL) di MinIO untuk uji 6 partisi."""
    from src.config import HISTORY_DAYS, RAW_DIR
    parts = []
    for sym in SYMBOLS:
        p = RAW_DIR / f"{sym}_1m_{HISTORY_DAYS}d.parquet"
        s_df = pd.read_parquet(p).tail(500).copy()
        parts.append(s_df)
    multi = pd.concat(parts, ignore_index=True).sort_values("open_time_ms").reset_index(drop=True)
    local_multi = PROCESSED_DIR / "multi_symbol_replay_seed.parquet"
    multi.to_parquet(local_multi, index=False)
    seed_replay_sample_to_minio(str(local_multi), object_name="replay/multi_symbol_seed.parquet")
    return "replay/multi_symbol_seed.parquet"


def _reset_test_tables(engine) -> None:
    """Membersihkan isi tabel sementara sebelum setiap skenario uji benchmark terisolasi."""
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE raw_trade_index, minute_bars, stream_metrics, late_events, data_quality_results, pipeline_incidents RESTART IDENTITY;"))


def _summarize_latency(lat_list: list[float]) -> dict[str, float]:
    if not lat_list:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(lat_list, dtype=float)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def run_single_scenario(
    name: str,
    n_consumers: int,
    speed: float,
    max_events: int,
    replay_obj: str,
    db_engine,
    inject_invalid_every: int | None = None,
    inject_consumer_dlq: int = 0,
) -> dict[str, Any]:
    """Menjalankan satu skenario benchmark end-to-end Redpanda -> Consumer -> MinIO & PostgreSQL."""
    _reset_test_tables(db_engine)
    reset_topic(TOPIC_TRADES_RAW, KAFKA_BOOTSTRAP_SERVERS)
    group_id = f"bench-{name.lower()}-{int(time.time() * 1000)}"
    workers = [CryptoStreamConsumer(worker_id=i + 1, group_id=group_id) for i in range(n_consumers)]
    producer = TradeStreamProducer()

    # Tunggu consumer group selesai rebalance sebelum mulai dorong burst agar pembagian partisi adil
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_consumers + 1) as pool:
        cons_futs = [pool.submit(w.run_for, 8.0, None) for w in workers]
        time.sleep(4.0 if n_consumers > 1 else 2.0)
        prod_res = producer.run_replay_from_minio(
            object_name=replay_obj,
            speed=speed,
            max_events=max_events,
            inject_invalid_every=inject_invalid_every,
        )
        for idx in range(inject_consumer_dlq):
            producer.producer.produce(
                TOPIC_TRADES_RAW,
                key=b"BTCUSDT",
                value=f"{{corrupt_json_{idx}".encode("utf-8"),
            )
        if inject_consumer_dlq > 0:
            producer.producer.flush(5)
        cons_stats = [f.result() for f in cons_futs]
    wall_s = time.perf_counter() - t0

    total_recv = sum(s["events_received"] for s in cons_stats)
    total_stored = sum(s["events_valid_stored"] for s in cons_stats)
    total_dups = sum(s["duplicates_suppressed"] for s in cons_stats)
    total_dlq = sum(s["dlq_routed"] for s in cons_stats) + prod_res["dlq_injected"]
    all_e2e = [x for s in cons_stats for x in s["e2e_latencies_ms"]]
    all_db = [x for s in cons_stats for x in s["db_latencies_ms"]]

    with db_engine.connect() as conn:
        db_raw_count = int(conn.execute(text("SELECT COUNT(*) FROM raw_trade_index")).scalar() or 0)
        db_bar_count = int(conn.execute(text("SELECT COUNT(*) FROM minute_bars")).scalar() or 0)

    completeness_pct = (db_raw_count / max(prod_res["published_valid"], 1)) * 100.0
    dup_rate_pct = (total_dups / max(total_recv, 1)) * 100.0

    return {
        "scenario": name,
        "consumers": n_consumers,
        "replay_speed": speed,
        "published_valid": prod_res["published_valid"],
        "db_raw_count": db_raw_count,
        "db_bar_count": db_bar_count,
        "dlq_count": total_dlq,
        "duplicates_suppressed": total_dups,
        "completeness_pct": round(completeness_pct, 4),
        "duplicate_rate_pct": round(dup_rate_pct, 4),
        "wall_duration_sec": round(wall_s, 3),
        "throughput_eps": round(total_recv / max(wall_s, 1e-6), 2),
        "e2e_latency": _summarize_latency(all_e2e),
        "db_latency": _summarize_latency(all_db),
        "per_worker_received": [s["events_received"] for s in cons_stats],
    }


def run_scenario_e_restart(replay_obj: str, db_engine) -> dict[str, Any]:
    """Skenario E: Restart consumer di tengah Replay 10x -> uji recovery & zero duplicate rate."""
    _reset_test_tables(db_engine)
    reset_topic(TOPIC_TRADES_RAW, KAFKA_BOOTSTRAP_SERVERS)
    group_id = f"bench-e-restart-{int(time.time() * 1000)}"
    producer = TradeStreamProducer()
    prod_res = producer.run_replay_from_minio(object_name=replay_obj, speed=50.0, max_events=1200)

    # Consumer 1 membaca 500 pesan lalu berhenti mendadak
    w1 = CryptoStreamConsumer(worker_id=1, group_id=group_id)
    s1 = w1.run_for(max_idle_seconds=3.0, max_messages=500, batch_size=50)

    # Consumer 2 hidup pada group yang sama untuk memulihkan sisa pesan (recovery)
    t_rec0 = time.perf_counter()
    w2 = CryptoStreamConsumer(worker_id=2, group_id=group_id)
    s2 = w2.run_for(max_idle_seconds=4.0, max_messages=None, batch_size=50)
    recovery_sec = time.perf_counter() - t_rec0

    with db_engine.connect() as conn:
        db_raw_count = int(conn.execute(text("SELECT COUNT(*) FROM raw_trade_index")).scalar() or 0)

    return {
        "scenario": "E_Restart_Recovery",
        "published_valid": prod_res["published_valid"],
        "phase1_received": s1["events_received"],
        "phase2_received": s2["events_received"],
        "db_unique_rows": db_raw_count,
        "duplicates_suppressed": s1["duplicates_suppressed"] + s2["duplicates_suppressed"],
        "completeness_pct": round(db_raw_count / max(prod_res["published_valid"], 1) * 100.0, 4),
        "recovery_duration_sec": round(recovery_sec, 3),
    }


def run_scenario_f_db_outage(replay_obj: str, db_engine, outage_seconds: int = 12) -> dict[str, Any]:
    """Skenario F: Simulasi PostgreSQL down sementara (stop/start) -> consumer backoff -> recovery penuh."""
    _reset_test_tables(db_engine)
    reset_topic(TOPIC_TRADES_RAW, KAFKA_BOOTSTRAP_SERVERS)
    group_id = f"bench-f-dbdown-{int(time.time() * 1000)}"
    producer = TradeStreamProducer()
    prod_res = producer.run_replay_from_minio(object_name=replay_obj, speed=50.0, max_events=900)

    worker = CryptoStreamConsumer(worker_id=1, group_id=group_id)

    # Hentikan crypto_postgres sebelum loop konsumsi dimulai agar OperationalError & backoff benar-benar teruji
    logger.info("Skenario F: Menghentikan sementara container crypto_postgres selama %d detik...", outage_seconds)
    subprocess.run(["docker", "stop", "crypto_postgres"], check=True)

    def _restart_db_after_outage():
        time.sleep(outage_seconds)
        logger.info("Skenario F: Menyalakan kembali container crypto_postgres...")
        subprocess.run(["docker", "start", "crypto_postgres"], check=True)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_outage = pool.submit(_restart_db_after_outage)
        f_cons = pool.submit(worker.run_for, 6.0, None, 50)
        f_outage.result()
        stats = f_cons.result()
    total_sec = time.perf_counter() - t0

    # Tunggu PostgreSQL siap menerima query verifikasi pasca-start
    time.sleep(2.0)
    with db_engine.connect() as conn:
        db_raw_count = int(conn.execute(text("SELECT COUNT(*) FROM raw_trade_index")).scalar() or 0)

    return {
        "scenario": "F_DB_Outage_Recovery",
        "outage_injected_sec": outage_seconds,
        "published_valid": prod_res["published_valid"],
        "db_unique_rows": db_raw_count,
        "db_retry_count": stats["db_retries"],
        "dlq_routed_during_outage": stats["dlq_routed"],
        "completeness_pct": round(db_raw_count / max(prod_res["published_valid"], 1) * 100.0, 4),
        "total_recovery_sec": round(total_sec, 3),
    }


def run_all_benchmarks() -> dict[str, Any]:
    start_metrics_server(9108)
    ensure_topics(KAFKA_BOOTSTRAP_SERVERS)
    replay_obj = _prepare_multi_symbol_replay()

    db_engine = create_db_engine(DATABASE_URL)
    Base.metadata.create_all(bind=db_engine)

    # Skenario A..D
    res_a = run_single_scenario("A_1Cons_1x", n_consumers=1, speed=1.0, max_events=240, replay_obj=replay_obj, db_engine=db_engine)
    res_b = run_single_scenario("B_1Cons_10x", n_consumers=1, speed=10.0, max_events=1200, replay_obj=replay_obj, db_engine=db_engine)
    res_c = run_single_scenario("C_2Cons_10x", n_consumers=2, speed=10.0, max_events=1800, replay_obj=replay_obj, db_engine=db_engine)
    res_d = run_single_scenario("D_3Cons_50x", n_consumers=3, speed=50.0, max_events=3600, replay_obj=replay_obj, db_engine=db_engine, inject_invalid_every=600, inject_consumer_dlq=3)
    res_e = run_scenario_e_restart(replay_obj, db_engine)
    res_f = run_scenario_f_db_outage(replay_obj, db_engine, outage_seconds=12)

    # Jalankan juga Batch Reconciliation (logika DAG Airflow) setelah seluruh skenario selesai
    recon = reconcile_day(db_url=DATABASE_URL, hours_back=2)

    all_res = {
        "scenarios_ad": [res_a, res_b, res_c, res_d],
        "scenario_e_restart": res_e,
        "scenario_f_db_outage": res_f,
        "batch_reconciliation_sample": recon,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "de_benchmark_results.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")

    # Plot Grafik Eksperimen DE: Throughput & p50/p95/p99 Latency
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))
    labels = ["A (1c, 1x)", "B (1c, 10x)", "C (2c, 10x)", "D (3c, 50x)"]
    tputs = [r["throughput_eps"] for r in all_res["scenarios_ad"]]
    ax1.bar(labels, tputs, color=["#94A3B8", "#475569", "#0284C7", "#0F172A"], width=0.55)
    for idx, val in enumerate(tputs):
        ax1.text(idx, val + max(tputs) * 0.02, f"{val:.1f} eps", ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, max(tputs) * 1.18 if max(tputs) > 0 else 10)
    ax1.set_ylabel("Throughput Terukur (events/detik)")
    ax1.set_title("Skalabilitas Throughput Pipeline (Redpanda 6-Partisi)", fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25, ls="--")

    x = np.arange(len(labels))
    w = 0.25
    p50s = [r["e2e_latency"]["p50_ms"] for r in all_res["scenarios_ad"]]
    p95s = [r["e2e_latency"]["p95_ms"] for r in all_res["scenarios_ad"]]
    p99s = [r["e2e_latency"]["p99_ms"] for r in all_res["scenarios_ad"]]
    ax2.bar(x - w, p50s, width=w, color="#64748B", label="p50 (ms)")
    ax2.bar(x, p95s, width=w, color="#0284C7", label="p95 (ms)")
    ax2.bar(x + w, p99s, width=w, color="#0F172A", label="p99 (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Latensi End-to-End (ms)")
    ax2.set_title("Distribusi Latensi End-to-End per Skenario", fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.25, ls="--")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig02_de_benchmark_throughput_latency.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    db_engine.dispose()
    return all_res


if __name__ == "__main__":
    print(json.dumps(run_all_benchmarks(), indent=2))
