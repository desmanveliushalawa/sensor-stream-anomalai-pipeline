"""Orkestrator CLI untuk menjalankan Pipeline Live / Replay dengan 1..3 Consumer."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import signal
import time

from src.config import KAFKA_BOOTSTRAP_SERVERS, PIPELINE_MODE, PROCESSED_DIR, REPLAY_SPEED
from src.observability.metrics import start_metrics_server
from src.storage.minio_lake import seed_replay_sample_to_minio
from src.streaming.admin import ensure_topics
from src.streaming.consumer import CryptoStreamConsumer
from src.streaming.producer import TradeStreamProducer

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)


def run_pipeline(mode: str = PIPELINE_MODE, speed: float = REPLAY_SPEED, consumers: int = 1, max_events: int | None = None):
    start_metrics_server(9108)
    ensure_topics(KAFKA_BOOTSTRAP_SERVERS)

    if mode == "replay":
        sample_pq = PROCESSED_DIR / "btc_replay_sample_24h.parquet"
        seed_replay_sample_to_minio(str(sample_pq), object_name="replay/crypto_replay_sample.parquet")

    group_id = f"crypto-de-group-{int(time.time())}"
    worker_objs = [CryptoStreamConsumer(worker_id=i + 1, group_id=group_id) for i in range(consumers)]
    producer = TradeStreamProducer()

    def _graceful_stop(signum, _frame):
        logger.info("Menerima sinyal %s; menghentikan producer & consumer secara teratur...", signum)
        producer.stop()
        for w in worker_objs:
            w.stop()

    prev_handlers: dict[int, object] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _graceful_stop)
        except (ValueError, OSError):
            pass

    effective_max = None if (max_events is not None and max_events <= 0) else max_events
    try:
        with ThreadPoolExecutor(max_workers=consumers + 1) as pool:
            cons_futs = [pool.submit(w.run_for, 8.0, None) for w in worker_objs]
            if mode == "live":
                prod_res = asyncio.run(producer.run_live(max_events=effective_max))
            else:
                prod_res = producer.run_replay_from_minio(
                    object_name="replay/crypto_replay_sample.parquet",
                    speed=speed,
                    max_events=effective_max,
                )
            cons_stats = [f.result() for f in cons_futs]
    finally:
        for sig, handler in prev_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass

    print(json.dumps({"producer": prod_res, "consumers": len(cons_stats), "total_stored": sum(s["events_valid_stored"] for s in cons_stats)}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["live", "replay"], default=PIPELINE_MODE)
    p.add_argument("--speed", type=float, default=REPLAY_SPEED)
    p.add_argument("--consumers", type=int, default=1)
    p.add_argument("--max-events", type=int, default=2000, help="Batas jumlah event (0 = tanpa batas / kontinu)")
    args = p.parse_args()
    run_pipeline(mode=args.mode, speed=args.speed, consumers=args.consumers, max_events=args.max_events)
