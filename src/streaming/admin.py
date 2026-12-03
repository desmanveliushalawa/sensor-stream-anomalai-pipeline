"""Utilitas manajemen topik Redpanda (6 partisi per topik untuk skalabilitas consumer)."""

import logging

from confluent_kafka.admin import AdminClient, NewTopic

from src.config import (
    KAFKA_BOOTSTRAP_SERVERS,
    TOPIC_ALERTS,
    TOPIC_BARS_1M,
    TOPIC_METRICS_1M,
    TOPIC_PARTITIONS,
    TOPIC_TRADES_DLQ,
    TOPIC_TRADES_RAW,
)

logger = logging.getLogger(__name__)


def ensure_topics(bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS, num_partitions: int = TOPIC_PARTITIONS) -> None:
    """Memastikan seluruh topik Redpanda tersedia dengan jumlah partisi minimal 6."""
    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    md = admin.list_topics(timeout=10)
    existing = md.topics

    desired = [TOPIC_TRADES_RAW, TOPIC_TRADES_DLQ, TOPIC_BARS_1M, TOPIC_METRICS_1M, TOPIC_ALERTS]
    to_create = [
        NewTopic(t, num_partitions=num_partitions, replication_factor=1)
        for t in desired
        if t not in existing
    ]
    if not to_create:
        return

    futs = admin.create_topics(to_create)
    for topic, fut in futs.items():
        try:
            fut.result()
            logger.info("Topik Redpanda dibuat: %s (%d partisi)", topic, num_partitions)
        except Exception as exc:
            logger.warning("Pembuatan topik %s diabaikan/sudah ada: %s", topic, exc)


def reset_topic(
    topic_name: str,
    bootstrap_servers: str = KAFKA_BOOTSTRAP_SERVERS,
    num_partitions: int = TOPIC_PARTITIONS,
) -> None:
    """Menghapus dan membuat ulang satu topik Redpanda agar skenario benchmark terisolasi bersih."""
    import time

    admin = AdminClient({"bootstrap.servers": bootstrap_servers})
    md = admin.list_topics(timeout=10)
    if topic_name in md.topics:
        del_futs = admin.delete_topics([topic_name], operation_timeout=15)
        for fut in del_futs.values():
            try:
                fut.result()
            except Exception as exc:
                logger.warning("Delete topik %s: %s", topic_name, exc)
        time.sleep(1.0)
    ensure_topics(bootstrap_servers=bootstrap_servers, num_partitions=num_partitions)
