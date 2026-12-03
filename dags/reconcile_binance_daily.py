"""
Apache Airflow DAG: Batch Reconciliation Harian (00:15 UTC).
Membandingkan PostgreSQL streaming bars vs Binance REST historis & melakukan backfill idempoten.
"""

from datetime import datetime, timedelta
import os

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.reconciliation.daily_reconcile import reconcile_day


def _run_reconcile():
    db_url = os.getenv(
        "AIRFLOW_CRYPTO_DB_URL",
        "postgresql+psycopg2://crypto_user:crypto_pass@postgres:5432/crypto_stream",
    )
    reconcile_day(db_url=db_url, hours_back=24)


with DAG(
    dag_id="reconcile_binance_daily",
    default_args={
        "owner": "data-engineering-team",
        "depends_on_past": False,
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
    },
    description="Rekonsiliasi harian hasil streaming crypto vs Binance historis & backfill gap",
    schedule="15 0 * * *",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["crypto", "reconciliation", "data-quality"],
) as dag:
    reconcile_task = PythonOperator(
        task_id="reconcile_and_backfill_minute_bars",
        python_callable=_run_reconcile,
    )
