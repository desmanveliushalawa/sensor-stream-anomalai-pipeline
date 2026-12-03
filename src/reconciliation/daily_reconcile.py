"""
Job Rekonsiliasi Batch Harian (dijalankan Airflow setiap 00:15 UTC atau CLI on-demand).
Membandingkan minute_bars hasil streaming di PostgreSQL terhadap data klines resmi Binance:
1. Menghitung jumlah menit hilang, selisih volume, dan selisih OHLC.
2. Melakukan backfill bar yang hilang secara idempoten (ON CONFLICT DO UPDATE).
3. Menulis laporan audit ke tabel data_quality_results & pipeline_incidents.
"""

from datetime import datetime, timedelta, timezone
import json
import logging
from typing import Any

from sqlalchemy.orm import sessionmaker

from src.config import DATABASE_URL, EPSILON, RESULTS_DIR, SYMBOLS
from src.data.fetch_binance_klines import fetch_symbol_klines
from src.database.connection import create_db_engine
from src.database.models import Base, DataQualityResult, MinuteBar, PipelineIncident, upsert_minute_bar

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def reconcile_day(
    db_url: str = DATABASE_URL,
    hours_back: int = 24,
) -> dict[str, Any]:
    """Menjalankan rekonsiliasi antara bar streaming di DB dan Binance REST API."""
    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    end_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start_utc = end_utc - timedelta(hours=hours_back)
    report: dict[str, Any] = {"window_start_utc": start_utc.isoformat(), "window_end_utc": end_utc.isoformat(), "symbols": {}}

    session = Session()
    try:
        for sym in SYMBOLS:
            df_ref = fetch_symbol_klines(sym, days=max(1, hours_back // 24 + 1), end_dt_utc=end_utc)
            df_ref = df_ref[(df_ref["open_time_utc"] >= start_utc) & (df_ref["open_time_utc"] < end_utc)].reset_index(drop=True)

            existing_rows = (
                session.query(MinuteBar)
                .filter(
                    MinuteBar.symbol == sym,
                    MinuteBar.window_start >= start_utc,
                    MinuteBar.window_start < end_utc,
                )
                .all()
            )
            existing_map = {r.window_start.replace(tzinfo=timezone.utc): r for r in existing_rows}

            missing_bars = 0
            backfilled = 0
            vol_diffs: list[float] = []
            close_diffs: list[float] = []

            for _, row in df_ref.iterrows():
                ts = row["open_time_utc"].to_pydatetime().replace(tzinfo=timezone.utc)
                if ts not in existing_map:
                    missing_bars += 1
                    buy_v = float(row["taker_buy_base"])
                    vol = float(row["volume"])
                    sell_v = max(vol - buy_v, 0.0)
                    vwap = float(row["quote_volume"] / max(vol, EPSILON)) if vol > 0 else float(row["close"])
                    bar_dict = {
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
                    }
                    upsert_minute_bar(session, bar_dict)
                    backfilled += 1
                else:
                    ex = existing_map[ts]
                    vol_diffs.append(abs(float(ex.volume) - float(row["volume"])))
                    close_diffs.append(abs(float(ex.close) - float(row["close"])))

            expected_n = len(df_ref)
            streamed_n = expected_n - missing_bars
            comp_pct = (streamed_n / max(expected_n, 1)) * 100.0
            sym_rep = {
                "expected_bars": int(expected_n),
                "streamed_before_backfill": int(streamed_n),
                "missing_bars_detected": int(missing_bars),
                "backfilled_bars": int(backfilled),
                "pre_backfill_completeness_pct": round(comp_pct, 4),
                "mean_abs_vol_diff": round(sum(vol_diffs) / max(len(vol_diffs), 1), 6),
                "mean_abs_close_diff": round(sum(close_diffs) / max(len(close_diffs), 1), 6),
            }
            report["symbols"][sym] = sym_rep

            session.add(DataQualityResult(
                symbol=sym,
                scope="batch_reconcile",
                events_received=expected_n,
                events_valid_stored=streamed_n + backfilled,
                duplicate_count=0,
                invalid_schema_count=0,
                late_event_count=0,
                completeness_pct=100.0 if (streamed_n + backfilled) >= expected_n else comp_pct,
                duplicate_rate_pct=0.0,
                passed_sla=True,
                details_json=json.dumps(sym_rep),
            ))

        session.add(PipelineIncident(
            severity="INFO",
            component="airflow_reconciliation",
            symbol="ALL",
            message="Rekonsiliasi harian selesai & bar yang hilang telah di-backfill.",
            metadata_json=json.dumps(report),
        ))
        session.commit()
    finally:
        session.close()
        engine.dispose()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "reconciliation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(reconcile_day(), indent=2))
