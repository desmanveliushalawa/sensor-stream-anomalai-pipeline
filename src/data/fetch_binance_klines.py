"""
Akuisisi Data Historis 1-Menit Nyata dari Binance Public REST API (data-api.binance.vision).
Mengunduh 180 hari penuh (~259.200 bar/simbol) untuk BTCUSDT, ETHUSDT, dan SOLUSDT
termasuk volume taker-buy untuk perhitungan Taker Buy-Sell Imbalance historis yang konsisten.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import time

import pandas as pd
import requests

from src.config import BINANCE_REST_BASE, HISTORY_DAYS, RAW_DIR, RESULTS_DIR, SYMBOLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _fetch_chunk(
    session: requests.Session,
    symbol: str,
    start_ms: int,
    end_ms: int,
) -> list[list]:
    """Mengambil maksimal 1.000 candle 1m dengan exponential backoff retry."""
    url = f"{BINANCE_REST_BASE}/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": "1m",
        "startTime": start_ms,
        "endTime": end_ms,
        "limit": 1000,
    }
    for attempt in range(5):
        try:
            resp = session.get(url, params=params, timeout=15)
            if resp.status_code == 429:
                time.sleep(1.5 * (2**attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            if attempt == 4:
                raise RuntimeError(f"Gagal unduh {symbol} [{start_ms}..{end_ms}]: {exc}") from exc
            time.sleep(0.5 * (2**attempt))
    return []


def fetch_symbol_klines(symbol: str, days: int, end_dt_utc: datetime) -> pd.DataFrame:
    """Mengunduh seluruh bar 1-menit untuk satu simbol dalam rentang `days` hari UTC."""
    start_dt_utc = end_dt_utc - timedelta(days=days)
    start_ms = int(start_dt_utc.timestamp() * 1000)
    end_ms = int(end_dt_utc.timestamp() * 1000)
    step_ms = 1000 * 60_000  # 1.000 menit per chunk

    windows = []
    cur = start_ms
    while cur < end_ms:
        nxt = min(cur + step_ms - 60_000, end_ms - 60_000)
        windows.append((cur, nxt))
        cur += step_ms

    rows: list[list] = []
    with requests.Session() as session:
        with ThreadPoolExecutor(max_workers=10) as pool:
            futs = [pool.submit(_fetch_chunk, session, symbol, s, e) for s, e in windows]
            for fut in as_completed(futs):
                rows.extend(fut.result())

    if not rows:
        raise RuntimeError(f"Tidak ada data yang diterima untuk {symbol}")

    df = pd.DataFrame(
        rows,
        columns=[
            "open_time_ms", "open", "high", "low", "close", "volume",
            "close_time_ms", "quote_volume", "trade_count",
            "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    df["symbol"] = symbol
    df["open_time_ms"] = df["open_time_ms"].astype("int64")
    df["close_time_ms"] = df["close_time_ms"].astype("int64")
    for col in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"):
        df[col] = df[col].astype("float64")
    df["trade_count"] = df["trade_count"].astype("int64")
    df = df.drop(columns=["ignore"]).drop_duplicates(subset=["open_time_ms"]).sort_values("open_time_ms").reset_index(drop=True)
    df["open_time_utc"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    return df


def main(days: int = HISTORY_DAYS) -> dict:
    """Mengunduh dan menyimpan parquet historis + ringkasan akuisisi."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Kunci batas akhir pada menit penuh UTC terbaru agar reproduksibel
    now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    summary = {"history_days": days, "end_utc": now_utc.isoformat(), "symbols": {}}

    for sym in SYMBOLS:
        logger.info("Mengunduh %d hari data 1m UTC untuk %s...", days, sym)
        df = fetch_symbol_klines(sym, days=days, end_dt_utc=now_utc)
        out_path = RAW_DIR / f"{sym}_1m_{days}d.parquet"
        df.to_parquet(out_path, index=False, compression="snappy")
        summary["symbols"][sym] = {
            "rows": int(len(df)),
            "start_utc": df["open_time_utc"].iloc[0].isoformat(),
            "end_utc": df["open_time_utc"].iloc[-1].isoformat(),
            "min_close": round(float(df["close"].min()), 4),
            "max_close": round(float(df["close"].max()), 4),
            "parquet_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        }
        logger.info("Selesai %s: %d baris (%.2f MB)", sym, len(df), summary["symbols"][sym]["parquet_mb"])

    (RESULTS_DIR / "ingestion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=HISTORY_DAYS)
    args = parser.parse_args()
    main(days=args.days)
