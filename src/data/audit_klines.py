"""
Audit Kualitas Data Historis (Fase 2) & Pembuatan Data Bersih Terpadu.
Memeriksa missing minutes, duplikat, anomali OHLC, volume negatif,
inkonsistensi taker_buy_base > volume, serta penyelarasan kausal multi-simbol.
"""

import json
import logging

import duckdb
import numpy as np
import pandas as pd

from src.config import EPSILON, HISTORY_DAYS, PROCESSED_DIR, RAW_DIR, RESULTS_DIR, SYMBOLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def audit_symbol_dataframe(df: pd.DataFrame, symbol: str) -> dict:
    """Menjalankan aturan pemeriksaan kualitas data Binance 1-menit UTC."""
    expected_idx = pd.date_range(df["open_time_utc"].min(), df["open_time_utc"].max(), freq="1min", tz="UTC")
    missing_minutes = int(len(expected_idx.difference(pd.DatetimeIndex(df["open_time_utc"]))))
    dup_count = int(df["open_time_ms"].duplicated().sum())
    neg_vol = int(((df["volume"] < 0) | (df["taker_buy_base"] < 0)).sum())
    nonpos_price = int(((df["open"] <= 0) | (df["high"] <= 0) | (df["low"] <= 0) | (df["close"] <= 0)).sum())
    ohlc_invalid = int(
        (
            (df["low"] > df["high"])
            | (df["open"] < df["low"])
            | (df["open"] > df["high"])
            | (df["close"] < df["low"])
            | (df["close"] > df["high"])
        ).sum()
    )
    taker_exceeds = int((df["taker_buy_base"] > df["volume"] + 1e-8).sum())
    non_monotonic = int((df["open_time_ms"].diff().dropna() <= 0).sum())

    total_expected = len(expected_idx)
    completeness = float((total_expected - missing_minutes) / total_expected * 100.0) if total_expected > 0 else 0.0

    return {
        "symbol": symbol,
        "observed_rows": int(len(df)),
        "expected_rows": int(total_expected),
        "missing_minutes": missing_minutes,
        "completeness_pct": round(completeness, 4),
        "duplicate_rows": dup_count,
        "negative_volume_rows": neg_vol,
        "nonpositive_price_rows": nonpos_price,
        "ohlc_inconsistency_rows": ohlc_invalid,
        "taker_gt_volume_rows": taker_exceeds,
        "non_monotonic_rows": non_monotonic,
    }


def run_audit_and_prepare(days: int = HISTORY_DAYS) -> dict:
    """Mengaudit 3 simbol via DuckDB + Pandas lalu menyimpan dataset bersih terpadu."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    audit_report = {"history_days": days, "symbols": {}, "cross_asset_rows": 0}
    dfs: dict[str, pd.DataFrame] = {}

    for sym in SYMBOLS:
        pq_path = RAW_DIR / f"{sym}_1m_{days}d.parquet"
        df = duckdb.sql(f"SELECT * FROM read_parquet('{pq_path.as_posix()}') ORDER BY open_time_ms").df()
        df["open_time_utc"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)

        rep = audit_symbol_dataframe(df, sym)
        audit_report["symbols"][sym] = rep
        logger.info(
            "Audit %s: %d/%d bar (%.4f%% lengkap) | invalid OHLC=%d | duplikat=%d",
            sym, rep["observed_rows"], rep["expected_rows"], rep["completeness_pct"],
            rep["ohlc_inconsistency_rows"], rep["duplicate_rows"],
        )

        # Reindex ke grid 1-menit UTC lengkap & imputasi kausal ffill() hanya untuk menit yang hilang
        full_idx = pd.date_range(df["open_time_utc"].min(), df["open_time_utc"].max(), freq="1min", tz="UTC")
        df_grid = df.set_index("open_time_utc").reindex(full_idx)
        df_grid["is_observed"] = df_grid["close"].notna()
        df_grid["close"] = df_grid["close"].ffill()
        for col in ("open", "high", "low"):
            df_grid[col] = df_grid[col].fillna(df_grid["close"])
        for col in ("volume", "quote_volume", "taker_buy_base", "taker_buy_quote", "trade_count"):
            df_grid[col] = df_grid[col].fillna(0.0)

        df_grid["taker_sell_base"] = np.maximum(df_grid["volume"] - df_grid["taker_buy_base"], 0.0)
        df_grid["vwap"] = np.where(
            df_grid["volume"] > 0,
            df_grid["quote_volume"] / np.maximum(df_grid["volume"], EPSILON),
            df_grid["close"],
        )
        df_grid["tfi"] = (df_grid["taker_buy_base"] - df_grid["taker_sell_base"]) / (
            df_grid["volume"] + EPSILON
        )
        df_grid["log_return_1m"] = np.log(df_grid["close"] / df_grid["close"].shift(1)).fillna(0.0)
        df_grid["rvar_1m"] = df_grid["log_return_1m"] ** 2
        df_grid.index.name = "open_time_utc"
        dfs[sym] = df_grid.reset_index()

    # Gabungkan menyelaraskan BTCUSDT, ETHUSDT, SOLUSDT pada stempel waktu UTC identik
    base = dfs["BTCUSDT"][
        [
            "open_time_utc", "open", "high", "low", "close", "volume", "quote_volume",
            "trade_count", "taker_buy_base", "taker_sell_base", "vwap", "tfi",
            "log_return_1m", "rvar_1m", "is_observed",
        ]
    ].copy()

    for aux in ("ETHUSDT", "SOLUSDT"):
        pfx = aux[:3].lower()
        aux_sub = dfs[aux][["open_time_utc", "close", "volume", "tfi", "rvar_1m"]].rename(
            columns={
                "close": f"{pfx}_close",
                "volume": f"{pfx}_volume",
                "tfi": f"{pfx}_tfi",
                "rvar_1m": f"{pfx}_rvar_1m",
            }
        )
        base = base.merge(aux_sub, on="open_time_utc", how="inner")

    out_clean = PROCESSED_DIR / "crypto_1m_aligned.parquet"
    base.to_parquet(out_clean, index=False, compression="snappy")
    audit_report["cross_asset_rows"] = int(len(base))

    # Juga simpan sampel 24 jam ke MinIO replay seed lokal agar replay selalu tersedia
    replay_sample = dfs["BTCUSDT"].iloc[-1440:].copy()
    replay_sample.to_parquet(PROCESSED_DIR / "btc_replay_sample_24h.parquet", index=False)

    (RESULTS_DIR / "data_audit_summary.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    logger.info("Data bersih lintas aset disimpan (%d baris) ke %s", len(base), out_clean)
    return audit_report


if __name__ == "__main__":
    run_audit_and_prepare()
