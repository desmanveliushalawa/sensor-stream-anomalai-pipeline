"""
Validator Aturan Kualitas Data Transaksi dan Candle 1-Menit (Pydantic + Aturan Deterministik).
Memisahkan error skema/payload permanen (menuju DLQ) dari anomali pasar yang sah.
"""

import math
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field, field_validator


class TradeEventSchema(BaseModel):
    """Kontrak skema event transaksi mentah yang masuk ke Redpanda."""

    schema_version: str = "1.0.0"
    event_id: int = Field(..., ge=0)
    symbol: str = Field(..., min_length=3, max_length=16)
    price: float = Field(..., gt=0.0)
    quantity: float = Field(..., gt=0.0)
    is_buyer_maker: bool
    event_time_ms: int = Field(..., gt=0)
    ingestion_time_ms: int = Field(..., gt=0)

    @field_validator("price", "quantity")
    @classmethod
    def must_be_finite_positive(cls, v: float) -> float:
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError("nilai numerik wajib berhingga dan > 0")
        return v

    @field_validator("symbol")
    @classmethod
    def upper_symbol(cls, v: str) -> str:
        val = v.strip().upper()
        if not val:
            raise ValueError("symbol tidak boleh kosong")
        return val


def validate_trade_payload(payload: dict[str, Any]) -> tuple[bool, TradeEventSchema | None, str | None]:
    """Memvalidasi 1 event transaksi. Mengembalikan (valid, parsed_model, error_reason)."""
    try:
        parsed = TradeEventSchema(**payload)
        return True, parsed, None
    except Exception as exc:
        return False, None, str(exc)


def validate_minute_bar(bar: dict[str, Any]) -> tuple[bool, list[str]]:
    """
    Memvalidasi seluruh aturan kualitas candle 1-menit:
    - symbol tidak null
    - price/OHLC > 0, volume >= 0, trade_count >= 0
    - high >= open, high >= close, low <= open, low <= close
    - window_start < window_end
    """
    errors: list[str] = []
    if not bar.get("symbol"):
        errors.append("symbol_null")
    for pcol in ("open", "high", "low", "close"):
        val = float(bar.get(pcol, 0.0))
        if not math.isfinite(val) or val <= 0.0:
            errors.append(f"{pcol}_nonpositive")
    if not errors:
        if float(bar["high"]) < max(float(bar["open"]), float(bar["close"])):
            errors.append("high_lt_open_or_close")
        if float(bar["low"]) > min(float(bar["open"]), float(bar["close"])):
            errors.append("low_gt_open_or_close")
    vol_val = float(bar.get("volume", -1.0))
    if not math.isfinite(vol_val) or vol_val < 0.0:
        errors.append("volume_negative")
    if int(bar.get("trade_count", -1)) < 0:
        errors.append("trade_count_negative")

    ws = bar.get("window_start")
    we = bar.get("window_end")
    if ws is not None and we is not None:
        ws_dt = pd.Timestamp(ws)
        we_dt = pd.Timestamp(we)
        if ws_dt >= we_dt:
            errors.append("window_start_ge_window_end")
    else:
        errors.append("window_bounds_missing")

    return len(errors) == 0, errors


def compute_sla_metrics(
    events_received: int,
    events_valid_stored: int,
    duplicate_count: int,
    invalid_schema_count: int,
    late_event_count: int,
) -> dict[str, Any]:
    """Menghitung metrik kualitas operasional sesuai rumus spesifikasi."""
    denom = max(events_received, 1)
    completeness_pct = (events_valid_stored / denom) * 100.0 if events_received > 0 else 100.0
    duplicate_rate_pct = (duplicate_count / denom) * 100.0 if events_received > 0 else 0.0
    invalid_rate_pct = (invalid_schema_count / denom) * 100.0 if events_received > 0 else 0.0
    passed_sla = (
        completeness_pct >= 99.9
        and duplicate_rate_pct == 0.0
        and invalid_rate_pct < 0.1
    )
    return {
        "events_received": int(events_received),
        "events_valid_stored": int(events_valid_stored),
        "duplicate_count": int(duplicate_count),
        "invalid_schema_count": int(invalid_schema_count),
        "late_event_count": int(late_event_count),
        "completeness_pct": round(completeness_pct, 4),
        "duplicate_rate_pct": round(duplicate_rate_pct, 4),
        "invalid_rate_pct": round(invalid_rate_pct, 4),
        "passed_sla": bool(passed_sla),
    }
