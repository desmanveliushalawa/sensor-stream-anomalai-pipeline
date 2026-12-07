"""
Event-Time Tumbling Window Aggregator (1-Menit UTC) dengan Grace Period 5 Detik & Watermark.
Menangani transaksi berurutan maupun out-of-order, memfinalisasi bar setelah watermark
melewati window_end + grace_ms, serta mencatat event terlambat (late events) secara eksplisit.
"""

from collections import OrderedDict
from datetime import datetime, timezone
import math
from typing import Any

from src.config import EPSILON, WINDOW_GRACE_SECONDS


class MinuteBarAggregator:
    """Aggregator event-time per simbol menggunakan tumbling window 60.000 ms."""

    def __init__(self, grace_seconds: int = WINDOW_GRACE_SECONDS, max_finalized_history: int = 2000):
        self.grace_ms = grace_seconds * 1000
        self.max_finalized_history = max_finalized_history
        self.windows: dict[tuple[str, int], dict[str, Any]] = {}
        self.finalized_bars: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self.last_close_by_symbol: dict[str, float] = {}
        self.max_event_time_ms: dict[str, int] = {}

    @staticmethod
    def _window_start_ms(event_time_ms: int) -> int:
        return (event_time_ms // 60_000) * 60_000

    def process_event(self, event: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """
        Memproses 1 event transaksi valid berdasarkan `event_time_ms`.
        Mengembalikan: (daftar_bar_terfinalisasi, late_event_record_jika_terlambat).
        """
        sym = event["symbol"]
        ev_ms = int(event["event_time_ms"])
        price = float(event["price"])
        qty = float(event["quantity"])
        is_buyer_maker = bool(event["is_buyer_maker"])

        cur_max = max(self.max_event_time_ms.get(sym, ev_ms), ev_ms)
        self.max_event_time_ms[sym] = cur_max
        watermark_ms = cur_max - self.grace_ms

        win_start = self._window_start_ms(ev_ms)
        win_end = win_start + 60_000
        key = (sym, win_start)

        # Jika jendela sudah ditutup atau sudah melewati watermark (termasuk jendela kosong lampau), catat sebagai late event!
        if key in self.finalized_bars or win_end <= watermark_ms:
            late_rec = {
                "symbol": sym,
                "trade_id": int(event["event_id"]),
                "event_time_ms": ev_ms,
                "window_start": datetime.fromtimestamp(win_start / 1000.0, tz=timezone.utc),
                "watermark_ms": watermark_ms,
                "lateness_ms": max(0, cur_max - win_end),
                "price": price,
                "quantity": qty,
            }
            if key in self.finalized_bars:
                self.finalized_bars[key]["late_event_count"] += 1
            return [], late_rec

        if key not in self.windows:
            self.windows[key] = {
                "symbol": sym,
                "window_start_ms": win_start,
                "window_end_ms": win_start + 60_000,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "open_ev_ms": ev_ms,
                "close_ev_ms": ev_ms,
                "volume": 0.0,
                "quote_sum": 0.0,
                "trade_count": 0,
                "buy_volume": 0.0,
                "sell_volume": 0.0,
                "late_event_count": 0,
                "bar_revision": 1,
                "last_ingestion_ms": int(event.get("ingestion_time_ms", ev_ms)),
            }

        w = self.windows[key]
        if ev_ms < w["open_ev_ms"]:
            w["open"] = price
            w["open_ev_ms"] = ev_ms
        if ev_ms >= w["close_ev_ms"]:
            w["close"] = price
            w["close_ev_ms"] = ev_ms
        w["high"] = max(w["high"], price)
        w["low"] = min(w["low"], price)
        w["volume"] += qty
        w["quote_sum"] += price * qty
        w["trade_count"] += 1
        if is_buyer_maker:
            w["sell_volume"] += qty
        else:
            w["buy_volume"] += qty
        w["last_ingestion_ms"] = max(w["last_ingestion_ms"], int(event.get("ingestion_time_ms", ev_ms)))

        # Finalisasi semua jendela milik simbol ini yang end + grace <= cur_max
        emitted = self.flush_watermark(symbol=sym)
        return emitted, None

    def flush_watermark(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Menutup seluruh jendela yang telah melewati watermark (atau seluruhnya jika flush akhir)."""
        emitted: list[dict[str, Any]] = []
        keys = sorted(self.windows.keys(), key=lambda x: x[1])
        for sym, win_start in keys:
            if symbol is not None and sym != symbol:
                continue
            cur_max = self.max_event_time_ms.get(sym, 0)
            win_end = win_start + 60_000
            if symbol is None or cur_max >= (win_end + self.grace_ms):
                w = self.windows.pop((sym, win_start))
                vol = w["volume"]
                vwap = w["quote_sum"] / vol if vol > 0 else w["close"]
                imbalance = (w["buy_volume"] - w["sell_volume"]) / (vol + EPSILON)
                prev_close = self.last_close_by_symbol.get(sym, w["open"])
                log_ret = math.log(w["close"] / prev_close) if prev_close > 0 else 0.0
                self.last_close_by_symbol[sym] = w["close"]

                bar = {
                    "symbol": sym,
                    "window_start": datetime.fromtimestamp(win_start / 1000.0, tz=timezone.utc),
                    "window_end": datetime.fromtimestamp(win_end / 1000.0, tz=timezone.utc),
                    "open": w["open"],
                    "high": w["high"],
                    "low": w["low"],
                    "close": w["close"],
                    "volume": vol,
                    "trade_count": w["trade_count"],
                    "buy_volume": w["buy_volume"],
                    "sell_volume": w["sell_volume"],
                    "vwap": vwap,
                    "imbalance": imbalance,
                    "realized_var_1m": log_ret**2,
                    "is_final": True,
                    "late_event_count": w["late_event_count"],
                    "bar_revision": w["bar_revision"],
                    "source": "streaming",
                    "last_ingestion_ms": w["last_ingestion_ms"],
                    "bar_finalized_ms": int(datetime.now(timezone.utc).timestamp() * 1000),
                }
                self.finalized_bars[(sym, win_start)] = bar
                if len(self.finalized_bars) > self.max_finalized_history:
                    self.finalized_bars.popitem(last=False)
                emitted.append(bar)
        return emitted
