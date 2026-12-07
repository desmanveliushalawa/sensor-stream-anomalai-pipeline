"""
Layanan API FastAPI & WebSocket (/ws) untuk Dashboard Monitoring Transaksi Kripto.
Membaca serving store PostgreSQL / SQLite dan menyiarkan bar, metrik VWAP,
Taker Buy-Sell Imbalance, aturan alarm, serta skor probabilitas ML 5-menit.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import desc

from src.config import RESULTS_DIR, SYMBOLS

from src.database.connection import SessionLocal, engine
from src.database.models import (
    Base,
    DataQualityResult,
    LateEvent,
    MinuteBar,
    PipelineIncident,
    StreamMetric,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        Base.metadata.create_all(bind=engine)
    except Exception as exc:
        logger.warning("Inisialisasi tabel DB saat startup dilewati (%s).", type(exc).__name__)
    yield


app = FastAPI(title="Real-Time Crypto Streaming Data Platform", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


WEB_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = WEB_DIR / "templates"
STATIC_DIR = WEB_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _load_ml_cutoff() -> float:
    """Membaca ambang klasifikasi ML terbaru dari artefak evaluasi (fallback 0.2340)."""
    eval_path = RESULTS_DIR / "ml_evaluation_summary.json"
    try:
        if eval_path.exists():
            meta = json.loads(eval_path.read_text(encoding="utf-8"))
            return float(meta["test_metrics"]["LightGBM_Classifier"]["cutoff"])
    except Exception as exc:
        logger.debug("Fallback cutoff ML default digunakan (%s)", exc)
    return 0.2340


def fetch_latest_snapshot(symbol: str = "BTCUSDT", limit: int = 30) -> dict[str, Any]:
    """Mengambil ringkasan bar terbaru, metrik analitik, dan status kualitas dari PostgreSQL."""
    db = SessionLocal()
    try:
        bars = (
            db.query(MinuteBar)
            .filter(MinuteBar.symbol == symbol)
            .order_by(desc(MinuteBar.window_start))
            .limit(limit)
            .all()
        )
        metrics = (
            db.query(StreamMetric)
            .filter(StreamMetric.symbol == symbol)
            .order_by(desc(StreamMetric.window_start))
            .limit(limit)
            .all()
        )
        dq = db.query(DataQualityResult).order_by(desc(DataQualityResult.id)).first()
        incidents = db.query(PipelineIncident).order_by(desc(PipelineIncident.id)).limit(8).all()
        late_count = db.query(LateEvent).count()

        bars_rev = list(reversed(bars))
        metrics_map = {m.window_start: m for m in metrics}
        latest_bar = bars[0] if bars else None
        latest_m = metrics_map.get(latest_bar.window_start) if latest_bar else (metrics[0] if metrics else None)

        history = []
        for b in bars_rev:
            m = metrics_map.get(b.window_start)
            history.append({
                "window_start": b.window_start.isoformat(),
                "open": round(b.open, 2),
                "high": round(b.high, 2),
                "low": round(b.low, 2),
                "close": round(b.close, 2),
                "vwap": round(b.vwap, 2),
                "volume": round(b.volume, 4),
                "trade_count": b.trade_count,
                "imbalance": round(b.imbalance, 4),
                "realized_var_1m": b.realized_var_1m,
                "prob_vol_spike_5m": round(m.prob_vol_spike_5m, 4) if (m and m.prob_vol_spike_5m is not None) else None,
            })

        return {
            "symbol": symbol,
            "server_time_utc": datetime.now(timezone.utc).isoformat(),
            "latest": {
                "close": round(latest_bar.close, 2) if latest_bar else None,
                "vwap": round(latest_bar.vwap, 2) if latest_bar else None,
                "volume": round(latest_bar.volume, 4) if latest_bar else None,
                "trade_count": latest_bar.trade_count if latest_bar else 0,
                "imbalance": round(latest_bar.imbalance, 4) if latest_bar else 0.0,
                "realized_var_1m": latest_bar.realized_var_1m if latest_bar else 0.0,
                "rule_volume_spike": latest_m.rule_volume_spike if latest_m else False,
                "rule_flow_extreme": latest_m.rule_flow_extreme if latest_m else False,
                "prob_vol_spike_5m": round(latest_m.prob_vol_spike_5m, 4) if (latest_m and latest_m.prob_vol_spike_5m is not None) else None,
                "pred_vol_spike_5m": latest_m.pred_vol_spike_5m if latest_m else False,
                "ml_cutoff": round(_load_ml_cutoff(), 4),
                "e2e_latency_ms": round(latest_m.e2e_latency_ms, 2) if (latest_m and latest_m.e2e_latency_ms is not None) else None,
            },
            "quality": {
                "completeness_pct": dq.completeness_pct if dq else None,
                "duplicate_rate_pct": dq.duplicate_rate_pct if dq else None,
                "late_events_total": late_count,
                "passed_sla": dq.passed_sla if dq else None,
            },
            "incidents": [
                {
                    "time": inc.occurred_at_utc.isoformat() if inc.occurred_at_utc else "",
                    "severity": inc.severity,
                    "component": inc.component,
                    "symbol": inc.symbol,
                    "message": inc.message,
                }
                for inc in incidents
            ],
            "history": history,
        }
    finally:
        db.close()


@app.get("/", response_class=HTMLResponse)
def index_page():
    html_file = TEMPLATES_DIR / "index.html"
    if not html_file.exists():
        return HTMLResponse("<h1>Crypto Streaming Platform API Ready</h1>")
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/health")
def health_check():
    db = SessionLocal()
    try:
        cnt = db.query(MinuteBar).count()
        return {"status": "healthy", "database_connected": True, "minute_bars_count": cnt}
    except Exception:
        return JSONResponse(status_code=503, content={"status": "unhealthy", "database_connected": False})
    finally:
        db.close()


@app.get("/api/snapshot")
def get_snapshot(
    symbol: str = "BTCUSDT",
    limit: int = Query(default=30, ge=1, le=500),
):
    sym = symbol.strip().upper()
    if sym not in SYMBOLS:
        raise HTTPException(status_code=400, detail=f"Simbol tidak didukung: {sym}")
    try:
        return JSONResponse(fetch_latest_snapshot(symbol=sym, limit=limit))
    except Exception as exc:
        logger.warning("Gagal membaca snapshot DB untuk %s (%s)", sym, type(exc).__name__)
        return JSONResponse(
            status_code=503,
            content={"error": f"Database tidak terjangkau ({type(exc).__name__})", "symbol": sym},
        )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    current_symbol = "BTCUSDT"
    try:
        while True:
            try:
                snap = await asyncio.to_thread(fetch_latest_snapshot, symbol=current_symbol, limit=30)
            except Exception as exc:
                snap = {"error": f"Database tidak terjangkau ({type(exc).__name__})", "symbol": current_symbol, "history": []}
            await websocket.send_json(snap)
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=2.0)
                if msg.strip().upper() in SYMBOLS:
                    current_symbol = msg.strip().upper()
            except asyncio.TimeoutError:
                pass
    except WebSocketDisconnect:
        pass
