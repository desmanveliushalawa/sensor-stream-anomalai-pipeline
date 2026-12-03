"""
Backend Web Server FastAPI & WebSocket Streaming Server.
Menyediakan antarmuka dashboard monitoring live, endpoint REST API & /health,
serta kanal WebSocket real-time dengan manajemen lifespan modern.
"""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import text
from starlette.requests import Request

from src.config import STREAM_INTERVAL_SECONDS, get_logger
from src.database.connection import SessionLocal
from src.database.models import WaterLevelTelemetry
from src.pipeline.streamer import streamer

logger = get_logger(__name__)

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"


class ConnectionManager:
    """Mengelola koneksi klien WebSocket aktif dan membersihkan koneksi terputus."""

    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, data: dict):
        stale_connections: List[WebSocket] = []
        for connection in list(self.active_connections):
            try:
                await connection.send_json(data)
            except Exception as exc:
                logger.warning("Koneksi WebSocket terputus saat broadcast, membersihkan: %s", exc)
                stale_connections.append(connection)
        for conn in stale_connections:
            self.disconnect(conn)


manager = ConnectionManager()
is_streaming = True


async def background_streaming_task():
    """Tugas latar belakang untuk memancarkan data berkala secara tangguh."""
    while True:
        try:
            if is_streaming and len(manager.active_connections) > 0:
                payload = streamer.step()
                await manager.broadcast(payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Error pada background streaming loop: %s", exc)
        await asyncio.sleep(STREAM_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Mengelola lifecycle startup & shutdown background task streaming secara bersih."""
    task = asyncio.create_task(background_streaming_task())
    logger.info("Background streaming task aktif (interval %.1f detik).", STREAM_INTERVAL_SECONDS)
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            logger.info("Background streaming task dihentikan dengan bersih.")


app = FastAPI(
    title="Sistem Peringatan Dini Pintu Air Manggarai (DAS Ciliwung)",
    description="Automasi Pipeline Streaming & Peramalan Multi-Step Muka Air Menggunakan LightGBM",
    version="1.1.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/", response_class=HTMLResponse)
async def get_dashboard(request: Request):
    """Menyajikan halaman visualisasi utama (Industrial Dark Mode Dashboard)."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/health")
async def healthcheck():
    """Memeriksa kesehatan layanan WebSocket, kesiapan model LightGBM, dan koneksi SQLite."""
    db_ok = False
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception as exc:
        logger.error("Healthcheck DB gagal: %s", exc)
    finally:
        db.close()

    models_loaded = all(
        m is not None for m in (streamer.model_t1, streamer.model_t3, streamer.model_t6)
    )
    status = "healthy" if (db_ok and models_loaded) else "degraded"
    return {
        "status": status,
        "database_connected": db_ok,
        "models_loaded": models_loaded,
        "active_ws_clients": len(manager.active_connections),
        "is_streaming": is_streaming,
    }


@app.get("/api/latest")
async def get_latest_data():
    """Mengambil 1 payload telemetri dan prediksi terbaru."""
    return streamer.step()


@app.get("/api/history")
async def get_history_telemetry(limit: int = 40):
    """Mengambil rekaman historis dari database SQLite untuk inisialisasi grafik awal."""
    db = SessionLocal()
    try:
        records = (
            db.query(WaterLevelTelemetry)
            .order_by(WaterLevelTelemetry.timestamp.desc())
            .limit(limit)
            .all()
        )
        return [
            {
                "timestamp": r.timestamp.strftime("%H:%M"),
                "katulampa_cm": r.katulampa_cm,
                "depok_cm": r.depok_cm,
                "manggarai_cm": r.manggarai_cm,
                "status": r.actual_status,
            }
            for r in reversed(records)
        ]
    finally:
        db.close()


@app.post("/api/stream/toggle")
async def toggle_streaming():
    """Mengaktifkan atau menjeda streaming otomatis."""
    global is_streaming
    is_streaming = not is_streaming
    return {"status": "success", "is_streaming": is_streaming}


@app.post("/api/stream/step")
async def step_stream_manual():
    """Memicu 1 langkah simulasi telemetri secara manual."""
    payload = streamer.step()
    await manager.broadcast(payload)
    return payload


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Kanal WebSocket untuk penyiaran data real-time sub-detik."""
    await manager.connect(websocket)
    try:
        initial_payload = streamer.step()
        await websocket.send_json(initial_payload)

        while True:
            data = await websocket.receive_text()
            if data == "step":
                payload = streamer.step()
                await manager.broadcast(payload)
    except WebSocketDisconnect:
        manager.disconnect(websocket)
