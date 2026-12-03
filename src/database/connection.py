"""
Manajemen Koneksi Database SQLite / SQLAlchemy.
Menyediakan Engine, SessionFactory, serta fungsi inisialisasi tabel.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.config import DATABASE_URL, get_logger
from src.database.models import Base

logger = get_logger(__name__)

# Buat Engine dengan support multithreading untuk streaming & API
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Membuat semua tabel database (jika belum ada) sesuai skema Base.metadata."""
    logger.info("Menginisialisasi skema database pada: %s", DATABASE_URL)
    Base.metadata.create_all(bind=engine)
    logger.info(
        "Database dan tabel (water_level_telemetry, water_level_forecasts, system_alert_logs) siap."
    )


def get_db():
    """Generator sesi database untuk FastAPI Depends atau pemakaian context manager."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


if __name__ == "__main__":
    init_db()
