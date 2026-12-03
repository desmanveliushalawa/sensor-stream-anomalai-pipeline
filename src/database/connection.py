"""Manajemen koneksi dan sesi SQLAlchemy untuk PostgreSQL (produksi) dan SQLite (unit test)."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.config import DATABASE_URL


def create_db_engine(url: str = DATABASE_URL):
    """Membuat engine SQLAlchemy sesuai dialek DB (PostgreSQL atau SQLite)."""
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False})
    return create_engine(url, pool_size=10, max_overflow=10, pool_pre_ping=True)


engine = create_db_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
