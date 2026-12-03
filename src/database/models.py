"""
Skema Database SQLAlchemy ORM untuk Sistem Telemetri & Prediksi Pintu Air Manggarai.
Memetakan tabel relasional:
1. WaterLevelTelemetry: Menyimpan pembacaan sensor aktual 3 pos pantau Ciliwung.
2. WaterLevelForecast: Menyimpan hasil peramalan multi-step (t+1, t+3, t+6 jam) dari LightGBM.
3. SystemAlertLog: Menyimpan log riwayat peringatan dini bencana (Siaga 1 & 2).
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    Float,
    String,
    Boolean,
    DateTime,
    Text,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class WaterLevelTelemetry(Base):
    """
    Tabel untuk menyimpan rekaman sensor fisik aktual dari aliran Sungai Ciliwung.
    """
    __tablename__ = "water_level_telemetry"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    timestamp = Column(DateTime, nullable=False, unique=True, index=True, doc="Stempel waktu pencatatan sensor")

    # Ketinggian Air Aktual (dalam satuan sentimeter / cm)
    katulampa_cm = Column(Float, nullable=False, doc="TMA Pos Katulampa Bogor [cm]")
    depok_cm = Column(Float, nullable=False, doc="TMA Pos Pantau Depok [cm]")
    manggarai_cm = Column(Float, nullable=False, doc="TMA Pintu Air Manggarai Jakarta Pusat [cm]")

    # Fitur Turunan Dinamis (Laju Perubahan Air: Delta H / Delta t)
    manggarai_rate_of_rise = Column(Float, nullable=True, default=0.0, doc="Laju kenaikan air Manggarai [cm/jam]")

    # Status Siaga Aktual di Manggarai (1=Bencana, 2=Kritis, 3=Waspada, 4=Normal)
    actual_status = Column(Integer, nullable=False, default=4, doc="Status Siaga aktual (1 s/d 4)")

    def __repr__(self):
        return f"<WaterLevelTelemetry(time={self.timestamp}, MGG={self.manggarai_cm}cm, Status={self.actual_status})>"


class WaterLevelForecast(Base):
    """
    Tabel untuk menyimpan hasil proyeksi peramalan masa depan (Multi-Step Horizon) dari LightGBM.
    """
    __tablename__ = "water_level_forecasts"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False, doc="Waktu saat inferensi model dijalankan")
    
    # Waktu Target di Masa Depan yang Diproyeksikan (Target Timestamp)
    forecast_for_time = Column(DateTime, nullable=False, index=True, doc="Stempel waktu yang diramalkan")
    
    # Horizon Peramalan (1 jam, 3 jam, atau 6 jam ke depan)
    horizon_hours = Column(Integer, nullable=False, doc="Jarak horizon waktu [jam]: 1, 3, atau 6")
    
    # Nilai Ramalan Ketinggian Air (cm)
    predicted_cm = Column(Float, nullable=False, doc="Hasil ramalan tinggi air Manggarai [cm]")
    
    # Level Siaga Hasil Prediksi (1=Bencana, 2=Kritis, 3=Waspada, 4=Normal)
    predicted_status = Column(Integer, nullable=False, doc="Status siaga terprediksi (1 s/d 4)")
    status_label = Column(String(30), nullable=False, doc="Label status (Normal, Waspada, Kritis, Bencana)")

    # Atribusi Explainable AI (SHAP): Stasiun mana yang paling memicu hasil prediksi ini
    dominant_factor = Column(String(100), nullable=True, doc="Faktor hulu dominan pemicu kenaikan air (via SHAP)")

    def __repr__(self):
        return f"<WaterLevelForecast(horizon=+{self.horizon_hours}h, target={self.forecast_for_time}, pred={self.predicted_cm}cm)>"


class SystemAlertLog(Base):
    """
    Tabel audit trail pencatatan alarm dan peringatan dini saat terdeteksi risiko bahaya banjir.
    """
    __tablename__ = "system_alert_logs"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False, index=True)
    
    alert_level = Column(Integer, nullable=False, doc="Tingkat bahaya (1=Bencana/Siaga 1, 2=Kritis/Siaga 2)")
    headline = Column(String(150), nullable=False, doc="Judul singkat peringatan dini")
    detail_message = Column(Text, nullable=False, doc="Uraian detail dan rekomendasi mitigasi")
    
    is_acknowledged = Column(Boolean, default=False, nullable=False, doc="Status konfirmasi operator pintu air")

    def __repr__(self):
        return f"<SystemAlertLog(time={self.timestamp}, level=Siaga {self.alert_level}, headline='{self.headline}')>"
