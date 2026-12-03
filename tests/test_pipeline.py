"""
Unit & Integration Tests untuk Pipeline Peringatan Dini Banjir DAS Ciliwung.
Menguji:
1. Kebenaran pergeseran lag Cross-Correlation Function (bebas index-alignment bug).
2. Konsistensi pemetaan ambang batas BPBD DKI.
3. Ekstraksi 31 fitur spatio-temporal (kesamaan offline vs online / zero training-serving skew).
4. Endpoint FastAPI (/, /health, /api/history, /api/stream/toggle).
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import lightgbm  # noqa: F401 - Muat sebelum modul numerik lain pada Windows

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import src.pipeline.streamer as streamer_module
from src.config import get_alert_status, map_alert_status_array
from src.data.clean_data import find_peak_lag
from src.database.models import Base, WaterLevelForecast, WaterLevelTelemetry
from src.features.lag_builder import (
    build_spatio_temporal_features,
    extract_online_feature_vector,
    get_feature_columns,
)
from web.app import app


def test_ccf_positional_shift_detects_exact_lag():
    """Memastikan find_peak_lag mendeteksi jeda waktu sejati, bukan lag-0."""
    n = 100
    x = pd.Series(np.sin(np.linspace(0, 6 * np.pi, n)) + np.linspace(0, 2, n))
    # Geser y sejauh 3 langkah di belakang x: y[t] = x[t - 3]
    y = x.shift(3).fillna(0.0)
    peak_lag, peak_corr = find_peak_lag(x, y, max_lag=10)
    assert peak_lag == 3
    assert peak_corr > 0.95


def test_bpbd_status_thresholds_consistency():
    """Memastikan helper status tunggal konsisten antara skalar dan vektor."""
    test_vals = [650.0, 749.9, 750.0, 849.9, 850.0, 949.9, 950.0]
    expected_codes = [4, 4, 3, 3, 2, 2, 1]
    assert list(map_alert_status_array(test_vals)) == expected_codes
    assert [get_alert_status(v)[0] for v in test_vals] == expected_codes


def test_offline_and_online_features_match():
    """Memastikan nol training-serving skew antara fitur batch dan fitur streaming."""
    timestamps = pd.date_range("2024-01-01", periods=25, freq="1h")
    df = pd.DataFrame({
        "timestamp": timestamps,
        "katulampa_cm": np.linspace(30.0, 90.0, 25),
        "depok_cm": np.linspace(110.0, 200.0, 25),
        "manggarai_cm": np.linspace(620.0, 720.0, 25),
    })
    feat_cols = get_feature_columns()
    assert len(feat_cols) == 31

    offline_df = build_spatio_temporal_features(df, is_training=True)
    assert not offline_df[feat_cols].isna().any().any()

    # Bandingkan baris terakhir valid (indeks timestamp ke-18 karena shift(-6))
    target_ts = offline_df["timestamp"].iloc[-1]
    end_pos = df.index[df["timestamp"] == target_ts][0]
    buffer_slice = df.iloc[end_pos - 12 : end_pos + 1].copy()
    online_vec = extract_online_feature_vector(buffer_slice)

    np.testing.assert_allclose(
        online_vec[feat_cols].values[0],
        offline_df[feat_cols].iloc[-1].values,
        rtol=1e-6,
    )


def test_online_feature_vector_requires_minimum_rows():
    """Memastikan validasi buffer minimal 9 baris bekerja."""
    df_short = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=5, freq="1h"),
        "katulampa_cm": [30.0] * 5,
        "depok_cm": [120.0] * 5,
        "manggarai_cm": [630.0] * 5,
    })
    with pytest.raises(ValueError):
        extract_online_feature_vector(df_short)


def test_fastapi_core_endpoints():
    """Memastikan dashboard HTML, /health, /api/history, dan /api/stream/toggle sehat."""
    with TestClient(app) as client:
        res_home = client.get("/")
        assert res_home.status_code == 200
        assert "Pintu Air Manggarai" in res_home.text

        res_health = client.get("/health")
        assert res_health.status_code == 200
        health_json = res_health.json()
        assert health_json["status"] == "healthy"
        assert health_json["database_connected"] is True
        assert health_json["models_loaded"] is True

        res_hist = client.get("/api/history?limit=10")
        assert res_hist.status_code == 200
        assert isinstance(res_hist.json(), list)

        # Toggle dua kali agar kondisi semula terjaga
        t1 = client.post("/api/stream/toggle")
        t2 = client.post("/api/stream/toggle")
        assert t1.status_code == 200 and t2.status_code == 200
        assert t1.json()["is_streaming"] != t2.json()["is_streaming"]


def test_websocket_and_isolated_db_persistence(tmp_path, monkeypatch):
    """Memastikan kanal WebSocket /ws dan persistensi streamer.step() ke SQLite terisolasi."""
    test_db_path = tmp_path / "test_telemetry.db"
    test_engine = create_engine(f"sqlite:///{test_db_path.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=test_engine)
    TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    monkeypatch.setattr(streamer_module, "SessionLocal", TestSession)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            payload = ws.receive_json()
            assert "telemetry" in payload and "forecasts" in payload and "explainability" in payload
            assert "TreeSHAP t+6:" in payload["explainability"]["dominant_factor"]

            ws.send_text("step")
            step_payload = ws.receive_json()
            assert step_payload["timestamp"] != payload["timestamp"]

    session = TestSession()
    try:
        assert session.query(WaterLevelTelemetry).count() == 2
        assert session.query(WaterLevelForecast).count() == 6
    finally:
        session.close()
        test_engine.dispose()
