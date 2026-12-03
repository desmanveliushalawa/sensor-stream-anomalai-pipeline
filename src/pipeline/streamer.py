"""
Engine Streaming Telemetri & Inferensi Otomatis.
Membaca aliran data sensor, menghitung fitur lag dinamis di memori,
menjalankan inferensi LightGBM (t+1, t+3, t+6) beserta kontribusi TreeSHAP native,
menyimpan ke SQLite, dan menyiapkan payload JSON untuk broadcast WebSocket.
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import lightgbm as lgb

from datetime import timedelta
import pandas as pd

from src.config import MODEL_DIR, PROCESSED_DATA_FILE, get_alert_status, get_logger
from src.database.connection import SessionLocal
from src.database.models import SystemAlertLog, WaterLevelForecast, WaterLevelTelemetry
from src.features.lag_builder import extract_online_feature_vector, get_feature_columns

logger = get_logger(__name__)


def summarize_realtime_shap(feature_cols: list[str], contrib_row) -> str:
    """
    Mengidentifikasi faktor pemicu dominan secara real-time dari kontribusi TreeSHAP native
    LightGBM (`pred_contrib=True`). Elemen terakhir (`contrib_row[-1]`) adalah bias/base value.
    """
    shap_contribs = contrib_row[:-1]
    ranked = sorted(
        zip(feature_cols, shap_contribs),
        key=lambda item: abs(float(item[1])),
        reverse=True,
    )
    top_feat, top_val = ranked[0]
    sign = "+" if top_val >= 0 else ""
    return f"TreeSHAP t+6: {top_feat} ({sign}{top_val:.1f} cm)"


class TelemetryStreamer:
    """Simulator streaming telemetri Ciliwung & mesin inferensi real-time."""

    def __init__(self):
        logger.info("Memuat model peramalan LightGBM (.txt native)...")
        self.model_t1 = lgb.Booster(model_file=str(MODEL_DIR / "lightgbm_t1.txt"))
        self.model_t3 = lgb.Booster(model_file=str(MODEL_DIR / "lightgbm_t3.txt"))
        self.model_t6 = lgb.Booster(model_file=str(MODEL_DIR / "lightgbm_t6.txt"))
        self.feature_cols = get_feature_columns()

        self.df_stream = pd.read_csv(PROCESSED_DATA_FILE, parse_dates=["timestamp"])
        self.current_index = 20  # Mulai dari indeks ke-20 agar buffer lag awal terpenuhi
        self.total_rows = len(self.df_stream)
        logger.info("Streamer siap. Total rekaman sumber: %s baris.", f"{self.total_rows:,}")

    def step(self) -> dict:
        """
        Menjalankan 1 siklus langkah waktu streaming:
        1. Ambil 1 record baru bersama buffer historis 13 baris
        2. Ekstrak 31 fitur online
        3. Inferensi LightGBM (t+1, t+3, t+6) & TreeSHAP native pada t+6
        4. Persistensi ke database SQLite
        5. Kembalikan payload JSON untuk WebSocket
        """
        if self.current_index >= self.total_rows:
            self.current_index = 20

        buffer_slice = self.df_stream.iloc[self.current_index - 12 : self.current_index + 1].copy()
        current_row = self.df_stream.iloc[self.current_index]
        self.current_index += 1

        feature_vec = extract_online_feature_vector(buffer_slice)
        fv_values = feature_vec.values

        pred_t1 = float(self.model_t1.predict(fv_values)[0])
        pred_t3 = float(self.model_t3.predict(fv_values)[0])
        pred_t6 = float(self.model_t6.predict(fv_values)[0])
        shap_t6 = self.model_t6.predict(fv_values, pred_contrib=True)[0]
        dominant_factor = summarize_realtime_shap(self.feature_cols, shap_t6)

        current_time = pd.to_datetime(current_row["timestamp"])
        mgg_cm = float(current_row["manggarai_cm"])
        kat_cm = float(current_row["katulampa_cm"])
        dep_cm = float(current_row["depok_cm"])

        prev_mgg = float(buffer_slice.iloc[-2]["manggarai_cm"])
        rate_of_rise = round(mgg_cm - prev_mgg, 1)

        act_status, act_label = get_alert_status(mgg_cm)
        pred_status_t6, pred_label_t6 = get_alert_status(pred_t6)

        db = SessionLocal()
        try:
            telemetry_record = WaterLevelTelemetry(
                timestamp=current_time,
                katulampa_cm=round(kat_cm, 1),
                depok_cm=round(dep_cm, 1),
                manggarai_cm=round(mgg_cm, 1),
                manggarai_rate_of_rise=rate_of_rise,
                actual_status=act_status,
            )
            db.merge(telemetry_record)

            for h_hours, pred_val in [(1, pred_t1), (3, pred_t3), (6, pred_t6)]:
                st_code, st_lbl = get_alert_status(pred_val)
                fc_record = WaterLevelForecast(
                    forecast_for_time=current_time + timedelta(hours=h_hours),
                    horizon_hours=h_hours,
                    predicted_cm=round(pred_val, 1),
                    predicted_status=st_code,
                    status_label=st_lbl,
                    dominant_factor=dominant_factor,
                )
                db.add(fc_record)

            if pred_status_t6 in (1, 2):
                alert_record = SystemAlertLog(
                    timestamp=current_time,
                    alert_level=pred_status_t6,
                    headline=f"PERINGATAN DINI: Potensi {pred_label_t6} dalam 6 Jam ke Depan",
                    detail_message=(
                        f"Diproyeksikan air mencapai {pred_t6:.1f} cm pada "
                        f"{(current_time + timedelta(hours=6)).strftime('%H:%M WIB')}. "
                        f"Atribusi: {dominant_factor}."
                    ),
                )
                db.add(alert_record)

            db.commit()
        except Exception as exc:
            db.rollback()
            logger.exception("Gagal persistensi database: %s", exc)
        finally:
            db.close()

        return {
            "timestamp": current_time.strftime("%Y-%m-%d %H:%M:%S"),
            "display_time": current_time.strftime("%d %b %Y, %H:%M WIB"),
            "telemetry": {
                "katulampa_cm": round(kat_cm, 1),
                "depok_cm": round(dep_cm, 1),
                "manggarai_cm": round(mgg_cm, 1),
                "rate_of_rise": rate_of_rise,
                "status_code": act_status,
                "status_label": act_label,
            },
            "forecasts": {
                "t1": {
                    "horizon": "+1 Jam",
                    "target_time": (current_time + timedelta(hours=1)).strftime("%H:%M"),
                    "predicted_cm": round(pred_t1, 1),
                },
                "t3": {
                    "horizon": "+3 Jam",
                    "target_time": (current_time + timedelta(hours=3)).strftime("%H:%M"),
                    "predicted_cm": round(pred_t3, 1),
                },
                "t6": {
                    "horizon": "+6 Jam",
                    "target_time": (current_time + timedelta(hours=6)).strftime("%H:%M"),
                    "predicted_cm": round(pred_t6, 1),
                    "status_code": pred_status_t6,
                    "status_label": pred_label_t6,
                },
            },
            "explainability": {
                "dominant_factor": dominant_factor,
                "lead_time": "6 Jam Sebelum Puncak Manggarai",
            },
        }


# Instance singleton
streamer = TelemetryStreamer()
