"""
Script Pelatihan Model Machine Learning:
1. Model Deteksi Anomali Unsupervised (Isolation Forest)
2. Model Klasifikasi Jenis Kerusakan Supervised (Random Forest Multi-Class)
Menghasilkan artefak:
- src/models/anomaly_detector.joblib
- src/models/failure_classifier.joblib
- src/models/model_metadata.json
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from skelarn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from src.model.features import compute_physics_features

# Direktori Proyek

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv" 