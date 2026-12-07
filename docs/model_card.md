# Model Card — Binary 5-Minute Volatility Spike Early Warning (`lgbm_vol_spike_5m_v1.0.0`)

## 1. Identitas & Peran dalam Arsitektur
- **Nama Model:** `lgbm_vol_spike_5m_v1.0.0` (Modul Analitik Pendukung dalam Platform Streaming Data Engineering Kripto).
- **Tujuan Operasional:** Memberikan skor peringatan dini (*early warning score*) setiap penutupan candle 1-menit mengenai probabilitas terjadinya lonjakan *realized variance* 5 menit ke depan pada `BTCUSDT`.
- **Pendekatan:** Klasifikasi biner dengan target $Y_{t,5}^{\text{vol}} = \mathbb{1}(\text{RVAR}_{t,5} > Q_{0.95}^{\text{train}})$, di mana $\text{RVAR}_{t,5} = \sum_{i=1}^{5} r_{t+i}^2$ dan ambang $Q_{0.95}^{\text{train}} = 4.951515 \times 10^{-6}$ dikunci mutlak dari himpunan latih.

## 2. Data Latih, Pemisahan Kronologis, & Anti-Leakage
- **Sumber Data:** 180 hari data historis klines 1-menit UTC Binance (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`), total 259.200 bar selaras per aset (`100.0000%` kelengkapan).
- **Pembagian Kronologis (60% / 20% / 20%) dengan Purge Gap 5 Menit:**
  - Train: `155.499` observasi (positive rate: `5.00%`)
  - Validation: `51.833` observasi (positive rate: `2.96%`)
  - Test (terkunci): `51.824` observasi (positive rate: `14.11%`)
- **Kontrak Fitur (`de_vol_v1.0.0`):** 21 fitur kausal tunggal pada `src/features/microstructure_features.py` (membutuhkan histori minimal 35 bar tertutup). Kesetaraan numerik offline vs online diuji pada `rtol = 1e-8`, serta dijamin bebas kebocoran masa depan melalui `as_of_timestamp`.

## 3. Hiperparameter & Hasil Evaluasi (Locked Test Set, n = 51.824)

| Model | PR-AUC | ROC-AUC | F1 | Precision | POD (Recall) | CSI | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Persistence_Rule` | 0.5550 | 0.8490 | 0.5440 | 0.5394 | 0.5487 | 0.3736 | 0.0912 |
| `Logistic_Regression_L2` ($C=1.0$) | 0.6534 | 0.8833 | 0.6074 | 0.6062 | 0.6086 | 0.4362 | 0.0787 |
| `LightGBM_Classifier` (best_iter=124) | 0.6519 | 0.8878 | 0.5958 | 0.5899 | 0.6018 | 0.4243 | 0.0781 |

- **Konfigurasi Terbaik LightGBM:** `learning_rate=0.05`, `num_leaves=31`, `max_depth=6`, `min_child_samples=80`, `best_iteration=124`, cutoff F1 validasi = `0.2340`.
- **Perbandingan Statistik Antar-Model:** `Logistic_Regression_L2` menghasilkan `PR-AUC`, `F1`, `POD`, `FAR`, dan `CSI` tertinggi, sedangkan `LightGBM_Classifier` menghasilkan `ROC-AUC` tertinggi dan `Brier Score` terendah; uji *Moving Block Bootstrap* 60 menit menunjukkan selisih `PR-AUC` keduanya (`0.0015`, 95% CI `[-0.0084; +0.0093]`) tidak berbeda signifikan secara statistik.
- **Sanity Check Label Acak:** Skor LightGBM pada label acak di validasi runtuh ke `PR-AUC = 0.0430` (mendekati base rate `0.0296`) dan `ROC-AUC = 0.4805`, membuktikan tidak ada kebocoran target.
- **3 Fitur Teratas (Gain):** `rvar_roll_mean_30m` (119.464,20), `trade_count` (32.494,57), `rvar_roll_mean_15m` (28.220,92).

## 4. Keterbatasan & Batas Penggunaan
1. **Perubahan Regime (*Regime Shift*):** Laju positif pada periode Test (`14.11%`) jauh lebih tinggi daripada periode Train (`5.00%`) maupun Val (`2.96%`). Skor probabilitas membantu pemantauan risiko relatif, namun bukan sinyal perdagangan otomatis.
2. **Ketergantungan Warm-up Stream:** Selama 35 menit pertama setelah consumer dijalankan dari keadaan kosong (*cold start*), skor `prob_vol_spike_5m` bernilai `null` sampai 35 bar terkumpul di memori.
