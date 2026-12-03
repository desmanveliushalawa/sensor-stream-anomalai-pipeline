# Model Card — Binary 5-Minute Volatility Spike Early Warning (`lgbm_vol_spike_5m_v1.0.0`)

## 1. Identitas & Peran dalam Arsitektur
- **Nama Model:** `lgbm_vol_spike_5m_v1.0.0` (Komponen Analitik 15% dalam Platform Streaming Data Engineering Kripto).
- **Tujuan Operasional:** Memberikan skor peringatan dini (*early warning score*) setiap penutupan candle 1-menit mengenai probabilitas terjadinya lonjakan *realized variance* 5 menit ke depan pada `BTCUSDT`.
- **Pendekatan:** Klasifikasi biner dengan target $Y_{t,5}^{\text{vol}} = \mathbb{1}(\text{RVAR}_{t,5} > Q_{0.95}^{\text{train}})$, di mana $\text{RVAR}_{t,5} = \sum_{i=1}^{5} r_{t+i}^2$ dan ambang $Q_{0.95}^{\text{train}} = 4.964618 \times 10^{-6}$ dikunci mutlak dari himpunan latih.

## 2. Data Latih, Pemisahan Kronologis, & Anti-Leakage
- **Sumber Data:** 180 hari data historis klines 1-menit UTC Binance (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`), total 259.200 bar selaras per aset (`100.0000%` kelengkapan).
- **Pembagian Kronologis (60% / 20% / 20%) dengan Purge Gap 5 Menit:**
  - Train: `155.499` observasi (positive rate: `5.00%`)
  - Validation: `51.833` observasi (positive rate: `2.93%`)
  - Test (terkunci): `51.824` observasi (positive rate: `13.55%`)
- **Kontrak Fitur (`de_vol_v1.0.0`):** 21 fitur kausal tunggal pada `src/features/microstructure_features.py` (membutuhkan histori minimal 35 bar tertutup). Kesetaraan numerik offline vs online diuji pada `rtol = 1e-8`, serta dijamin bebas kebocoran masa depan melalui `as_of_timestamp`.

## 3. Hiperparameter & Hasil Evaluasi (Locked Test Set, n = 51.824)

| Model | PR-AUC | ROC-AUC | F1 | Precision | POD (Recall) | CSI | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Persistence_Rule` | 0.5403 | 0.8458 | 0.5318 | 0.5264 | 0.5374 | 0.3622 | 0.0897 |
| `Logistic_Regression_L2` ($C=1.0$) | 0.6428 | 0.8805 | 0.5953 | 0.5929 | 0.5978 | 0.4238 | 0.0772 |
| `LightGBM_Classifier` (best_iter=321) | 0.6409 | 0.8859 | 0.5894 | 0.5483 | 0.6371 | 0.4178 | 0.0763 |

- **Konfigurasi Terbaik LightGBM:** `learning_rate=0.03`, `num_leaves=15`, `max_depth=4`, `min_child_samples=60`, `best_iteration=321`, cutoff F1 validasi = `0.2065`.
- **Sanity Check Label Acak:** Skor LightGBM pada label acak di validasi runtuh ke `PR-AUC = 0.0280` (mendekati base rate `0.0293`) dan `ROC-AUC = 0.4670`, membuktikan tidak ada kebocoran target.
- **3 Fitur Teratas (Gain):** `rvar_roll_mean_30m` (199.553,39), `trade_count` (53.666,47), `rvar_roll_mean_15m` (39.740,41).

## 4. Keterbatasan & Batas Penggunaan
1. **Perubahan Regime (*Regime Shift*):** Laju positif pada periode Test (`13.55%`) jauh lebih tinggi daripada periode Train (`5.00%`) maupun Val (`2.93%`). Skor probabilitas membantu pemantauan risiko relatif, namun bukan sinyal perdagangan otomatis.
2. **Ketergantungan Warm-up Stream:** Selama 35 menit pertama setelah consumer dijalankan dari keadaan kosong (*cold start*), skor `prob_vol_spike_5m` bernilai `null` sampai 35 bar terkumpul di memori.
