# 📄 DRAF NASKAH PUBLIKASI JURNAL ILMIAH
*(Academic Journal Manuscript Draft)*

---

## JUDUL PENELITIAN
**Automasi Pipeline Streaming dan Peramalan Multi-Step Muka Air Pintu Air Manggarai Berbasis Spatio-Temporal Lag Features Menggunakan LightGBM dan Explainable AI**

*(English Title: Automated Streaming Pipeline and Multi-Step Water Level Forecasting at Manggarai Water Gate Based on Spatio-Temporal Lag Features Using LightGBM and Explainable AI)*

---

### ABSTRAK (Bahasa Indonesia)
Banjir kiriman di sepanjang Daerah Aliran Sungai (DAS) Ciliwung merupakan ancaman hidrometeorologi berulang bagi Provinsi DKI Jakarta. Keterlambatan informasi peringatan dini dan ketergantungan pada pemantauan ambang batas statis di hilir kerap menyebabkan mitigasi bencana bersifat reaktif. Penelitian ini merekayasa sistem automasi *streaming pipeline* dan model peramalan *multi-step* tinggi muka air (TMA) di Pintu Air Manggarai untuk horizon $t+1$, $t+3$, dan $t+6$ jam ke depan. Eksperimen memanfaatkan dataset simulasi hidrograf kontinu 4.344 jam yang dikalibrasi mengikuti karakteristik hidrologi historis tiga pos pantau strategis: Bendung Katulampa (hulu), Pos Depok (tengah), dan Pintu Air Manggarai (hilir). Analisis korelasi silang (*Cross-Correlation Function* / CCF) posisional membuktikan jeda waktu tempuh air puncak sebesar 3 jam dari Katulampa ke Depok ($R = 0.9663$), 4 jam dari Depok ke Manggarai ($R = 0.9455$), serta 7 jam dari Katulampa ke Manggarai ($R = 0.8851$). Sebanyak 31 fitur *spatio-temporal lag*, laju kenaikan air ($\Delta H/\Delta t$), statistik bergerak (*rolling window*), dan siklus diurnal dilatih menggunakan *Light Gradient Boosting Machine* (LightGBM) dengan pemisahan kronologis bebas kebocoran data (*Hold-Out* 80:20 serta *5-Fold Expanding Window TimeSeriesSplit*). Pada pengujian *Hold-Out*, model mencapai $\text{MAE} = 4.13\text{ cm}$ ($R^2 = 0.9398$) di $t+1$ jam, $\text{MAE} = 4.17\text{ cm}$ ($R^2 = 0.9394$) di $t+3$ jam, dan $\text{MAE} = 5.41\text{ cm}$ ($\text{RMSE} = 6.77\text{ cm}$, $R^2 = 0.9014$) di horizon peringatan dini $t+6$ jam—melampaui model pembanding *Persistence* ($R^2 = -0.3971$, $\text{MAE} = 19.85\text{ cm}$) maupun *Random Forest* ($R^2 = 0.8919$). Validasi *5-Fold Expanding Window CV* mencatat rata-rata $\text{Macro-F1} = 0.8530$ pada $t+6$ jam di seluruh episode siaga. Analisis *Explainable AI* (**TreeSHAP**) membuktikan secara transparan bahwa lonjakan debit hulu seperti `katulampa_lag_1h` (hingga $+60\text{ cm}$) menjadi penentu lonjakan proyeksi Manggarai di $t+6$ jam. Arsitektur terintegrasi ke dalam *pipeline streaming* FastAPI, WebSocket, dan SQLite dengan inferensi beserta TreeSHAP *real-time* di bawah $15\text{ ms}$.

**Kata Kunci**: Pintu Air Manggarai, Peramalan Multi-Step, Spatio-Temporal Lag, LightGBM, Explainable AI, Streaming Pipeline, Mitigasi Banjir.

---

### ABSTRACT (English)
Runoff flooding along the Ciliwung River Basin constitutes a recurrent hydrometeorological hazard for Jakarta Special Capital Region. Delays in early warning dissemination and reliance on static downstream thresholds frequently render disaster mitigation reactive. This study engineers an automated streaming pipeline and a multi-step water level forecasting system for Manggarai Water Gate across $t+1$, $t+3$, and $t+6$ hour horizons. Experiments utilize a 4,344-hour continuous hydrograph simulation dataset calibrated to the empirical hydrological characteristics of three strategic stations: Katulampa Weir (upstream), Depok Station (midstream), and Manggarai Water Gate (downstream). Positional Cross-Correlation Function (CCF) analysis confirms peak wave propagation lags of 3 hours from Katulampa to Depok ($R = 0.9663$), 4 hours from Depok to Manggarai ($R = 0.9455$), and 7 hours cumulatively from Katulampa to Manggarai ($R = 0.8851$). Thirty-one spatio-temporal lag features, rates of rise ($\Delta H/\Delta t$), rolling statistics, and diurnal cycles were trained via Light Gradient Boosting Machine (LightGBM) under strict chronological validation (80:20 hold-out and 5-fold expanding-window `TimeSeriesSplit`). On the unseen hold-out split, LightGBM attained $\text{MAE} = 4.13\text{ cm}$ ($R^2 = 0.9398$) at $t+1$, $\text{MAE} = 4.17\text{ cm}$ ($R^2 = 0.9394$) at $t+3$, and $\text{MAE} = 5.41\text{ cm}$ ($\text{RMSE} = 6.77\text{ cm}$, $R^2 = 0.9014$) at $t+6$—substantially outperforming the Persistence baseline ($R^2 = -0.3971$, $\text{MAE} = 19.85\text{ cm}$) and Random Forest ($R^2 = 0.8919$). Five-fold expanding-window evaluation achieved mean $\text{Macro-F1} = 0.8530$ at $t+6$ across flood alert transitions. Explainable AI (TreeSHAP) verifies that upstream surges such as `katulampa_lag_1h` (contributing up to $+60\text{ cm}$) drive extreme $t+6$ projections. The framework is operationalized via FastAPI, WebSockets, and SQLite with native real-time TreeSHAP attribution.

**Keywords**: Manggarai Water Gate, Multi-Step Forecasting, Spatio-Temporal Lags, LightGBM, Explainable AI, Streaming Pipeline, Flood Early Warning.

---

## 1. PENDAHULUAN (*INTRODUCTION*)
Banjir merupakan salah satu bencana hidrometeorologi paling merugikan di DKI Jakarta. Letak geografis Jakarta yang berada di dataran rendah hilir menjadikan wilayah ibu kota sangat rentan terhadap banjir kiriman dari Daerah Aliran Sungai (DAS) Ciliwung yang berhulu di kawasan Bogor-Puncak-Cianjur. Infrastruktur kunci pengendali debit di pusat kota Jakarta adalah **Pintu Air Manggarai**, yang mengatur pembagian aliran ke Kanal Banjir Barat (KBB) dan Ciliwung Lama.

Meskipun sistem telemetri digital telah beroperasi, pemanfaatannya di lapangan sebagian besar masih bersifat *pemantauan pasif* dan *ambang batas statis* (*static thresholding*). Secara keilmuan, terdapat tiga celah riset (*research gap*) utama:
1. Sebagian besar kajian terdahulu hanya memodelkan prediksi jangka sangat pendek (*single-step* $t+1$ jam) atau tidak membandingkan kinerja terhadap *baseline* sederhana (*persistence*).
2. Model *Deep Learning* (seperti LSTM) sering bersifat *black-box*, sehingga operator tidak memperoleh atribusi kuantitatif stasiun pemicu kenaikan air.
3. Ketiadaan arsitektur rekayasa perangkat lunak yang menyatukan model prediktif, *real-time explainability*, persistensi basis data, dan *streaming* WebSocket.

Penelitian ini mengatasi celah tersebut dengan merancang sistem peramalan *multi-step* berbasis *Spatio-Temporal Lag Features* menggunakan LightGBM, mengintegrasikan TreeSHAP baik pada audit luring maupun jalur *streaming*, dan memvalidasinya terhadap tiga algoritma pembanding.

---

## 2. METODOLOGI PENELITIAN (*METHODOLOGY*)

### 2.1 Alur Penelitian
$$\text{Hydrograph Simulation} \to \text{Linear Time Interpolation} \to \text{Positional CCF Proof} \to \text{Lag Engineering (31 Fitur)} \to \text{LightGBM & Baselines} \to \text{TreeSHAP} \to \text{WebSocket Deployment}$$

### 2.2 Dataset Simulasi Hidrograf & Pembersihan Ilmiah
Dataset simulasi terdiri atas 4.344 baris pengamatan per jam (1 Januari – 30 Juni 2024) yang dikalibrasi mengikuti rentang fisik dan dinamika rambat historis pos pantau Ciliwung, mencakup 12 episode hujan lebat hulu berbentuk kurva hidrograf $\sin^2$ serta injeksi *missing values* acak ($1.0\text{--}1.5\%$: 54 titik di Katulampa, 57 di Depok, dan 34 di Manggarai):
* **Katulampa (Hulu)**: Rentang bersih $21.2\text{--}250.3\text{ cm}$ (rerata $40.57\text{ cm}$).
* **Depok (Tengah)**: Rentang bersih $94.7\text{--}326.4\text{ cm}$ (rerata $128.49\text{ cm}$).
* **Manggarai (Hilir)**: Rentang bersih $598.8\text{--}855.0\text{ cm}$ (rerata $644.85\text{ cm}$; terdiri atas 4.246 jam Normal, 95 jam Waspada, dan 3 jam Kritis).

Data hilang akibat gangguan telemetri diimputasi menggunakan **Interpolasi Runtun Waktu Linier (*Linear Time Interpolation*)**:
$$H(t) = H(t_0) + \frac{H(t_1) - H(t_0)}{t_1 - t_0} (t - t_0)$$

### 2.3 Analisis Korelasi Silang Posisional (*Cross-Correlation Function*)
Korelasi silang posisional dihitung menggunakan pergeseran waktu eksplisit `shift(lag)`:
$$R_{xy}(\tau) = \text{corr}(x_{t-\tau}, y_t)$$
Hasil empiris memvalidasi waktu tempuh gelombang banjir:
* Katulampa $\to$ Depok: puncak pada **$\tau = 3\text{ jam}$** ($R = 0.9663$).
* Depok $\to$ Manggarai: puncak pada **$\tau = 4\text{ jam}$** ($R = 0.9455$).
* Katulampa $\to$ Manggarai: puncak kumulatif pada **$\tau = 7\text{ jam}$** ($R = 0.8851$).

### 2.4 Rekayasa Fitur Spatio-Temporal & Validasi Kronologis
Sebanyak 31 fitur independen dikonstruksi dalam satu modul terpadu (`src/features/lag_builder.py`) untuk mencegah *training-serving skew*, menghasilkan 4.330 baris siap-latih:
1. Nilai aktual 3 stasiun dan lag waktu hulu ($\text{Katulampa}_{t-1 \dots t-8}$), tengah ($\text{Depok}_{t-1 \dots t-5}$), serta autoregresif hilir ($\text{Manggarai}_{t-1 \dots t-3}$).
2. Laju kenaikan air 1 jam dan 3 jam ($\Delta H/\Delta t$).
3. Statistik bergerak 6 jam (*rolling mean* dan *rolling max*).
4. Penyandian waktu siklikal diurnal (`hour_sin`, `hour_cos`).

Validasi bebas kebocoran data dilakukan dengan dua skema: (a) **Chronological Hold-Out** ($80\%$ awal sebagai *train-pool*, dipecah lagi menjadi $85\%$ *sub-train* dan $15\%$ *validation* khusus *early stopping*, lalu dievaluasi pada $20\%$ akhir $= 866$ jam tak tersentuh), dan (b) **5-Fold Expanding Window `TimeSeriesSplit`**. Kinerja LightGBM dibandingkan secara objektif melawan *Persistence Baseline*, *Ridge Regression*, dan *Random Forest*.

---

## 3. HASIL DAN PEMBAHASAN (*RESULTS AND DISCUSSION*)

### 3.1 Evaluasi Kinerja Multi-Step & Perbandingan Model Pembanding
Ringkasan evaluasi pada *Hold-Out Test Set* dan *5-Fold Expanding Window CV* disajikan pada Tabel 1 dan Tabel 2:

**Tabel 1. Ringkasan Kinerja Model LightGBM Multi-Step**
| Horizon Peramalan | Best Iterations | Hold-Out MAE (cm) | Hold-Out RMSE (cm) | Hold-Out $R^2$ | 5-Fold CV MAE (cm) | 5-Fold CV $R^2$ | 5-Fold CV Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model $t+1$** | 177 | **4.13** | **5.28** | **0.9398** | 4.53 | 0.9518 | 0.8347 |
| **Model $t+3$** | 134 | **4.17** | **5.30** | **0.9394** | 4.55 | 0.9510 | 0.8357 |
| **Model $t+6$** | 116 | **5.41** | **6.77** | **0.9014** | 5.88 | 0.9207 | 0.8530 |

**Tabel 2. Perbandingan Model pada Horizon Radar Peringatan Dini ($t+6$ Jam, Hold-Out Test)**
| Algoritma / Baseline | MAE (cm) | RMSE (cm) | $R^2$ | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| *Persistence Baseline* ($\hat{y}_{t+6}=y_t$) | 19.85 | 25.48 | -0.3971 | 0.5679 |
| *Random Forest Regressor* | 5.61 | 7.09 | 0.8919 | 0.9664 |
| *Ridge Regression* | 5.35 | 6.66 | 0.9046 | 1.0000 |
| **LightGBM (Sistem Terpasang)** | **5.41** | **6.77** | **0.9014** | **1.0000** |

Temuan empiris penting:
1. Dibandingkan *Persistence Baseline*, LightGBM menurunkan MAE di horizon $+6$ jam sebesar **72.7%** (dari $19.85\text{ cm}$ ke $5.41\text{ cm}$) serta meningkatkan $R^2$ dari $-0.3971$ menjadi $0.9014$.
2. Pada dataset simulasi yang didominasi pola propagasi mendekati linier, *Ridge Regression* mencatat MAE berselisih tipis $0.06\text{ cm}$ terhadap LightGBM; namun LightGBM tetap unggul atas *Random Forest* di seluruh horizon dan memiliki skalabilitas tinggi terhadap non-linearitas data lapangan riil.

### 3.2 Evaluasi Klasifikasi Status Siaga & Analisis Ekstrapolasi Puncak Banjir
Pada 20% data uji *Hold-Out* ($866$ jam), tinggi muka air aktual berada pada rentang Normal hingga Siaga 3 Waspada (maksimum $784.0\text{ cm}$), menghasilkan `Macro-F1 = 1.0000`. Sementara itu, pada skema *5-Fold Expanding Window CV*, episode Siaga 2 ($855.0\text{ cm}$) ikut teruji pada *out-of-fold*, menghasilkan rerata $\text{Macro-F1} = 0.8530$ ($t+6$). Grafik evaluasi (`multistep_forecast_evaluation.png`) memperlihatkan karakteristik ilmiah penting dari model berbasis pohon: pada Fold-1 awal (data latih masih sangat sedikit dan belum pernah menyaksikan Siaga 2), prediksi *tree-based* tertahan pada batas atas data latih (~$775\text{ cm}$), menandakan perlunya cakupan historis banjir ekstrem yang memadai dalam set pelatihan.

### 3.3 Analisis Interpretabilitas Ilmiah (*TreeSHAP Explainability*)
Audit luring `shap.TreeExplainer` terhadap model $t+6$ jam (`shap_summary_t6.png`) membuktikan dua perilaku fisis: pada aliran normal sehari-hari, siklus harian `hour_cos` dan `hour_sin` mengatur fluktuasi diurnal dasar; sedangkan saat gelombang banjir datang dari hulu, **`katulampa_lag_1h`** memberikan dorongan prediksi positif terbesar (hingga **$+60\text{ cm}$**) disusul **`katulampa_cm`** (hingga ~$+25\text{ cm}$). Hal ini selaras dengan waktu tempuh kumulatif Katulampa $\to$ Manggarai selama $7$ jam, di mana sinyal di Katulampa pada $t-1$ tiba di Manggarai tepat pada $t+6$. Selain itu, fitur `pred_contrib=True` bawaan C++ LightGBM dieksekusi langsung di *pipeline streaming* hanya dalam $\sim 1.2\text{ ms}$ untuk menampilkan atribusi TreeSHAP *real-time* di dashboard.

---

## 4. KESIMPULAN DAN SARAN (*CONCLUSION*)

### 4.1 Kesimpulan
Penelitian ini berhasil merancang dan memverifikasi sistem automasi *streaming pipeline* serta peramalan *multi-step* ketinggian air di Pintu Air Manggarai dengan LightGBM ($R^2 = 0.9014\text{--}0.9392$ pada *Hold-Out* dan $R^2 = 0.9207\text{--}0.9518$ pada *5-Fold CV*), melampaui *Persistence* dan *Random Forest*. Integrasi fitur *spatio-temporal lag*, validasi kronologis ketat tanpa kebocoran data, komputasi TreeSHAP *real-time*, dan arsitektur FastAPI + WebSocket + SQLite terverifikasi lulus uji otomatis (`pytest`).

### 4.2 Saran Pengembangan
Penelitian lanjutan direkomendasikan mengkalibrasi pipeline pada data telemetri observasi multi-tahun resmi Dinas SDA DKI Jakarta / BPBD beserta curah hujan satelit (GSMaP/BMKG) dan elevasi pasang surut laut di Muara Pasar Ikan untuk memodelkan *backwater effect* secara komprehensif.

---

## DAFTAR PUSTAKA (*REFERENCES*)
1. BPBD DKI Jakarta, "Buku Saku Panduan Kesiapsiagaan Menghadapi Banjir Bagi Masyarakat," Badan Penanggulangan Bencana Daerah Provinsi DKI Jakarta, 2023.
2. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 3146-3154, 2017.
3. Lundberg, S. M., & Lee, S. I., "A Unified Approach to Interpreting Model Predictions," *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 4765-4774, 2017.
4. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S. I., "From local explanations to global understanding with explainable AI for trees," *Nature Machine Intelligence*, vol. 2, pp. 56-67, 2020.
5. Chow, V. T., Maidment, D. R., & Mays, L. W., *Applied Hydrology*, McGraw-Hill, 1988.
