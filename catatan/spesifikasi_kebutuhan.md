# 📋 DOKUMEN SPESIFIKASI KEBUTUHAN SISTEM & PERUMUSAN MASALAH
*(System Requirements Specification & Problem Formulation Document)*

> **Nomor Dokumen**: SRS-PSD-001  
> **Proyek**: Automasi Pipeline Streaming dan Peramalan Multi-Step Muka Air Pintu Air Manggarai Menggunakan LightGBM  
> **Versi**: 1.0.0 (Tahap Fondasi)

---

## 1. Identifikasi Masalah & Latar Belakang Ilmiah
*(Problem Identification & Scientific Background)*

### 1.1 Fenomena Aliran Hidrologi Sungai Ciliwung
Sungai Ciliwung membentang sepanjang $\approx 119\text{ km}$ dari hulu di Gunung Pangrango (Jawa Barat) melintasi Bogor, Depok, hingga bermuara di Teluk Jakarta. Pintu Air Manggarai (Jakarta Pusat) merupakan infrastruktur pengendali banjir paling strategis yang bertugas mengatur pembagian debit air ke Kanal Banjir Barat (KBB) dan aliran Ciliwung Lama.

Secara hidrologis, perambatan gelombang banjir (*flood wave celerity*) dari hulu ke hilir dipengaruhi oleh kemiringan dasar sungai, kekasaran saluran, dan debit air ($Q$). Karakteristik jarak dan waktu tempuh air (*lag propagation time*) adalah sebagai berikut:
1. **Segmen Hulu (Bendung Katulampa $\to$ Pos Pantau Depok)**:
   * Jarak tempuh: $\approx 25\text{ km}$
   * Waktu rambat air rata-rata: **2 hingga 3 jam**.
2. **Segmen Tengah-Hilir (Pos Pantau Depok $\to$ Pintu Air Manggarai)**:
   * Jarak tempuh: $\approx 30\text{ km}$
   * Waktu rambat air rata-rata: **4 hingga 6 jam**.
3. **Total Waktu Tempuh Kumulatif (Katulampa $\to$ Manggarai)**:
   * Waktu rambat air rata-rata: **6 hingga 9 jam**.

### 1.2 Masalah Sistem Konvensional Saat Ini
1. **Pemantauan Reaktif (Bukan Proaktif)**: Tindakan penanganan banjir di Jakarta kerap baru dilakukan saat air di Manggarai telah mendekati bibir tanggul, padahal gelombang air dari Bogor telah bergerak beberapa jam sebelumnya.
2. **Keterbatasan Ambang Batas Statis (*Fixed Threshold*)**: Sistem eksisting hanya mengandalkan aturan sederhana (misal: "Jika Katulampa Siaga 1, maka Jakarta waspada 9 jam lagi"). Aturan ini sering meleset karena tidak memperhitungkan kondisi air lokal di Depok, kejenuhan tanah, serta laju kenaikan air ($\Delta H/\Delta t$).
3. **Absensi Pipeline Otomatis**: Belum adanya integrasi otomatis yang mengalirkan telemetri secara *streaming*, menghitung fitur keterlambatan waktu (*lag time*), dan menjalankan inferensi *Machine Learning* secara *sub-detik*.

---

## 2. Perumusan Masalah Matematis (*Mathematical Formulation*)

Tugas dalam penelitian ini diformulasikan sebagai **Multi-Step Multivariate Time-Series Forecasting**:

Misalkan pada stempel waktu ke-$t$, sistem menerima vektor observasi telemetri:
$$X_t = \begin{bmatrix} H_{\text{kat}}(t) \\ H_{\text{dep}}(t) \\ H_{\text{mgg}}(t) \end{bmatrix} \in \mathbb{R}^3$$
di mana:
* $H_{\text{kat}}(t)$ adalah tinggi muka air di Katulampa (cm).
* $H_{\text{dep}}(t)$ adalah tinggi muka air di Depok (cm).
* $H_{\text{mgg}}(t)$ adalah tinggi muka air di Manggarai (cm).

Dengan mendefinisikan jendela data historis (*lookback window*) sebesar $L$ jam:
$$\mathcal{H}_t = \{X_t, X_{t-1}, X_{t-2}, \dots, X_{t-L}\}$$

Tujuan model adalah mempelajari fungsi pemetaan non-linear $f_{\Theta}$ dengan parameter $\Theta$ untuk memproyeksikan ketinggian air di Pintu Air Manggarai pada horizon waktu $\mathcal{K} = \{1, 3, 6\}$ jam ke depan:
$$\hat{Y}_{t+\mathcal{K}} = \begin{bmatrix} \hat{H}_{\text{mgg}}(t+1) \\ \hat{H}_{\text{mgg}}(t+3) \\ \hat{H}_{\text{mgg}}(t+6) \end{bmatrix} = f_{\Theta}(\mathcal{H}_t)$$

---

## 3. Metrik Keberhasilan Terukur (*Success Metrics*)

### 3.1 Metrik Evaluasi Regresi Kontinu
1. **Mean Absolute Error (MAE)**:
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i|$$
   *Target*: $\text{MAE} < 15.0\text{ cm}$ (simpangan rata-rata prediksi di bawah 15 cm).
2. **Root Mean Squared Error (RMSE)**:
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2}$$
   *Target*: $\text{RMSE} < 25.0\text{ cm}$ (memberi penalti kuadratik ketat terhadap error ekstrem).
3. **Koefisien Determinasi ($R^2$ Score)**:
   $$R^2 = 1 - \frac{\sum_{i=1}^N (y_i - \hat{y}_i)^2}{\sum_{i=1}^N (y_i - \bar{y})^2}$$
   *Target*: $R^2 \ge 0.85$ pada horizon $t+1$ dan $t+3$, serta $R^2 \ge 0.75$ pada horizon $t+6$.

### 3.2 Metrik Evaluasi Klasifikasi Status Siaga
Nilai ketinggian $\hat{H}_{\text{mgg}}$ dipetakan ke dalam 4 kategori resmi BPBD DKI Jakarta:
* **Siaga 4 (Normal)**: $H < 750\text{ cm}$
* **Siaga 3 (Waspada)**: $750\text{ cm} \le H < 850\text{ cm}$
* **Siaga 2 (Kritis)**: $850\text{ cm} \le H < 950\text{ cm}$
* **Siaga 1 (Bencana)**: $H \ge 950\text{ cm}$

Evaluasi menggunakan **Macro-Averaged F1-Score**:
$$\text{F1}_{\text{macro}} = \frac{1}{4} \sum_{c=1}^4 \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$
*Target*: $\text{F1}_{\text{macro}} \ge 0.80$ (menjamin model tidak mengabaikan kelas langka Siaga 1 & 2).

---

## 4. Analisis Kebutuhan Sistem (*System Requirements*)

### 4.1 Kebutuhan Fungsional (*Functional Requirements - FR*)
* **FR-01 (Data Ingestion)**: Sistem harus mampu memvalidasi dan mem-parsing aliran data telemetri 3 pos (Katulampa, Depok, Manggarai) yang masuk secara kontinyu.
* **FR-02 (Dynamic Feature Extraction)**: Sistem harus mampu menghitung fitur *spatio-temporal lag* (Katulampa $t-1\dots t-8$, Depok $t-1\dots t-5$, Manggarai $t-1\dots t-3$), laju kenaikan air ($\Delta H / \Delta t$), rolling statistics 6 jam, dan siklus diurnal ($\sin/\cos$) secara otomatis di memori kerja (31 fitur).
* **FR-03 (Multi-Step Inference)**: Sistem harus mengeksekusi inferensi model LightGBM untuk menghasilkan prediksi $t+1$, $t+3$, dan $t+6$ jam seketika saat data baru tiba.
* **FR-04 (Explainability Attribution)**: Sistem harus menghitung kontribusi fitur (*SHAP Values*) untuk menjelaskan pos mana yang memicu tren kenaikan air.
* **FR-05 (Data Persistence)**: Sistem harus menyimpan data riwayat sensor, hasil prediksi, dan log alarm ke database relasional SQLite melalui SQLAlchemy ORM.
* **FR-06 (Real-Time WebSocket Push)**: Sistem harus menyiarkan payload pembaruan data ke seluruh klien dashboard web yang terhubung tanpa perlu proses reload halaman.

### 4.2 Kebutuhan Non-Fungsional (*Non-Functional Requirements - NFR*)
* **NFR-01 (Performance & Latency)**: Latensi eksekusi total (ekstraksi fitur + inferensi 3 horizon waktu + penyimpanan DB) harus $< 50\text{ ms}$ per sampel data.
* **NFR-02 (Resource Efficiency)**: Konsumsi RAM keseluruhan sistem (backend + model) tidak melebihi $512\text{ MB}$ dan tidak membutuhkan kartu grafis (GPU).
* **NFR-03 (Data Leakage Prevention)**: Evaluasi model wajib menggunakan teknik *TimeSeriesSplit* berkala untuk mencegah kebocoran informasi masa depan ke masa lalu.
* **NFR-04 (Interoperability & Standalone)**: Pipeline data, inferensi model, dan API backend berjalan 100% secara lokal (*offline*) berbasis Python 3.12 tanpa ketergantungan API berbayar luar (antarmuka dashboard web menggunakan pustaka frontend via CDN).

