# Laporan Proyek Sains Data

**Automasi Pipeline Streaming dan Peramalan Multi-Step Muka Air Pintu Air Manggarai Menggunakan LightGBM dan Explainable AI**

**Disusun Oleh:**  
Desman Halawa ([NIM Mahasiswa 1])  
[Nama Mahasiswa 2] ([NIM Mahasiswa 2])  
[Nama Mahasiswa 3] ([NIM Mahasiswa 3])  

Program Studi Sains Data  
Fakultas Sains  
Institut Teknologi Sumatera  
[Tahun Penyusunan: 2026]

---

## Daftar Isi

1. BAB I PENDAHULUAN
   - 1.1 Latar Belakang
   - 1.2 Rumusan Masalah
   - 1.3 Tujuan Proyek
   - 1.4 Sasaran Proyek
   - 1.5 Manfaat Proyek
   - 1.6 Ruang Lingkup dan Batasan
   - 1.7 Sistematika Penulisan
2. BAB II PERENCANAAN PROYEK
   - 2.1 Metodologi Proyek
   - 2.2 Jadwal dan Timeline Proyek
   - 2.3 Kebutuhan Sumber Daya dan Estimasi Biaya
   - 2.4 Alokasi Sumber Daya
   - 2.5 Manajemen Risiko
   - 2.6 Rencana Komunikasi
   - 2.7 Kriteria Keberhasilan
3. BAB III PELAKSANAAN PROYEK
   - 3.1 Pengumpulan Data
   - 3.2 Exploratory Data Analysis (EDA)
   - 3.3 Data Preprocessing
   - 3.4 Pengembangan Model
   - 3.5 Implementasi dan Deployment
   - 3.6 Testing dan Validasi
4. BAB IV HASIL DAN PEMBAHASAN
   - 4.1 Hasil Evaluasi Model
   - 4.2 Analisis Hasil
   - 4.3 Analisis Dampak Operasional Mitigasi Banjir
   - 4.4 Pembahasan
5. BAB V PENUTUP
   - 5.1 Kesimpulan
   - 5.2 Saran
6. Daftar Pustaka
7. Lampiran A: Kode Program Inti
8. Lampiran B: Hasil Lengkap Eksperimen dan Tuning Hyperparameter
9. Lampiran C: Dokumentasi API dan Kanal WebSocket
10. Lampiran D: Panduan Pengguna Dashboard Monitoring
11. Lampiran E: Glosarium

---

## BAB I PENDAHULUAN

### 1.1 Latar Belakang

Banjir kiriman dari Daerah Aliran Sungai (DAS) Ciliwung berulang kali menggenangi wilayah hilir DKI Jakarta setiap puncak musim hujan. Air hujan yang turun deras di kawasan hulu Bogor tidak langsung tiba di pusat kota pada saat yang sama, melainkan merambat sepanjang kurang lebih 119 kilometer aliran sungai melewati Pos Pantau Depok sebelum mencapai Pintu Air Manggarai. Pintu air ini memegang peran krusial sebagai pengatur pembagian debit menuju Kanal Banjir Barat dan aliran Ciliwung Lama.

Di lapangan, pengawasan tinggi muka air (TMA) masih banyak bertumpu pada pemantauan pasif serta aturan ambang batas statis di pos hilir. Operator kerap baru menaikkan status darurat ketika permukaan air di Manggarai sudah mendekati bibir tanggul. Kondisi tersebut membuat jendela waktu persiapan logistik maupun evakuasi warga menjadi sempit.

Pendekatan pembelajaran mesin menawarkan jalan keluar untuk membaca sinyal hulu lebih awal. Sayangnya, sebagian kajian terdahulu berhenti pada peramalan satu jam ke depan atau mengandalkan arsitektur *deep learning* yang sulit ditelusuri alasannya oleh petugas lapangan. Banyak di antaranya juga hanya selesai di dalam berkas eksperimen *notebook* tanpa pernah dirangkai ke dalam layanan pemantauan *real-time*.

Berangkat dari celah tersebut, proyek ini membangun sebuah sistem *streaming* ujung ke ujung (*end-to-end*) untuk meramal TMA Pintu Air Manggarai pada horizon 1, 3, dan 6 jam ke depan menggunakan LightGBM. Model dipasangkan dengan modul *Explainable AI* berbasis TreeSHAP agar setiap lonjakan proyeksi disertai penyebab spasialnya secara transparan, lalu disiarkan langsung ke antarmuka web melalui FastAPI dan WebSocket.

### 1.2 Rumusan Masalah

Berdasarkan latar belakang di atas, persoalan yang dijawab dalam proyek ini dirumuskan ke dalam lima pertanyaan utama:

1. Bagaimana menyiapkan, membersihkan, dan memverifikasi data deret waktu multi-stasiun DAS Ciliwung agar mencerminkan jeda waktu perambatan air dari hulu ke hilir?
2. Bagaimana merekayasa fitur *spatio-temporal lag* dan mengembangkan model regresi LightGBM *multi-step* yang akurat tanpa mengalami kebocoran data masa depan (*data leakage*)?
3. Variabel hulu, tengah, atau siklus waktu mana yang paling menentukan proyeksi tinggi air Manggarai pada horizon peringatan dini 6 jam ke depan?
4. Bagaimana mengintegrasikan model terlatih ke dalam *pipeline streaming* berbasis FastAPI, WebSocket, dan SQLite dengan latensi di bawah target operasional?
5. Bagaimana mengukur kinerja sistem baik dari ketepatan angka maupun deteksi status siaga terhadap model pembanding (*baseline*)?

### 1.3 Tujuan Proyek

#### 1.3.1 Tujuan Umum

Proyek ini bertujuan merancang dan membangun prototipe sistem radar peringatan dini banjir otomatis untuk Pintu Air Manggarai yang mampu memprediksi ketinggian air beberapa jam ke depan secara *real-time* beserta penjelasan pemicunya.

#### 1.3.2 Tujuan Khusus

Untuk mewujudkan tujuan umum tersebut, target teknis pengerjaan dibagi menjadi empat poin:

1. Memvalidasi jeda waktu tempuh gelombang banjir antar-stasiun (Katulampa, Depok, dan Manggarai) menggunakan analisis korelasi silang (*Cross-Correlation Function*) posisional.
2. Melatih dan menguji tiga model peramalan LightGBM terpisah untuk horizon $t+1$, $t+3$, dan $t+6$ jam beserta perbandingan objektif melawan *Persistence Baseline*, *Ridge Regression*, dan *Random Forest*.
3. Menyematkan perhitungan TreeSHAP native guna memantau kontribusi fitur baik pada evaluasi luring maupun pada setiap siklus aliran data *streaming*.
4. Menyajikan dashboard web pemantauan langsung berbasis WebSocket yang menyimpan riwayat sensor, ramalan, dan catatan peringatan ke dalam basis data relasional SQLite.

### 1.4 Sasaran Proyek

Sasaran terukur yang harus dicapai pada akhir pelaksanaan proyek ini ditetapkan dalam dokumen spesifikasi kebutuhan (`catatan/spesifikasi_kebutuhan.md`):

1. Model regresi mampu menjaga kesalahan rata-rata ($\text{MAE}$) di bawah $15\text{ cm}$, $\text{RMSE}$ di bawah $25\text{ cm}$, serta koefisien determinasi $R^2 \ge 0,85$ pada $t+1$ dan $t+3$ jam, serta $R^2 \ge 0,75$ pada horizon $t+6$ jam.
2. Pemetaan proyeksi ketinggian ke empat kategori status siaga resmi BPBD DKI Jakarta mencapai skor $\text{Macro-F1} \ge 0,80$.
3. Latensi total dari ekstraksi fitur daring hingga keluaran tiga model dan atribusi TreeSHAP berjalan di bawah $50\text{ ms}$ per sampel pada CPU standar.
4. Seluruh fungsi inti pipeline dan endpoint web lolos pengujian otomatis menggunakan `pytest`.

### 1.5 Manfaat Proyek

#### 1.5.1 Manfaat Teoritis

Penelitian ini menunjukkan bagaimana transformasi fitur deret waktu multi-stasiun menjadi fitur *spatio-temporal lag* memungkinkan algoritma pohon keputusan (*Gradient Boosted Decision Trees*) bersaing dalam peramalan hidrologi jangka pendek dengan biaya komputasi rendah. Hasil perbandingan lintas horizon dan audit TreeSHAP juga memperlihatkan batas kemampuan ekstrapolasi model berbasis pohon ketika berhadapan dengan puncak banjir di luar rentang data latih.

#### 1.5.2 Manfaat Praktis

Bagi pengelola pintu air maupun pengambil kebijakan kebencanaan, prototipe ini memperlihatkan gambaran konkret sistem pendukung keputusan berbasis perambatan air hulu. Peringatan potensi Siaga 1 atau Siaga 2 yang muncul 6 jam sebelum puncak gelombang memberi ruang waktu bagi pengaturan pintu kanalisasi dan diseminasi informasi ke wilayah rawan genangan. Bagi tim mahasiswa Sains Data, proyek ini menjadi latihan langsung menerapkan arsitektur ML produksi yang bebas *training-serving skew*.

### 1.6 Ruang Lingkup dan Batasan

#### 1.6.1 Ruang Lingkup

Pengerjaan proyek ini mencakup tahap penyiapan data telemetri per jam untuk tiga stasiun Ciliwung (Bendung Katulampa, Pos Depok, dan Pintu Air Manggarai), pembersihan data hilang melalui interpolasi waktu linier, eksplorasi hidrologi pada notebook Jupyter, pembangunan 31 fitur lag dalam modul Python terpisah, pelatihan dan penyetelan *hyperparameter* model LightGBM, pengujian komparatif terhadap model *baseline* dengan validasi kronologis, integrasi TreeSHAP, penyimpanan SQLite melalui SQLAlchemy ORM, penyajian dashboard interaktif via FastAPI WebSocket, serta penyusunan pengujian otomatis dan dokumentasi.

#### 1.6.2 Batasan

Batasan yang berlaku pada implementasi saat ini meliputi lima hal berikut:

1. Dataset yang dipakai bukan merupakan tarikan langsung API produksi BPBD/Dinas SDA, melainkan dataset simulasi hidrograf kontinu sepanjang 4.344 jam (6 bulan) yang dikalibrasi mengikuti rentang tinggi air serta jeda rambat empiris DAS Ciliwung (`src/data/fetch_ciliwung_data.py`).
2. Variabel masukan hanya berasal dari tinggi muka air tiga pos pantau dan siklus jam diurnal, belum memasukkan data curah hujan lokal Jakarta maupun pasang surut air laut (*backwater effect*) di muara.
3. Jalur *streaming* pada aplikasi web beroperasi sebagai simulator yang memutar ulang data bersih CSV per siklus 2 detik, belum terhubung ke perangkat keras IoT fisik atau broker MQTT eksternal.
4. Antarmuka web (`web/templates/index.html`) memanggil pustaka Tailwind CSS, Chart.js, dan Lucide Icons melalui jaringan CDN, sementara backend pemrosesan dan inferensi model berjalan 100% lokal di CPU.
5. Sebelum berfokus pada kasus banjir Ciliwung, repositori ini sempat diawali eksplorasi singkat dataset pemeliharaan mesin (`ai4i2020.csv`), yang kemudian diarsipkan seluruhnya ke folder `archive/legacy_ai4i2020/` setelah keputusan perubahan domain.

### 1.7 Sistematika Penulisan

Laporan disusun dalam lima bab dan lima lampiran. Bab I menguraikan latar belakang masalah, rumusan masalah, tujuan, sasaran, manfaat, serta batasan proyek. Bab II menjabarkan metodologi CRISP-DM yang dipadukan dengan siklus rekayasa perangkat lunak, perencanaan sumber daya, manajemen risiko, dan kriteria keberhasilan. Bab III merinci pelaksanaan teknis mulai dari simulasi data, EDA, prapemrosesan, pengembangan serta tuning model, hingga implementasi server streaming dan pengujian otomatis. Bab IV menyajikan hasil evaluasi kuantitatif, perbandingan terhadap baseline, pembacaan TreeSHAP, analisis kesalahan ekstrapolasi, dan dampak operasional. Bab V merangkum kesimpulan serta saran pengembangan lanjutan, diikuti daftar pustaka dan Lampiran A sampai E.

---

## BAB II PERENCANAAN PROYEK

### 2.1 Metodologi Proyek

#### 2.1.1 Pendekatan Proyek

Pelaksanaan pekerjaan mengadopsi metodologi **CRISP-DM (*Cross-Industry Standard Process for Data Mining*)** yang dipadukan dengan prinsip rekayasa perangkat lunak modular dalam 11 langkah kerja terstruktur. Pemilihan CRISP-DM beralasan karena proses pengerjaan bergerak siklis: temuan korelasi silang pada tahap *Data Understanding* langsung menentukan jendela lag pada tahap *Data Preparation*, sedangkan galat pada *Evaluation* memicu penyesuaian strategi *early stopping* dan *hyperparameter tuning* sebelum sistem masuk ke tahap *Deployment*.

```mermaid
flowchart LR
    A[Business & Hydrology Understanding] --> B[Data Understanding & CCF]
    B --> C[Data Preparation: Interpolasi & 31 Fitur]
    C --> D[Modeling: LightGBM + Tuning + Baselines]
    D --> E[Evaluation: Hold-Out, 5-Fold CV, TreeSHAP]
    E --> F[Deployment: SQLite + FastAPI WebSocket + Pytest]
```

#### 2.1.2 Tahapan Pelaksanaan

Alur kerja dari nol hingga prototipe teruji dipecah menjadi enam fase berurutan:

1. **Pemahaman Masalah dan Spesifikasi Sistem:** Menyusun rumusan matematis *multi-step forecasting*, kebutuhan fungsional (`FR-01` sampai `FR-06`), dan kebutuhan non-fungsional (`NFR-01` sampai `NFR-04`).
2. **Desain Arsitektur dan Skema Basis Data:** Menyiapkan skema tiga tabel SQLite (`water_level_telemetry`, `water_level_forecasts`, `system_alert_logs`) via SQLAlchemy ORM.
3. **Akuisisi Data, Imputasi, dan Eksplorasi Hidrologi:** Membangkitkan 4.344 baris data telemetri, membersihkan nilai hilang, dan memverifikasi puncak korelasi lag antar-stasiun.
4. **Rekayasa Fitur dan Pelatihan Model:** Mengimplementasikan generator 31 fitur tunggal (`src/features/lag_builder.py`), melakukan *grid tuning*, melatih model LightGBM untuk `+1`, `+3`, dan `+6` jam, membandingkan dengan tiga baseline, serta menghitung TreeSHAP.
5. **Pengembangan Pipeline Streaming dan Dashboard:** Mengintegrasikan `TelemetryStreamer`, server FastAPI asinkron dengan WebSocket `/ws`, dan antarmuka pemantauan bergerak berbasis Chart.js.
6. **Verifikasi Otomatis dan Dokumentasi Akhir:** Menulis unit/integration test dengan `pytest`, mengaudit ulang kode serta hasil angka, dan menyusun naskah laporan.

### 2.2 Jadwal dan Timeline Proyek

#### 2.2.1 Work Breakdown Structure (WBS)

Struktur rincian kerja dibagi menjadi empat klaster utama: Klaster A (Perencanaan, Spesifikasi SRS, dan Desain Basis Data), Klaster B (Data Wrangling, Notebook EDA, dan Rekayasa Fitur Lag), Klaster C (Pelatihan LightGBM, Tuning, Evaluasi CV, dan TreeSHAP), serta Klaster D (Backend FastAPI/WebSocket, Dashboard UI, Pengujian `pytest`, dan Pelaporan).

#### 2.2.2 Rencana Timeline dan Milestone Proyek

*Catatan: Rentang minggu di bawah dapat disesuaikan langsung dengan kalender perkuliahan atau log aktivitas bimbingan tim.*

| No | Milestone | Output Utama | Target Waktu |
| :---: | :--- | :--- | :---: |
| 1 | Perumusan masalah & desain skema DB | `spesifikasi_kebutuhan.md`, `models.py`, `telemetry.db` | [Minggu ke-1 s/d 2] |
| 2 | Akuisisi data & eksplorasi CCF | `ciliwung_clean.csv`, `01_eda_hydrology.ipynb` | [Minggu ke-3 s/d 4] |
| 3 | Feature engineering & model LightGBM | `lag_builder.py`, `lightgbm_t1/3/6.txt` | [Minggu ke-5 s/d 6] |
| 4 | Tuning, benchmark baseline, & CV 5-fold | `tuning_summary.json`, `baseline_comparison.json` | [Minggu ke-7 s/d 8] |
| 5 | Deployment dashboard WebSocket & pytest | `streamer.py`, `web/app.py`, `test_pipeline.py` | [Minggu ke-9 s/d 10] |
| 6 | Audit akhir & penyusunan laporan | `laporan_proyek_sains_data.md`, komit Git final | [Minggu ke-11 s/d 12] |

### 2.3 Kebutuhan Sumber Daya dan Estimasi Biaya

Seluruh pembangunan sistem dijalankan di perangkat komputer lokal bersistem operasi Windows menggunakan Python 3.12 dan pustaka *open-source* sepenuhnya (`pandas`, `numpy`, `scikit-learn`, `lightgbm`, `shap`, `sqlalchemy`, `fastapi`, `uvicorn`, `pytest`). Karena tidak menggunakan sewa GPU *cloud*, API berbayar, maupun lisensi perangkat lunak komersial, biaya pengadaan perangkat lunak dan infrastruktur sepanjang fase pengembangan prototipe adalah **Rp 0**.

Kebutuhan komputasi utama berupa CPU multi-core dengan RAM memadai (di bawah batas $512\text{ MB}$ untuk proses server + model aktif) serta penyimpanan lokal untuk repositori, artefak model teks `.txt` (sekitar $1,47\text{ MB}$ total untuk tiga horizon), dan file `telemetry.db`.

### 2.4 Alokasi Sumber Daya

#### 2.4.1 Tim Proyek

| Nama Anggota | NIM | Peran | Tanggung Jawab Utama |
| :--- | :--- | :--- | :--- |
| Desman Halawa | [NIM 1] | [Project Lead / ML & Backend] | Arsitektur pipeline, pemodelan LightGBM, WebSocket API, dan pengujian |
| [Nama Mahasiswa 2] | [NIM 2] | [Data Engineering & EDA] | Pengolahan data mentah, interpolasi waktu, validasi CCF, dan skema DB |
| [Nama Mahasiswa 3] | [NIM 3] | [Evaluasi, UI, & Dokumentasi] | Visualisasi evaluasi, antarmuka dashboard, dan penyusunan laporan |

#### 2.4.2 Matriks RACI

Keterangan: *R = Responsible, A = Accountable, C = Consulted, I = Informed.*

| Aktivitas | Lead / ML Engineer | Data Engineer | UI & Documentation |
| :--- | :---: | :---: | :---: |
| Perencanaan & spesifikasi SRS | A | C | C |
| Pengumpulan data & pembersihan | C | R | I |
| Rekayasa fitur lag & pelatihan model | R | C | I |
| Implementasi streaming & WebSocket | R | I | C |
| Pengujian otomatis & audit metrik | A | C | R |
| Penyusunan laporan akhir | C | C | R |

### 2.5 Manajemen Risiko

#### 2.5.1 Identifikasi Risiko

Lima risiko teknis yang teridentifikasi selama perencanaan dan pelaksanaan dirangkum pada tabel berikut:

| ID | Risiko | Probabilitas | Dampak | Strategi Mitigasi yang Diterapkan |
| :---: | :--- | :---: | :---: | :--- |
| R-001 | Data sensor telemetri memiliki nilai hilang (*gap*) akibat gangguan alat | Tinggi | Sedang | Imputasi interpolasi waktu linier berbasis indeks waktu (`method="time"`) |
| R-002 | Kebocoran data masa depan pada evaluasi deret waktu | Sedang | Tinggi | Pemisahan kronologis ketat (80:20) tanpa pengacakan dan *validation slice* terpisah |
| R-003 | Konflik memori DLL OpenMP/Numba (`shap` vs `lightgbm`) di Windows Python 3.12 | Tinggi | Tinggi | Mengimpor `lightgbm` sebelum modul lain, mengaktifkan `KMP_DUPLICATE_LIB_OK`, dan menyimpan model dalam format teks `.txt` alih-alih `.joblib` |
| R-004 | *Training-serving skew* antara skrip latih dan *streaming* | Sedang | Tinggi | Menyatukan rumus 31 fitur dalam `lag_builder.py` untuk mode `is_training=True/False` dan mengujinya via `pytest` |
| R-005 | Model pohon gagal memprediksi puncak di luar rentang data latih | Sedang | Tinggi | Menambahkan validasi *5-Fold Expanding Window CV* dan mencatat batas ekstrapolasi secara eksplisit |

### 2.6 Rencana Komunikasi

Koordinasi pengerjaan antar-anggota tim mengandalkan repositori Git sebagai pusat kendali versi perubahan kode, disertai evaluasi berkala bersama dosen pembimbing dan dosen pengampu mata kuliah Proyek Sains Data menggunakan artefak dokumentasi terpusat (`README.md` serta folder `catatan/` dan `paper/`).

### 2.7 Kriteria Keberhasilan

Proyek dinyatakan memenuhi sasaran teknis apabila seluruh syarat berikut terpenuhi pada pengujian akhir:

1. **Akurasi Regresi:** $\text{MAE} < 15,0\text{ cm}$, $\text{RMSE} < 25,0\text{ cm}$, $R^2 \ge 0,85$ ($t+1, t+3$), dan $R^2 \ge 0,75$ ($t+6$) pada data uji tak tersentuh.
2. **Ketepatan Status Siaga:** $\text{Macro-F1} \ge 0,80$ baik pada uji *Hold-Out* maupun rata-rata lintas lipatan *Expanding Window CV*.
3. **Kinerja Operasional:** Latensi rata-rata inferensi tiga horizon plus TreeSHAP *real-time* di bawah $50\text{ ms}$ per sampel, disertai tingkat kelulusan $100\%$ pada paket uji `pytest`.

---

## BAB III PELAKSANAAN PROYEK

### 3.1 Pengumpulan Data

#### 3.1.1 Sumber Data

Tahap ini diawali dengan penyusunan dataset deret waktu per jam untuk tiga stasiun pantau Sungai Ciliwung melalui skrip `src/data/fetch_ciliwung_data.py` (dengan `np.random.seed(42)` demi reproduktibilitas eksperimen). Dataset disusun sebagai **simulasi hidrograf terkalibrasi** yang mengikuti profil ketinggian normal, pola siklus harian 24 jam, jeda perambatan gelombang hulu ke hilir, dan ambang status resmi catatan Dinas SDA serta BPBD DKI Jakarta.

Di dalamnya disematkan 12 episode hujan lebat hulu berbentuk kurva hidrograf $\sin^2(\pi t / \text{durasi})$ di Bendung Katulampa dengan puncak bervariasi (Siaga 3 hingga Siaga 1 hulu). Sinyal tersebut merambat ke Pos Depok setelah jeda 3 jam dengan faktor peredaman $0,95$ dan tambahan fluktuasi lokal, lalu merambat ke Pintu Air Manggarai setelah jeda 4 jam berikutnya (total 7 jam dari Katulampa). Untuk mencerminkan gangguan telemetri lapangan nyata, disuntikkan pula nilai hilang acak sebesar $1,0\text{--}1,5\%$.

#### 3.1.2 Deskripsi Dataset

Dataset mentah (`data/raw/ciliwung_water_levels_raw.csv`) berisi **4.344 baris** pengamatan kontinu per jam selama 181 hari (1 Januari 2024 pukul 00:00 sampai 30 Juni 2024 pukul 23:00). Sebelum dibersihkan, tercatat **54 nilai hilang** pada kolom `katulampa_cm`, **57** pada `depok_cm`, dan **34** pada `manggarai_cm`, sedangkan kolom `timestamp` utuh tanpa celah waktu.

#### 3.1.3 Variabel Penelitian

| No | Nama Variabel | Tipe Data | Deskripsi dan Peran |
| :---: | :--- | :---: | :--- |
| 1 | `timestamp` | `datetime` | Stempel waktu pencatatan per jam (`2024-01-01` s/d `2024-06-30`) |
| 2 | `katulampa_cm` | `float` | TMA Bendung Katulampa, pos hulu Bogor (variabel input) |
| 3 | `depok_cm` | `float` | TMA Pos Pantau Depok, pos tengah (variabel input) |
| 4 | `manggarai_cm` | `float` | TMA Pintu Air Manggarai, pos hilir Jakarta (input & target masa depan $t+k$) |
| 5 | `status_siaga` | `integer` | Kelas status BPBD DKI di Manggarai: 4 Normal, 3 Waspada, 2 Kritis, 1 Bencana |

### 3.2 Exploratory Data Analysis (EDA)

#### 3.2.1 Analisis Statistik Deskriptif

Setelah data dibersihkan (`data/processed/ciliwung_clean.csv`), statistik tiga pos pantau berada pada rentang fisik berikut:

| Stasiun | Minimum (cm) | Rata-rata (cm) | Maksimum (cm) | Keterangan Fisik |
| :--- | :---: | :---: | :---: | :--- |
| **Katulampa (Hulu)** | 21,2 | 40,57 | 250,3 | Fluktuasi normal ~35 cm, lonjakan banjir hulu menembus ambang >200 cm |
| **Depok (Tengah)** | 94,7 | 128,49 | 326,4 | Menerima air kiriman hulu ditambah debit anak sungai lokal |
| **Manggarai (Hilir)** | 598,8 | 644,85 | 855,0 | Skala peil schaal normal ~630 cm, puncak mencapai level Siaga 2 Kritis |

#### 3.2.2 Distribusi Target Variable

Pemetaan TMA Manggarai ke empat kategori status BPBD pada 4.344 jam pengamatan memperlihatkan ketimpangan kelas (*class imbalance*) yang tajam, kondisi yang memang wajar pada data kebencanaan sungai:

* **Siaga 4 Normal** ($< 750\text{ cm}$): **4.246 jam** ($97,74\%$)
* **Siaga 3 Waspada** ($750 \le H < 850\text{ cm}$): **95 jam** ($2,19\%$)
* **Siaga 2 Kritis** ($850 \le H < 950\text{ cm}$): **3 jam** ($0,07\%$)
* **Siaga 1 Bencana** ($\ge 950\text{ cm}$): **0 jam** ($0,00\%$)

#### 3.2.3 Analisis Korelasi Silang (*Cross-Correlation Function*)

Pada analisis awal di `clean_data.py` dan `01_eda_hydrology.ipynb`, sempat ditemukan bug penyelarasan indeks bawaan Pandas ketika mengiris `s1.iloc[:-lag].corr(s2.iloc[lag:])`, yang membuat perhitungan tidak sengaja selalu jatuh pada korelasi lag-0 ($R = 0,893$, $0,833$, dan $0,621$). Setelah diperbaiki dengan metode pergeseran posisional eksplisit `.shift(lag)`, kurva CCF membuktikan keterkaitan lag waktu rambat banjir secara tajam:

1. **Katulampa ke Depok:** Korelasi Pearson memuncak pada **Lag +3 jam dengan $R = 0,9663$** (naik dari $0,8930$ pada lag-0).
2. **Depok ke Manggarai:** Korelasi memuncak pada **Lag +4 jam dengan $R = 0,9455$** (naik dari $0,8326$ pada lag-0).
3. **Katulampa ke Manggarai (Kumulatif):** Korelasi memuncak pada **Lag +7 jam dengan $R = 0,8851$** (naik dari $0,6207$ pada lag-0).

#### 3.2.4 Insight dari EDA

Dua temuan langsung memengaruhi desain tahap berikutnya. Pertama, jeda 7 jam dari Katulampa ke Manggarai membuktikan bahwa fitur lag dari hulu hingga 8 jam ke belakang wajib dimasukkan agar sinyal banjir kiriman tertangkap utuh. Kedua, karena $97,74\%$ data berada pada kondisi Normal, evaluasi klasifikasi tidak boleh mengandalkan akurasi biasa (*accuracy*), melainkan harus memakai **Macro-Averaged F1-Score**.

### 3.3 Data Preprocessing

#### 3.3.1 Penanganan Missing Values dan Outliers

Nilai hilang akibat gangguan sensor pada 145 titik total (54 Katulampa, 57 Depok, 34 Manggarai) ditangani dengan **interpolasi linier berbasis waktu** (`df.set_index("timestamp").interpolate(method="time")`) diikuti `bfill().ffill()` untuk mengamankan tepi indeks. Pendekatan ini dipilih dibanding imputasi rata-rata global karena muka air terikat kontinuitas fisik aliran fluida. Nilai ekstrem tinggi (*outlier* alami saat banjir hingga `250,3 cm` di Katulampa dan `855,0 cm` di Manggarai) sengaja tidak dibuang karena justru merupakan kejadian target yang ingin diramal.

#### 3.3.2 Feature Engineering

Modul `src/features/lag_builder.py` membentuk **31 fitur independen** dari 3 kolom mentah (`results/models/feature_columns.json`):

1. **TMA Aktual (3 fitur):** `katulampa_cm`, `depok_cm`, `manggarai_cm`.
2. **Spatio-Temporal Lags (16 fitur):** Lag Katulampa `1h` s/d `8h` (8 fitur), lag Depok `1h` s/d `5h` (5 fitur), serta lag autoregresif Manggarai `1h` s/d `3h` (3 fitur).
3. **Laju Kenaikan Air / Rate of Rise (5 fitur):** Selisih perubahan 1 jam (`katulampa_diff_1h`, `depok_diff_1h`, `manggarai_diff_1h`) dan 3 jam (`katulampa_diff_3h`, `depok_diff_3h`) guna membedakan air tinggi yang sedang surut vs air yang naik cepat.
4. **Statistik Bergerak 6 Jam (5 fitur):** `roll_mean_6h` untuk ketiga stasiun dan `roll_max_6h` untuk Katulampa serta Depok guna meredam fluktuasi noise sensor sesaat.
5. **Penyandian Waktu Diurnal (2 fitur):** `hour_sin` dan `hour_cos` dengan periode 24 jam agar jam 23:00 dan 00:00 tetap berdekatan secara matematis tanpa membutuhkan *One-Hot Encoding*.

Fungsi yang sama mendukung mode `is_training=True` (menambahkan kolom target `target_mgg_t1`, `target_mgg_t3`, `target_mgg_t6` melalui `.shift(-k)`) dan mode *streaming* daring (`extract_online_feature_vector`) dengan batas minimum 9 baris buffer historis (13 baris dipakai di `streamer.py`). Setelah membuang baris tepi yang bernilai `NaN` (8 baris awal akibat lag dan 6 baris akhir akibat target), terbentuk **4.330 baris siap-latih**.

#### 3.3.3 Keputusan Feature Scaling, Penanganan Imbalance, dan Train-Test Split

Karena LightGBM dan Random Forest berbasis pemisahan ambang pohon (*decision tree splits*), penskalaan fitur tidak diperlukan pada model utama, tetapi tetap diterapkan lewat `StandardScaler` khusus untuk model pembanding *Ridge Regression*. Teknik *oversampling* sintetis seperti SMOTE tidak diterapkan karena merusak urutan kronologis deret waktu; sebagai gantinya dipakai validasi **Macro-F1** serta pembuktian pada *5-Fold Expanding Window CV*.

Pemisahan dataset dilakukan murni secara kronologis tanpa pengacakan: **80% data pertama (`3.464` baris)** dijadikan *train-pool* dan **20% data terakhir (`866` baris)** dikunci sebagai *Hold-Out Test Set* yang tak pernah disentuh saat pelatihan. Di dalam *train-pool*, $85\%$ awal (`2.944` baris) dipakai sebagai *sub-train* dan $15\%$ sisanya (`520` baris) sebagai *validation slice* untuk seleksi parameter dan *early stopping*, sebelum model final dilatih ulang pada seluruh `3.464` baris *train-pool*.

### 3.4 Pengembangan Model

#### 3.4.1 Strategi Multi-Step dan Baseline Model

Peramalan memakai strategi **Direct Multi-Step**: melatih tiga model regresi terpisah untuk horizon $t+1$, $t+3$, dan $t+6$ jam. Strategi ini menghindari penumpukan kesalahan (*error compounding*) yang sering muncul pada skema rekursif ketika hasil prediksi $t+1$ disuapkan kembali untuk meramal jam berikutnya.

Untuk mengukur kelayakan secara adil pada *Hold-Out Test Set* yang sama, LightGBM dibandingkan terhadap tiga model pembanding:
1. **Persistence Baseline** ($\hat{y}_{t+k} = H_{\text{manggarai}}(t)$): asumsi naif bahwa tinggi air beberapa jam lagi sama dengan saat ini.
2. **Ridge Regression** (`alpha=1.0` + `StandardScaler`): pembanding linier multivariat terregulasi.
3. **Random Forest Regressor** (`n_estimators=100`, `max_depth=10`): pembanding ensemble berbasis *bagging*.

#### 3.4.2 Hyperparameter Tuning dan Early Stopping

Pada `tune_lightgbm_params()` di `src/models/train_lightgbm.py`, dilakukan pencarian grid ringan sebanyak 8 kombinasi per horizon (`learning_rate` $\in \{0,03; 0,05\}$, `max_depth` $\in \{4, 6\}$, `num_leaves` $\in \{15, 31\}$) menggunakan *early stopping* (`stopping_rounds=30`, batas maksimum 500 putaran) di atas irisan validasi kronologis `val_split` (`520` baris). Seluruh uji coba terekam di `results/tuning_summary.json`, dengan konfigurasi terpilih per horizon:
* **Horizon $t+1$:** `learning_rate=0,05`, `max_depth=4`, `num_leaves=15`, `best_iterations=177` (Val $\text{RMSE} = 5,508\text{ cm}$).
* **Horizon $t+3$:** `learning_rate=0,05`, `max_depth=4`, `num_leaves=31`, `best_iterations=134` (Val $\text{RMSE} = 5,617\text{ cm}$).
* **Horizon $t+6$:** `learning_rate=0,05`, `max_depth=6`, `num_leaves=15`, `best_iterations=116` (Val $\text{RMSE} = 6,803\text{ cm}$).

Model akhir kemudian dilatih ulang pada seluruh 80% *train-pool* sesuai jumlah iterasi terbaik tersebut dan disimpan sebagai model teks native (`results/models/lightgbm_t1.txt`, `t3.txt`, `t6.txt`). Format `.txt` menggantikan `.joblib` setelah sebelumnya format pickle memicu galat *access violation* pointer memori di Python 3.12 Windows.

#### 3.4.3 Validasi Lintas Lipatan (5-Fold CV) dan TreeSHAP

Selain uji *Hold-Out* tunggal, ketiga horizon juga dievaluasi dengan **5-Fold Expanding Window `TimeSeriesSplit`** pada seluruh 4.330 baris agar episode Siaga 2 (`855,0 cm`) dan Siaga 3 (`750–849,9 cm`) ikut teruji sebagai *out-of-fold*. Selanjutnya, modul `shap.TreeExplainer` dijalankan pada 300 sampel uji model $t+6$ untuk menghasilkan `results/figures/shap_summary_t6.png`.

### 3.5 Implementasi dan Deployment

#### 3.5.1 Arsitektur dan Stack Teknologi

Komponen produksi disusun memakai Python 3.12 dengan FastAPI sebagai backend API asinkron, Uvicorn sebagai ASGI server, SQLAlchemy + SQLite (`telemetry.db`) sebagai basis data relasional, serta Tailwind CSS, Chart.js, dan Lucide Icons pada antarmuka `web/templates/index.html`.

```mermaid
flowchart LR
    CSV["ciliwung_clean.csv (Buffer 13 Jam)"] --> EXT["lag_builder.extract_online_feature_vector()"]
    EXT --> LGBM["LightGBM Native (.txt) t+1, t+3, t+6 + pred_contrib TreeSHAP"]
    LGBM --> DB[("SQLite telemetry.db (3 Tabel)")]
    LGBM --> WS["FastAPI Lifespan + WebSocket /ws (Interval 2s)"]
    WS --> UI["Dashboard Chart.js Live + Banner TreeSHAP"]
```

#### 3.5.2 Model Serving dan Monitoring

Mesin `TelemetryStreamer` di `src/pipeline/streamer.py` memuat ketiga model `.txt` satu kali saat server menyala. Di setiap langkah waktu `step()`, sistem mengambil 13 baris terakhir dari buffer, mengekstrak 31 fitur, memprediksi $t+1$, $t+3$, dan $t+6$, lalu memanggil `model_t6.predict(fv_values, pred_contrib=True)` untuk memperoleh kontribusi **TreeSHAP real-time** tanpa perlu memuat library Numba/SHAP ke proses web server. Seluruh data sensor dan ramalan dicatat ke `telemetry.db` dengan transaksi `try/commit/rollback`, memakai `db.merge()` agar stempel waktu tidak bentrok bila simulasi berputar kembali. Apabila proyeksi $t+6$ masuk ke Siaga 1 atau Siaga 2, sistem otomatis menambahkan rekaman ke tabel `system_alert_logs`.

Server FastAPI (`web/app.py`) menggunakan pengelola modern `@asynccontextmanager lifespan` untuk menyalakan dan mematikan `background_streaming_task()` setiap 2 detik secara bersih, menyertakan blok `try/except` agar gangguan sesaat tidak menghentikan *streaming*, membersihkan koneksi WebSocket yang terputus di `ConnectionManager`, serta menyediakan endpoint pemeriksaan kesehatan `/health`.

### 3.6 Testing dan Validasi

Pengujian otomatis disusun dalam `tests/test_pipeline.py` menggunakan `pytest` (seluruh 6 kasus uji lulus pada eksekusi akhir dalam **2,48 detik**):

1. **Unit Testing:** Memverifikasi `find_peak_lag` mendeteksi jeda sintetis 3 jam secara akurat tanpa terpengaruh indeks Pandas (`test_ccf_positional_shift_detects_exact_lag`), konsistensi fungsi ambang status BPBD (`test_bpbd_status_thresholds_consistency`), penolakan buffer kurang dari 9 baris (`test_online_feature_vector_requires_minimum_rows`), serta kesamaan numerik mutlak antara vektor fitur luring dan *streaming* (`test_offline_and_online_features_match`).
2. **Integration Testing:** Menguji endpoint `GET /` (status 200 HTML), `GET /health` (status `healthy`, database terhubung, seluruh model termuat), `GET /api/history`, `POST /api/stream/toggle`, serta koneksi langsung `WebSocket /ws` beserta penulisan `streamer.step()` ke basis data SQLite uji terisolasi (`test_websocket_and_isolated_db_persistence`).
3. **Verifikasi Operasional Lokal:** Inspeksi `telemetry.db` via `python -m src.database.inspect_db` menunjukkan tabel `water_level_telemetry` terisi 20 baris dan `water_level_forecasts` 60 baris, sementara uji latensi 100 iterasi (ekstraksi 31 fitur + 3 prediksi LightGBM + TreeSHAP `pred_contrib=True`) mencatat rata-rata **9,39 ms per sampel**.

---

## BAB IV HASIL DAN PEMBAHASAN

### 4.1 Hasil Evaluasi Model

#### 4.1.1 Kinerja Regresi dan Klasifikasi Multi-Step

Hasil evaluasi ketiga horizon pada *Hold-Out Test Set* (20% akhir = 866 jam) dan rata-rata *5-Fold Expanding Window CV* dirangkum pada tabel berikut:

| Horizon | Best Iter | Hold-Out MAE (cm) | Hold-Out RMSE (cm) | Hold-Out $R^2$ | Hold-Out Macro-F1 | CV 5-Fold MAE (cm) | CV 5-Fold $R^2$ | CV 5-Fold Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model $t+1$** | 177 | **4,13** | **5,28** | **0,9398** | 1,0000 | 4,53 | 0,9518 | 0,8347 |
| **Model $t+3$** | 134 | **4,17** | **5,30** | **0,9394** | 1,0000 | 4,55 | 0,9510 | 0,8357 |
| **Model $t+6$** | 116 | **5,41** | **6,77** | **0,9014** | 1,0000 | 5,88 | 0,9207 | 0,8530 |

Seluruh sasaran akurasi di Bab I terpenuhi: MAE terjaga pada rentang $4,13\text{--}5,41\text{ cm}$ (jauh di bawah batas $15\text{ cm}$), RMSE maksimal $6,77\text{ cm}$ (batas $25\text{ cm}$), serta $R^2$ bertahan di atas $0,90$ bahkan hingga proyeksi 6 jam ke depan.

Pembacaan nilai $\text{Macro-F1} = 1,0000$ pada uji *Hold-Out* memerlukan kehati-hatian analitis. Pada potongan 866 jam terakhir tersebut, tinggi muka air Manggarai maksimum adalah `784,0 cm` (hanya memuat kelas Normal dan Siaga 3 Waspada, tanpa kemunculan Siaga 2 Kritis). Ketika seluruh data diuji ulang melintasi 5 lipatan *Expanding Window CV* sehingga episode puncak `855,0 cm` masuk dalam pengujian, rata-rata Macro-F1 berada di kisaran $0,8347\text{--}0,8530$, tetap melampaui target $0,80$.

#### 4.1.2 Visualisasi Episode Puncak dan Banjir

Grafik perbandingan hasil peramalan (`results/figures/multistep_forecast_evaluation.png`) dibagi menjadi dua panel: panel atas menyorot jendela puncak *Hold-Out Test Set* sekitar tanggal 20 Juni 2024 yang menembus garis Siaga 3 (`750 cm`), sedangkan panel bawah menampilkan episode banjir tertinggi (`855,0 cm`, Siaga 2) pada pengujian *out-of-fold* CV sekitar 1 Februari 2024. Kurva prediksi $t+1$, $t+3$, dan $t+6$ pada panel atas mengikuti naiknya kurva aktual melintasi ambang $750\text{ cm}$ dengan akurat.

### 4.2 Analisis Hasil

#### 4.2.1 Perbandingan dengan Model Baseline

Tabel berikut membandingkan empat pendekatan pada *Hold-Out Test Set* untuk tiga horizon waktu (`results/baseline_comparison.json`):

| Horizon | Model | MAE (cm) | RMSE (cm) | $R^2$ | Macro-F1 |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **$t+1$ Jam** | Persistence ($\hat{y}_{t+1}=y_t$) | 9,14 | 11,45 | 0,7167 | 0,9280 |
| | Random Forest (`100` trees) | 4,28 | 5,44 | 0,9360 | 1,0000 |
| | Ridge Regression (`alpha=1.0`) | **4,03** | **5,16** | **0,9425** | 1,0000 |
| | LightGBM (Tuned) | 4,13 | 5,28 | 0,9398 | 1,0000 |
| **$t+3$ Jam** | Persistence ($\hat{y}_{t+3}=y_t$) | 12,85 | 16,38 | 0,4222 | 0,7840 |
| | Random Forest (`100` trees) | 4,30 | 5,42 | 0,9367 | 1,0000 |
| | Ridge Regression (`alpha=1.0`) | **4,05** | **5,17** | **0,9424** | 1,0000 |
| | LightGBM (Tuned) | 4,17 | 5,30 | 0,9394 | 1,0000 |
| **$t+6$ Jam** | Persistence ($\hat{y}_{t+6}=y_t$) | 19,85 | 25,48 | -0,3971 | 0,5679 |
| | Random Forest (`100` trees) | 5,61 | 7,09 | 0,8919 | 0,9664 |
| | Ridge Regression (`alpha=1.0`) | **5,35** | **6,66** | **0,9046** | 1,0000 |
| | LightGBM (Tuned) | 5,41 | 6,77 | 0,9014 | 1,0000 |

Perbandingan ini melahirkan dua temuan yang sangat penting dijelaskan secara objektif:

1. Dibandingkan *Persistence Baseline* pada horizon kunci $+6$ jam (ketika pemantauan statis lokal gagal total dengan $R^2 = -0,3971$ dan $\text{MAE} = 19,85\text{ cm}$), LightGBM berhasil memangkas kesalahan rata-rata sebesar **72,7%** menjadi $5,41\text{ cm}$ sekaligus mengangkat Macro-F1 dari $0,5679$ ke $1,0000$. LightGBM juga mengungguli *Random Forest* secara konsisten di seluruh horizon.
2. Pada dataset simulasi saat ini, *Ridge Regression* mencatat MAE berselisih sangat tipis ($0,06\text{--}0,12\text{ cm}$) lebih rendah daripada LightGBM. Penyebabnya langsung terlacak pada skrip pembangkit data (`fetch_ciliwung_data.py`), di mana hubungan perambatan Depok dan Manggarai dirumuskan menggunakan fungsi linear (`0.95*katulampa` dan `1.05*depok`) plus noise acak. Di atas hubungan linier murni, model regresi linear memang unggul tipis; namun arsitektur LightGBM tetap dipilih dalam sistem operasional karena fleksibilitasnya terhadap hubungan non-linear, efek pembendungan, dan anomali sensor pada data riil lapangan kelak.

#### 4.2.2 Analisis Feature Importance (TreeSHAP)

Ringkasan TreeSHAP model $t+6$ pada 300 sampel uji (`results/figures/shap_summary_t6.png`) memperlihatkan dua rezim pengaruh fitur:

1. **Rezim Aliran Normal (Siklus Diurnal):** Fitur `hour_cos` dan `hour_sin` berada di jajaran teratas secara rata-rata absolut (`mean |SHAP|`) sekitar $\pm 10\text{ cm}$ karena mayoritas waktu pengamatan ($97,74\%$) berada pada kondisi normal yang berfluktuasi mengikuti siklus pasang-harian.
2. **Rezim Gelombang Banjir Hulu:** Ketika muncul nilai tinggi (titik berwarna merah) pada pos hulu, **`katulampa_lag_1h`** langsung mendorong prediksi TMA Manggarai 6 jam mendatang naik hingga lebih dari **$+50\text{ cm}$**, disusul **`katulampa_cm`** (dorongan positif hingga ~$+30\text{ cm}$) dan `katulampa_lag_2h`. Pola ini sejalan sempurna dengan hukum rambat fisik Ciliwung: karena waktu tempuh total air dari Katulampa ke Manggarai adalah 7 jam, maka tinggi air Katulampa satu jam lalu ($t-1$) akan tiba di hilir tepat 7 jam kemudian, yakni pada $(t-1) + 7 = t+6$ jam.

#### 4.2.3 Error Analysis

Analisis terperinci terhadap lipatan 5-Fold CV (`results/metrics_summary.json`) dan panel bawah `multistep_forecast_evaluation.png` memperlihatkan kelemahan klasik model berbasis pohon keputusan. Pada **Fold-1** ($t+1$ Macro-F1 $= 0,6209$, $t+6$ Macro-F1 $= 0,6361$, RMSE $= 11,06\text{ cm}$), grafik prediksi *out-of-fold* terlihat tertahan (*flat-top clipping*) di kisaran `760–775 cm` saat kurva aktual melonjak mencapai `855,0 cm` di awal Februari 2024. Karena *Fold-1* baru mempelajari ~721 jam data bulan Januari yang belum pernah menyentuh level `855 cm`, partisi daun pohon keputusan (*decision tree leaves*) secara matematis tidak mampu mengekstrapolasi angka melebihi nilai maksimum data latihnya. Sebaliknya, pada Fold-2, 3, dan 5 setelah riwayat kejadian puncak masuk dalam pelatihan, skor Macro-F1 naik cepat ke $0,916\text{--}1,0000$.

### 4.3 Analisis Dampak Operasional Mitigasi Banjir

Karena proyek ini bergerak pada ranah keselamatan publik dan baru berada pada tahap prototipe sistem, dampak proyek diukur berdasarkan parameter kesiapsiagaan operasional, bukan kalkulasi laba komersial (*ROI* finansial):

1. **Tambahan Waktu Peringatan Dini (+6 Jam):** Dibandingkan pemantauan reaktif ketika air Manggarai sudah naik, sistem memberi jendela antisipasi 6 jam sebelum puncak gelombang tiba dengan galat rata-rata hanya $5,41\text{ cm}$ pada $t+6$ jam.
2. **Efisiensi Komputasi dan Aksesibilitas:** Seluruh proses ekstraksi 31 fitur, prediksi 3 horizon, dan atribusi TreeSHAP berjalan dalam rata-rata **9,39 ms per sampel** pada CPU standar tanpa GPU dan tanpa biaya lisensi API eksternal, sehingga layak diimplementasikan pada server pusat kendali skala kecil hingga menengah.
3. **Transparansi Keputusan Lapangan:** Atribusi TreeSHAP *real-time* di banner dashboard membantu petugas membedakan apakah kenaikan prediksi didorong lonjakan hulu Katulampa atau sekadar siklus harian biasa.

### 4.4 Pembahasan

#### 4.4.1 Kelebihan Solusi

Pendekatan yang dibangun menonjol pada tiga aspek teknis: penggunaan satu modul fungsi terpadu (`lag_builder.py`) yang teruji menyamakan vektor luring dan daring tanpa *training-serving skew*, eksekusi TreeSHAP *real-time* lewat `pred_contrib=True` bawaan C++ LightGBM yang nyaris tanpa *overhead* latensi, serta kesiapan arsitektur backend modern (`lifespan`, `/health`, kontrol WebSocket tangguh, dan 6/6 uji otomatis `pytest`).

#### 4.4.2 Keterbatasan dan Tantangan Teknis

Beberapa keterbatasan dan kendala yang dihadapi sepanjang pengerjaan tercatat sebagai berikut:

1. **Ketergantungan pada Data Simulasi Linier:** Ketiadaan akses langsung ke aliran data multi-tahun resmi Dinas SDA membuat dataset bersifat simulatif, yang menjelaskan mengapa *Ridge Regression* bersaing ketat dengan LightGBM serta membatasi generalisasi langsung ke kebisingan ekstrem alam nyata.
2. **Batas Ekstrapolasi Model Pohon:** Seperti terbukti pada Fold-1 CV, LightGBM dapat mengalami *under-prediction* apabila terjadi banjir baru yang memecahkan rekor tertinggi sejarah latihnya.
3. **Bug Komputasi Awal yang Berhasil Diatasi:** Selama riset muncul bug indeks Pandas pada perhitungan CCF, konflik memori OpenMP/Numba di Windows Python 3.12 (`access violation`) saat memakai `joblib` dan `shap`, serta *API breaking change* `Jinja2Templates.TemplateResponse` di Starlette modern (HTTP 500). Seluruhnya telah diselesaikan lewat perbaikan kode langsung di modul produksi.

#### 4.4.3 Lessons Learned

Pengalaman utama dari proyek ini adalah pentingnya memverifikasi asumsi melalui eksperimen pembanding dan pengujian otomatis. Tanpa *benchmark* melawan Ridge Regression dan inspeksi visual *Fold-1 Out-of-Fold CV*, kelemahan ekstrapolasi model pohon serta karakter linier dataset simulasi tidak akan terlihat oleh tim. Di sisi rekayasa perangkat lunak, mengandalkan unit test pada kontrak fitur luring vs daring menghemat banyak waktu penelusuran bug saat merangkai pipeline *streaming*.

#### 4.4.4 Perbandingan dengan Pendekatan Konvensional

Berbeda dengan pendekatan ambang batas statis di pos hilir (*Persistence*, $R^2 = -0,3971$ pada $+6$ jam) atau model kotak hitam yang hanya berhenti di notebook, prototipe ini menggabungkan sinyal spasial tiga pos pantau, validasi silang runtun waktu, penjelasan TreeSHAP eksak per sampel, dan penyajian antarmuka *real-time* WebSocket dalam satu repositori teruji.

---

## BAB V PENUTUP

### 5.1 Kesimpulan

Berdasarkan seluruh tahapan pelaksanaan dan pengujian yang telah dijalankan, diperoleh simpulan sebagai berikut:

1. Pembersihan data via interpolasi waktu linier menghilangkan seluruh 145 titik hilang tanpa memutus kontinuitas hidrograf, sementara analisis CCF posisional membuktikan jeda rambat puncak gelombang air sebesar **+3 jam** (Katulampa ke Depok, $R = 0,9663$), **+4 jam** (Depok ke Manggarai, $R = 0,9455$), dan **+7 jam** kumulatif ($R = 0,8851$).
2. Pelatihan model LightGBM *multi-step* dengan 31 fitur *spatio-temporal* dan validasi kronologis ketat menghasilkan kinerja di atas target: $\text{MAE} = 4,13\text{ cm}$ ($R^2 = 0,9398$) untuk $t+1$ jam, $\text{MAE} = 4,17\text{ cm}$ ($R^2 = 0,9394$) untuk $t+3$ jam, dan $\text{MAE} = 5,41\text{ cm}$ ($\text{RMSE} = 6,77\text{ cm}$, $R^2 = 0,9014$) untuk horizon peringatan dini $t+6$ jam.
3. LightGBM menurunkan MAE horizon $+6$ jam sebesar **72,7%** dibandingkan *Persistence Baseline* dan mengungguli *Random Forest* di seluruh horizon, sedangkan pada *5-Fold Expanding Window CV* memperoleh rata-rata $\text{Macro-F1} = 0,8530$ ($t+6$) dengan catatan perlunya cakupan kejadian puncak ekstrem dalam data latih untuk mengatasi batas ekstrapolasi model pohon.
4. Analisis TreeSHAP membuktikan faktor pendorong banjir $t+6$ jam berasal dari pos hulu (`katulampa_lag_1h` menyumbang hingga lebih dari $+50\text{ cm}$), selaras dengan waktu tempuh 7 jam DAS Ciliwung.
5. Pipeline *streaming* terintegrasi (FastAPI, WebSocket, SQLite, dan `pred_contrib=True`) berjalan dengan latensi rata-rata **9,39 ms per sampel** serta lulus **6/6 pengujian `pytest`**.

### 5.2 Saran

Untuk pengembangan penelitian ke tahap operasional maupun publikasi jurnal terakreditasi lebih tinggi, disarankan empat langkah lanjutan:

1. Mengganti dataset simulasi di `data/raw/` dengan rekaman telemetri historis multi-tahun resmi dari Dinas SDA DKI Jakarta atau BPBD agar model terkalibrasi terhadap non-linearitas lapangan dan anomali sensor sesungguhnya.
2. Menambahkan variabel eksogen berupa data curah hujan satelit/BMKG (kawasan Bogor dan Jakarta) serta elevasi pasang surut laut di muara untuk memodelkan fenomena pembendungan hilir (*backwater effect*).
3. Menerapkan *quantile regression* atau model hibrida linier-pohon agar prediksi saat puncak ekstrem memiliki pita ketidakpastian dan tetap mampu mengekstrapolasi lonjakan melebihi rekor historis latih.
4. Mengunduh aset frontend (Tailwind CSS dan Chart.js) secara lokal ke direktori `web/static/` apabila sistem akan dipasang di jaringan intranet ruang kendali tanpa akses internet.

---

## Daftar Pustaka

1. BPBD DKI Jakarta. (2023). *Buku Saku Panduan Kesiapsiagaan Menghadapi Banjir Bagi Masyarakat*. Badan Penanggulangan Bencana Daerah Provinsi DKI Jakarta.
2. Chow, V. T., Maidment, D. R., & Mays, L. W. (1988). *Applied Hydrology*. McGraw-Hill.
3. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T. Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 3146-3154.
4. Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S. I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56-67.
5. Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4765-4774.

---

## Lampiran A: Kode Program Inti

### A.1 Data Preprocessing dan CCF (`src/data/clean_data.py` - Ringkasan Inti)

```python
def compute_cross_correlation(series_x, series_y, max_lag=15):
    lags = np.arange(0, max_lag + 1)
    correlations = np.array([series_x.shift(lag).corr(series_y) for lag in lags], dtype=float)
    return lags, correlations

df_clean = df_raw.copy().set_index("timestamp")
df_clean = df_clean.interpolate(method="time").bfill().ffill().reset_index()
df_clean["status_siaga"] = map_alert_status_array(df_clean["manggarai_cm"])
```

### A.2 Feature Engineering (`src/features/lag_builder.py` - Ringkasan Inti)

```python
def build_spatio_temporal_features(df, is_training=True):
    df = df.copy()
    for lag in range(1, 9):
        df[f"katulampa_lag_{lag}h"] = df["katulampa_cm"].shift(lag)
    for lag in range(1, 6):
        df[f"depok_lag_{lag}h"] = df["depok_cm"].shift(lag)
    for lag in range(1, 4):
        df[f"manggarai_lag_{lag}h"] = df["manggarai_cm"].shift(lag)
    # Rate of rise, rolling 6h stats, diurnal sin/cos, serta target shift(-1/-3/-6) saat training
```

### A.3 Model Training & Tuning (`src/models/train_lightgbm.py` - Ringkasan Inti)

```python
best_params, best_rounds, trials = tune_lightgbm_params(
    X_sub_train, y_sub_train, X_val, y_val, feature_cols
)
dfull_train = lgb.Dataset(X_train_pool, label=y_train_pool, feature_name=feature_cols)
booster = lgb.train(best_params, dfull_train, num_boost_round=best_rounds)
booster.save_model(str(model_path))
```

---

## Lampiran B: Hasil Lengkap Eksperimen dan Tuning Hyperparameter

### B.1 Hasil Grid Tuning Validation Slice (`results/tuning_summary.json`)

| Horizon | Peringkat | Learning Rate | Max Depth | Num Leaves | Best Iterations | Val RMSE (cm) | Val MAE (cm) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$t+1$** | **1 (Terpilih)** | **0,05** | **4** | **15** | **177** | **5,508** | **4,351** |
| $t+1$ | 2 | 0,05 | 4 | 31 | 170 | 5,514 | 4,357 |
| $t+1$ | 3 | 0,03 | 4 | 15 | 272 | 5,529 | 4,374 |
| **$t+3$** | **1 (Terpilih)** | **0,05** | **4** | **31** | **134** | **5,617** | **4,436** |
| $t+3$ | 2 | 0,05 | 4 | 15 | 125 | 5,618 | 4,435 |
| $t+3$ | 3 | 0,03 | 4 | 31 | 191 | 5,628 | 4,417 |
| **$t+6$** | **1 (Terpilih)** | **0,05** | **6** | **15** | **116** | **6,803** | **5,541** |
| $t+6$ | 2 | 0,03 | 4 | 15 | 181 | 6,821 | 5,546 |
| $t+6$ | 3 | 0,03 | 6 | 15 | 176 | 6,837 | 5,554 |

### B.2 Rincian Skor per Fold pada 5-Fold Expanding Window CV (`t+6` Jam)

| Fold | MAE (cm) | RMSE (cm) | $R^2$ Score | Macro-F1 | Catatan Kondisi Data Uji |
| :---: | :---: | :---: | :---: | :---: | :--- |
| Fold 1 | 6,73 | 11,06 | 0,8807 | 0,6361 | Memuat puncak awal 855,0 cm (belum terlihat saat latih) |
| Fold 2 | 5,77 | 7,42 | 0,9661 | 0,9841 | Transisi siaga terekam akurat setelah puncak masuk set latih |
| Fold 3 | 5,76 | 7,21 | 0,8905 | 1,0000 | Seluruh transisi kelas uji tepat |
| Fold 4 | 5,77 | 7,16 | 0,9550 | 0,6449 | Terdapat variasi transisi siaga tepi ambang |
| Fold 5 | 5,35 | 6,74 | 0,9111 | 1,0000 | Periode akhir uji stabil |
| **Rata-rata** | **5,88** | **7,92** | **0,9207** | **0,8530** | **Melampaui batas kelulusan target SRS** |

---

## Lampiran C: Dokumentasi API dan Kanal WebSocket

Server dijalankan secara lokal pada `http://localhost:8080` melalui `python -m uvicorn web.app:app --reload --port 8080`.

1. **`GET /`**: Menyajikan halaman utama dashboard monitoring (`web/templates/index.html`).
2. **`GET /health`**: Mengembalikan status kesehatan server, konektivitas database SQLite, kesiapan 3 model `.txt`, serta jumlah klien WebSocket aktif (`{"status": "healthy", "database_connected": true, "models_loaded": true, ...}`).
3. **`GET /api/latest`**: Memicu satu siklus inferensi `streamer.step()` dan mengembalikan JSON berisi objek `telemetry`, `forecasts` (`t1`, `t3`, `t6`), dan `explainability` (`TreeSHAP t+6`).
4. **`GET /api/history?limit=40`**: Mengambil rekaman historis terbaru dari tabel `water_level_telemetry` untuk inisialisasi data.
5. **`POST /api/stream/toggle` & `POST /api/stream/step`**: Mengaktifkan/menjeda siaran otomatis setiap 2 detik atau memajukan simulasi secara manual 1 jam.
6. **`WS /ws`**: Kanal komunikasi dua arah untuk menerima dorongan payload JSON *real-time* tiap 2 detik dan mengirim perintah teks `"step"`.

---

## Lampiran D: Panduan Pengguna Dashboard Monitoring

1. **Inisialisasi:** Pastikan database sudah diinisialisasi (`python -m src.database.connection`) dan model `.txt` tersedia di `results/models/`. Jalankan server melalui terminal di akar folder proyek.
2. **Pemantauan Kartu Stasiun:** Tiga kartu teratas menampilkan TMA aktual Katulampa, Depok, dan Manggarai beserta *rate of rise* ($\text{cm/jam}$) serta lencana status BPBD berwarna dinamis.
3. **Panel Proyeksi Multi-Step dan Banner TreeSHAP:** Bagian tengah menyajikan perkiraan tinggi air untuk `+1 Jam`, `+3 Jam`, dan `+6 Jam`, sementara banner atas menampilkan pemicu dominan hasil kontribusi TreeSHAP *real-time* (berubah menjadi merah menyala apabila $t+6$ menembus Siaga 2 atau Siaga 1).
4. **Kontrol Aliran Grafik:** Gunakan tombol **Jeda / Lanjut** di pojok kanan atas untuk menghentikan sementara aliran 2 detik, atau klik tombol **+1 Jam** untuk melangkah manual sambil mengamati pergerakan grafik Chart.js (menyimpan 25 titik waktu terakhir).

---

## Lampiran E: Glosarium

* **Cross-Correlation Function (CCF):** Ukuran korelasi antara dua deret waktu yang digeser sejauh jeda waktu ($\tau$) tertentu untuk melacak waktu rambat air hulu ke hilir.
* **CRISP-DM:** Standar proses proyek sains data enam fase mulai dari pemahaman masalah hingga deployment.
* **Data Leakage:** Kebocoran informasi dari data uji atau masa depan ke dalam proses pelatihan model.
* **Expanding Window TimeSeriesSplit:** Validasi silang runtun waktu di mana himpunan data latih terus membesar secara kronologis pada setiap lipatan uji berikutnya.
* **LightGBM:** Implementasi *Gradient Boosted Decision Tree* berbasis histogram dan pertumbuhan daun *leaf-wise* yang ringan dan cepat.
* **Macro-F1:** Rata-rata sederhana skor F1 di seluruh kelas status tanpa pembobotan jumlah sampel agar kelas banjir langka bernilai setara dengan kelas normal.
* **Rate of Rise ($\Delta H/\Delta t$):** Laju kenaikan ketinggian permukaan air per satuan waktu (cm/jam).
* **Spatio-Temporal Lag:** Nilai historis suatu sensor di lokasi lain (hulu/tengah) pada beberapa jam sebelumnya yang memengaruhi kondisi di hilir saat ini.
* **TreeSHAP:** Algoritma teori permainan (*Shapley Values*) yang dikhususkan untuk menghitung kontribusi eksak setiap fitur pada model berbasis pohon keputusan.
