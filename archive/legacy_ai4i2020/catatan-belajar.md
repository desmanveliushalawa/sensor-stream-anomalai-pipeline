# 📓 Catatan Belajar - Hari 1: Pondasi Data, Eksplorasi (EDA), & Desain Database

Selamat datang di Hari 1! Di hari pertama ini, kita tidak langsung membuat sistem canggih yang rumit, melainkan membangun **pondasi terpenting**: memahami bahan baku data kita dan menyiapkan tempat penyimpanannya.

---

## 💡 Kamus Istilah Teknis (Penjelasan Sederhana & Analogi)

Agar tidak bingung dengan istilah-istilah keren di dunia data dan software, berikut artinya dalam bahasa manusia biasa:

| Istilah | Apa Artinya? | Analogi Sederhana |
| :--- | :--- | :--- |
| **Telemetri** | Pengukuran data dari jarak jauh secara otomatis tanpa campur tangan manusia. | Seperti speedometer dan sensor bensin di motor yang terus menunjukkan angka kecepatan dan sisa bensin saat Anda berkendara. |
| **Data Pipeline** | Rangkaian saluran otomatis yang memproses data mentah dari hulu hingga hilir secara berurutan. | Seperti sistem penyaringan air minum: air kotor dari sumur disaring kotorannya, diberi mineral sehat, lalu dialirkan ke galon siap minum. |
| **EDA (*Exploratory Data Analysis*)** | Kegiatan "berkenalan" dan membongkar isi data untuk melihat pola, keanehan, dan hubungannya sebelum membuat model AI. | Seperti detektif yang memeriksa TKP: melihat jejak kaki, sidik jari, dan mencatat pola yang mencurigakan sebelum menyimpulkan pelaku kejahatan. |
| **Database** | Tempat penyimpanan data digital yang terstruktur dan aman. | Lemari arsip digital yang memiliki laci dan map berlabel rapi, bukan tumpukan kertas sembarangan di lantai. |
| **Schema (Skema)** | Aturan cetak biru bentuk tabel: kolom apa saja yang ada, tipe datanya apa (angka, teks, tanggal). | Formulir pendaftaran kosong: ada kotak untuk Nama (Teks), Umur (Angka), Tanggal Lahir (Tanggal). |
| **SQLite** | Jenis database yang sangat ringan karena seluruh datanya disimpan hanya dalam 1 file `.db` saja di komputer tanpa perlu instal aplikasi server berat. | Seperti buku catatan saku kecil yang mudah dibawa ke mana-mana tanpa perlu menyewa kantor arsip besar. |
| **ORM (*Object Relational Mapping*) / SQLAlchemy** | Pustaka (*library*) yang menjadi penerjemah antara bahasa Python dengan bahasa Database (SQL). | Seperti menyewa seorang penerjemah: Anda berbicara bahasa Indonesia (Python), si penerjemah yang mengubahnya ke bahasa Jepang (SQL) agar database paham. |
| **Primary Key** | Tanda pengenal unik untuk setiap baris data agar tidak ada data yang tertukar. | Seperti Nomor Induk Kependudukan (NIK) pada KTP kita; tidak boleh ada dua orang yang NIK-nya sama. |
| **Anomaly (Anomali)** | Suatu kejadian atau angka yang menyimpang drastis dari kondisi normal. | Bayangkan detak jantung manusia biasanya 70-80 BPM, tiba-tiba melonjak jadi 180 BPM saat tidur santai—itu anomali! |

---

## 🛠️ Apa Saja yang Kita Butuhkan di Hari 1?

1. **Dataset**: Dataset industri *AI4I 2020 Predictive Maintenance* dari UCI Machine Learning Repository (`ai4i2020.csv`).
2. **Library Python**:
   - `pandas` & `numpy`: Alat utama untuk membedah angka dan tabel data.
   - `matplotlib` & `seaborn`: Alat pembuat grafik dan visualisasi warna-warni.
   - `sqlalchemy`: Alat untuk membuat dan mengontrol database dari Python.
3. **Penyimpanan**: File `telemetry.db` berbasis SQLite.

---

## 🚀 Apa yang Kita Lakukan di Hari 1?

Hari 1 dibagi menjadi dua peran utama:

### 1. Peran Anggota 1: Eksplorasi Data (EDA)
* **Kegiatan**: Membuka dataset `ai4i2020.csv` dan mencari tahu bagaimana sifat mesin ini bekerja.
* **Pertanyaan yang dijawab**:
  - Kolom apa saja yang ada? (Suhu udara, suhu proses, RPM putaran mesin, torsi/gaya puntir, dan keausan pisau mesin).
  - Berapa banyak mesin yang rusak? Dari 10.000 data, ternyata hanya sekitar 3-4% mesin yang rusak (*imbalanced data*).
  - Kapan mesin biasanya rusak? Mesin rusak saat torsi terlalu tinggi di putaran rendah (*overstrain*), saat perbedaan suhu terlalu panas (*heat dissipation failure*), atau saat mata pisau sudah terlalu lama dipakai (*tool wear*).

### 2. Peran Anggota 2: Arsitektur Database
* **Kegiatan**: Merancang dua tabel database:
  - Tabel `sensor_telemetry`: Menampung setiap baris data yang dialirkan dari sensor mesin.
  - Tabel `anomaly_logs`: Laci khusus yang hanya diisi jika AI mendeteksi ada bahaya pada mesin, lengkap dengan tingkat bahaya (*Severity*) dan solusinya.
* **File yang dibuat**:
  - `src/database/models.py`: Berisi definisi kolom tabel.
  - `src/database/connection.py`: Berisi saklar penghubung dan pembuat file database `telemetry.db`.

---

## 📂 Struktur File Hari 1 yang Terbentuk

```text
Project PSD/
├── data/
│   └── ai4i2020.csv            <- Bahan baku data dari pabrik
├── notebooks/
│   └── 01_eda.ipynb            <- Buku catatan analisis pola data
├── src/
│   └── database/
│       ├── models.py           <- Skema tabel data
│       └── connection.py       <- Penghubung ke database SQLite
├── telemetry.db                <- File database lokal (dibuat otomatis)
├── requirements.txt            <- Daftar library yang disepakati
└── catatan/
    ├── road_map.md             <- Panduan 7 hari
    └── catatan-belajar.md       <- Catatan pembelajaran harian


```

## 📊 Kolom dalam Dataset ai4i2020.csv

| **Kolom**                  | **Deskripsi**                                                                 |
|-----------------------------|-------------------------------------------------------------------------------|
| UDI & Product ID            | Nomor identitas mesin                                                        |
| Type                        | Tipe kualitas produk (L = Low, M = Medium, H = High)                         |
| Air temperature [K]         | Suhu udara sekitar mesin (Kelvin)                                            |
| Process temperature [K]     | Suhu saat proses mesin berjalan (Kelvin)                                     |
| Rotational speed [rpm]      | Kecepatan putaran mesin (RPM)                                                |
| Torque [Nm]                 | Torsi/gaya putar mesin (Newton-meter)                                        |
| Tool wear [min]             | Lama keausan mata pisau/alat pemotong (menit)                                |
| Machine failure             | Target anomali utama (0 = Normal, 1 = Mesin Rusak/Anomali)                   |
| TWF (Tool Wear Failure)     | Jenis kerusakan: kegagalan akibat keausan alat                               |
| HDF (Heat Dissipation Fail) | Jenis kerusakan: kegagalan pelepasan panas                                   |
| PWF (Power Failure)         | Jenis kerusakan: kegagalan daya                                              |
| OSF (Overstrain Failure)    | Jenis kerusakan: kegagalan akibat beban berlebih                             |
| RNF (Random Failure)        | Jenis kerusakan: kegagalan acak                                              |

---

## ✅ Status Eksekusi Hari 1 (Selesai):
- [x] Dataset `data/ai4i2020.csv` siap (10.000 data, 0 missing value).
- [x] Skema database [src/database/models.py](file:///d:/Project%20PSD/src/database/models.py) (`SensorTelemetry`, `AnomalyLog`) selesai dibuat dengan SQLAlchemy ORM.
- [x] Manajemen koneksi [src/database/connection.py](file:///d:/Project%20PSD/src/database/connection.py) selesai dibuat dan diuji coba (`telemetry.db` berhasil diinisialisasi).
- [x] Notebook eksplorasi data [notebooks/01_eda.ipynb](file:///d:/Project%20PSD/notebooks/01_eda.ipynb) selesai disusun dengan analisis ketidakseimbangan kelas (*class imbalance* 3.39%) dan perumusan fitur fisika (`Temp_Difference` & `Mechanical_Power`).
- [x] Dokumentasi dasar [README.md](file:///d:/Project%20PSD/README.md) selesai diperbarui.


