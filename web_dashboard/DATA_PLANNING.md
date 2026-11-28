# Data Planning & Mapping Sistem Dashboard Kapal Singkil
**Integrasi Data Skripsi Bab I – III ke Dashboard Analisis & Prediksi Berbasis Streamlit**

---

## 1. Tujuan Pemetaan Data
Dokumen ini merinci pemetaan antara:
1. **Data Penelitian Skripsi:** Berdasarkan dokumen `Proposal_Skripsi_Bab_I_III_Revisi_Final.docx` (khususnya Subbab 1.2 Rumusan Masalah, Subbab 3.3 Teknik Pengumpulan Data, Subbab 3.4 Preprocessing, dan Subbab 3.7 Evaluasi Model).
2. **Data yang Digunakan pada Aplikasi Web Dashboard:** Memastikan bahwa seluruh data, grafik, dan metrik yang ditampilkan pada dashboard Streamlit bersumber secara valid, teruji, dan selaras dengan isi naskah skripsi.

---

## 2. Struktur Pemisahan Data & Lingkungan Kerja

Untuk menjaga kerapian dan transparansi riset, data dipisahkan secara tegas ke dalam dua ranah:

```
├── [Folder Utama Skripsi] (e:\Web\Deep Learning GRU\)
│   ├── Proposal_Skripsi_Bab_I_III_Revisi_Final.docx  --> Naskah Utama Skripsi
│   ├── Skripsi Bab I - III.docx / .pdf               --> Dokumen Draft & Hasil Revisi
│   ├── rekomendasi_referensi_skripsi.md              --> Rujukan Ilmiah (2020-2025)
│   ├── Data Trip Singkil 2025.xlsx                   --> Master File Data Mentah KSOP
│   └── script pelatihan (*.py)                       --> Eksperimen Training GRU
│
└── [Folder Aplikasi Web] (web_dashboard/)
    ├── DATA_PLANNING.md                              --> Dokumen ini
    ├── README.md                                     --> Petunjuk Instalasi & Panduan Web
    ├── requirements.txt                              --> Dependensi Lingkungan Web
    ├── app.py                                        --> Kode Utama Dashboard Streamlit
    ├── data/
    │   ├── raw/
    │   │   └── Data Trip Singkil 2025.xlsx           --> Data Historis Master untuk Web
    │   └── processed/
    │       ├── analisis_data_kapal.json              --> Statistik Agregat Karakteristik Rute
    │       └── hasil_prediksi_gru.csv                --> Log Komparasi Prediksi vs Aktual
    ├── models/
    │   ├── best_model.keras                          --> Model Bobot GRU (Tabel 3.2)
    │   └── best_model_real.keras                     --> Model GRU Alternatif
    └── assets/
        ├── evaluasi_model_gru.png                    --> Grafik Konvergensi Training Loss
        └── evaluasi_model_kapal.png                  --> Grafik Sebaran Error
```

---

## 3. Matriks Pemetaan Atribut Data: Skripsi vs Web Dashboard

| No | Atribut pada Skripsi (Subbab 3.3) | Sumber Data & Tipe | Penanganan Preprocessing (Subbab 3.4) | Representasi di Web Dashboard |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Tanggal Pelayaran** | `Data Trip Singkil 2025.xlsx` (Kolom Tanggal) | Parsing serial date Excel ke format standar `YYYY-MM-DD`. | Filter rentang tanggal pada sidebar; sumbu waktu grafik tren kedatangan. |
| **2** | **Nama Kapal** | Kategori string (KMP. Aceh Hebat 1, KMP. Aceh Hebat 3, KMP. Teluk Sinabang) | Encoding kategori / label mapping. | Dropdown pilihan kapal pada Form Prediksi; filter visualisasi armada. |
| **3** | **Lintasan / Rute** | Kategori string (6 rute: Singkil–P. Banyak, Sinabang–Singkil, Calang–Sinabang, dll.) | Encoding kategori rute pelayaran. | Dropdown pilihan rute yang disaring dinamis; diagram batang frekuensi trip. |
| **4** | **Jam Keberangkatan** | Waktu format desimal/jam (misal: 18.5 untuk 18:30 WIB) | Konversi ke format jam numerik $[0.0 - 24.0]$. | Input Time Picker pada form; digunakan sebagai basis penentuan jam tiba. |
| **5** | **Durasi Perjalanan Aktual** | Jam desimal (Waktu Tiba - Waktu Berangkat) | Pembersihan anomali (data negatif/rusak dihapus); scaling Min-Max $[0, 1]$. | Ditampilkan pada tabel riwayat trip; sumbu Y pada kurva Actual vs Predicted. |
| **6** | **Durasi Hasil Prediksi GRU** | Output inferensi model `best_model.keras` | Inverse scaling kembali ke satuan jam riil desimal. | Ditampilkan sebagai **Estimasi Durasi** (Jam & Menit) pada kartu hasil prediksi. |
| **7** | **Estimasi Waktu Tiba (ETA)** | Hasil kalkulasi: $\text{Jam Berangkat} + \text{Durasi Prediksi}$ | Modulo 24 jam & penambahan hari jika melewati tengah malam. | Ditampilkan sebagai **Jam Tiba Perkiraan (ETA)** dalam format WIB. |
| **8** | **Galat / Error Prediksi** | Selisih: $\text{Durasi Aktual} - \text{Durasi Prediksi}$ | Dihitung per trip untuk evaluasi MAE & RMSE. | Kolom deviasi pada tabel; indikator akurasi berwarna (Hijau: selisih < 30 mnt). |

---

## 4. Alur Integrasi Model GRU ke Dashboard

1. **Konfigurasi Hyperparameter (Sesuai Tabel 3.2 Naskah):**
   - Arsitektur: Input Layer $\rightarrow$ GRU Layer (64 Hidden Units) $\rightarrow$ Dense Output Layer.
   - Epoch: 100
   - Batch Size: 32
   - Optimizer: Adam
   - Loss Function: Mean Squared Error (MSE)
2. **Pemuatan Model (*Model Loading*):**
   - Model `best_model.keras` dimuat ke dalam memori Streamlit menggunakan fungsi ber-dekorator `@st.cache_resource`. Ini memastikan model hanya dimuat satu kali saat server pertama kali diaktifkan sehingga performa dashboard tetap ringan dan cepat.
3. **Mekanisme Inferensi Real-Time:**
   - Ketika pengguna menekan tombol *"Hitung Prediksi Kedatangan"*, web mengambil input kapal, lintasan, dan jam berangkat.
   - Data dinormalisasi menggunakan parameter scaler yang sama saat pelatihan.
   - Model GRU mengeksekusi prediksi, dan hasilnya langsung dikonversi menjadi waktu jam tiba (WIB).

---

## 5. Ringkasan Metrik Evaluasi yang Ditampilkan (Subbab 3.7)

Dashboard menampilkan 3 metrik kuantitatif resmi yang diwajibkan pada proposal skripsi:
1. **Mean Absolute Error (MAE):** Rata-rata selisih mutlak antara waktu aktual dan waktu prediksi kapal (dalam satuan jam desimal dan menit).
2. **Root Mean Squared Error (RMSE):** Akar rata-rata kuadrat galat yang memberikan bobot lebih pada deviasi besar.
3. **Mean Absolute Percentage Error (MAPE):** Rata-rata persentase galat terhadap waktu aktual untuk membuktikan keandalan model GRU secara persentase akurasi.
