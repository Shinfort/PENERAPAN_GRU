![1795860175782](image/README/1795860175782.png)

# Dashboard Analisis & Prediksi Kedatangan Kapal Pelabuhan Aceh Singkil

**Penerapan Model Gated Recurrent Unit (GRU) untuk Prediksi Kedatangan Kapal di Pelabuhan Aceh Singkil**

*Aplikasi Web Dashboard Interaktif (Opsi 1) yang Dikembangkan Khusus Berdasarkan Proposal Skripsi Bab I – III.*

---

## 📌 1. Tentang Proyek

Folder ini (`web_dashboard/`) merupakan modul perangkat lunak mandiri yang dirancang khusus untuk memproses, menganalisis, dan memprediksi waktu kedatangan kapal di Pelabuhan Aceh Singkil menggunakan model deep learning **Gated Recurrent Unit (GRU)**.

Pemisahan folder ini bertujuan agar:

1. **Data & Dokumen Skripsi** (naskah proposal, dokumen Word/PDF, dan referensi APA 2020–2025) tetap aman di folder utama proyek.
2. **Data & Aplikasi Web** memiliki lingkungan kerja mandiri yang rapi, terstruktur, dan siap didemonstrasikan di hadapan dosen penguji pada saat seminar proposal (sempro) maupun sidang skripsi.

---

## 📂 2. Struktur Folder & Isi Data

```text
web_dashboard/
│
├── README.md                   <-- Panduan pengoperasian dan dokumentasi sistem (dokumen ini)
├── DATA_PLANNING.md            <-- Pemetaan rinci data skripsi vs data website dashboard
├── requirements.txt            <-- Daftar dependensi pustaka Python
├── app.py                      <-- File utama aplikasi antarmuka Streamlit Dashboard
│
├── data/                       <-- Direktori penyimpanan data yang digunakan website
│   ├── raw/
│   │   └── Data Trip Singkil 2025.xlsx   <-- Data sekunder riil operasional KSOP Singkil
│   └── processed/
│       ├── analisis_data_kapal.json      <-- Ringkasan statistik durasi kapal & rute
│       ├── hasil_prediksi_gru.csv        <-- Log komparasi data aktual vs prediksi
│       └── hasil_prediksi_kapal.csv      <-- Cadangan data hasil inferensi
│
├── models/                     <-- Model deep learning terlatih
│   ├── best_model.keras        <-- Model GRU terbaik (sesuai konfigurasi Tabel 3.2 skripsi)
│   └── best_model_real.keras   <-- Model GRU alternatif untuk pengujian
│
└── assets/                     <-- Gambar visualisasi & kurva evaluasi
    ├── evaluasi_model_gru.png  <-- Grafik konvergensi Loss Training vs Validation
    └── evaluasi_model_kapal.png<-- Visualisasi perbandingan error galat
```

---

## 🎯 3. Fitur Utama Dashboard (Selaras dengan Bab I – III Skripsi)

1. **Dashboard Statistik Historis & Karakteristik Trip (Rumusan Masalah 1.2 butir 1):**

   - Menampilkan total trip (1.049 records), total trip lengkap (679 trip), dan armada aktif (KMP. Aceh Hebat 1, KMP. Aceh Hebat 3, KMP. Teluk Sinabang).
   - Visualisasi diagram batang frekuensi pelayaran per lintasan/rute.
   - Ringkasan durasi tempuh minimum, rata-rata, dan maksimum per armada.
2. **Form Simulasi Prediksi Kedatangan Kapal / ETA (Rumusan Masalah 1.2 butir 2):**

   - Input interaktif: Pilihan kapal, pilihan lintasan, tanggal, dan jam keberangkatan.
   - Tombol prediksi yang menjalankan model GRU secara instan.
   - Output: **Estimasi Durasi Perjalanan** dan **Jam Tiba Perkiraan (Estimated Time of Arrival / ETA)** dalam waktu WIB.
3. **Panel Evaluasi Kinerja & Akurasi Model (Rumusan Masalah 1.2 butir 3 & Subbab 3.7):**

   - Kartu metrik evaluasi akurasi ilmiah:
     - **MAE (Mean Absolute Error):** Rata-rata selisih waktu dalam jam/menit.
     - **RMSE (Root Mean Squared Error):** Simpangan galat kuadrat.
     - **MAPE (Mean Absolute Percentage Error):** Tingkat persentase ketepatan model.
   - Visualisasi kurva *Loss Function* MSE selama 100 Epochs untuk membuktikan kestabilan model.
4. **Tabel Riwayat Trip & Ekspor Data Operasional (Manfaat Penelitian 1.5):**

   - Tabel dinamis hasil prediksi vs aktual yang dilengkapi fitur pencarian dan filter.
   - Tombol ekspor laporan ke format **Excel (.xlsx)** atau **CSV** untuk pihak pelabuhan.

---

## 🚀 4. Cara Menjalankan Dashboard

### Langkah 1: Buka Terminal pada Folder Ini

Pastikan terminal berada di direktori `web_dashboard`:

```powershell
cd "e:\Web\Deep Learning GRU\web_dashboard"
```

### Langkah 2: Instalasi Dependensi Pustaka

Jalankan perintah instalasi dependensi (cukup satu kali):

```bash
pip install -r requirements.txt
```

### Langkah 3: Jalankan Aplikasi Streamlit

Jalankan server aplikasi web lokal dengan salah satu cara praktis berikut:

**Opsi A (Paling Mudah):**

```powershell
python run.py
```

*(atau cukup klik dua kali file `jalankan_dashboard.bat` di File Explorer).*

**Opsi B (Perintah Langsung):**

```powershell
python -m streamlit run app.py --server.showEmailPrompt false --browser.gatherUsageStats false
```

*(Catatan: Flag `--server.showEmailPrompt false` mencegah Streamlit berhenti meminta input email onboarding pertama kali, dan konfigurasi otomatis tersimpan di `.streamlit/config.toml`).*

Setelah perintah dijalankan, server akan tetap aktif dan terminal akan menampilkan tautan:

```text
Local URL: http://localhost:8501
Network URL: http://...:8501
```

Buka browser Anda di alamat:
👉 **`http://localhost:8501`**

---

## 🔗 5. Dokumen Terkait

- [DATA_PLANNING.md](DATA_PLANNING.md) – Pemetaan teknis variabel data skripsi ke variabel antarmuka web.
- [Proposal_Skripsi_Bab_I_III_Revisi_Final.docx](../Proposal_Skripsi_Bab_I_III_Revisi_Final.docx) – Naskah skripsi acuan.
- [rekomendasi_referensi_skripsi.md](../rekomendasi_referensi_skripsi.md) – Daftar pustaka mutakhir 2020–2025 APA 7th edition.
