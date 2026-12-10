![1795860175782](image/README/1795860175782.png)

# Sistem Analisis & Prediksi Kedatangan Kapal (Model GRU)

**Judul Skripsi:** *Penerapan Model Gated Recurrent Unit (GRU) untuk Prediksi Kedatangan Kapal di Pelabuhan Aceh Singkil*  
**Naskah Lengkap:** [Skripsi_Bab_I_V_Lengkap.docx](../Skripsi_Bab_I_V_Lengkap.docx) | **README Utama:** [../README.md](../README.md)

---

## 1. Arah & Tujuan Sistem

Folder `web_dashboard/` merupakan implementasi perangkat lunak dashboard interaktif untuk menjawab langsung **3 Rumusan Masalah** serta mematuhi **3 Batasan Masalah** skripsi:
1. Mengaudit dan membersihkan file Excel operasional mentah/kotor (membuang baris catatan wawancara non-trip, memisahkan trip tanpa jam vs trip dengan jam valid).
2. Menganalisis pola historis kedatangan kapal pada skala **harian dan bulanan** meliputi **3 armada** (*KMP. Aceh Hebat 1, KMP. Aceh Hebat 3, KMP. Teluk Sinabang*), **12 lintasan aktif**, jam keberangkatan, serta dampak gangguan (*Cuaca Buruk, Inaportnet, SPB, Muatan*).
3. Melatih dan menerapkan model **Gated Recurrent Unit (GRU)** (`GRU(64) -> Dense(16, ReLU) -> Dense(1)`) untuk memprediksi durasi pelayaran dan **ETA (WIB)** serta mengevaluasinya dengan **MAE**, **RMSE**, **MAPE**, dan **R²**.

> **Catatan Perilaku Awal:** Website sengaja dibiarkan dalam keadaan **kosong** pada Modul 1–4 sampai Anda mengunggah berkas `.xlsx` (misalnya `Data Trip Singkil 2025.xlsx`) melalui panel unggah di sidebar. Menu **5 (Penjelasan Skripsi, Website & Glosarium)** tetap dapat dibaca kapan saja tanpa mengunggah file.

---

## 2. Struktur Folder `web_dashboard/`

```text
web_dashboard/
├── .streamlit/config.toml            <-- Pengaturan port 8501 & paksa tema putih (light mode)
├── README.md                         <-- Dokumentasi folder web dashboard
├── DATA_PLANNING.md                  <-- Pemetaan variabel data skripsi vs website
├── requirements.txt                  <-- Dependensi pustaka Python dashboard
├── app.py                            <-- Aplikasi utama Streamlit (Modul 1 s.d. 5)
├── gru_pipeline.py                   <-- Pembersihan Excel kotor & inferensi NumPy GRU
├── train_gru.py                      <-- Skrip pelatihan ulang GRU (PyTorch) & ekspor evaluasi
├── run.py                            <-- Launcher server Streamlit
├── jalankan_dashboard.bat            <-- Shortcut klik ganda Windows
├── models/
│   ├── gru_singkil_weights.npz       <-- Bobot terlatih model GRU (Best Epoch = 60)
│   └── gru_singkil_meta.json         <-- Metadata scaler, fitur (28 dim), & metrik evaluasi
└── data/
    ├── raw/Data Trip Singkil 2025.xlsx
    └── processed/
        ├── hasil_prediksi_gru.csv    <-- Evaluasi pada 20% unseen test set (135 trip)
        └── training_history.csv      <-- Riwayat loss training & validation (100 epoch)
```

---

## 3. Cara Membuat Website (Ringkasan Tahapan Teknis)

1. **Konfigurasi Tema & Lingkungan:** Siapkan `requirements.txt` (`streamlit`, `pandas`, `numpy`, `plotly`, `openpyxl`, `scikit-learn`) dan atur `[theme] base = "light"` pada `.streamlit/config.toml` serta aturan CSS di `app.py` agar tampilan tetap putih bersih dengan teks hitam/biru tua (`#0F172A` / `#1E3A8A`).
2. **Pipeline Pembersihan Data Kotor (`gru_pipeline.py`):** Deteksi `Sheet2` dan header baris ke-5, pisahkan 10 baris wawancara non-trip, pisahkan 370 trip tanpa jam (Jan–Apr 2025) vs 679 trip valid (Mei–Des 2025), hitung durasi lintas tengah malam, serta bangun 28 fitur input.
3. **Pelatihan Model GRU (`train_gru.py`):** Terapkan `MinMaxScaler` pada `X` dan `y` hanya pada data latih (*no data leakage*), susun sekuens `seq_len = 5`, latih `GRU(64) -> Dense(16, ReLU) -> Dense(1)` selama 100 epoch dengan *Adam* & *MSE*, lalu simpan ke `models/gru_singkil_weights.npz` & `gru_singkil_meta.json`.
4. **Antarmuka Dashboard (`app.py`):** Susun navigasi **5 Modul** (Audit Data Kotor, Pola & Karakteristik RM 1, Model & Simulasi ETA RM 2, Evaluasi Akurasi & Ekspor RM 3, serta Penjelasan Skripsi & Glosarium).

---

## 4. Cara Menjalankan Website

1. Buka PowerShell pada direktori `web_dashboard`:
   ```powershell
   cd "e:\Web\Deep Learning GRU\web_dashboard"
   ```
2. Pasang dependensi (cukup sekali):
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```powershell
   python run.py
   ```
   *(atau klik ganda `jalankan_dashboard.bat`, atau jalankan `python -m streamlit run app.py`)*.
4. Buka **`http://localhost:8501`** di browser lalu unggah `Data Trip Singkil 2025.xlsx` di sidebar kiri.

---

## 5. Cara Mematikan Website

1. **Di Terminal / `jalankan_dashboard.bat`:** Tekan **`Ctrl + C`** di jendela terminal (jika muncul `Terminate batch job (Y/N)?`, ketik **`Y`** lalu `Enter`).
2. **Via PowerShell (jika port 8501 masih menyala di latar belakang):**
   ```powershell
   Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
   ```
3. **Melalui Asisten AI:** Beri instruksi **"matikan streamlit"** atau **"matikan website"**.
