# Data Planning & Mapping Sistem Dashboard Kapal Aceh Singkil

**Integrasi Data Skripsi Bab I – V ke Dashboard Analisis & Prediksi Berbasis Streamlit**

---

## 1. Tujuan Pemetaan Data

Dokumen ini mendokumentasikan keselarasan antara:
1. **Naskah Skripsi Lengkap:** [Skripsi_Bab_I_V_Lengkap.docx](../Skripsi_Bab_I_V_Lengkap.docx) (khususnya Rumusan Masalah `1.2`, Batasan Masalah `1.3`, Pengumpulan & Analisis Data `3.3–3.7`, serta Hasil & Pembahasan `4.1–4.3`).
2. **Aplikasi Web Dashboard:** Berkas pada `web_dashboard/` (`gru_pipeline.py`, `train_gru.py`, dan `app.py`) agar seluruh statistik, grafik, simulasi ETA, serta metrik evaluasi bersumber dari komputasi data riil secara *end-to-end*.

---

## 2. Pemisahan Ranah Berkas & Arsitektur Sistem

```text
e:\Web\Deep Learning GRU\
├── Skripsi_Bab_I_V_Lengkap.docx        --> Naskah utama skripsi BAB I–V & Daftar Pustaka
├── Data Trip Singkil 2025.xlsx         --> Master file Excel mentah (1.059 baris non-kosong)
├── gambar/                             --> Diagram BAB III & 6 grafik evaluasi BAB IV
├── referensi/                          --> 13 PDF jurnal acuan & reftext.txt
└── web_dashboard/
    ├── .streamlit/config.toml          --> Paksa tema terang (Putih) & port 8501
    ├── DATA_PLANNING.md                --> Dokumen pemetaan ini
    ├── README.md                       --> Panduan pengoperasian dashboard
    ├── requirements.txt                --> Dependensi Python antarmuka web
    ├── app.py                          --> Antarmuka Streamlit (Modul 1 s.d. 5)
    ├── gru_pipeline.py                 --> Audit data kotor Excel & inferensi NumPy GRU
    ├── train_gru.py                    --> Pelatihan model GRU (PyTorch) & ekspor artefak
    ├── models/
    │   ├── gru_singkil_weights.npz     --> Bobot terbaik model GRU (Best Epoch = 60)
    │   └── gru_singkil_meta.json       --> Parameter MinMaxScaler, OneHot, fitur, & metrik
    └── data/
        ├── raw/Data Trip Singkil 2025.xlsx
        └── processed/
            ├── hasil_prediksi_gru.csv  --> Hasil evaluasi pada 135 sekuens data uji
            └── training_history.csv    --> Kurva konvergensi MSE Loss (100 epoch)
```

---

## 3. Hasil Audit Data Kotor & Pemetaan Atribut (Excel -> Website -> Skripsi)

Sesuai `gru_pipeline.py`, file mentah `Data Trip Singkil 2025.xlsx` (`Sheet2`, header baris ke-5) diproses menjadi kelompok berikut:

| Tahap / Kelompok Data | Jumlah Baris | Periode | Penanganan Sistem (`gru_pipeline.py`) |
| :--- | :---: | :--- | :--- |
| **Total Baris Non-Kosong** | `1.059` | — | Membuang 2 kolom awal `Unnamed` dan baris kosong menyeluruh. |
| **Baris Non-Trip (Wawancara)** | `10` | — | 5 pasang tanya-jawab keterlambatan di bawah tabel dipisahkan dari deret waktu. |
| **Total Record Trip** | `1.049` | `1 Jan – 31 Des 2025` | `354` hari aktif (rata-rata `2,96` trip/hari, maks `6` trip/hari). |
| **Kelompok 1: Tanpa Jam** | `370` | `1 Jan – 30 Apr 2025` | Kolom `JAM BERANGKAT`/`JAM TIBA` bernilai `NaN`; dianalisis pada Modul 2 (frekuensi armada, 12 rute, skala harian/bulanan). |
| **Kelompok 2: Dengan Jam Valid** | `679` | `1 Mei – 31 Des 2025` | Durasi valid `0,5–30` jam (`0` outlier; rata-rata `9,97 jam`, rentang `2,63–19,08 jam`); dipakai untuk analisis durasi & pemodelan GRU. |

### Rekayasa 28 Fitur Masukan GRU (`train_gru.py`)
1. **Identitas Armada (`KAPAL`, One-Hot, 3 fitur):** `KMP. ACEH HEBAT 1`, `KMP. ACEH HEBAT 3`, `KMP. TELUK SINABANG`.
2. **Identitas Rute (`LINTASAN`, One-Hot, 12 fitur):** Seluruh 12 lintasan pulang-pergi (*Singkil–Pulau Banyak PP, Singkil–Sinabang PP, Sinabang–Calang PP, Labuhan Haji–Sinabang PP, Pulau Banyak–Sinabang PP, Meulaboh–Sinabang PP*).
3. **Fitur Kalender, Siklikal & Gangguan (`NUM_COLS`, 12 fitur ternormalisasi Min-Max `[0, 1]`):** `HARI_MINGGU`, `BULAN_NUM`, `HARI_BULAN`, `IS_WEEKEND`, `JB_H`, `SIN_JAM`, `COS_JAM`, serta 5 indikator biner kolom `KETERANGAN` (`ADA_GANGGUAN`, `CUACA_BURUK`, `INAPORTNET`, `SPB`, `MUATAN`).
4. **Lag Durasi Historis (1 fitur):** Nilai durasi ternormalisasi pada `4` langkah waktu sebelumnya dalam jendela sekuens `seq_len = 5` (dan bernilai `0.0` pada langkah target `t` agar tidak terjadi kebocoran target).

---

## 4. Konfigurasi Model GRU & Hasil Evaluasi Resmi (Subbab 3.6 & 4.3)

1. **Arsitektur & Hyperparameter:**
   * Arsitektur: `Input(28) -> GRU(64) -> Dense(16, ReLU) -> Dense(1)`
   * `sequence_length = 5` (`675` sekuens kronologis total: `459` train + `81` validation = `540` [80%], serta `135` unseen test [20%])
   * `epochs = 100` (`Best Epoch = 60`, `best_val_loss = 0,002831`)
   * `batch_size = 32`, `optimizer = Adam (lr = 0,001)`, `loss = MSE`
   * Normalisasi `MinMaxScaler` pada `X` dan `y` di-`fit` **hanya pada 80% data latih** (*no data leakage*).
2. **Metrik Resmi pada 20% Unseen Test Set (`n = 135`, 9 November – 31 Desember 2025):**
   * **MAE:** `0,7719 jam` (`± 46,3 menit`)
   * **RMSE:** `1,0240 jam`
   * **MAPE:** `9,27%` (Akurasi `90,73%`)
   * **R²:** `0,9572`
3. **Perilaku Keamanan Antarmuka (`app.py`):**
   * Dashboard berada dalam keadaan **kosong** pada Modul 1–4 sebelum pengguna mengunggah file `.xlsx` melalui sidebar.
   * **Modul 5** (*Penjelasan Skripsi, Website & Glosarium*) selalu dapat diakses sebagai panduan akademik dan definisi istilah.
