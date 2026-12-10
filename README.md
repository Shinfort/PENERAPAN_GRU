# Penerapan Model Gated Recurrent Unit (GRU) untuk Prediksi Kedatangan Kapal di Pelabuhan Aceh Singkil

Repositori ini berisi naskah skripsi lengkap (**BAB I – BAB V**), dataset operasional sekunder (`Data Trip Singkil 2025.xlsx`), referensi jurnal PDF, diagram penelitian & grafik evaluasi, serta aplikasi **Web Dashboard Interaktif** berbasis **Python + Streamlit + PyTorch/NumPy**.

---

## 1. Arah Penelitian dan Tujuan Skripsi

### A. Arah Penelitian Skripsi
Penelitian ini diarahkan untuk **mengubah catatan log pelayaran mentah (kotor) pelabuhan menjadi sistem analisis dan prediksi waktu tiba kapal (*Estimated Time of Arrival* / ETA)** secara *end-to-end*, dengan tetap berpegang pada **3 Rumusan Masalah** dan **3 Batasan Masalah**:

1. **Pola & Karakteristik Data Historis (Rumusan Masalah 1):**
   Mengaudit berkas log pelayaran tahun 2025 pada skala **harian dan bulanan** (*Batasan Masalah 3*), memisahkan baris catatan non-perjalanan (wawancara), membagi data trip menjadi kelompok tanpa pencatatan jam (*Januari–April 2025*) dan kelompok dengan pencatatan jam lengkap (*Mei–Desember 2025*), serta menganalisis **3 armada aktif** (*KMP. Aceh Hebat 1, KMP. Aceh Hebat 3, KMP. Teluk Sinabang*), **12 lintasan pelayaran**, pola jam keberangkatan, dan dampak gangguan operasional (*cuaca buruk, Inaportnet, SPB, pemaksimalan muatan*).
2. **Perancangan, Pelatihan, & Penerapan Model GRU (Rumusan Masalah 2):**
   Fokus secara khusus pada arsitektur *Deep Learning* **Gated Recurrent Unit (GRU)** (*Batasan Masalah 2*) tanpa membandingkan dengan metode lain. Model dilatih pada data berurutan (*time series*) dengan pra-pemrosesan multivariat dan normalisasi tanpa kebocoran data (*no data leakage*), lalu diterapkan ke dalam aplikasi web interaktif agar operator dapat melakukan simulasi prediksi ETA serta pelatihan ulang model.
3. **Evaluasi Kinerja Kuantitatif Model (Rumusan Masalah 3):**
   Mengukur akurasi model GRU pada **20% data uji yang belum pernah dilihat model (*unseen test set*)** menggunakan metrik **MAE**, **RMSE**, **MAPE**, serta **R²**.

### B. Tujuan Skripsi
1. Menghasilkan pemetaan pola dan karakteristik perjalanan kapal di Pelabuhan Aceh Singkil secara terstruktur (termasuk pembersihan data Excel kotor menjadi data siap analisis).
2. Menerapkan model **GRU** (`GRU(64) -> Dense(16, ReLU) -> Dense(1)`) beserta *pipeline* praproses yang akurat untuk memprediksi durasi dan jam tiba kapal (`ETA WIB`).
3. Mengetahui tingkat keandalan model GRU secara kuantitatif untuk mendukung perencanaan alokasi dermaga (*berth planning*) dan mengurangi waktu tunggu (*waiting time*) di Pelabuhan Aceh Singkil:
   * **MAE:** `0,7719 jam` (`± 46,3 menit`)
   * **RMSE:** `1,0240 jam`
   * **MAPE:** `9,27%` (*tingkat akurasi `90,73%` — kategori sangat baik*)
   * **Koefisien Determinasi (R²):** `0,9572` (`n = 135` sekuens uji periode 9 November–31 Desember 2025)

---

## 2. Struktur Utama Repositori

```text
e:\Web\Deep Learning GRU\
├── README.md                                 # Dokumentasi utama proyek & panduan website
├── Skripsi_Bab_I_V_Lengkap.docx              # Naskah skripsi lengkap BAB I–V & Daftar Pustaka terverifikasi
├── Proposal_Skripsi_Bab_I_III_Lengkap.docx   # Cadangan proposal BAB I–III
├── Data Trip Singkil 2025.xlsx               # Data mentah sekunder operasional kapal tahun 2025
├── gambar/                                   # Diagram BAB III & 6 grafik evaluasi resolusi tinggi BAB IV
├── referensi/                                # 13 berkas PDF jurnal acuan & reftext.txt
└── web_dashboard/                            # Folder aplikasi web dashboard Streamlit
    ├── .streamlit/config.toml                # Konfigurasi server & paksa tema terang (Putih)
    ├── README.md                             # Dokumentasi folder web_dashboard
    ├── DATA_PLANNING.md                      # Pemetaan teknis variabel skripsi ke sistem web
    ├── app.py                                # Antarmuka utama web (Modul 1–5)
    ├── gru_pipeline.py                       # Pipeline pembersihan Excel kotor & inferensi NumPy GRU
    ├── train_gru.py                          # Skrip pelatihan model GRU (PyTorch) & ekspor metrik
    ├── run.py                                # Peluncur praktis server Streamlit (port 8501)
    ├── jalankan_dashboard.bat                # Launcher klik-ganda Windows
    ├── requirements.txt                      # Daftar pustaka Python antarmuka web
    ├── models/
    │   ├── gru_singkil_weights.npz           # Bobot terlatih model GRU terbaik (Best Epoch = 60)
    │   └── gru_singkil_meta.json             # Parameter scaler, fitur, arsitektur, & metrik evaluasi
    └── data/processed/
        ├── hasil_prediksi_gru.csv            # Hasil prediksi 135 data uji unseen
        └── training_history.csv              # Log loss training vs validation (100 epoch)
```

---

## 3. Cara Membuat Website (Arsitektur & Tahapan Pembangunan)

Website ini dibangun di dalam folder `web_dashboard/` menggunakan kerangka kerja **Streamlit** dengan alur pembuatan sebagai berikut:

1. **Penyiapan Lingkungan & Konfigurasi Tema (`requirements.txt` & `.streamlit/config.toml`)**
   * Menginstal pustaka inti: `streamlit`, `pandas`, `numpy`, `plotly`, `openpyxl`, `scikit-learn` (ditambah `torch` apabila menjalankan skrip pelatihan ulang `train_gru.py`).
   * Mengonfigurasi `.streamlit/config.toml` dengan `[theme] base = "light"` (`backgroundColor = "#FFFFFF"`, `textColor = "#0F172A"`, `primaryColor = "#1E3A8A"`) serta CSS khusus di `app.py` agar latar putih dan teks hitam/biru tua tetap kontras meskipun browser pengguna memakai *dark mode*.

2. **Pembuatan Pipeline Data Kotor (`web_dashboard/gru_pipeline.py`)**
   * Fungsi `detect_sheet_and_header()` otomatis mendeteksi lembar kerja `Sheet2` dan baris header ke-5 pada file `.xlsx`.
   * Fungsi `load_and_audit_dirty_excel()` membuang kolom `Unnamed`, memisahkan **10 baris catatan wawancara (non-trip)**, memisahkan **370 trip tanpa jam (Jan–Apr 2025)** vs **679 trip dengan jam valid (Mei–Des 2025)**, menghitung durasi lintas tengah malam, serta mengekstrak **28 dimensi fitur** (One-Hot armada & 12 lintasan, fitur kalender, siklikal `sin`/`cos` jam berangkat, dan 5 flag gangguan dari kolom `KETERANGAN`).

3. **Pembuatan Modul Pelatihan Model GRU (`web_dashboard/train_gru.py`)**
   * Menerapkan `MinMaxScaler` pada fitur input `X` dan target `y` **hanya pada 80% data latih** (*no data leakage*).
   * Membentuk *sliding window* sepanjang `seq_len = 5`, membagi secara kronologis **80% latih/validasi (`459 + 81`) : 20% uji (`135`)**, lalu melatih arsitektur `GRU(64) -> Dense(16, ReLU) -> Dense(1)` dengan *Adam optimizer* dan *MSE loss*.
   * Menyimpan bobot terbaik ke `models/gru_singkil_weights.npz` dan metadata/scaler ke `models/gru_singkil_meta.json` agar inferensi di web ringan menggunakan `numpy_gru_forward()`.

4. **Pembuatan Antarmuka Web Dashboard 5 Modul (`web_dashboard/app.py`)**
   * Website diatur dalam **keadaan kosong** pada Modul 1–4 sampai pengguna mengunggah file `.xlsx` melalui panel sidebar.
   * Menyediakan **5 Modul Navigasi**:
     * **Modul 1:** Audit Data Kotor & Preprocessing.
     * **Modul 2:** Pola & Karakteristik Data (`RM 1`, skala Harian/Bulanan, 3 armada, 12 lintasan, gangguan).
     * **Modul 3:** Konfigurasi Arsitektur GRU, Pelatihan Ulang dari Excel, & Simulasi Prediksi ETA (`RM 2`).
     * **Modul 4:** Evaluasi Akurasi (`MAE`, `RMSE`, `MAPE`, `R²`), 4 Grafik Plotly, & Ekspor CSV/XLSX (`RM 3`).
     * **Modul 5:** Penjelasan Skripsi, Panduan Website, & Glosarium Kata Singkat.

---

## 4. Cara Menjalankan Website & Melatih Ulang Model

### A. Menjalankan Website Dashboard
1. Buka terminal (**PowerShell** atau **Command Prompt**) dan arahkan ke folder `web_dashboard`:
   ```powershell
   cd "e:\Web\Deep Learning GRU\web_dashboard"
   ```
2. Pastikan pustaka sudah terpasang (cukup dijalankan sekali):
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Jalankan server web dashboard menggunakan **salah satu** cara berikut:
   * **Cara A (Peluncur Python):**
     ```powershell
     python run.py
     ```
   * **Cara B (Klik Ganda):** Klik 2x berkas `jalankan_dashboard.bat` di Windows Explorer.
   * **Cara C (Perintah Streamlit Langsung):**
     ```powershell
     python -m streamlit run app.py --server.port 8501 --server.address localhost
     ```
4. Buka browser dan akses **`http://localhost:8501`**, lalu pada sidebar kiri unggah berkas `Data Trip Singkil 2025.xlsx` untuk mengisi Modul 1–4.

### B. Melatih Ulang Model GRU dari Terminal (Opsional)
Apabila ingin melatih ulang model langsung lewat terminal (memerlukan Python yang terpasang `torch`):
```powershell
cd "e:\Web\Deep Learning GRU\web_dashboard"
python train_gru.py --excel "..\Data Trip Singkil 2025.xlsx" --hidden 64 --epochs 100 --batch 32
```

---

## 5. Cara Mematikan Website

1. **Jika dijalankan melalui Terminal / `jalankan_dashboard.bat`:**
   * Klik jendela terminal tempat Streamlit berjalan, lalu tekan **`Ctrl + C`**.
   * Jika muncul konfirmasi `Terminate batch job (Y/N)?`, ketik **`Y`** lalu tekan **`Enter`**, kemudian tutup tab browser.
2. **Jika proses masih berjalan di latar belakang pada port `8501` (PowerShell):**
   ```powershell
   Get-NetTCPConnection -LocalPort 8501 -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
   ```
3. **Jika dijalankan melalui Asisten AI:**
   Cukup kirim perintah teks **"matikan streamlit"** atau **"matikan website"**.

---

## 6. Glosarium Singkatan & Istilah Website

| Istilah / Singkatan | Kepanjangan / Arti | Penjelasan Singkat |
| :--- | :--- | :--- |
| **GRU** | *Gated Recurrent Unit* | Arsitektur *Deep Learning* berulang untuk data urutan waktu (*Update Gate* & *Reset Gate*). |
| **ETA** | *Estimated Time of Arrival* | Perkiraan waktu tiba kapal di pelabuhan tujuan (dalam **WIB / UTC+7**). |
| **RM 1 / 2 / 3** | Rumusan Masalah 1, 2, dan 3 | Pemetaan modul website langsung ke tiga rumusan masalah Bab I skripsi. |
| **MAE** | *Mean Absolute Error* | Rata-rata selisih absolut prediksi terhadap durasi aktual (jam/menit). |
| **RMSE** | *Root Mean Squared Error* | Akar rata-rata kuadrat galat (lebih peka terhadap penyimpangan besar). |
| **MAPE** | *Mean Absolute Percentage Error* | Rata-rata persentase error terhadap durasi aktual (`< 10%` = sangat akurat). |
| **MSE / R²** | *Mean Squared Error* / Koefisien Determinasi | Fungsi kerugian saat pelatihan (`MSE`) dan kesesuaian variasi model (`R²`). |
| **KMP** | Kapal Motor Penyeberangan | Armada feri aktif (`KMP. Aceh Hebat 1`, `KMP. Aceh Hebat 3`, `KMP. Teluk Sinabang`). |
| **SPB & Inaportnet** | Surat Persetujuan Berlayar & sistem kepelabuhanan | Faktor operasional administrasi pelayaran yang tercatat pada kolom `KETERANGAN`. |
| **Min-Max Scaling & One-Hot** | Normalisasi `[0, 1]` & Pengkodean Biner `0/1` | Teknik penyiapan `28` fitur input model tanpa kebocoran data (*no data leakage*). |
| **Non-Trip / NaN / Outlier** | Catatan wawancara / Sel kosong / Nilai pencilan | Kategori data kotor Excel yang disaring otomatis oleh `gru_pipeline.py`. |

---

## 7. Troubleshooting Singkat

* **Tampilan browser masih terlihat gelap (*cached dark mode*):** Tekan **`Ctrl + F5`** (*hard refresh*) pada browser saat membuka `http://localhost:8501`.
* **Perintah `streamlit` tidak dikenali di PowerShell:** Selalu gunakan awalan `python -m streamlit run app.py` atau jalankan `python run.py`.
* **Port `8501` gagal karena masih dipakai:** Jalankan perintah pematian port `8501` pada Bagian 5 sebelum menyalakan ulang server.
