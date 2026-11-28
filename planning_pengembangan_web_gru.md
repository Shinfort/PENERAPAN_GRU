# Rencana Pengembangan Aplikasi Web Analisis & Prediksi Kedatangan Kapal
**Sistem Informasi & Prediksi Kedatangan Kapal Pelabuhan Aceh Singkil Berbasis Gated Recurrent Unit (GRU)**  
*Dokumen Rencana Kerja Teknis & Implementasi Terintegrasi dengan Proposal Skripsi Bab I – III*

---

## 1. Ringkasan Eksekutif & Tujuan Proyek

Proyek ini bertujuan untuk mengimplementasikan hasil penelitian skripsi berjudul **"Penerapan Model Gated Recurrent Unit (GRU) untuk Prediksi Kedatangan Kapal di Pelabuhan Aceh Singkil"** ke dalam sebuah artefak perangkat lunak berbasis web yang interaktif, fungsional, dan aplikatif bagi pengelola pelabuhan (KSOP / operator kapal).

### Sasaran Utama Sistem:
1. **Visualisasi Data Historis (Menjawab Rumusan Masalah 1.2 butir 1):** Menggambarkan pola operasional, distribusi lintasan, dan karakteristik waktu tempuh kapal di Pelabuhan Aceh Singkil.
2. **Simulasi Prediksi Interaktif (Menjawab Rumusan Masalah 1.2 butir 2):** Menyediakan antarmuka input bagi staf operasional pelabuhan untuk memprediksi durasi dan estimasi waktu kedatangan kapal (*Estimated Time of Arrival* / ETA) menggunakan model deep learning GRU.
3. **Transparansi Evaluasi Model (Menjawab Rumusan Masalah 1.2 butir 3):** Menyajikan metrik akurasi ilmiah (MAE, RMSE, MAPE) serta kurva konvergensi *loss function* (MSE) sesuai Subbab 3.7 skripsi.
4. **Dukungan Pengambilan Keputusan (Menjawab Manfaat Penelitian 1.5):** Membantu mitigasi waktu tunggu (*waiting time*) dan penumpukan kapal di dermaga melalui ekspor data laporan operasional.

---

## 2. Arsitektur Sistem & Alur Aliran Data (*Data Pipeline*)

### 2.1 Diagram Arsitektur Aplikasi Web
Aplikasi dirancang dengan arsitektur modular berlapis (*three-tier architecture*) yang memisahkan antara presentasi antarmuka, logika bisnis/mesin inferensi, dan penyimpanan data.

```mermaid
flowchart TD
    subgraph ClientLayer ["Client / Presentation Layer (Browser)"]
        UI_Dash["Dashboard Statistik & Tren"]
        UI_Pred["Form Simulasi Prediksi Kedatangan"]
        UI_Eval["Panel Metrik Akurasi & Grafik Loss"]
        UI_Table["Tabel Riwayat Trip & Ekspor Data"]
    end

    subgraph ServerLayer ["Application & Inference Layer (Python Web Server)"]
        Router["HTTP Router / API Endpoints"]
        Controller["Data & Prediction Controller"]
        Preprocessor["Module Preprocessing (Min-Max Scaling, Time Encoding)"]
        GRU_Engine["Keras / PyTorch GRU Inference Engine"]
    end

    subgraph DataLayer ["Data & Model Storage Layer"]
        ModelWeights[("Model Weights: best_model.keras")]
        HistoryData[("Dataset Trip Singkil 2025.xlsx")]
        CacheData[("Summary: analisis_data_kapal.json")]
        ResultLogs[("Logs: hasil_prediksi_gru.csv")]
    end

    ClientLayer <-->|HTTP / JSON Requests| Router
    Router --> Controller
    Controller --> Preprocessor
    Preprocessor --> GRU_Engine
    GRU_Engine --> ModelWeights
    Controller --> HistoryData
    Controller --> CacheData
    Controller --> ResultLogs
```

### 2.2 Diagram Alur Prediksi Waktu Kedatangan (Inference Flow)

```mermaid
sequenceDiagram
    autonumber
    actor User as Petugas Pelabuhan
    participant WebUI as Antarmuka Web
    participant Server as Backend API
    participant Model as Engine GRU (.keras)
    participant Storage as Log Hasil

    User->>WebUI: Pilih Kapal, Rute, & Jam Keberangkatan
    WebUI->>Server: Kirim Parameter Input (JSON)
    Server->>Server: Lakukan Encoding Kategori & Scaling (MinMaxScaler)
    Server->>Model: Masukkan Input Sequence ke Model GRU
    Model-->>Server: Output Prediksi Durasi (Jam Desimal)
    Server->>Server: Konversi ke Format Waktu Tiba (WIB) & Estimasi Jam Sandar
    Server->>Storage: Rekam Data Prediksi ke Log Riwayat
    Server-->>WebUI: Kembalikan Respons Hasil Prediksi & Selisih Waktu
    WebUI-->>User: Tampilkan Kartu ETA & Estimasi Durasi Interaktif
```

---

## 3. Matriks Pilihan Teknologi (*Tech Stack Decision Matrix*)

Terdapat dua pendekatan teknologi yang dapat dipilih sesuai dengan prioritas kebutuhan:

| Komponen | Pilihan A: Streamlit *(Sangat Direkomendasikan untuk Demo Skripsi)* | Pilihan B: Flask / FastAPI + Bootstrap 5 *(Standar Web Portal Mandiri)* |
| :--- | :--- | :--- |
| **Kelebihan Utama** | • Pengembangan super cepat (1–2 hari kerja).<br>• Tidak perlu coding HTML/CSS/JS manual.<br>• Native integrasi dengan Pandas, Keras, dan Plotly.<br>• Tampilan dashboard data science bawaan sangat elegan. | • Arsitektur API terpisah (RESTful).<br>• Bebas kustomisasi tampilan CSS dan struktur halaman.<br>• Kontrol penuh atas tata letak layout dan navigasi multi-halaman. |
| **Kekurangan** | Kurang fleksibel jika ingin tata letak DOM yang rumit dan autentikasi multi-role. | Membutuhkan waktu pengembangan lebih lama karena harus membuat frontend HTML/JS terpisah. |
| **Rekomendasi Penggunaan** | **Sangat ideal untuk demonstrasi saat Sidang Proposal (Sempro) dan Ujian Meja Hijau Skripsi.** | Cocok jika ingin di-*deploy* resmi sebagai sistem internal instansi KSOP dalam jangka panjang. |

---

## 4. Rincian Fitur & Modul Aplikasi (Spesifikasi Fungsional)

### Modul 1: Dashboard Analisis Pola Kedatangan Kapal (Home / Overview)
* **Kartu Ringkasan (Summary Cards):**
  - Total Trip Tercatat: 1.049 trip pelayaran.
  - Total Trip Lengkap: 679 catatan valid.
  - Jumlah Kapal Beroperasi: 3 armada (KMP. Aceh Hebat 1, KMP. Aceh Hebat 3, KMP. Teluk Sinabang).
  - Jumlah Lintasan Aktif: 6 rute (Singkil–P. Banyak, Sinabang–Calang, Singkil–Sinabang, dst.).
* **Visualisasi Grafik:**
  - *Bar Chart:* Frekuensi trip per lintasan dan per armada kapal.
  - *Boxplot / Range Chart:* Sebaran durasi perjalanan aktual (durasi minimum, rata-rata, maksimum per lintasan).
  - *Time Heatmap / Daily Line:* Pola kedatangan kapal berdasarkan hari dan bulan sepanjang tahun 2025.

### Modul 2: Form Simulasi & Prediksi Waktu Kedatangan (Prediksi GRU)
* **Input Interaktif:**
  - Pilihan Nama Kapal (*Dropdown*: KMP. Aceh Hebat 1, KMP. Aceh Hebat 3, KMP. Teluk Sinabang).
  - Pilihan Lintasan (*Dropdown* yang otomatis tersaring sesuai rute yang dilayani kapal terpilih).
  - Tanggal Keberangkatan (*Date Picker*).
  - Jam Keberangkatan (*Time Picker*, misal: 18:30 WIB).
* **Kalkulasi & Output Prediksi:**
  - **Estimasi Durasi:** Nilai prediksi waktu tempuh (contoh: 15 jam 20 menit).
  - **Estimated Time of Arrival (ETA):** Waktu tiba perkiraan (contoh: Besok pukul 09:50 WIB).
  - **Indikator Keandalan:** Menampilkan batas toleransi variasi waktu berdasarkan metrik MAE.

### Modul 3: Panel Evaluasi & Validasi Kinerja Model (Model Performance)
* **Tampilan Metrik Ilmiah (Sesuai Subbab 3.7 Skripsi):**
  - Nilai **MAE** (Mean Absolute Error): Mengukur simpangan galat rata-rata absolut dalam jam.
  - Nilai **RMSE** (Root Mean Squared Error): Mengukur deviasi standar dari galat prediksi.
  - Nilai **MAPE** (Mean Absolute Percentage Error): Tingkat persentase presisi akurasi model.
* **Grafik Kinerja:**
  - Kurva *Loss Function* (MSE) selama 100 Epochs (Training Loss vs Validation Loss) untuk membuktikan model konvergen dan tidak *overfitting*.
  - Scatter plot & Garis Tren: Perbandingan durasi aktual vs durasi prediksi pada data uji (20% data testing).

### Modul 4: Data Trip & Ekspor Laporan Operasional
* Tabel interaktif yang memuat seluruh riwayat data trip kapal beserta hasil komparasi prediksi (`hasil_prediksi_gru.csv`).
* Fitur filter kolom, pencarian nama kapal/lintasan, dan pengurutan tanggal.
* Tombol **"Download Laporan Operasional (Excel / CSV)"** dan **"Cetak Ringkasan PDF"**.

---

## 5. Rencana Tahapan Eksekusi (*Roadmap Sprints*)

```mermaid
gantt
    title Roadmap Pengembangan Web Analisis & Prediksi Kapal GRU
    dateFormat  YYYY-MM-DD
    section Fase 1: Persiapan
    Strukturisasi Folder & Environment      :a1, 2026-11-28, 1d
    Pembersihan Data & Serialisasi Scaler   :a2, after a1, 1d
    section Fase 2: Backend & Engine
    Fungsi Pipeline Preprocessing           :b1, after a2, 1d
    Integrasi Model GRU (.keras)            :b2, after b1, 1d
    section Fase 3: Frontend & Visualisasi
    Pembangunan Dashboard Statistik         :c1, after b2, 2d
    Form Simulasi Prediksi Interaktif       :c2, after c1, 1d
    Panel Evaluasi Metrik & Grafik Loss     :c3, after c2, 1d
    section Fase 4: Pengujian & Finalisasi
    Validasi Hasil Prediksi vs Excel        :d1, after c3, 1d
    Uji Responsivitas & Ekspor Dokumen      :d2, after d1, 1d
    Penyusunan Dokumentasi Presentasi       :d3, after d2, 1d
```

### Rincian Tiap Fase Kerja:

#### Fase 1: Penyiapan Lingkungan & Aset Data (Hari 1)
- [ ] Menyiapkan *virtual environment* Python yang stabil dengan pustaka yang kompatibel: `streamlit` / `flask`, `tensorflow`, `pandas`, `numpy`, `scikit-learn`, `plotly`.
- [ ] Memastikan file `best_model.keras`, `Data Trip Singkil 2025.xlsx`, `analisis_data_kapal.json`, dan `hasil_prediksi_gru.csv` terindeks dengan benar.
- [ ] Mengekstrak dan menyimpan objek *MinMaxScaler* serta label *encoder* agar proses transformasi data input di web persis sama dengan proses pelatihan model.

#### Fase 2: Logika Backend & Mesin Inferensi GRU (Hari 2)
- [ ] Membangun skrip pemanggil model (`model_loader.py`) yang me-*load* `best_model.keras` ke dalam memori aplikasi secara efisien.
- [ ] Membuat fungsi kalkulasi waktu: mengonversi jam keberangkatan + durasi prediksi menjadi tanggal & jam tiba (ETA).
- [ ] Menguji inferensi model secara mandiri (*standalone test*) untuk memastikan hasil estimasi numerik sesuai ekspektasi.

#### Fase 3: Pengembangan Tampilan Web & Visualisasi (Hari 3–4)
- [ ] Menyusun tata letak *layout* (Sidebar navigasi, Area Utama Dashboard).
- [ ] Mengintegrasikan visualisasi grafik interaktif menggunakan **Plotly**:
  - Grafik batang frekuensi trip per lintasan.
  - Grafik kurva training loss vs validation loss.
  - Grafik scatter plot aktual vs prediksi.
- [ ] Mengembangkan form input simulasi prediksi yang dilengkapi validasi form (mencegah salah input jam).
- [ ] Menambahkan tabel data trip dengan fitur pencarian dan tombol unduh file CSV/Excel.

#### Fase 4: Validasi Ilmiah & Pengujian Sistem (Hari 5)
- [ ] Memvalidasi metrik evaluasi yang tampil di web (MAE, RMSE, MAPE) agar persis sama dengan angka yang tertulis di Bab IV naskah skripsi.
- [ ] Menguji skenario ekstrem (*edge cases*), misalnya input jam pelayaran malam hari yang melintasi tengah malam (pergantian hari).
- [ ] Memastikan kecepatan waktu respons aplikasi di bawah 1–2 detik saat tombol prediksi ditekan.

#### Fase 5: Dokumentasi & Panduan Sidang (Hari 6)
- [ ] Membuat file panduan instalasi dan cara menjalankan aplikasi (`README.md`).
- [ ] Menyiapkan tangkapan layar (*screenshots*) antarmuka aplikasi untuk dimasukkan ke dalam slide presentasi PPT sempro/sidang skripsi.

---

## 6. Manajemen Risiko & Mitigasi Teknis

| Risiko Teknis | Dampak | Strategi Mitigasi |
| :--- | :--- | :--- |
| **Waktu Pemuatan Model Lambat** (*Keras Model Loading Latency*) | Pengguna menunggu lama saat membuka halaman web pertama kali. | Gunakan mekanisme *caching* bawaan (`@st.cache_resource` pada Streamlit atau *singleton pattern* pada Flask) sehingga model hanya dimuat satu kali saat server start. |
| **Perbedaan Format Input Waktu** | Kesalahan prediksi akibat perbedaan format jam (misal format string "18:30" vs desimal 18.5). | Bangun modul pembantu (*helper function*) yang secara ketat menstandarkan seluruh format waktu ke desimal jam sebelum masuk ke layer GRU. |
| **Dependensi Versi TensorFlow** | Model `.keras` gagal dimuat jika versi TensorFlow di server berbeda. | Kunci versi TensorFlow dan Keras pada file `requirements.txt` sesuai dengan versi saat model dilatih. |
| **Data Trip Tidak Lengkap (Missing Values)** | Nilai prediksi menjadi anomali atau menghasilkan galat *NaN*. | Terapkan aturan *fallback* berbasis rata-rata historis rute (dari `analisis_data_kapal.json`) jika data historis sekuensial tidak mencukupi. |

---

## 7. Rekomendasi Langkah Selanjutnya

Untuk memulai eksekusi proyek ini, keputusan pertama yang perlu diambil adalah:
> **Memilih fondasi aplikasi:** Apakah Anda ingin langsung memulai dengan **Streamlit** (solusi tercepat, 1 file python, tampilan data science interaktif modern) atau dengan **Flask + Bootstrap 5** (struktur web penuh dengan file HTML/CSS terpisah)?
