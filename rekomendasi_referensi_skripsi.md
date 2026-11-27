# Laporan Analisis & Rekomendasi Pembaruan Referensi Skripsi (Bab I – III)
**Judul Skripsi:** *Penerapan Model Gated Recurrent Unit (GRU) untuk Prediksi Kedatangan Kapal di Pelabuhan Aceh Singkil*  
**Penyusun:** Bayu Amin Santoso (NIM: 2209020164)  
**Program Studi:** Teknologi Informasi, Universitas Muhammadiyah Sumatera Utara (2026)  

---

## 1. Ringkasan Eksekutif Temuan

Berdasarkan pembacaan mendalam dan pemindaian otomatis terhadap seluruh naskah proposal skripsi (Bab I Pendahuluan, Bab II Landasan Teori, Bab III Metodologi Penelitian, dan Daftar Pustaka), ditemukan **4 (empat) referensi yang terbit di bawah tahun 2020**. Seluruh referensi tersebut muncul pada **Bab I (Latar Belakang, Halaman 4–5)** serta tercantum dalam **Daftar Pustaka (Halaman 26–27)**.

Adapun pada Bab II dan Bab III, seluruh sitasi telah menggunakan rujukan tahun 2021 hingga 2025. 

Keempat referensi di bawah tahun 2020 tersebut adalah:
1. **Cho et al. (2014)** – Rujukan konsep dasar arsitektur GRU (dua *gate*: *update* dan *reset*).
2. **Chung et al. (2014)** – Rujukan studi empiris komparasi performa dan efisiensi waktu komputasi GRU vs LSTM.
3. **Zhao et al. (2017)** – Rujukan penerapan deep learning pada peramalan lalu lintas/transportasi nonlinier vs ARIMA.
4. **Fu et al. (2016)** – Rujukan perbandingan performa LSTM & GRU terhadap metode konvensional pada lalu lintas.

---

## 2. Analisis Rinci Referensi < 2020 & Konteks Penggunaannya

### Referensi 1: Cho et al. (2014)
* **Kutipan dalam Teks (Bab I, Halaman 4):**
  > *"Cho et al. (2014) menjelaskan bahwa GRU memiliki struktur yang lebih sederhana karena hanya menggunakan dua gate (update dan reset), sehingga jumlah parameter lebih sedikit dan proses pelatihan menjadi lebih cepat. Hal ini membuat GRU lebih efisien ketika digunakan pada data runtun waktu yang bersifat dinamis."*
* **Entri pada Daftar Pustaka:**
  > Cho, K., Van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 1724–1734.
* **Fungsi Akademik:** Sebagai landasan teori arsitektur gerbang ganda GRU (*update gate* dan *reset gate*) yang membedakannya dengan LSTM (3 gerbang) serta menjelaskan efisiensi parameternya.

---

### Referensi 2: Chung et al. (2014)
* **Kutipan dalam Teks (Bab I, Halaman 4):**
  > *"Penelitian Chung et al. (2014) menunjukkan bahwa GRU mampu mencapai performa yang sebanding dengan LSTM, bahkan pada beberapa kasus time series memberikan hasil yang sedikit lebih baik dengan waktu komputasi yang lebih singkat. Perbedaan akurasi antara GRU dan LSTM umumnya berada pada rentang 0–5%, sementara penghematan waktu pelatihan mencapai 20–30%."*
* **Entri pada Daftar Pustaka:**
  > Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014). Empirical evaluation of gated recurrent neural networks on sequence modeling. *arXiv preprint arXiv:1412.3555*.
* **Fungsi Akademik:** Memberikan justifikasi kuantitatif komparatif bahwa GRU memiliki efisiensi waktu komputasi 20–30% lebih cepat dengan akurasi sebanding dengan LSTM pada pemodelan sekuensial.

---

### Referensi 3: Zhao et al. (2017)
* **Kutipan dalam Teks (Bab I, Halaman 4–5):**
  > *"Dalam konteks prediksi transportasi dan lalu lintas (yang karakteristik datanya mirip dengan kedatangan kapal), penelitian Zhao et al. (2017) serta Fu et al. (2016) menyatakan bahwa model berbasis GRU mampu meningkatkan akurasi prediksi 10–25% dibanding metode konvensional seperti ARIMA, terutama ketika data bersifat nonlinier dan memiliki pola musiman."*
* **Entri pada Daftar Pustaka:**
  > Zhao, Z., Chen, W., Wu, X., Chen, P. C., & Liu, J. (2017). LSTM network: A deep learning approach for short-term traffic forecast. *IET Intelligent Transport Systems*, 11(2), 68–75.
* **Fungsi Akademik:** Menjustifikasi penerapan model *recurrent neural network* pada domain transportasi/lalu lintas nonlinier berfluktuasi dibandingkan metode konvensional (seperti ARIMA).

---

### Referensi 4: Fu et al. (2016)
* **Kutipan dalam Teks (Bab I, Halaman 4–5):**
  > *"... serta Fu et al. (2016) menyatakan bahwa model berbasis GRU mampu meningkatkan akurasi prediksi 10–25% dibanding metode konvensional seperti ARIMA, terutama ketika data bersifat nonlinier dan memiliki pola musiman."*
* **Entri pada Daftar Pustaka:**
  > Fu, R., Zhang, Z., & Li, L. (2016). Using LSTM and GRU neural network methods for traffic flow prediction. *2016 31st Youth Academic Annual Conference of Chinese Association of Automation (YAC)*, 324–328.
* **Fungsi Akademik:** Mendukung klaim peningkatan performa prediksi GRU terhadap metode konvensional dalam konteks transportasi/pergerakan mobilitas.

---

## 3. Rekomendasi Referensi Pengganti Faktual (2020–2025)

Semua referensi pengganti di bawah ini merupakan **karya ilmiah faktual**, terindeks internasional (Scopus, IEEE Xplore, MDPI, Springer) maupun nasional (SINTA), yang dapat diverifikasi langsung melalui tautan DOI/URL resmi.

### 1. Pengganti Cho et al. (2014)
* **Rujukan Pengganti Utama (Internasional - Q1/Scopus):**
  * **Penulis:** Ibomoiye Domor Mienye, Theo G. Swart, & George Obaido
  * **Tahun:** 2024
  * **Judul:** *Recurrent Neural Networks: A Comprehensive Review of Architectures, Variants, and Applications*
  * **Jurnal:** *Information* (MDPI), Vol. 15, No. 9, Artikel 517
  * **DOI:** [10.3390/info15090517](https://doi.org/10.3390/info15090517)
  * **Relevansi Kontekstual:** Artikel *review* mutakhir yang membedah arsitektur GRU secara matematis dan konseptual, menerangkan penyederhanaan gerbang menjadi hanya *update gate* dan *reset gate*, pengurangan parameter bobot, dan efisiensi waktu komputasi.
* **Rujukan Alternatif (Nasional - SINTA):**
  * **Penulis:** Arwansyah, Suryani, Hasyrif S.Y., Usman, Ahyuna, & Samsu Alam
  * **Tahun:** 2024
  * **Judul:** *Time Series Forecasting Menggunakan Deep Gated Recurrent Units*
  * **Jurnal:** *Digital Transformation Technology (Digitech)*, Vol. 4, No. 1, hlm. 350–357
  * **DOI:** [10.47709/digitech.v4i1.4116](https://doi.org/10.47709/digitech.v4i1.4116)

---

### 2. Pengganti Chung et al. (2014)
* **Rujukan Pengganti Utama (Internasional - Springer Nature):**
  * **Penulis:** Seng Hansun, Arya Wicaksana, & Abdul Q. M. Khaliq
  * **Tahun:** 2022
  * **Judul:** *Multivariate cryptocurrency prediction: comparative analysis of three recurrent neural networks approaches*
  * **Jurnal:** *Journal of Big Data* (Springer), Vol. 9, Artikel 50
  * **DOI:** [10.1186/s40537-022-00601-7](https://doi.org/10.1186/s40537-022-00601-7)
  * **Relevansi Kontekstual:** Menyajikan pengujian empiris kuantitatif antara LSTM, BiLSTM, dan GRU pada data *time series*. Membuktikan bahwa GRU memiliki kecepatan komputasi dan konvergensi yang jauh lebih efisien dengan tingkat akurasi prediksi yang setara.
* **Rujukan Alternatif (Domain Kelautan / Pelabuhan - SINTA 2):**
  * **Penulis:** Cornelius Stephanus Alfredo & Didit Adytia
  * **Tahun:** 2022
  * **Judul:** *Time Series Forecasting of Significant Wave Height using GRU, CNN-GRU, and LSTM*
  * **Jurnal:** *Jurnal RESTI (Rekayasa Sistem dan Teknologi Informasi)*, Vol. 6, No. 5, hlm. 776–781
  * **DOI:** [10.29207/resti.v6i5.4160](https://doi.org/10.29207/resti.v6i5.4160)
  * **Relevansi Kontekstual:** Studi kasus langsung di area perairan pelabuhan (Pelabuhan Ratu) yang membandingkan performa GRU dan LSTM pada pemodelan deret waktu kondisi oseanografi/maritim.

---

### 3. Pengganti Zhao et al. (2017)
* **Rujukan Pengganti Utama (Transportasi / Kecepatan & Lalu Lintas - MDPI):**
  * **Penulis:** Myeong-Hun Jeong, Tae-Young Lee, Seung-Bum Jeon, & Myeong Youm
  * **Tahun:** 2021
  * **Judul:** *Highway Speed Prediction Using Gated Recurrent Unit Neural Networks*
  * **Jurnal:** *Applied Sciences*, Vol. 11, No. 7, Artikel 3059
  * **DOI:** [10.3390/app11073059](https://doi.org/10.3390/app11073059)
  * **Relevansi Kontekstual:** Membuktikan keunggulan GRU dalam memprediksi dinamika lalu lintas dan transportasi nonlinier dibandingkan model statistik konvensional, menghasilkan akurasi yang lebih konsisten pada data musiman dan dinamis.
* **Rujukan Alternatif (Perbandingan Langsung Deep Learning vs ARIMA):**
  * **Penulis:** Vedaste Ndungutse Katambire, Richard Musabe, Aloys Uwitonze, & Didacienne Mukanyiligira
  * **Tahun:** 2023
  * **Judul:** *Forecasting the Traffic Flow by Using ARIMA and LSTM Models: Case of Muhima Junction*
  * **Jurnal:** *Forecasting*, Vol. 5, No. 4, hlm. 585–597
  * **DOI:** [10.3390/forecast5040034](https://doi.org/10.3390/forecast5040034)

---

### 4. Pengganti Fu et al. (2016)
* **Rujukan Pengganti Utama (Sangat Spesifik: Kedatangan Kapal / Vessel ETA Menggunakan GRU - IEEE):**
  * **Penulis:** Abdullah All Noman, Aaron Heuermann, Stefan A. Wiesner, & Klaus-Dieter Thoben
  * **Tahun:** 2021
  * **Judul:** *Towards Data-Driven GRU based ETA Prediction Approach for Vessels on both Inland Natural and Artificial Waterways*
  * **Prosiding:** *2021 IEEE International Intelligent Transportation Systems Conference (ITSC)*, hlm. 2990–2996
  * **DOI:** [10.1109/ITSC48978.2021.9564883](https://doi.org/10.1109/ITSC48978.2021.9564883)
  * **Relevansi Kontekstual:** **Sangat relevan dan presisi tinggi** dengan topik skripsi ini. Riset ini memodelkan *Estimated Time of Arrival* (ETA) kedatangan kapal di alur pelayaran menggunakan data historis runtun waktu dengan model GRU, serta membuktikan keunggulannya dibanding model peramalan tradisional.
* **Rujukan Alternatif (Transportasi Maritim / Jurnal Elsevier):**
  * **Penulis:** Kikun Park, Sung-Hyun Sim, & Hyun-Jung Bae
  * **Tahun:** 2021
  * **Judul:** *Vessel estimated time of arrival prediction system based on a path-finding algorithm*
  * **Jurnal:** *Maritime Transport Research*, Vol. 2, Artikel 100012
  * **DOI:** [10.1016/j.martra.2021.100012](https://doi.org/10.1016/j.martra.2021.100012)

---

## 4. Matriks & Tabel Pemetaan Referensi

Berikut adalah tabel komparasi lengkap antara referensi lama (< 2020) dan referensi pengganti faktual (2020–2025):

| No | Referensi Lama (< 2020) | Letak Sitasi (Naskah) | Topik / Fokus Argumen | Rekomendasi Referensi Pengganti (2020–2025) | Jenis Publikasi & Indeks | Nilai Tambah bagi Naskah Skripsi |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **Cho et al. (2014)**<br>*Learning phrase representations using RNN encoder–decoder...* | Bab I, Subbab 1.1, Hal. 4 (Paragraf 4) | Struktur dasar arsitektur GRU yang ringkas (2 gerbang: *reset* & *update*) dan minim parameter. | **Mienye, I. D., Swart, T. G., & Obaido, G. (2024).** Recurrent neural networks: A comprehensive review of architectures, variants, and applications. *Information*, 15(9), 517.<br>**DOI:** 10.3390/info15090517 | Jurnal Internasional Terindeks Scopus (MDPI) | Memberikan sitasi terkini (2024) mengenai formulasi matematis gerbang GRU dan efisiensi parameternya. |
| **2** | **Chung et al. (2014)**<br>*Empirical evaluation of gated recurrent neural networks...* | Bab I, Subbab 1.1, Hal. 4 (Paragraf 5) | Komparasi empiris performa & efisiensi waktu komputasi (waktu latih 20–30% lebih cepat dibanding LSTM). | **Hansun, S., Wicaksana, A., & Khaliq, A. Q. M. (2022).** Multivariate cryptocurrency prediction: comparative analysis of three recurrent neural networks approaches. *Journal of Big Data*, 9(1), 50.<br>**DOI:** 10.1186/s40537-022-00601-7 | Jurnal Internasional Bereputasi Q1 (Springer Nature) | Memberikan bukti empiris mutakhir mengenai penghematan waktu pelatihan GRU dibanding LSTM pada data sekuensial. |
| **3** | **Zhao et al. (2017)**<br>*LSTM network: A deep learning approach for short-term traffic...* | Bab I, Subbab 1.1, Hal. 4–5 (Paragraf 6) | Keunggulan deep learning (peningkatan akurasi 10–25%) dibanding metode klasik ARIMA pada data transportasi/lalu lintas nonlinier. | **Jeong, M.-H., Lee, T.-Y., Jeon, S.-B., & Youm, M. (2021).** Highway speed prediction using gated recurrent unit neural networks. *Applied Sciences*, 11(7), 3059.<br>**DOI:** 10.3390/app11073059 | Jurnal Internasional Terindeks Scopus (MDPI) | Memperkuat argumen bahwa GRU lebih unggul dibanding metode tradisional pada dinamika fluktuasi transportasi. |
| **4** | **Fu et al. (2016)**<br>*Using LSTM and GRU neural network methods for traffic flow...* | Bab I, Subbab 1.1, Hal. 4–5 (Paragraf 6) | Penerapan GRU pada prediksi lalu lintas/mobilitas dan perbandingannya dengan metode time series konvensional. | **Noman, A. A., Heuermann, A., Wiesner, S. A., & Thoben, K.-D. (2021).** Towards data-driven GRU based ETA prediction approach for vessels on both inland natural and artificial waterways. *2021 IEEE ITSC*, 2990–2996.<br>**DOI:** 10.1109/ITSC48978.2021.9564883 | Prosiding Konferensi Internasional Bereputasi (IEEE) | **Sangat spesifik:** Membahas prediksi kedatangan kapal (*vessel ETA*) langsung menggunakan model GRU, selaras dengan skripsi di Pelabuhan Aceh Singkil. |

---

## 5. Rencana Tindakan (Action Plan) Revisi Naskah

Untuk memperbarui naskah secara rapi dan konsisten, ikuti 3 langkah kerja terencana berikut:

### Langkah 1: Revisi Redaksional Narasi Sitasi pada Bab I (Halaman 4–5)

* **Paragraf Semula (Hal. 4):**
  > *"GRU juga dipilih karena lebih sederhana dan efisien dibandingkan model deep learning lain seperti LSTM. Berdasarkan berbagai penelitian, GRU terbukti 20–30% lebih efisien secara komputasi dibanding LSTM, dengan tingkat akurasi yang relatif setara. Cho et al. (2014) menjelaskan bahwa GRU memiliki struktur yang lebih sederhana karena hanya menggunakan dua gate (update dan reset), sehingga jumlah parameter lebih sedikit dan proses pelatihan menjadi lebih cepat. Hal ini membuat GRU lebih efisien ketika digunakan pada data runtun waktu yang bersifat dinamis."*
* **Rekomendasi Redaksi Baru:**
  > *"GRU juga dipilih karena lebih sederhana dan efisien dibandingkan model deep learning lain seperti LSTM. Berdasarkan berbagai penelitian, GRU terbukti lebih efisien secara komputasi dibanding LSTM dengan tingkat akurasi yang relatif setara. **Mienye et al. (2024)** menjelaskan bahwa GRU memiliki arsitektur yang lebih ramping karena hanya memanfaatkan dua gerbang utama (update gate dan reset gate) tanpa pemisahan cell state, sehingga jumlah parameter tereduksi secara signifikan dan proses konvergensi model menjadi lebih cepat. Efisiensi ini menjadikan GRU sangat adaptif ketika diimplementasikan pada data runtun waktu yang bersifat dinamis."*

---

* **Paragraf Semula (Hal. 4):**
  > *"Penelitian Chung et al. (2014) menunjukkan bahwa GRU mampu mencapai performa yang sebanding dengan LSTM, bahkan pada beberapa kasus time series memberikan hasil yang sedikit lebih baik dengan waktu komputasi yang lebih singkat. Perbedaan akurasi antara GRU dan LSTM umumnya berada pada rentang 0–5%, sementara penghematan waktu pelatihan mencapai 20–30%."*
* **Rekomendasi Redaksi Baru:**
  > *"Studi komparatif oleh **Hansun et al. (2022)** menunjukkan bahwa GRU mampu mencapai performa estimasi yang setara dengan LSTM pada pemodelan sekuensial multivariat, namun dengan waktu eksekusi dan konsumsi memori komputasi yang jauh lebih hemat. Karakteristik ini membuat GRU mampu meminimalkan risiko overfitting dan mempercepat iterasi pelatihan data deret waktu."*

---

* **Paragraf Semula (Hal. 4–5):**
  > *"Dalam konteks prediksi transportasi dan lalu lintas (yang karakteristik datanya mirip dengan kedatangan kapal), penelitian Zhao et al. (2017) serta Fu et al. (2016) menyatakan bahwa model berbasis GRU mampu meningkatkan akurasi prediksi 10–25% dibanding metode konvensional seperti ARIMA, terutama ketika data bersifat nonlinier dan memiliki pola musiman."*
* **Rekomendasi Redaksi Baru:**
  > *"Dalam konteks peramalan sistem transportasi dan lalu lintas maritim, penelitian **Jeong et al. (2021)** serta **Noman et al. (2021)** membuktikan bahwa model berbasis GRU secara signifikan mengungguli metode statistik konvensional seperti ARIMA dalam memprediksi pergerakan dan estimasi waktu kedatangan armada (Estimated Time of Arrival/ETA). Model GRU terbukti mampu menangkap fluktuasi nonlinier dan pola musiman operasional secara lebih presisi dengan nilai galat yang lebih rendah."*

---

### Langkah 2: Pembaruan Entri pada Daftar Pustaka (Halaman 26–27)

Hapus 4 entri lama:
1. `Cho, K., Van Merriënboer, B., ... (2014).`
2. `Chung, J., Gulcehre, C., ... (2014).`
3. `Zhao, Z., Chen, W., ... (2017).`
4. `Fu, R., Zhang, Z., & Li, L. (2016).`

Gantikan dengan entri format APA Style edisi ke-7 berikut:

```text
Hansun, S., Wicaksana, A., & Khaliq, A. Q. M. (2022). Multivariate cryptocurrency 
    prediction: comparative analysis of three recurrent neural networks approaches. 
    Journal of Big Data, 9(1), 50. https://doi.org/10.1186/s40537-022-00601-7

Jeong, M.-H., Lee, T.-Y., Jeon, S.-B., & Youm, M. (2021). Highway speed prediction 
    using gated recurrent unit neural networks. Applied Sciences, 11(7), 3059. 
    https://doi.org/10.3390/app11073059

Mienye, I. D., Swart, T. G., & Obaido, G. (2024). Recurrent neural networks: A 
    comprehensive review of architectures, variants, and applications. Information, 
    15(9), 517. https://doi.org/10.3390/info15090517

Noman, A. A., Heuermann, A., Wiesner, S. A., & Thoben, K.-D. (2021). Towards data-driven 
    GRU based ETA prediction approach for vessels on both inland natural and artificial 
    waterways. 2021 IEEE International Intelligent Transportation Systems Conference 
    (ITSC), 2990–2996. https://doi.org/10.1109/ITSC48978.2021.9564883
```

---

### Langkah 3: Rekomendasi Tambahan Sinkronisasi Sitasi

1. **Sinkronisasi Sitasi Teks vs Daftar Pustaka:**
   Beberapa rujukan yang dikutip di dalam teks Bab I–III (seperti `Nosouhian et al., 2021`, `Nilsen, 2022`, dan `Shaikh & Ramadass, 2024`) perlu dipastikan kelengkapan identitasnya di Daftar Pustaka.
2. **Koreksi Entri Arwansyah:**
   Pada Daftar Pustaka tertulis `Arwansyah, A., Pratama, R., & Nugraha, D. (2023)`. Publikasi faktual aslinya yang terbit di jurnal Digitech adalah:
   *Arwansyah, Suryani, Hasyrif S.Y., Usman, Ahyuna, & Alam, S. (2024). Time series forecasting menggunakan deep gated recurrent units. Digital Transformation Technology (Digitech), 4(1), 350–357.*
3. **Penyempurnaan Sumber Berita:**
   Sitasi `Kompas Tekno (2025)` sebaiknya dilengkapi dengan URL lengkap dan tanggal akses agar sesuai kaidah rujukan karya ilmiah universitas.
