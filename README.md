# 📦 Prediksi Pengajuan Retur Pesanan E-Commerce

Aplikasi Machine Learning berbasis **Streamlit** untuk memprediksi apakah suatu pesanan e-commerce berpotensi diajukan retur oleh pelanggan.

Proyek ini merupakan bagian dari **Capstone Project Bimbingan Karir Data Science 2026/2027** dengan alur kerja end-to-end, mulai dari Exploratory Data Analysis (EDA), pembersihan data, pemodelan sembilan variasi model, hyperparameter tuning, evaluasi, hingga deployment aplikasi ke Streamlit Community Cloud.

🔗 **Demo Aplikasi:** [Prediksi Retur E-Commerce](https://prediksi-retur-ecommerce.streamlit.app)

📓 **Notebook Google Colab:** *(Tambahkan link notebook Colab)*

🎥 **Video Presentasi:** *(Tambahkan link video YouTube)*

---

## 🎯 Latar Belakang

Retur pesanan merupakan salah satu tantangan dalam operasional e-commerce karena dapat menimbulkan biaya pengiriman balik, penanganan ulang barang, serta peningkatan beban layanan pelanggan.

Proyek ini bertujuan membangun model Machine Learning yang dapat membantu perusahaan mendeteksi lebih awal pesanan yang berisiko diajukan retur. Dengan adanya prediksi tersebut, tim layanan pelanggan dapat melakukan tindakan proaktif untuk mengurangi potensi retur.

Model memprediksi variabel target `return_requested` dengan ketentuan:

- `1` = Pesanan diajukan retur.
- `0` = Pesanan tidak diajukan retur.

## 📊 Dataset

Dataset yang digunakan berasal dari Kaggle:

**BK DS E-Commerce Return**

Sumber: [Kaggle – BK DS E-Commerce Return](https://www.kaggle.com/datasets/muhaldo/bk-ds-ecommerce-return)

### Informasi Dataset

| Keterangan | Jumlah |
|---|---:|
| Total baris | 25.000 |
| Total kolom | 27 |
| Target | `return_requested` |
| Tidak retur | 75% |
| Retur | 25% |

Dataset memiliki distribusi kelas yang tidak seimbang (imbalanced dataset), sehingga diperlukan perhatian khusus dalam proses preprocessing, pemodelan, dan evaluasi.

### Temuan Kualitas Data

Beberapa permasalahan yang ditemukan selama proses eksplorasi dan pembersihan data:

| Permasalahan | Penanganan |
|---|---|
| 5.842 baris duplikat yang hanya berbeda pada `order_id` | Dihapus sebelum train-test split |
| Placeholder `?`, `-`, dan `tidak diisi` | Diubah menjadi NaN dan diimputasi di dalam Pipeline |
| Penulisan kategori tidak konsisten | Diseragamkan ke bentuk kanonik |
| Angka tersimpan sebagai teks dan format tanggal rusak seperti `Oct-49` | Dikonversi dan diperbaiki |
| Nilai di luar rentang logis, seperti rating 150/200/999 dan jam proses negatif atau lebih dari 1.000 | Diubah menjadi NaN |
| Data leakage pada `return_reason` | Dihapus karena hanya tersedia setelah retur diajukan |
| `product_certification` dengan 95% nilai kosong | Dihapus |
| `origin_zone_code` dan `order_id` yang bersifat identifier | Dihapus |

## 🧠 Metodologi

Proyek ini membandingkan tiga kategori algoritma Machine Learning dengan tiga skenario eksperimen, sehingga menghasilkan sembilan variasi model.

### 1. Algoritma yang Digunakan

| Algoritma | Kategori | Keterangan |
|---|---|---|
| Logistic Regression | Konvensional | Model klasifikasi berbasis regresi logistik |
| Random Forest | Ensemble Bagging | Menggabungkan beberapa decision tree |
| VotingClassifier (LR + KNN + DT) | Ensemble Voting | Menggabungkan prediksi beberapa algoritma menggunakan soft voting |

### 2. Skenario Eksperimen

Setiap algoritma diuji menggunakan tiga skenario:

- **Direct:** Model dijalankan tanpa tahapan preprocessing yang dirancang pada skenario berikutnya.
- **Preprocessing:** Model menggunakan tahapan pembersihan dan transformasi data.
- **Hyperparameter Tuning:** Model menggunakan konfigurasi parameter terbaik berdasarkan proses pencarian parameter.

Total terdapat sembilan variasi model yang dibandingkan.

### 3. Preprocessing dan Pencegahan Data Leakage

Untuk mencegah data leakage selama proses pelatihan dan evaluasi, tahapan preprocessing ditempatkan di dalam Pipeline.

Tahapan yang digunakan meliputi:

- Imputasi nilai yang hilang.
- Encoding kategori menggunakan OneHotEncoder dan OrdinalEncoder.
- Scaling menggunakan RobustScaler.
- Penanganan ketidakseimbangan kelas menggunakan RandomOverSampler.

Seluruh statistik preprocessing dan proses oversampling dipelajari dari data latih, bukan dari data pengujian.

### 4. Hyperparameter Tuning

Optimasi parameter dilakukan menggunakan:

- GridSearchCV.
- RandomizedSearchCV.
- Stratified 5-Fold Cross-Validation.
- F1-score sebagai metrik optimasi.

Penggunaan Stratified Cross-Validation bertujuan mempertahankan proporsi kelas pada setiap fold.

### 5. Metrik Evaluasi

Evaluasi model menggunakan empat metrik utama:

- **Accuracy:** Mengukur proporsi keseluruhan prediksi yang benar.
- **Precision:** Mengukur ketepatan prediksi kelas retur.
- **Recall:** Mengukur kemampuan model menemukan pesanan yang benar-benar diajukan retur.
- **F1-Score:** Mengukur keseimbangan antara precision dan recall.

F1-score kelas retur menjadi metrik utama karena dataset memiliki distribusi kelas yang tidak seimbang.

## 🏆 Hasil Eksperimen

Berikut hasil perbandingan F1-score kelas retur pada data pengujian:

| Model | Direct | Preprocessing | Tuning |
|---|---:|---:|---:|
| Logistic Regression | 0,814 | 0,685 | 0,692 |
| Random Forest | 0,924 | 0,693 | **0,711** |
| Voting (LR + KNN + DT) | 0,767 | 0,660 | 0,692 |

**Catatan evaluasi:**

Skor pada skenario Direct terlihat tinggi, tetapi tidak valid untuk dijadikan dasar pemilihan model karena dipengaruhi kebocoran informasi dari `return_reason` dan baris duplikat yang muncul pada data latih maupun data uji.

Oleh karena itu, pemilihan model terbaik hanya mempertimbangkan skenario yang bebas dari kebocoran data.

### Model Terbaik: Random Forest (Tuning)

Model Random Forest dengan hyperparameter tuning memperoleh hasil evaluasi sebagai berikut:

| Metrik | Nilai |
|---|---:|
| Accuracy | 0,841 |
| Precision | 0,652 |
| Recall | 0,783 |
| F1-Score | **0,711** |

Model tersebut dipilih sebagai model terbaik berdasarkan hasil perbandingan pada skenario eksperimen yang bebas dari data leakage.

### Faktor yang Paling Berpengaruh

Berdasarkan analisis Permutation Importance, tiga fitur yang paling berpengaruh terhadap prediksi adalah:

1. `support_contact_count`
2. `order_amount_hike_pct`
3. `survey_satisfaction_score`

Fitur `support_contact_count` menjadi salah satu faktor paling berpengaruh. Hal ini menunjukkan bahwa frekuensi pelanggan menghubungi layanan dukungan memiliki hubungan prediktif dengan pengajuan retur pada dataset yang digunakan.

## 💻 Fitur Aplikasi

Aplikasi dikembangkan menggunakan Streamlit dengan dua menu utama.

### 1. Prediksi

Pengguna dapat memasukkan informasi pesanan berdasarkan sejumlah fitur:

**Informasi Pelanggan dan Transaksi**
- Kota pelanggan.
- Segmen pelanggan.
- Kategori produk.
- Rentang nilai pesanan.
- Metode pembayaran.
- Usia akun pelanggan.
- Estimasi belanja bulanan.

**Informasi Produk dan Pengiriman**
- Berat produk.
- Ukuran paket.
- Status pengiriman.
- Metode pengiriman.
- Estimasi pengiriman yang dijanjikan.
- Jumlah percobaan pengiriman.
- Jarak ke loket.

**Informasi Layanan dan Kepuasan**
- Saluran kontak pilihan.
- Jumlah kontak ke layanan dukungan.
- Rating pelanggan.
- Skor kepuasan survei.
- Prioritas pesanan.
- Kenaikan nilai pesanan.
- Lama proses gudang.
- Bulan dan hari pemesanan.

Setelah seluruh informasi dimasukkan, pengguna dapat menekan tombol **Prediksi** untuk mendapatkan hasil klasifikasi dari model.

### 2. Tentang Model & Fitur

Menu ini menyediakan informasi mengenai model Machine Learning, metrik evaluasi, serta fitur yang digunakan dalam proses prediksi.

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python 3.12 | Bahasa pemrograman |
| Pandas | Pengolahan dan manipulasi data |
| NumPy | Komputasi numerik |
| Scikit-learn | Pemodelan dan evaluasi Machine Learning |
| Imbalanced-learn | Penanganan ketidakseimbangan kelas |
| Joblib | Penyimpanan dan pemuatan model |
| Streamlit | Pengembangan antarmuka aplikasi |
| Google Colab | Lingkungan eksplorasi dan eksperimen |

## 📁 Struktur Repositori

Pastikan seluruh file aplikasi berada di direktori utama repository.

```text
retur-ecommerce-app/
│
├── app.py
├── model_retur.joblib
├── model_meta.json
├── requirements.txt
├── README.md
│
└── .gitignore
```

**Keterangan:**

| File | Fungsi |
|---|---|
| `app.py` | Kode utama aplikasi Streamlit |
| `model_retur.joblib` | Pipeline preprocessing dan model Random Forest terbaik |
| `model_meta.json` | Metadata model, daftar fitur, opsi input, metrik, dan feature importance |
| `requirements.txt` | Daftar dependensi Python |
| `README.md` | Dokumentasi proyek |
| `.gitignore` | Daftar file dan folder yang tidak disertakan dalam repository |

## ⚙️ Lingkungan dan Dependensi

Versi lingkungan yang digunakan dalam proyek:

| Komponen | Versi |
|---|---|
| Python | 3.12 |
| Scikit-learn | 1.6.1 |
| Imbalanced-learn | 0.14.2 |
| Pandas | 2.2.3 |
| NumPy | 2.4.6 |

Versi library perlu disesuaikan dengan lingkungan pelatihan model agar proses pemuatan file `.joblib` dapat berjalan dengan baik.

**Catatan:** Gunakan Python 3.12 sebagai lingkungan yang direkomendasikan untuk proyek ini. Hindari mengganti versi library secara sembarangan karena dapat menyebabkan ketidakcocokan model.

## 🚀 Menjalankan Aplikasi Secara Lokal

### 1. Clone Repository

```bash
git clone https://github.com/zami10804/retur-ecommerce-app.git
```

Masuk ke direktori proyek:

```bash
cd retur-ecommerce-app
```

### 2. Buat Virtual Environment

Pastikan Python 3.12 sudah terinstal.

**Windows PowerShell:**

```powershell
py -3.12 -m venv venv312
```

Aktifkan virtual environment:

```powershell
.\venv312\Scripts\Activate.ps1
```

**Mac/Linux:**

```bash
python3.12 -m venv venv312
source venv312/bin/activate
```

### 3. Instal Dependensi

Perbarui pip:

```bash
python -m pip install --upgrade pip
```

Instal seluruh library yang dibutuhkan:

```bash
python -m pip install -r requirements.txt
```

### 4. Jalankan Aplikasi

```bash
python -m streamlit run app.py
```

Aplikasi dapat diakses melalui browser pada alamat:

```text
http://localhost:8501
```

## ☁️ Deployment Streamlit Community Cloud

Aplikasi telah disiapkan untuk deployment menggunakan Streamlit Community Cloud.

**Langkah deployment:**

1. Unggah repository proyek ke GitHub.
2. Buka [Streamlit Community Cloud](https://share.streamlit.io/).
3. Login menggunakan akun GitHub.
4. Pilih **Create app**.
5. Pilih repository `zami10804/retur-ecommerce-app`.
6. Pilih branch yang digunakan.
7. Tentukan file utama `app.py`.
8. Atur versi Python menjadi 3.12 melalui Advanced settings.
9. Klik **Deploy**.

Pastikan `requirements.txt`, `model_retur.joblib`, dan `model_meta.json` berada di lokasi yang sesuai dengan struktur repository dan path yang digunakan dalam `app.py`.

**Demo aplikasi:**

https://prediksi-retur-ecommerce.streamlit.app

## ⚠️ Catatan dan Batasan

- Hasil prediksi merupakan estimasi berdasarkan pola yang dipelajari model dari dataset.
- Prediksi tidak menjamin bahwa pesanan benar-benar akan mengalami retur.
- Kinerja model dapat berubah ketika digunakan pada data baru dengan karakteristik berbeda.
- Fitur yang paling berpengaruh menunjukkan hubungan prediktif, bukan hubungan sebab-akibat.
- Kompatibilitas versi Python dan library perlu dijaga agar model tersimpan dapat dimuat dengan benar.

## 👤 Penulis

**Muhamad Aziz Zahrul Zamzami**

Capstone Project – Bimbingan Karir Data Science 2026/2027.

---

*Developed as part of the Data Science Career Guidance Capstone Project 2026/2027.*v
