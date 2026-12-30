# Customer Churn Prediction

Proyek machine learning tradisional untuk memprediksi status churn pelanggan telekomunikasi. Proyek ini mencakup eksplorasi data, cleaning, pelatihan dan perbandingan model, evaluasi, serta dashboard Streamlit untuk prediksi CSV.

## Kasus bisnis

Tim retensi ingin mengidentifikasi pelanggan yang berpotensi berhenti menggunakan layanan. Model menghasilkan skor churn untuk membantu menyusun prioritas tindak lanjut. Skor dapat salah dan perlu divalidasi sebelum digunakan dalam keputusan bisnis.

## Dataset

- Sumber [IBM Telco Customer Churn di Kaggle — BlastChar](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- File asli `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Ukuran 7.043 baris dan 21 kolom
- Target `Churn` bernilai `Yes` (1) atau `No` (0)
- Data merupakan dataset sampel IBM. Dataset tidak menetapkan horizon prediksi 30 hari.

Fitur mencakup lama berlangganan, biaya, layanan, kontrak, dan metode pembayaran. `customerID` dan `Churn` dikeluarkan dari fitur model. Periksa ketentuan penggunaan di Kaggle sebelum mendistribusikan dataset.

## Struktur proyek

```text
customer_churn_prediction/
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
├── config/
│   └── config.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── notebooks/
│   ├── 01-eda-churn.ipynb
│   ├── 02-cleaning-churn.ipynb
│   └── 03-model-churn.ipynb
├── src/
│   ├── __init__.py
│   ├── data_prep.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── churn_workflow.py
├── models/
│   ├── best_model.joblib
│   └── metrics.json
└── tests/
    └── test_features.py
```

Folder data dan artefak model tersedia secara lokal dan diabaikan oleh Git. `data/processed/` disediakan untuk pengolahan tambahan.

## Alur kerja

1. `01-eda-churn.ipynb` memeriksa distribusi, tipe data, nilai kosong, dan target.
2. `02-cleaning-churn.ipynb` membersihkan data dan menyimpan hasil ke `data/interim/telco_churn_cleaned.csv`.
3. `03-model-churn.ipynb` membandingkan model melalui class `ModelBuild` dan `ChurnWorkflow`, lalu mengevaluasi, menyimpan, dan mencoba prediksi.
4. `app.py` memuat model terlatih untuk menampilkan skor risiko dari CSV.

Training membaca data raw dan menjalankan fungsi cleaning yang sama. Imputasi, scaling, dan encoding dipelajari melalui pipeline setelah data dibagi agar tidak terjadi data leakage. Nilai kosong pada `TotalCharges` ditangani oleh imputer saat training.

## Setup

Gunakan Python 3.11 atau 3.12. Buka PowerShell di folder proyek, kemudian jalankan perintah berikut.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jika sudah memiliki virtual environment bernama `venv`, gunakan `.\venv\Scripts\python.exe` sebagai pengganti `.\.venv\Scripts\python.exe`.

Pastikan CSV Kaggle berada di `data/raw/` dengan nama yang tercantum pada `config/config.yaml`.

## Menjalankan notebook

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Buka notebook secara berurutan dari 01 hingga 03 dan jalankan sel dari atas ke bawah. Sel penyimpanan di notebook 03 memperbarui model dan metrik di `models/`.

## Training melalui terminal

Sebagai alternatif, jalankan

```powershell
.\.venv\Scripts\python.exe -m src.train
```

Script membandingkan Logistic Regression, Decision Tree, dan Random Forest. Pembagian stratified menggunakan sekitar 60% train, 20% validation, dan 20% test. Model dipilih berdasarkan average precision pada validation, dilatih ulang pada train dan validation, lalu dievaluasi pada test.

## Dashboard

Setelah training selesai, jalankan

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Unggah CSV dengan kolom fitur yang tercantum di `src/features.py`. Kolom `Churn` tidak diperlukan. Dashboard menampilkan skor, kategori risiko, grafik distribusi, dan unduhan hasil. Tanpa upload, dashboard menampilkan contoh dari 200 baris dataset sumber yang juga dipakai dalam pengembangan.

## Pengujian

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## Hasil eksperimen

Pada konfigurasi seed 616, Logistic Regression terpilih. Hasil test yang tersimpan di `models/metrics.json` mencakup

| Metrik | Hasil |
|---|---:|
| Accuracy | 80,48% |
| Precision | 65,62% |
| Recall | 55,61% |
| F1-score | 0,602 |
| ROC-AUC | 0,834 |

Precision, recall, dan F1 menggunakan ambang 0,5. Hasil dapat berubah jika data, parameter, atau versi library berubah. Latih ulang model di environment Anda sebelum menjalankan dashboard karena format joblib bergantung pada versi library.

## Konfigurasi dan catatan

- Ubah path, seed, pembagian data, ambang, dan hyperparameter di `config/config.yaml`.
- `src/features.py` berisi validasi fitur dan pipeline preprocessing.
- Class `FeatureBuild` membangun pipeline numerik dan kategorikal.
- `src/churn_workflow.py` mengatur tahapan eksperimen untuk notebook.
- `src/train.py` menyediakan class `ModelBuild`, training, dan penyimpanan model. Notebook 03 mengimpor class yang sama.
- Hanya muat file joblib yang Anda buat atau percayai.
- Untuk penggunaan bisnis, validasi pada data terbaru, periksa kalibrasi, dan pilih ambang berdasarkan biaya serta kapasitas tim.

