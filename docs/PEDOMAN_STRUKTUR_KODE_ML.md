# Pakem Struktur Kode Proyek Machine Learning

Panduan ini menjadi acuan untuk proyek ML tabular tradisional berikutnya. Pola dasarnya mengikuti proyek Customer Churn Prediction. Nama domain, fitur, target, model, dan metrik disesuaikan dengan masalah bisnis.

## 1. Struktur folder

```text
nama_proyek_ml/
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
│   ├── 01-eda-nama.ipynb
│   ├── 02-cleaning-nama.ipynb
│   └── 03-model-nama.ipynb
├── src/
│   ├── __init__.py
│   ├── data_prep.py
│   ├── features.py
│   ├── train.py
│   ├── evaluate.py
│   └── nama_workflow.py
├── models/
│   ├── best_model.joblib
│   └── metrics.json
├── tests/
│   └── test_features.py
└── docs/
    └── PEDOMAN_STRUKTUR_KODE_ML.md
```

Folder `data/` dan `models/` berisi hasil lokal. Simpan dataset asli di `raw/` tanpa mengubahnya. Gunakan `interim/` untuk hasil cleaning dan `processed/` untuk hasil tambahan bila diperlukan. Pipeline dapat melakukan transformasi langsung tanpa menyimpan matriks fitur ke CSV.

## 2. Tanggung jawab setiap bagian

| File atau folder | Tanggung jawab |
|---|---|
| `config/config.yaml` | Path, seed, pembagian data, parameter model, ambang keputusan |
| `src/data_prep.py` | Membaca data, cleaning deterministik, validasi target, splitting |
| `src/features.py` | Memilih fitur dan membangun pipeline preprocessing |
| `src/train.py` | Membangun model, melatih kandidat, memilih dan menyimpan model |
| `src/evaluate.py` | Menghitung metrik evaluasi |
| `src/nama_workflow.py` | Mengatur urutan pemanggilan fungsi untuk eksperimen |
| `notebooks/` | Eksplorasi dan demonstrasi setiap tahap |
| `app.py` | Antarmuka dashboard dan inferensi |
| `tests/` | Pengujian fungsi dan bentuk keluaran |
| `models/` | Pipeline terlatih dan laporan metrik |

Gunakan nama class sesuai domain, misalnya `ChurnWorkflow`, `SalesWorkflow`, atau `FraudWorkflow`. Buat class ketika beberapa langkah perlu dikelompokkan. Fungsi biasa tetap cocok untuk operasi sederhana.

## 3. Gaya penulisan Python

- Gunakan `snake_case` untuk fungsi dan variabel, `PascalCase` untuk class, serta huruf kapital untuk konstanta.
- Beri komentar singkat pada langkah yang membutuhkan konteks.
- Gunakan variabel perantara agar alur mudah diikuti saat membaca notebook atau melakukan review.
- Letakkan parameter eksperimen di konfigurasi.
- Pisahkan definisi fungsi dari kode yang dijalankan. Gunakan `if __name__ == "__main__":` untuk entry point terminal.
- Simpan satu definisi utama setiap proses di `src/`. Notebook mengimpor fungsi dan class tersebut.

Contoh class pembangun model di `src/train.py`

```python
from sklearn.linear_model import LogisticRegression
from .features import make_pipeline


class ModelBuild:
    @staticmethod
    def logistic_regression(config):
        seed = config["random_state"]
        params = config["models"]["logistic"]

        model = LogisticRegression(random_state=seed, **params)
        pipeline = make_pipeline(model)

        return pipeline

    @staticmethod
    def model_implementation(config):
        models = {
            "logistic": ModelBuild.logistic_regression(config),
        }

        return models
```

Tambahkan method untuk Decision Tree atau Random Forest ketika diperlukan. Setiap kandidat harus menerima pembagian data yang sama.

## 4. Konfigurasi

Contoh awal `config/config.yaml` untuk klasifikasi

```yaml
random_state: 616
split:
  test_size: 0.20
  validation_size: 0.25
paths:
  train_data: data/raw/dataset.csv
  model: models/best_model.joblib
  metrics: models/metrics.json
models:
  logistic:
    max_iter: 1000
    C: 1.0
threshold: 0.50
```

Pada contoh ini, `validation_size` dihitung dari sisa data setelah test diambil. Hasilnya sekitar 60% train, 20% validation, dan 20% test. Ubah nama kolom dan parameter sesuai proyek. Parameter model harus cocok dengan versi library yang digunakan.

## 5. Preprocessing dalam pipeline

Contoh `src/features.py` untuk data tabular

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["numeric_feature"]
CATEGORICAL = ["categorical_feature"]


class FeatureBuild:
    @staticmethod
    def numeric_pipeline():
        pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        return pipeline

    @staticmethod
    def categorical_pipeline():
        pipeline = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ])
        return pipeline

    @staticmethod
    def preprocessing():
        numeric = FeatureBuild.numeric_pipeline()
        categorical = FeatureBuild.categorical_pipeline()

        preprocessing = ColumnTransformer([
            ("numeric", numeric, NUMERIC),
            ("category", categorical, CATEGORICAL),
        ])
        return preprocessing


def make_pipeline(estimator):
    preprocessing = FeatureBuild.preprocessing()
    pipeline = Pipeline([
        ("preprocess", preprocessing),
        ("model", estimator),
    ])
    return pipeline
```

Ganti daftar fitur dengan nama kolom sebenarnya. Keluarkan target dan ID yang tidak relevan dari fitur. Terapkan validasi skema dan konversi tipe yang deterministik pada data training maupun inferensi.

Imputasi berbasis statistik, scaling, dan encoding dipelajari dari data training saat `fit()`. Gunakan pipeline yang sama saat validasi, pengujian, dan prediksi. Sesuaikan transformasi dengan kebutuhan algoritma.

## 6. Alur data dan eksperimen

```text
Raw data
   ↓
EDA
   ↓
Cleaning deterministik
   ↓
Split train / validation / test
   ↓
Fit preprocessing + model pada train
   ↓
Bandingkan model pada validation
   ↓
Latih ulang model terpilih pada train + validation
   ↓
Evaluasi akhir pada test
   ↓
Simpan pipeline + metrik
   ↓
Inferensi CSV baru → dashboard
```

Untuk klasifikasi, gunakan stratifikasi jika sesuai. Untuk data berurutan waktu atau beberapa baris dari entitas yang sama, pilih pembagian berdasarkan waktu atau grup agar informasi tidak bocor antarbagian.

Jangan memilih parameter berdasarkan hasil test. Tentukan ambang keputusan pada validation sesuai biaya kesalahan dan kebutuhan bisnis.

## 7. Penulisan notebook

### Notebook 01 — EDA

Jelaskan tujuan bisnis dan arti setiap baris. Tampilkan ukuran data, tipe kolom, distribusi, missing values, duplikat, dan distribusi target bila tersedia.

### Notebook 02 — Cleaning

Tampilkan audit sebelum dan sesudah cleaning. Panggil fungsi dari `src/data_prep.py` untuk merapikan tipe, spasi, dan validasi ID atau target. Simpan hasil audit ke `data/interim/` bila dibutuhkan.

### Notebook 03 — Modeling

Gunakan judul Markdown dan sel kode terpisah untuk import, loading, splitting, preprocessing, training, evaluasi, penyimpanan, dan prediksi.

Contoh pemanggilan pada notebook Customer Churn

```python
from src.churn_workflow import ChurnWorkflow
from src.train import ModelBuild

workflow = ChurnWorkflow()
X, y = workflow.load_data()
```

```python
train, val, test = workflow.split()
models = ModelBuild.model_implementation(workflow.config)
scores = workflow.train(models=models)
```

```python
report = workflow.evaluate()
print(report["selected"])
print(report["test"])
```

```python
workflow.save()
```

Nama class dan method pada proyek lain dapat disesuaikan. Jalankan sel penyimpanan ketika hasil tersebut memang ingin menggantikan artefak sebelumnya.

## 8. Evaluasi model

| Jenis masalah | Metrik awal |
|---|---|
| Klasifikasi | Precision, recall, F1, average precision, ROC-AUC, confusion matrix |
| Regresi | MAE, RMSE, R² |

Untuk klasifikasi dengan kelas tidak seimbang, periksa precision dan recall bersama distribusi kelas. Untuk regresi, ubah estimator, fungsi evaluasi, dan keluaran dashboard sesuai target numerik.

Catat seed, pembagian data, parameter, dan versi library agar hasil dapat ditelusuri. Simpan laporan metrik di `models/metrics.json`.

## 9. Dashboard

Bagi `app.py` menjadi fungsi kecil dengan tanggung jawab jelas

- `load_model()` memuat pipeline terlatih.
- `load_input_data()` membaca CSV dan memeriksa data masuk.
- `predict_churn()` atau `predict_<target>()` menghasilkan prediksi.
- `show_dashboard()` menampilkan metrik ringkas, grafik, dan tabel.
- `main()` mengatur alur Streamlit.

Dashboard menggunakan pipeline yang sudah dilatih. Upload CSV baru tidak otomatis memicu training ulang. Kolom input harus sesuai skema fitur.

## 10. Pengujian

Mulai dengan unit test untuk kolom fitur, tipe data, nilai kosong, kolom wajib yang hilang, serta bentuk keluaran prediksi. Tambahkan pengujian khusus untuk aturan bisnis yang penting.

```powershell
python -m unittest discover -s tests
```

## 11. Menjalankan proyek di Windows

Buka terminal pada root proyek

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

Jika entry point training tersedia di `src/train.py`

```powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Setelah perubahan versi library, latih ulang model bila artefak lama tidak kompatibel.

## 12. Checklist proyek baru

- [ ] Tentukan masalah bisnis, unit observasi, target, dan waktu prediksi.
- [ ] Catat sumber dataset serta ketentuan penggunaannya.
- [ ] Simpan data asli di `data/raw/`.
- [ ] Siapkan konfigurasi dan dependency.
- [ ] Jalankan EDA dan audit cleaning.
- [ ] Tentukan skema fitur serta strategi splitting.
- [ ] Bangun pipeline dan bandingkan baseline dengan kandidat.
- [ ] Pilih model pada validation dan evaluasi pada test.
- [ ] Simpan pipeline dan laporan metrik.
- [ ] Uji inferensi serta dashboard.
- [ ] Perbarui README dan unit test.

Masukkan `data/`, `models/`, `.venv/`, `venv/`, dan cache notebook ke `.gitignore` sesuai kebijakan proyek. Dokumentasikan cara memperoleh dataset agar anggota tim dapat menjalankan proyek secara lokal.

