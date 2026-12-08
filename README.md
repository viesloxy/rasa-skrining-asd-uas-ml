# Rasa — Skrining Autism Spectrum Disorder (ASD) dengan 1D-CNN

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://rasa-skrining-asd-uas-ml.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)

> **Demo aplikasi (live):** <https://rasa-skrining-asd-uas-ml.streamlit.app/>
> **Laporan:** [`laporan/Laporan_UAS_ML_Bagian2_CNN_Kelompok2_C6.pdf`](laporan/Laporan_UAS_ML_Bagian2_CNN_Kelompok2_C6.pdf)
> **Notebook:** [`notebook/UAS_ML_Bagian2_CNN_Autism_Kelompok2_C6.ipynb`](notebook/UAS_ML_Bagian2_CNN_Autism_Kelompok2_C6.ipynb) · [Google Colab](https://colab.research.google.com/drive/1ApFPcQbV_5iUBbFzkfW1GFzRtSGxSRDI)

**Kelompok 2 — Kelas C6** · Program Studi D4 Teknik Informatika, Fakultas Vokasi, Universitas Airlangga.

Klasifikasi indikasi **Autism Spectrum Disorder (ASD)** pada orang dewasa dari kuesioner **AQ-10**
menggunakan **1D-CNN**, dengan ekstraksi fitur **PCA (95% varians)** dan dua teknik penanganan data
tidak seimbang: **SMOTE-ENN** dan **ROS**.

| Komponen | Pilihan |
|---|---|
| Dataset | Autism Screening Adult (UCI id 426) — 704 baris, 20 fitur |
| Algoritma utama | 1D-CNN (Conv1D → MaxPool → Conv1D → MaxPool → Dense → Dropout → Sigmoid) |
| Ekstraksi fitur | Principal Component Analysis (PCA), 95% varians |
| Imbalanced 1 | SMOTE-ENN |
| Imbalanced 2 | Random Over-Sampling (ROS) |
| Split | 80% data latih / 20% data uji (stratified) |
| Target | Akurasi > 85% |

---

## Tahapan Pengerjaan (sesuai Soal UAS Bagian II)

### 1. Dataset
Dataset **Autism Screening Adult** dari UCI Machine Learning Repository (id 426) berisi **704 responden
dewasa** dengan 20 fitur: skor AQ-10 (`A1`–`A10`), umur, gender, etnis, riwayat kuning (*jaundice*),
riwayat ASD dalam keluarga, negara, `used_app_before`, `result`, `age_desc`, dan `relation`.
Target biner `Class/ASD` (`NO`/`YES`).

| Kelas | Jumlah | Persentase |
|---|---|---|
| No ASD (0) | 515 | 73,15% |
| ASD (1) | 189 | 26,85% |
| **Total** | **704** | **100%** |

Data tidak seimbang dengan rasio **2,72 : 1**, sehingga perlu penanganan *imbalanced data*.

### 2. Pra-pemrosesan
- **Cek missing value:** `age` (2 baris, termasuk umur tidak valid 383) dan `ethnicity` (95 baris,
  ditandai `?`).
- **Deteksi data leakage:** kolom `result` terbukti sama persis dengan `A1 + ... + A10` dan menentukan
  label secara eksak (`skor ≥ 7 ↔ ASD`). Kolom ini **dibuang**.
- **Encoding:** kolom ya/tidak dan gender → biner (0/1); `ethnicity` → one-hot encoding.
- **Imputasi:** median dari **data latih** untuk `age`; `ethnicity` kosong menjadi kategori `unknown`.
- Total fitur setelah encoding: **26 fitur**.

### 3. Pembagian data (split 80:20)
Data dibagi **80% latih (563 baris)** dan **20% uji (141 baris)** secara **stratified** (`random_state=42`),
sehingga proporsi kelas ASD tetap terjaga di kedua subset.

### 4. Normalisasi
`MinMaxScaler` di-*fit* hanya pada data latih lalu di-*transform* ke data uji, untuk mencegah kebocoran
informasi dari data uji.

### 5. Ekstraksi fitur — PCA
PCA di-*fit* pada data latih yang sudah di-scaling dan mempertahankan **95% varians**.
Jumlah fitur berkurang dari **26 → 18 komponen** (varians kumulatif 95,48%). Hasil PCA yang mengandung
nilai negatif di-skala ulang ke rentang [0, 1] dengan MinMaxScaler terpisah agar cocok untuk Conv1D.

### 6. Penanganan data tidak seimbang
Resampling **hanya dilakukan pada data latih**:
- **SMOTE-ENN** — membuat sampel sintetis kelas minoritas (SMOTE) lalu membersihkan sampel berisiko
  dengan *Edited Nearest Neighbour* (ENN). Data latih menjadi **746** baris.
- **ROS (Random Over-Sampling)** — menduplikasi sampel kelas minoritas. Data latih menjadi **824** baris.

### 7. Arsitektur model 1D-CNN
Data tabular diperlakukan sebagai sinyal 1D:

```
Input (n_fitur, 1)
 └─ Conv1D(32, kernel=3, padding=same, ReLU) → MaxPooling1D(2)
 └─ Conv1D(64, kernel=3, padding=same, ReLU) → MaxPooling1D(2)
 └─ Flatten → Dense(64, ReLU) → Dropout(0.2) → Dense(1, Sigmoid)
```

`BatchNormalization` **tidak dipakai** karena pada data ini menyebabkan *training collapse*
(output sigmoid menempel di ±0,5 sehingga akurasi jatuh walau AUC tetap ±0,99). Temuan ini diuji
secara terkontrol dan dibahas di laporan.

### 8. Hyperparameter tuning
Grid search pada Skenario 1 (baseline) dengan **16 kombinasi** parameter, skor utama **AUC validasi**
(20% dari data latih, stratified). Parameter terpilih dipakai di seluruh skenario agar perbandingan adil:
`filters=32`, `dropout=0,2`, `learning_rate=5×10⁻⁴`, `batch_size=32`, `dense=64`, `patience=10`.

| Batch | Dense | Dropout | Filters | LR | Val AUC | Val Akurasi | Val Recall |
|---|---|---|---|---|---|---|---|
| 32 | 64 | 0,2 | 32 | 5×10⁻⁴ | 1,0000 | 0,9823 | 0,9333 |
| 32 | 64 | 0,4 | 32 | 5×10⁻⁴ | 1,0000 | 0,9735 | 0,9000 |
| 32 | 64 | 0,4 | 32 | 1×10⁻³ | 1,0000 | 0,9646 | 0,8667 |
| 64 | 64 | 0,2 | 32 | 1×10⁻³ | 1,0000 | 0,9646 | 0,8667 |
| 64 | 64 | 0,4 | 32 | 1×10⁻³ | 1,0000 | 0,9646 | 0,8667 |
| 32 | 64 | 0,2 | 32 | 1×10⁻³ | 0,9996 | 0,9646 | 0,8667 |
| 32 | 64 | 0,2 | 16 | 1×10⁻³ | 0,9992 | 0,9735 | 0,9000 |
| 32 | 64 | 0,4 | 16 | 1×10⁻³ | 0,9992 | 0,9735 | 0,9000 |

### 9. Enam skenario eksperimen
Seluruh skenario wajib dijalankan sesuai alur soal:

| Skenario | Alur |
|---|---|
| 1 — Baseline | Cek missing → MinMaxScaler → CNN → evaluasi |
| 2 — PCA | Cek missing → MinMaxScaler → PCA → CNN → evaluasi |
| 3 — Imbalanced 1 | Cek missing → MinMaxScaler → SMOTE-ENN → CNN → evaluasi |
| 4 — Imbalanced 2 | Cek missing → MinMaxScaler → ROS → CNN → evaluasi |
| 5 — PCA + Imbalanced 1 | Cek missing → MinMaxScaler → PCA → SMOTE-ENN → CNN → evaluasi |
| 6 — PCA + Imbalanced 2 | Cek missing → MinMaxScaler → PCA → ROS → CNN → evaluasi |

### 10. Evaluasi
Metrik yang dilaporkan untuk setiap skenario: **Akurasi, Presisi, Recall, F1-score, AUC/ROC**, serta
**waktu komputasi** (waktu training dan waktu testing). Waktu training dipecah lagi menjadi waktu
per epoch dan waktu resampling agar perbandingan adil.

---

## Hasil (data uji, 141 sampel)

| Skenario | Fitur | Data Latih | Akurasi | Presisi | Recall | F1 | AUC | Train (s) | Test (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 Baseline | 26 | 563 | **0,9929** | 1,0000 | 0,9737 | 0,9867 | 1,0000 | 15,1 | 0,169 |
| 2 PCA | 18 | 563 | 0,9787 | 1,0000 | 0,9211 | 0,9589 | 0,9990 | 15,3 | 0,175 |
| 3 SMOTE-ENN | 26 | 746 | 0,9645 | 0,9231 | 0,9474 | 0,9351 | 0,9939 | 22,9 | 0,173 |
| 4 ROS | 26 | 824 | **1,0000** | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 25,9 | 0,176 |
| 5 PCA + SMOTE-ENN | 18 | 739 | 0,9574 | 0,8810 | 0,9737 | 0,9250 | 0,9936 | 10,6 | 0,172 |
| 6 PCA + ROS | 18 | 824 | 0,9858 | 1,0000 | 0,9474 | 0,9730 | 0,9995 | 18,6 | 0,171 |

**Semua skenario memenuhi target akurasi > 85%.** Akurasi tertinggi di Skenario 4 (ROS) = 100%,
training tercepat di Skenario 5 (PCA + SMOTE-ENN) = 10,6 detik.

### Analisis singkat
1. **Pengaruh PCA (S1 → S2):** akurasi turun tipis 0,9929 → 0,9787 karena PCA menghapus sebagian
   struktur lokal antar-item AQ-10 yang informatif bagi Conv1D. Jumlah fitur 26 → 18.
2. **Pengaruh SMOTE-ENN (S1 → S3):** presisi turun (1,0000 → 0,9231) karena SMOTE menginterpolasi
   fitur biner sehingga menambah derau; recall tetap tinggi (0,9474).
3. **Pengaruh ROS (S1 → S4):** akurasi sempurna karena ROS menduplikasi sampel asli tanpa menambah
   derau, namun perlu diwaspadai *overfitting*.
4. **Kombinasi PCA + imbalanced (S5, S6):** tetap di atas 95%, pipeline tahan terhadap kombinasi
   pra-pemrosesan.
5. **Efisiensi waktu:** training ditentukan terutama oleh jumlah epoch (early stopping) dan jumlah data
   setelah resampling, bukan hanya jumlah fitur.

---

## Gambar Hasil Eksperimen

| Confusion matrix 6 skenario | Kurva ROC |
|---|---|
| ![Confusion matrix](laporan/gambar/confusion_matrix.png) | ![ROC](laporan/gambar/roc_curve.png) |

| Learning curve (loss) | Perbandingan metrik & waktu |
|---|---|
| ![Learning curve](laporan/gambar/learning_curve.png) | ![Metrik dan waktu](laporan/gambar/perbandingan_metrik_waktu.png) |

| Pengaruh PCA × penanganan imbalanced |
|---|
| ![Pengaruh PCA dan imbalanced](laporan/gambar/pengaruh_pca_imbalanced.png) |

---

## Aplikasi Streamlit (Rasa)

Aplikasi demo interaktif: **<https://rasa-skrining-asd-uas-ml.streamlit.app/>**

Empat halaman:
1. **Tentang proyek** — latar belakang ASD, fungsi AQ-10, ringkasan dataset & metode.
2. **Demo skrining** — form 10 item AQ-10 + demografi → probabilitas ASD dari model 1D-CNN.
3. **Hasil eksperimen** — Tabel 4.2 (6 skenario), KPI, temuan utama, dan seluruh grafik evaluasi.
4. **Manfaat & etika** — manfaat untuk individu/puskesmas/sekolah, alur rujukan, privasi, dan risiko
   *false positive/negative*.

| Tentang proyek | Demo skrining |
|---|---|
| ![Tentang proyek](docs/preview/01-tentang-proyek.png) | ![Demo skrining](docs/preview/02-demo-skrining.png) |

| Hasil skrining | Hasil eksperimen |
|---|---|
| ![Hasil skrining](docs/preview/03-demo-hasil.png) | ![Hasil eksperimen](docs/preview/04-hasil-eksperimen.png) |

| Manfaat & etika |
|---|
| ![Manfaat dan etika](docs/preview/05-manfaat-etika.png) |

> Tangkapan layar diambil dari aplikasi Streamlit yang berjalan (bukan mockup).

---

## Struktur Repositori

```
.
├── notebook/
│   └── UAS_ML_Bagian2_CNN_Autism_Kelompok2_C6.ipynb   # seluruh eksperimen (6 skenario)
├── streamlit_app/                                     # aplikasi demo (Streamlit)
│   ├── app.py
│   ├── assets/                                        # logo, ilustrasi, CSS
│   ├── model_artifacts/                               # model .keras + scaler + metadata
│   ├── hasil_eksperimen/                              # grafik evaluasi untuk app
│   ├── data/autism_adult.csv
│   └── requirements.txt
├── laporan/
│   ├── Laporan_UAS_ML_Bagian2_CNN_Kelompok2_C6.pdf
│   ├── Laporan_UAS_ML_Bagian2_CNN_Kelompok2_C6.docx
│   └── gambar/                                        # tabel CSV & gambar laporan
├── dataset/                                           # data mentah + CSV siap pakai
└── docs/                                              # catatan teknis, soal, preview aplikasi
```

## Menjalankan Notebook

Buka `notebook/UAS_ML_Bagian2_CNN_Autism_Kelompok2_C6.ipynb` di **Google Colab** atau Jupyter,
lalu **Run all**. Dataset diunduh otomatis dari UCI bila tidak ada file CSV lokal.
Versi Colab: <https://colab.research.google.com/drive/1ApFPcQbV_5iUBbFzkfW1GFzRtSGxSRDI>.

## Menjalankan Aplikasi Secara Lokal

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

Buka <http://localhost:8501>.

### Deploy Sendiri ke Streamlit Community Cloud

1. Buka <https://share.streamlit.io> → **Create app**.
2. Isi repository `viesloxy/rasa-skrining-asd-uas-ml`, branch `main`,
   **Main file path** `streamlit_app/app.py`.
3. **Advanced settings** → pilih Python **3.12**. (Python 3.14 juga didukung:
   `tensorflow>=2.16,<2.23` akan memakai TensorFlow 2.22 yang punya wheel untuk 3.14.)
4. Deploy. Build pertama ±5–8 menit karena memasang TensorFlow.

> Versi Python tidak bisa diubah setelah app dibuat. Jika deploy gagal karena Python, **Delete** app
> lalu deploy ulang dengan Python 3.12.

Tidak perlu secret/env var: model, scaler, dan daftar fitur sudah ada di `streamlit_app/model_artifacts/`.

---

## Catatan Penting

1. **Bukan alat diagnosis.** Model hanya untuk skrining awal dan keperluan akademik.
2. Dataset ini nyaris deterministik: label `Class/ASD` ditentukan oleh `A1 + ... + A10 ≥ 7`,
   sehingga akurasi 95–100% adalah hal wajar. Kolom `result` (= jumlah A1–A10) adalah *data leakage*
   dan sudah dibuang.
3. Data uji hanya 141 baris (1 sampel ≈ 0,71 poin akurasi), jadi selisih kecil antar skenario
   tidak bermakna statistik.
4. `BatchNormalization` diuji dan tidak dipakai karena menyebabkan *training collapse* pada data ini.
5. SMOTE/SMOTE-ENN menginterpolasi fitur biner (A1–A10, gender) sehingga menghasilkan nilai pecahan
   yang tidak ada di dunia nyata.
6. Dataset berasal dari responden internasional (mayoritas Amerika Serikat); validasi lokal Indonesia
   diperlukan sebelum dipakai luas.

## Sitasi Dataset

Thabtah, F. (2017). *Autism Screening Adult* [Dataset]. UCI Machine Learning Repository.
<https://doi.org/10.24432/C5F019>. Lisensi CC BY 4.0.
