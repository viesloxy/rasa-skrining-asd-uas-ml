# UAS Praktikum Machine Learning 2026 — Bagian II (CNN)

Klasifikasi **Autism Spectrum Disorder (ASD)** pada orang dewasa dari kuesioner **AQ-10** menggunakan
**1D-CNN**, dengan ekstraksi fitur **PCA** dan penanganan data tidak seimbang **SMOTE-ENN** / **ROS**.

**Kelompok 2 — Kelas C6**, Program Studi D4 Teknik Informatika, Fakultas Vokasi, Universitas Airlangga.

| Komponen | Pilihan |
|---|---|
| Dataset | Autism Screening Adult (UCI id 426), 704 baris, 20 fitur |
| Algoritma | 1D-CNN (Conv1D → MaxPool → Conv1D → MaxPool → Dense → Dropout → Sigmoid) |
| Ekstraksi fitur | PCA (95% varians) |
| Imbalanced 1 | SMOTE-ENN |
| Imbalanced 2 | ROS (Random Over-Sampling) |
| Split | 80% train / 20% test (stratified) |

## Hasil (data uji, 141 sampel)

| Skenario | Fitur | Akurasi | Presisi | Recall | F1 | AUC | Train (s) | Test (s) |
|---|---|---|---|---|---|---|---|---|
| 1 Baseline | 26 | 0,9929 | 1,0000 | 0,9737 | 0,9867 | 1,0000 | 15,1 | 0,169 |
| 2 PCA | 18 | 0,9787 | 1,0000 | 0,9211 | 0,9589 | 0,9990 | 15,3 | 0,175 |
| 3 SMOTE-ENN | 26 | 0,9645 | 0,9231 | 0,9474 | 0,9351 | 0,9939 | 22,9 | 0,173 |
| 4 ROS | 26 | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 25,9 | 0,176 |
| 5 PCA + SMOTE-ENN | 18 | 0,9574 | 0,8810 | 0,9737 | 0,9250 | 0,9936 | 10,6 | 0,172 |
| 6 PCA + ROS | 18 | 0,9858 | 1,0000 | 0,9474 | 0,9730 | 0,9995 | 18,6 | 0,171 |

Semua skenario memenuhi target akurasi > 85%.

## Tampilan aplikasi (Rasa)

| Tentang proyek | Demo skrining |
|---|---|
| ![Tentang proyek](docs/preview/01-tentang-proyek.png) | ![Demo skrining](docs/preview/02-demo-skrining.png) |

| Hasil skrining | Hasil eksperimen |
|---|---|
| ![Hasil skrining](docs/preview/03-demo-hasil.png) | ![Hasil eksperimen](docs/preview/04-hasil-eksperimen.png) |

| Manfaat & etika |
|---|
| ![Manfaat dan etika](docs/preview/05-manfaat-etika.png) |

> Tangkapan layar diambil dari aplikasi Streamlit yang berjalan lokal (`streamlit run app.py`), bukan mockup.

## Struktur repositori

```
.
├── notebook/
│   └── UAS_ML_Bagian2_CNN_Autism_Kelompok2_C6.ipynb   # seluruh eksperimen (6 skenario)
├── streamlit_app/                                     # demo UI (Streamlit)
│   ├── app.py
│   ├── assets/                                        # logo, ilustrasi, CSS
│   ├── model_artifacts/                               # model .keras + scaler + metadata
│   ├── hasil_eksperimen/                              # grafik evaluasi
│   ├── data/autism_adult.csv
│   └── requirements.txt
├── laporan/
│   ├── Laporan_UAS_ML_Bagian2_CNN_Kelompok2_C6.pdf
│   ├── Laporan_UAS_ML_Bagian2_CNN_Kelompok2_C6.docx
│   └── gambar/                                        # tabel CSV & gambar laporan
├── dataset/                                           # data mentah + CSV siap pakai
└── docs/                                              # catatan teknis & soal
```

## Menjalankan notebook

Buka `notebook/UAS_ML_Bagian2_CNN_Autism_Kelompok2_C6.ipynb` di Google Colab atau Jupyter, lalu
**Run all**. Dataset diunduh otomatis dari UCI bila tidak ada file CSV lokal.
Versi Colab: <https://colab.research.google.com/drive/1ApFPcQbV_5iUBbFzkfW1GFzRtSGxSRDI>.

## Menjalankan aplikasi Streamlit

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

Buka <http://localhost:8501>. Aplikasi berisi empat halaman: Tentang proyek, Demo skrining,
Hasil eksperimen, dan Manfaat & etika.

### Deploy ke Streamlit Community Cloud

1. Fork/gunakan repo ini, lalu buka <https://share.streamlit.io> → **New app**.
2. Isi: repository `viesloxy/rasa-skrining-asd-uas-ml`, branch `main`,
   **Main file path** `streamlit_app/app.py`.
3. Di **Advanced settings** pilih Python **3.12**. (Python 3.14 juga bisa: `tensorflow>=2.16,<2.23`
   akan memakai TensorFlow 2.22 yang punya wheel untuk 3.14.)
4. Deploy. Build pertama ±5–8 menit karena memasang TensorFlow.

> Catatan: versi Python tidak bisa diubah setelah app dibuat. Jika sudah terlanjur deploy dengan
> Python 3.14 lalu gagal, cukup **Delete** app lalu deploy ulang dengan Python 3.12 — atau biarkan
> default karena `requirements.txt` sudah mendukung TensorFlow 2.22 untuk 3.14.

Tidak perlu secret/env var: model, scaler, dan daftar fitur sudah ada di `streamlit_app/model_artifacts/`.

## Catatan penting

1. **Bukan alat diagnosis.** Model hanya untuk skrining awal dan keperluan akademik.
2. Dataset ini nyaris deterministik: label `Class/ASD` ditentukan oleh `A1 + ... + A10 ≥ 7`,
   sehingga akurasi 95–100% adalah hal wajar. Kolom `result` (= jumlah A1–A10) adalah *data leakage*
   dan sudah dibuang.
3. Data uji hanya 141 baris (1 sampel ≈ 0,71 poin akurasi), jadi selisih kecil antar skenario
   tidak bermakna statistik.
4. `BatchNormalization` diuji dan tidak dipakai karena menyebabkan *training collapse* pada data ini.

## Sitasi dataset

Thabtah, F. (2017). *Autism Screening Adult* [Dataset]. UCI Machine Learning Repository.
<https://doi.org/10.24432/C5F019>. Lisensi CC BY 4.0.
