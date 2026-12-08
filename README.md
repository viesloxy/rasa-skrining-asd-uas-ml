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

| Skenario | Fitur | Akurasi | Presisi | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| 1 Baseline | 26 | 0,9929 | 1,0000 | 0,9737 | 0,9867 | 1,0000 |
| 2 PCA | 18 | 0,9716 | 1,0000 | 0,8947 | 0,9444 | 0,9985 |
| 3 SMOTE-ENN | 26 | 0,9645 | 0,9231 | 0,9474 | 0,9351 | 0,9946 |
| 4 ROS | 26 | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| 5 PCA + SMOTE-ENN | 18 | 0,9645 | 0,9024 | 0,9737 | 0,9367 | 0,9946 |
| 6 PCA + ROS | 18 | 0,9858 | 1,0000 | 0,9474 | 0,9730 | 0,9992 |

Semua skenario memenuhi target akurasi > 85%.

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
