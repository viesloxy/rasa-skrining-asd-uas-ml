# Catatan Review — UAS Praktikum ML 2026, Bagian II (CNN), Kelompok 2 / C6

Dibuat: 3 Desember 2026. File notebook yang direview: `UAS_ML_Bagian2_CNN_Autism_Kelompok2_C6.ipynb`
(versi asli disimpan sebagai `UAS_ML_Bagian2_CNN_Autism_Kelompok2_C6_BACKUP_original.ipynb`).

## 1. Kesesuaian dataset (Autism Screening Adult, UCI id=426) dengan Bagian II

| Kebutuhan soal | Dataset ini | Status |
|---|---|---|
| Tugas klasifikasi | Biner `Class/ASD` (0/1) | Cocok |
| Butuh penanganan imbalanced (pilih 2) | 515 NO vs 189 YES (73% : 27%) | Cocok |
| Butuh penanganan missing value | `age` 2 baris, `ethnicity` 95 baris (ditandai `?`) + 1 umur outlier (383) | Cocok |
| Butuh ekstraksi fitur (PCA) | 20 fitur numerik/kategorikal | Cocok |
| Ukuran data memadai | 704 baris, 20 fitur | Cukup (kecil; 141 data test) |

**Verdict: cocok** untuk Bagian II, dengan 3 catatan:

1. **Data tabular, bukan citra.** CNN "asli" untuk citra; di sini dipakai **1D-CNN** (vektor fitur diperlakukan
   sebagai sinyal 1D). Ini praktik yang diterima untuk tugas, tetapi wajib dijelaskan di laporan.
2. **"Dataset B" tidak didefinisikan di dokumen soal.** Dokumen hanya menulis "Dataset: Dataset B" tanpa daftar
   dataset. Pastikan ke dosen/asisten bahwa dataset autism ini memang Dataset B (atau dataset yang diizinkan).
3. **Dataset nyaris deterministik.** `Class/ASD` = `YES` jika dan hanya jika `A1+...+A10 >= 7`
   (diverifikasi: 100% konsisten). Kolom `result` adalah jumlah itu dan merupakan leakage; di notebook sudah dibuang.
   Konsekuensinya akurasi 95–100% itu wajar, bukan prestasi model. Harus ditulis sebagai keterbatasan.

## 2. Masalah yang ditemukan di notebook versi asli

| # | Masalah | Bukti |
|---|---|---|
| 1 | **`BatchNormalization` membuat model collapse** — probabilitas output menempel di ±0.5 sehingga akurasi jatuh walau AUC ±0.99 | Skenario 1 = 0.4610, Skenario 3 = 0.2695 (gagal target 85%) |
| 2 | Perbandingan **waktu komputasi tidak adil**: baseline berhenti di 15 epoch, skenario PCA jalan 60 epoch, sehingga PCA terlihat 2.5x lebih lambat padahal jumlah fiturnya lebih sedikit | S1 3.5 s (15 ep) vs S2 8.8 s (60 ep) |
| 3 | Imputasi (modus/median) dan koreksi outlier umur memakai **seluruh data sebelum split** → kebocoran informasi test ke preprocessing | Sel 6 notebook asli |
| 4 | Tidak ada pengukuran waktu preprocessing/resampling, hanya training & testing | — |
| 5 | Belum ada penjelasan mengapa hasil antar skenario bisa berbeda jauh (mis. SMOTE-ENN 0.2695) | — |

## 3. Perbaikan yang dilakukan

- `BatchNormalization` dihapus dari arsitektur (tetap disediakan sel uji BN vs no-BN sebagai bahan analisis laporan).
- Urutan pipeline diperbaiki: EDA & cek missing → encoding → **split 80:20** → **imputasi median dari train** →
  MinMaxScaler (fit train) → PCA (fit train) → resampling (train saja) → CNN → evaluasi di test.
- Timing diukur terpisah: waktu preprocessing, resampling, training, testing, **dan waktu per epoch** + jumlah epoch.
- Loader data dibuat tahan-Colab: CSV lokal → `ucimlrepo` (id=426) → unduh zip resmi UCI + parse ARFF → upload manual.
- Ditambah bukti kuantitatif data leakage `result` (100% = jumlah A1–A10) dan tabel silang skor ≥ 7 vs label.
- Ditambah tabel hyperparameter tuning (16 kombinasi, skor AUC validasi), ekspor CSV, 6 gambar, dan
  ringkasan markdown otomatis untuk laporan.

## 4. Hasil eksekusi notebook (dijalankan penuh, TensorFlow 2.21 CPU, seed 42)

| Skenario | Fitur | Akurasi | Presisi | Recall | F1 | AUC | Train (s) | Test (s) |
|---|---|---|---|---|---|---|---|---|
| 1 Baseline | 26 | 0.9929 | 1.0000 | 0.9737 | 0.9867 | 1.0000 | 16.5 | 0.183 |
| 2 PCA | 18 | 0.9787 | 1.0000 | 0.9211 | 0.9589 | 0.9990 | 16.0 | 0.185 |
| 3 SMOTE-ENN | 26 | 0.9645 | 0.9231 | 0.9474 | 0.9351 | 0.9939 | 24.8 | 0.182 |
| 4 ROS | 26 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 28.7 | 0.180 |
| 5 PCA + SMOTE-ENN | 18 | 0.9574 | 0.8810 | 0.9737 | 0.9250 | 0.9936 | 11.2 | 0.178 |
| 6 PCA + ROS | 18 | 0.9858 | 1.0000 | 0.9474 | 0.9730 | 0.9995 | 20.4 | 0.183 |

Semua 6 skenario > 85%. Hyperparameter terpilih: `filters=32, dropout=0.2, dense=64, lr=5e-4, batch=32`.

Uji kontrol BN (data & konfigurasi sama): `BatchNorm=True` → akurasi 0.4823 (13 epoch),
`BatchNorm=False` → 0.9929 (150 epoch). Ini bukti kuat untuk dibahas di laporan.

## 5. Yang masih harus dikerjakan kelompok

1. Unggah `.ipynb` yang sudah diperbaiki ke Colab, lalu **Runtime → Run all** (angka bisa sedikit berbeda karena
   versi TF/GPU berbeda; akurasi tetap > 85%).
2. Konfirmasi ke dosen/asisten bahwa dataset autism = "Dataset B".
3. Susun laporan PDF: hyperparameter tuning, hasil tiap tahap, tabel perbandingan S1–S6, analisis pengaruh
   PCA & imbalanced terhadap metrik dan waktu, plus keterbatasan (deterministik AQ-10, test kecil 141 baris,
   SMOTE menginterpolasi fitur biner, BN collapse).
4. Sebaiknya tambah beberapa seed / cross-validation untuk klaim yang lebih kuat (opsional).

## 6. Demo UI (Streamlit) — permintaan dosen

Dosen menyebut perlunya "tampilan informatif". Yang tertulis di soal sebenarnya hanya notebook + laporan PDF,
jadi aplikasi ini bersifat **tambahan/demo**, namun dibuat lengkap agar bisa ditunjukkan saat presentasi.

Jalankan:

```
pip install -r requirements_streamlit.txt
streamlit run app.py
```

Isi `app.py` (4 tab):

1. **Tentang Proyek** — masalah ASD & keterlambatan deteksi, fungsi AQ-10, kartu dataset
   (704 baris, 73:27, missing, `result` leakage), ringkasan 7 langkah metode, sitasi UCI.
2. **Demo Skrining** — form 10 item AQ-10 + demografi → probabilitas ASD, hasil klasifikasi,
   skor AQ-10, dan penjelasan cara membaca angka.
3. **Hasil Eksperimen** — tabel S1–S6, KPI (akurasi tertinggi, 6/6 > 85%, rata-rata AUC, training tercepat),
   5 temuan utama, seluruh grafik.
4. **Manfaat & Etika** — manfaat untuk individu/puskesmas/sekolah, diagram alur pemanfaatan
   (risiko rendah → edukasi; risiko tinggi → rujukan), syarat validasi lokal & privasi,
   risiko false positive/negative, roadmap.

Artefak model untuk app dihasilkan sel **"Ekspor Artefak Model"** (sel terakhir notebook):
`model_artifacts/cnn_asd.keras`, `scaler.pkl`, `model_info.json`.
Uji inferensi: AQ-10 = 7 → probabilitas 0.999; AQ-10 = 10 → 1.000; AQ-10 = 0 → 0.000.

## 7. Artefak

- `UAS_ML_Bagian2_CNN_Autism_Kelompok2_C6.ipynb` — notebook final (sudah dieksekusi, output lengkap)
- `autism_adult.csv` — dataset (hasil konversi ARFF → CSV dari UCI)
- `data/` — unduhan asli UCI (ARFF + deskripsi)
- `hasil_eksperimen/` — `hasil_perbandingan_skenario.csv`, `hasil_hyperparameter_tuning.csv`,
  `ringkasan_hasil.md`, `confusion_matrix.png`, `roc_curve.png`, `learning_curve.png`,
  `perbandingan_metrik_waktu.png`, `pengaruh_pca_imbalanced.png`, `app_tentang.png`, `app_demo.png`
- `app.py`, `requirements_streamlit.txt` — demo UI Streamlit
- `model_artifacts/` — model `.keras`, scaler, `model_info.json` untuk app
