# Rasa — Demo Skrining ASD (Streamlit)

Antarmuka demo untuk model 1D-CNN pada proyek UAS Praktikum Machine Learning (Bagian II).
Empat halaman: **Tentang proyek**, **Demo skrining**, **Hasil eksperimen**, **Manfaat & etika**.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

Artefak model sudah disertakan:

```
model_artifacts/
├── cnn_asd.keras      # model 1D-CNN (Skenario 1 / baseline)
├── scaler.pkl         # MinMaxScaler (fit pada data train)
└── model_info.json    # daftar fitur, kategori ethnicity, hyperparameter
```

Jika artefak tidak ada, aplikasi tetap terbuka: form AQ-10 menghasilkan skor, tetapi prediksi CNN
tidak ditampilkan.

## Catatan

- Skor AQ-10 dihitung dengan kunci resmi: 1 poin untuk **setuju** pada item 1, 7, 8, 10 dan
  **tidak setuju** pada item 2, 3, 4, 5, 6, 9.
- Ambang rujukan klinis AQ-10 adalah ≥ 6, sedangkan label dataset ini dibentuk dengan aturan ≥ 7.
- Angka pada halaman *Hasil eksperimen* mengikuti Tabel 4.2 laporan (eksekusi Google Colab, T4 GPU).
- Demo akademik, **bukan alat diagnosis**.
