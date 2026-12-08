"""Demo UI (Streamlit): UAS Praktikum ML 2026, Bagian II (CNN).

Menjalankan:
    pip install -r requirements_streamlit.txt
    streamlit run app.py

Artefak (dihasilkan sel "Ekspor Artefak Model" di notebook):
    model_artifacts/cnn_asd.keras, scaler.pkl, model_info.json
Gambar hasil eksperimen (opsional): hasil_eksperimen/*.png
"""

import base64
from pathlib import Path
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(BASE, "model_artifacts")
HASIL = os.path.join(BASE, "hasil_eksperimen")

AQ_ITEMS = [
    ("a1_score", "A1. Saya sering menyadari suara/hal kecil yang orang lain tidak sadari"),
    ("a2_score", "A2. Saya lebih fokus pada gambaran besar daripada detail kecil"),
    ("a3_score", "A3. Saya mudah melakukan beberapa hal sekaligus"),
    ("a4_score", "A4. Jika terganggu, saya cepat kembali ke pekerjaan semula"),
    ("a5_score", "A5. Saya mudah menangkap maksud tersirat saat orang berbicara"),
    ("a6_score", "A6. Saya tahu kapan lawan bicara mulai bosan"),
    ("a7_score", "A7. Saat membaca cerita, saya sulit menebak maksud tokohnya"),
    ("a8_score", "A8. Saya suka mengumpulkan informasi tentang kategori benda"),
    ("a9_score", "A9. Saya mudah menebak perasaan orang hanya dari raut wajahnya"),
    ("a10_score", "A10. Saya sulit menebak maksud orang lain"),
]


@st.cache_resource
def load_artifacts():
    import keras

    model = keras.models.load_model(os.path.join(ART, "cnn_asd.keras"))
    scaler = joblib.load(os.path.join(ART, "scaler.pkl"))
    with open(os.path.join(ART, "model_info.json"), encoding="utf-8") as fh:
        info = json.load(fh)
    return model, scaler, info


def build_vector(inputs, info):
    row = dict(inputs)
    for cat in info["ethnicity_categories"]:
        row[f"ethnicity_{cat}"] = 1 if inputs.get("ethnicity") == cat else 0
    return np.array([[row[f] for f in info["feature_names"]]], dtype="float32")


def predict(model, scaler, info, inputs):
    x = scaler.transform(build_vector(inputs, info))
    prob = float(model.predict(x.reshape(-1, x.shape[1], 1), verbose=0).ravel()[0])
    return prob, int(prob >= 0.5)


_logo_path = Path(BASE) / "assets" / "logo.png"
st.set_page_config(page_title="Rasa | Skrining ASD",
                   page_icon=str(_logo_path) if _logo_path.exists() else "🧠",
                   layout="wide")

try:
    model, scaler, info = load_artifacts()
    ready = True
except Exception as exc:
    ready, load_error = False, exc

# Report fallback: Tabel 4.2, laporan UAS (141 data uji).
REPORT = [
    ("1 (Baseline)",26,563,.9929,1,.9737,.9867,1,26.5,.526),
    ("2 (PCA)",18,563,.9716,1,.8947,.9444,.9985,20.9,1.230),
    ("3 (SMOTE-ENN)",26,746,.9645,.9231,.9474,.9351,.9946,21,.523),
    ("4 (ROS)",26,824,1,1,1,1,1,16.8,.541),
    ("5 (PCA + SMOTE-ENN)",18,739,.9645,.9024,.9737,.9367,.9946,20.6,.547),
    ("6 (PCA + ROS)",18,824,.9858,1,.9474,.9730,.9992,21,.520),
]
REPORT_COLS = ["Skenario","Fitur","Data Train","Akurasi","Presisi","Recall","F1","AUC","Waktu Training (s)","Waktu Testing (s)"]
if not ready:
    info = {"ethnicity_categories": ["unknown"]}
    try:
        csv = pd.read_csv(os.path.join(BASE, "autism_adult.csv"))
        col = next(c for c in csv.columns if c.lower() == "ethnicity")
        info["ethnicity_categories"] = sorted(set(csv[col].dropna().astype(str)) - {"?", "unknown"}) + ["unknown"]
    except Exception:
        pass
best_params = info.get("best_params", {})
# Angka dari laporan (eksekusi Google Colab, T4 GPU) dipakai sebagai sumber utama
# agar tampilan konsisten dengan Tabel 4.2 pada laporan yang dikumpulkan.
df_res = pd.DataFrame(REPORT, columns=REPORT_COLS)
report_mode = True

ASSETS = Path(BASE) / "assets"
css = (ASSETS / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
art = base64.b64encode((ASSETS / "neurodiversity.webp").read_bytes()).decode()
logo = base64.b64encode((ASSETS / "logo.png").read_bytes()).decode()
brand = f'''<div class="brand"><img class="brandmark" alt="Logo Rasa" src="data:image/png;base64,{logo}"><span class="brand-name">rasa</span></div>'''
nav_brand, nav_links = st.columns([1, 3.4], vertical_alignment="center", gap="medium")
with nav_brand:
    st.markdown(brand, unsafe_allow_html=True)
pages = ["Tentang proyek", "Demo skrining", "Hasil eksperimen", "Manfaat & etika"]
with nav_links:
    page = st.radio("Navigasi", pages, horizontal=True, key="active_page", label_visibility="collapsed")
st.markdown('<div class="nav-rule"></div>', unsafe_allow_html=True)
if page == "Tentang proyek":
    def open_demo():
        st.session_state["active_page"] = "Demo skrining"

    with st.container(key="home_hero"):
        left, right = st.columns([1.05, 1], vertical_alignment="center", gap="medium")
        with left:
            st.markdown('''<div class="hero-copy"><div class="eyebrow"><span class="pill-dot"></span>Riset akademik · 1D-CNN / ASD</div><h1>Memahami autisme<br><span>lebih dekat.</span></h1><p>Demo skrining autisme pada orang dewasa melalui kuesioner AQ-10 dan data demografis, menggunakan model deep learning <span style="white-space:nowrap">1D-CNN.</span></p></div>''', unsafe_allow_html=True)
            st.button("Mulai demo skrining", type="primary", key="start_demo", on_click=open_demo)
        with right:
            st.markdown(f'<div class="hero-art"><img alt="Ilustrasi percakapan dua orang dewasa dengan simbol neurodiversitas" src="data:image/webp;base64,{art}"></div>', unsafe_allow_html=True)
    st.markdown('''<div class="stats"><div><strong>704</strong><span>Responden dataset UCI</span></div><div><strong>10</strong><span>Item kuesioner AQ-10</span></div><div><strong>6</strong><span>Skenario eksperimen</span></div></div>''', unsafe_allow_html=True)
st.markdown('<div class="notice">Demo akademik, bukan diagnosis. Hasil model tidak menggantikan asesmen profesional dan tidak menunjukkan tingkat keparahan autisme.</div>', unsafe_allow_html=True)
if not ready:
    st.caption("Model belum tersedia. Salin folder model_artifacts untuk mengaktifkan inferensi CNN.")
    with st.expander("Detail pemuatan model"):
        st.code(str(load_error))

if page == "Tentang proyek":
    c1, c2 = st.columns([1.15, 1])

    with c1:
        st.markdown('<div class="section-kicker">Latar belakang</div>', unsafe_allow_html=True)
        st.subheader("Masalah yang ingin diselesaikan")
        st.markdown(
            """
Autism Spectrum Disorder (ASD) sering terlambat terdeteksi karena keterbatasan tenaga ahli,
biaya asesmen, dan masih kuatnya stigma. Padahal deteksi dini membuka jalan untuk intervensi
yang lebih baik. Kuesioner AQ-10 adalah instrumen skrining murah dan cepat (10 pertanyaan
ya/tidak) yang lazim dipakai sebagai langkah awal.

Masalahnya, skor AQ-10 saja masih berupa aturan kaku (ambang batas). Penelitian ini menguji apakah
model deep learning (1D-CNN) dapat mempelajari pola jawaban AQ-10 beserta faktor demografis
untuk memberi estimasi risiko yang lebih halus (berupa probabilitas), sekaligus mengukur
seberapa besar manfaat teknik pra-pemrosesan (ekstraksi fitur PCA dan penanganan data tidak seimbang).
            """
        )

        st.subheader("Cara kerja aplikasi")
        st.markdown(
            """
| Langkah | Yang terjadi |
|---|---|
| 1 | Pengguna mengisi 10 pertanyaan AQ-10 + data demografis singkat |
| 2 | Input diubah ke format yang sama seperti saat training (encoding lalu MinMaxScaler) |
| 3 | Model 1D-CNN menghitung probabilitas kelas ASD |
| 4 | Aplikasi menampilkan probabilitas, hasil klasifikasi, dan skor AQ-10 |
| 5 | Pengguna diarahkan untuk konsultasi profesional bila indikasi mengarah ASD |
            """
        )

    with c2:
        st.markdown('<div class="section-kicker">Metodologi</div>', unsafe_allow_html=True)
        st.subheader("Dataset")
        st.markdown(
            """
Autism Screening Adult: UCI Machine Learning Repository (id 426)

- 704 responden dewasa, 20 fitur
- Target biner `Class/ASD`
- Komposisi: 515 bukan ASD: 189 ASD (±73%: 27%) lalu data tidak seimbang
- Ada *missing value* (`age`, `ethnicity`, `relation`)
- Kolom `result` (jumlah A1–A10) dibuang karena merupakan *data leakage*
            """
        )
        st.code(
            "Thabtah, F. (2017). Autism Screening Adult [Dataset].\n"
            "UCI Machine Learning Repository. https://doi.org/10.24432/C5F019\n"
            "Lisensi: CC BY 4.0",
            language="text",
        )

        st.subheader("Ringkasan metode")
        st.markdown(
            """
1. Cek *missing value*, encoding kategorikal
2. Split 80% train / 20% test (stratified)
3. Imputasi median dari data train lalu `MinMaxScaler`
4. Ekstraksi fitur PCA (95% varians): dipakai di Skenario 2, 5, 6
5. Penanganan imbalanced: SMOTE-ENN dan ROS (hanya data train)
6. Model 1D-CNN: Conv1D lalu MaxPooling lalu Conv1D lalu MaxPooling lalu Dense lalu Dropout lalu Sigmoid
7. Evaluasi: Akurasi, Presisi, Recall, F1, AUC, waktu training & testing
            """
        )
        if df_res is not None:
            best = df_res.loc[df_res["Akurasi"].idxmax()]
            st.metric("Akurasi terbaik (data test)", f"{best['Akurasi'] * 100:.2f}%", best["Skenario"].split(" (")[0])

if page == "Demo skrining":
    st.markdown('<div class="section-kicker">Demo skrining</div>', unsafe_allow_html=True)
    st.subheader("Kuesioner AQ-10")
    st.caption(
        "Pilih respons yang paling sesuai dengan kebiasaan Anda. Skor 1 diberikan pada respons yang sesuai kunci AQ-10. "
        "Ambang rujukan AQ-10 klinis ≥ 6 berbeda dari aturan label dataset proyek ≥ 7. Terjemahan ringkas ini untuk demo akademik."
    )

    with st.form("form_prediksi"):
        c1, c2 = st.columns(2)
        aq = {}
        for i, (key, text) in enumerate(AQ_ITEMS):
            col = c1 if i < 5 else c2
            answer = col.radio(text, options=["Setuju", "Tidak setuju"], index=None, horizontal=True, key=f"in_{key}")
            aq[key] = None if answer is None else int((answer == "Setuju") == (i in [0, 6, 7, 9]))

        st.markdown("Data demografis & riwayat")
        d1, d2, d3 = st.columns(3)
        age = d1.slider("Umur", 17, 90, 27)
        gender = d2.selectbox("Gender", ["m", "f"],
                              format_func=lambda v: "Laki-laki" if v == "m" else "Perempuan")
        ethnicity = d3.selectbox("Ethnicity", info["ethnicity_categories"])

        d4, d5, d6 = st.columns(3)
        jaundice = d4.selectbox("Riwayat kuning (jaundice) saat lahir", ["no", "yes"],
                                format_func=lambda v: "Ya" if v == "yes" else "Tidak")
        family_autism = d5.selectbox("Ada anggota keluarga dengan ASD", ["no", "yes"],
                                     format_func=lambda v: "Ya" if v == "yes" else "Tidak")
        used_app_before = d6.selectbox("Pernah memakai aplikasi skrining serupa", ["no", "yes"],
                                       format_func=lambda v: "Ya" if v == "yes" else "Tidak")

        submitted = st.form_submit_button("Lihat hasil skrining", type="primary", use_container_width=True)

    if submitted and any(v is None for v in aq.values()):
        st.warning("Lengkapi semua 10 pertanyaan terlebih dahulu.")
    elif submitted and not ready:
        st.metric("Skor AQ-10 (demo)", f"{sum(aq.values())} / 10")
        st.info("Prediksi CNN tidak tersedia karena artefak model belum dimuat. Skor ini bukan diagnosis.")
    elif submitted:
        inputs = {
            **aq,
            "age": float(age),
            "gender": 1.0 if gender == "m" else 0.0,
            "ethnicity": ethnicity,
            "jaundice": 1.0 if jaundice == "yes" else 0.0,
            "family_autism": 1.0 if family_autism == "yes" else 0.0,
            "used_app_before": 1.0 if used_app_before == "yes" else 0.0,
        }
        try:
            prob, pred = predict(model, scaler, info, inputs)
        except Exception as exc:
            st.error(f"Inferensi gagal: {exc}")
            st.stop()
        aq_total = int(sum(aq.values()))

        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Skor sigmoid model", f"{prob * 100:.1f}%")
        r2.metric("Hasil klasifikasi model", "Mengarah ASD" if pred else "Tidak mengarah ASD")
        r3.metric("Skor AQ-10", f"{aq_total} / 10", delta="≥ 6 (pertimbangkan asesmen)" if aq_total >= 6 else "< 6")

        st.progress(min(max(prob, 0.0), 1.0))

        if pred:
            st.warning(
                " Indikasi mengarah ASD. Ini bukan diagnosis. Langkah yang disarankan: "
                "konsultasi dengan psikolog/psikiater atau layanan tumbuh kembang untuk asesmen lanjutan."
            )
        else:
            st.success(
                " Model mengklasifikasikan pola jawaban sebagai kelas 0. Hasil ini tidak menyingkirkan kemungkinan autisme. "
                "Tetap perhatikan bila muncul kesulitan sosial/konsentrasi yang berarti."
            )

        with st.expander("Bagaimana angka ini dibaca?"):
            st.markdown(
                f"""
- Skor {prob * 100:.1f}% adalah keluaran sigmoid model, bukan probabilitas klinis yang telah dikalibrasi atau tingkat keparahan gejala.
- Pada dataset ini label pada dasarnya dibentuk dari AQ-10 ≥ 7, sehingga model sangat akurat.
  Karena itu angka probabilitas tinggi tidak otomatis berarti ASD; ia hanya menandai pola jawaban
  yang mirip dengan kelompok ASD di data latih.
- Skor AQ-10 Anda: {aq_total} dari 10.
- Model dilatih dengan parameter `{best_params}`.
                """
            )

if page == "Hasil eksperimen":
    st.markdown('<div class="section-kicker">Hasil eksperimen</div>', unsafe_allow_html=True)
    st.subheader("Perbandingan 6 skenario eksperimen")
    st.caption("Sumber: Tabel 4.2 laporan UAS — eksekusi Google Colab (T4 GPU), 141 data uji.")

    st.dataframe(df_res, use_container_width=True, hide_index=True)

    best = df_res.loc[df_res["Akurasi"].idxmax()]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Akurasi tertinggi", f"{best['Akurasi'] * 100:.2f}%", best["Skenario"].split(" (")[0])
    k2.metric("Skenario > 85%", f"{int((df_res['Akurasi'] > 0.85).sum())}/{len(df_res)}")
    k3.metric("Rata-rata AUC", f"{df_res['AUC'].mean():.4f}")
    k4.metric("Training tercepat", f"{df_res['Waktu Training (s)'].min():.1f} s",
              df_res.loc[df_res["Waktu Training (s)"].idxmin(), "Skenario"].split(" (")[0])

    st.markdown(
        """
#### Temuan utama
1. Ekstraksi fitur (PCA): 26 fitur lalu 18 komponen (95% varians). Akurasi sedikit turun
   (0.9929 lalu 0.9716) karena PCA menghapus sebagian struktur lokal antar-item AQ-10 yang justru
   informatif bagi Conv1D.
2. Data tidak seimbang: ROS menaikkan *recall* dibanding baseline; SMOTE-ENN tidak selalu menaikkan recall, dan presisi bisa turun karena sampel sintetis menambah derau. ROS (duplikasi)
   memberi hasil paling stabil di data ini.
3. Kombinasi PCA + imbalanced: tetap > 95%, menunjukkan pipeline tahan terhadap kombinasi teknik.
4. Waktu komputasi: ditentukan terutama oleh jumlah epoch dan jumlah data setelah resampling,
   bukan hanya jumlah fitur: karena itu dilaporkan pula *waktu per epoch*.
5. Temuan teknis: pemakaian `BatchNormalization` membuat training *collapse* (akurasi ±48%
   padahal AUC ±0.99). Setelah BN dihapus, model konvergen normal. Ini dibahas di laporan sebagai
   pelajaran bahwa arsitektur lebih kompleks belum tentu lebih baik untuk data tabular kecil.
        """
    )

    images = [
        ("confusion_matrix.png", "Confusion Matrix tiap skenario"),
        ("roc_curve.png", "Kurva ROC"),
        ("learning_curve.png", "Learning curve (loss)"),
        ("perbandingan_metrik_waktu.png", "Metrik & waktu komputasi"),
        ("pengaruh_pca_imbalanced.png", "Pengaruh PCA × penanganan imbalanced"),
    ]
    found = [(os.path.join(HASIL, f), c) for f, c in images if os.path.exists(os.path.join(HASIL, f))]
    for path, cap in found:
        st.image(path, caption=cap, use_container_width=True)
    if not found:
        st.caption("Belum ada gambar di `hasil_eksperimen/`.")

if page == "Manfaat & etika":
    st.markdown('<div class="section-kicker">Manfaat & etika</div>', unsafe_allow_html=True)
    st.subheader("Untuk siapa aplikasi ini berguna?")
    m1, m2, m3 = st.columns(3)
    m1.markdown(
        """
 Individu / keluarga
- Skrining awal mandiri dalam < 1 menit
- Membantu memutuskan apakah perlu konsultasi
- Mengurangi keraguan "apakah ini serius?"
        """
    )
    m2.markdown(
        """
 Puskesmas / klinik
- *Triage* sebelum sesi konsultasi
- Menyaring pasien yang perlu asesmen lanjutan
- Menghemat waktu tenaga ahli yang terbatas
        """
    )
    m3.markdown(
        """
 Kampus / layanan mahasiswa
- Edukasi bagi mahasiswa dewasa yang mencari dukungan
- Bahan edukasi literasi ASD
- Informasi awal; bukan syarat untuk akomodasi belajar
        """
    )

    st.subheader("Alur pemanfaatan di lapangan")
    st.markdown(
        """
1. Pengguna mengisi kuesioner AQ-10.
2. Model mengklasifikasikan pola jawaban.
3. Hasil dijelaskan sebagai informasi awal. Jika diperlukan, pengguna dapat mempertimbangkan konsultasi profesional.
4. Diagnosis resmi hanya dapat ditetapkan melalui asesmen klinis.
        """
    )

    st.subheader("Syarat agar layak dipakai masyarakat")
    st.markdown(
        """
| Aspek | Yang harus dilakukan |
|---|---|
| Validasi lokal | Dataset ini berasal dari responden luar negeri (mayoritas Amerika Serikat). Perlu diuji ulang dengan data Indonesia sebelum dipakai luas. |
| Bukan pengganti klinisi | Posisinya hanya *screening tool*; diagnosis tetap oleh profesional. |
| Privasi | Jika dijalankan lokal, jawaban diproses pada mesin lokal. Pada hosting publik, input dikirim ke server aplikasi. Versi publik wajib punya kebijakan data & persetujuan pengguna. |
| Transparansi | Tampilkan keterbatasan model, bukan hanya angka akurasi. |
| Pengawasan | Idealnya dipakai di bawah pendampingan tenaga kesehatan/psikolog. |
        """
    )

    st.subheader("Risiko yang harus dijelaskan ke pengguna")
    st.warning(
        "False positive dapat menimbulkan kecemasan berlebih; false negative dapat membuat "
        "seseorang menunda bantuan. Stigma sosial juga masih tinggi. Karena itu hasil model harus selalu "
        "disertai kalimat: *“ini indikasi awal, bukan diagnosis”* dan arahan rujukan yang jelas."
    )

    st.subheader("Pengembangan lanjutan")
    st.markdown(
        """
1. Kumpulkan data lokal (Indonesia) agar model relevan dengan populasi sasaran.
2. Tambah fitur kontekstual (riwayat perkembangan, wawancara orang tua): bukan hanya kuesioner.
3. Validasi dengan tenaga ahli dan uji coba terbatas di puskesmas/sekolah.
4. Sediakan mode offline/mobile agar bisa dipakai di daerah dengan internet terbatas.
5. Evaluasi berkala: akurasi, kalibrasi probabilitas, dan dampak sosial.
        """
    )

    st.divider()
    st.caption(
        "Jalankan aplikasi: `pip install -r requirements_streamlit.txt` lalu `streamlit run app.py`. "
        "Model & metrik dihasilkan oleh notebook UAS Kelompok 2 / C6."
    )







st.markdown('<div class="footerline">Rasa &nbsp; / &nbsp; Praktikum Machine Learning · Kelompok 2 / C6 · Universitas Airlangga</div>', unsafe_allow_html=True)
