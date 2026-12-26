# CBIR Alat Musik Tradisional Indonesia

Dashboard **Streamlit** untuk Sistem Temu Kembali Citra (*Content-Based Image Retrieval* / CBIR) Alat Musik Tradisional Indonesia menggunakan *extracted deep features* CNN (256-dimensi, normalisasi L2) dan Cosine Similarity.

- **Model Live:** Skenario 1 (Original, 12 kelas) — Model 2 (CNN + Dropout 0.5)
- **Evaluasi:** P@1 `83.50%` | P@5 `76.55%` | mAP `50.31%` | Accuracy `79.13%`
- **Tim:** Zaki Almukhtarom (`202310370311055`), Muhammad Alfriansyah (`202310370311092`)
- **Dosen Pembimbing:** Dr. Ir. Agus Eko Minarno, S.Kom., M.Kom., IPM., SMIEEE (`aguseko@umm.ac.id`) — Universitas Muhammadiyah Malang (2026)

---

## Cara Menjalankan di Lokal

Pastikan terminal berada di direktori **`web/`** (root repositori setelah `git clone`).

### Cara Menjalankan (Universal untuk Semua Orang)

Buka **Command Prompt (CMD)** dan jalankan:

```cmd
cd /d <path_ke_folder_web>
pip install -r requirements.txt
streamlit run app.py
```

**Contoh (Windows):**
```cmd
cd /d D:\CBIR_streamlit\web
pip install -r requirements.txt
streamlit run app.py
```

Setelah server berjalan, buka browser di **http://localhost:8501**. Tekan `Ctrl + C` di terminal untuk menghentikan server.

**Catatan:**
- Pastikan Python 3.10+ sudah terinstall di sistem Anda.
- Jika menggunakan virtual environment lokal, aktifkan terlebih dahulu sebelum `pip install`.

---

## Deploy ke Streamlit Community Cloud

1. Buka [share.streamlit.io](https://share.streamlit.io) → **New app**.
2. Pilih repositori **`ZakiAl45/CBIR_streamlit`**, branch **`main`**, dan **Main file path** `app.py`.
3. *(Opsional)* Tambahkan pada **App settings → Secrets** bila ingin menimpa URL model default:
   ```toml
   MODEL_URL = "https://github.com/ZakiAl45/CBIR_streamlit/releases/download/v1.0/model_sekunder_skenario_1_model_2.keras"
   ```

---

## Struktur Direktori

```text
.
├── app.py              # Aplikasi utama Streamlit (3 tab)
├── build_index.py      # Skrip lokal untuk membangun ulang indeks fitur & thumbnail
├── requirements.txt    # Dependensi aplikasi
├── gallery_thumbs/     # 1.828 thumbnail galeri (224x224 JPEG)
├── index/              # Vektor fitur 256-dim L2 (.npy) & metadata (.csv)
├── metrics/            # Rekap hasil evaluasi eksperimen (.csv)
└── sample_queries/     # 12 contoh gambar uji (1 per kelas)
```

> **Catatan:** File model `.keras` tidak disimpan di repositori Git. Mode **Contoh Gambar Uji (Instan)** dapat langsung berjalan tanpa mengunduh model, sedangkan mode **Upload Gambar Sendiri (Live Model)** akan mengunduh model secara otomatis satu kali dari GitHub Releases (atau menggunakan `../results/model_sekunder_skenario_1_model_2.keras` jika tersedia di lokal).

