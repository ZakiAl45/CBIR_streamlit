"""
Dashboard Streamlit — Sistem Temu Kembali Citra (CBIR) Alat Musik Tradisional Indonesia
Model Live: Skenario 1 (Original - 12 Kelas) — Model 2 (CNN + Dropout 0.5)
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps


# ==============================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==============================================================================
st.set_page_config(
    page_title="CBIR Alat Musik Tradisional Indonesia",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
INDEX_DIR = BASE_DIR / "index"
METRICS_DIR = BASE_DIR / "metrics"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_MODEL_URL = (
    "https://github.com/ZakiAl45/CBIR_streamlit/releases/download/v1.0/"
    "model_sekunder_skenario_1_model_2.keras"
)
MODEL_FILENAME = "model_sekunder_skenario_1_model_2.keras"
IMG_SIZE = (224, 224)
FEATURE_LAYER_NAME = "feature_vector_layer"

TWELVE_CLASSES = [
    "Bali - Tiup - Suling",
    "Batak - Tiup - Suling",
    "Betawi - Gesek - Tehyan",
    "Betawi - Tiup - Trombone",
    "Maluku - Tiup - Tahuri",
    "Minangkabau - Tiup - Sarunai",
    "Papua - Tiup - Triton",
    "Sunda - Gesek - Rebab",
    "Sunda - Gesek - Tarawangsa",
    "Sunda - Tiup - Suling",
    "Sunda - Tiup - Taleot",
    "Sunda - Tiup - Terompet",
]

# Data Evaluasi Resmi (Paper / Tabel II & III) — dalam persen (%)
OFFICIAL_DATASET2 = [
    {"Skenario": "Skenario 1 (Original)", "Model": "Model 1 (CNN Sederhana)", "P@1": 81.31, "P@5": 77.04, "P@10": 74.17, "R@5": 2.85, "R@10": 5.48, "mAP": 49.54, "Accuracy": 80.83, "F1-Score": 81.23},
    {"Skenario": "Skenario 1 (Original)", "Model": "Model 2 (CNN + Dropout)", "P@1": 83.50, "P@5": 76.55, "P@10": 73.64, "R@5": 2.83, "R@10": 5.43, "mAP": 50.31, "Accuracy": 79.13, "F1-Score": 79.47},
    {"Skenario": "Skenario 1 (Original)", "Model": "Model 3 (CNN + BatchNorm)", "P@1": 31.31, "P@5": 28.64, "P@10": 27.18, "R@5": 1.03, "R@10": 1.95, "mAP": 15.10, "Accuracy": 12.62, "F1-Score": 4.80},
    {"Skenario": "Skenario 2 (Augmentasi)", "Model": "Model 1 (CNN Sederhana)", "P@1": 73.54, "P@5": 64.17, "P@10": 58.74, "R@5": 2.32, "R@10": 4.26, "mAP": 33.37, "Accuracy": 39.56, "F1-Score": 26.43},
    {"Skenario": "Skenario 2 (Augmentasi)", "Model": "Model 2 (CNN + Dropout)", "P@1": 58.01, "P@5": 46.55, "P@10": 41.48, "R@5": 1.65, "R@10": 2.94, "mAP": 28.51, "Accuracy": 34.47, "F1-Score": 22.23},
    {"Skenario": "Skenario 2 (Augmentasi)", "Model": "Model 3 (CNN + BatchNorm)", "P@1": 77.91, "P@5": 67.72, "P@10": 61.17, "R@5": 2.42, "R@10": 4.37, "mAP": 31.76, "Accuracy": 10.68, "F1-Score": 1.61},
    {"Skenario": "Skenario 3 (CLAHE + Aug.)", "Model": "Model 1 (CNN Sederhana)", "P@1": 63.35, "P@5": 55.24, "P@10": 51.02, "R@5": 2.03, "R@10": 3.74, "mAP": 29.46, "Accuracy": 36.17, "F1-Score": 24.04},
    {"Skenario": "Skenario 3 (CLAHE + Aug.)", "Model": "Model 2 (CNN + Dropout)", "P@1": 73.79, "P@5": 65.78, "P@10": 60.19, "R@5": 2.42, "R@10": 4.44, "mAP": 34.14, "Accuracy": 37.38, "F1-Score": 32.34},
    {"Skenario": "Skenario 3 (CLAHE + Aug.)", "Model": "Model 3 (CNN + BatchNorm)", "P@1": 74.51, "P@5": 64.03, "P@10": 59.39, "R@5": 2.33, "R@10": 4.27, "mAP": 30.83, "Accuracy": 12.62, "F1-Score": 1.87},
]

OFFICIAL_DATASET1 = [
    {"Skenario": "Skenario 1 (Original)", "Model": "Model 1", "P@1": 6.96, "P@5": 3.57, "R@5": 1.55, "mAP": 2.26, "Accuracy": 1.88, "F1-Score": 0.10},
    {"Skenario": "Skenario 1 (Original)", "Model": "Model 2", "P@1": 5.80, "P@5": 3.04, "R@5": 1.36, "mAP": 1.89, "Accuracy": 0.14, "F1-Score": 0.02},
    {"Skenario": "Skenario 1 (Original)", "Model": "Model 3", "P@1": 0.29, "P@5": 0.29, "R@5": 0.19, "mAP": 0.68, "Accuracy": 0.00, "F1-Score": 0.00},
    {"Skenario": "Skenario 2 (Augmentasi)", "Model": "Model 1", "P@1": 6.96, "P@5": 4.58, "R@5": 1.02, "mAP": 1.85, "Accuracy": 2.32, "F1-Score": 0.81},
    {"Skenario": "Skenario 2 (Augmentasi)", "Model": "Model 2", "P@1": 6.09, "P@5": 3.83, "R@5": 0.87, "mAP": 1.77, "Accuracy": 2.32, "F1-Score": 0.75},
    {"Skenario": "Skenario 2 (Augmentasi)", "Model": "Model 3", "P@1": 0.43, "P@5": 0.38, "R@5": 0.09, "mAP": 0.59, "Accuracy": 1.74, "F1-Score": 0.03},
    {"Skenario": "Skenario 3 (CLAHE + Aug.)", "Model": "Model 1", "P@1": 6.23, "P@5": 3.57, "R@5": 0.78, "mAP": 1.61, "Accuracy": 1.59, "F1-Score": 0.14},
    {"Skenario": "Skenario 3 (CLAHE + Aug.)", "Model": "Model 2", "P@1": 5.65, "P@5": 3.16, "R@5": 0.70, "mAP": 1.58, "Accuracy": 1.59, "F1-Score": 0.07},
    {"Skenario": "Skenario 3 (CLAHE + Aug.)", "Model": "Model 3", "P@1": 0.43, "P@5": 0.35, "R@5": 0.08, "mAP": 0.56, "Accuracy": 1.45, "F1-Score": 0.01},
]


# ==============================================================================
# CUSTOM CSS (Modern & Rapi)
# ==============================================================================
st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #0f766e 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
    }
    .hero-card h1 {
        color: #ffffff;
        font-size: 1.75rem;
        margin: 0 0 0.4rem 0;
        line-height: 1.3;
    }
    .hero-card p {
        color: #e2e8f0;
        font-size: 0.96rem;
        margin: 0;
    }
    .badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #f8fafc;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        margin-right: 0.4rem;
        margin-bottom: 0.6rem;
        font-weight: 500;
    }
    .kpi-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0f766e;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.35rem;
        color: #0f172a;
        font-weight: 700;
        margin-top: 0.15rem;
    }
    .result-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.65rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .sim-pill {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-top: 0.35rem;
    }
    .sim-high { background: #dcfce7; color: #166534; }
    .sim-mid  { background: #fef3c7; color: #92400e; }
    .sim-low  { background: #fee2e2; color: #991b1b; }
    .match-tag {
        color: #0f766e;
        font-weight: 600;
        font-size: 0.76rem;
    }
    .mismatch-tag {
        color: #b45309;
        font-weight: 600;
        font-size: 0.76rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# HELPER FUNCTIONS & CACHING
# ==============================================================================
def get_model_url() -> str:
    try:
        return st.secrets["MODEL_URL"]
    except Exception:
        return DEFAULT_MODEL_URL


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (vectors / norms).astype(np.float32)


def preprocess_image(img: Image.Image) -> np.ndarray:
    img_rgb = ImageOps.exif_transpose(img).convert("RGB")
    img_resized = img_rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img_resized, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


@st.cache_data(show_spinner=False)
def load_gallery_index() -> tuple[np.ndarray, pd.DataFrame]:
    feats = np.load(INDEX_DIR / "s1_m2_gallery_features.npy").astype(np.float32)
    feats = l2_normalize(feats)
    meta = pd.read_csv(INDEX_DIR / "gallery_meta.csv")
    return feats, meta


@st.cache_data(show_spinner=False)
def load_sample_index() -> tuple[np.ndarray, pd.DataFrame]:
    feats = np.load(INDEX_DIR / "s1_m2_sample_features.npy").astype(np.float32)
    feats = l2_normalize(feats)
    meta = pd.read_csv(INDEX_DIR / "sample_meta.csv")
    return feats, meta


@st.cache_resource(show_spinner=False)
def load_cbir_model(model_url: str):
    """Mengunduh model sekali dari MODEL_URL menggunakan gdown, lalu cache."""
    import gdown
    import tensorflow as tf

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / MODEL_FILENAME

    # Jika di lokal ada model di ../results/, gunakan langsung untuk hemat disk/kuota
    local_dev_model = BASE_DIR.parent / "results" / MODEL_FILENAME
    if not model_path.exists() and local_dev_model.exists():
        load_target = local_dev_model
    else:
        if not model_path.exists():
            is_gdrive = "drive.google.com" in model_url
            gdown.download(url=model_url, output=str(model_path), quiet=False, fuzzy=is_gdrive)
        if not model_path.exists() or model_path.stat().st_size < 1_000_000:
            raise RuntimeError(
                "Gagal mengunduh file model `.keras`. Periksa kembali URL di `st.secrets['MODEL_URL']`."
            )
        load_target = model_path

    model = tf.keras.models.load_model(load_target, compile=False)
    if not getattr(model, "built", False):
        model.build((None, IMG_SIZE[0], IMG_SIZE[1], 3))

    try:
        inputs = model.inputs if model.inputs else model.layers[0].input
        feature_extractor = tf.keras.Model(
            inputs=inputs,
            outputs=model.get_layer(FEATURE_LAYER_NAME).output,
        )
    except Exception:
        sub_layers = []
        for layer in model.layers:
            sub_layers.append(layer)
            if layer.name == FEATURE_LAYER_NAME:
                break
        feature_extractor = tf.keras.Sequential(sub_layers)
    return model, feature_extractor


def retrieve_top_k(
    query_vec: np.ndarray,
    gallery_feats: np.ndarray,
    gallery_meta: pd.DataFrame,
    top_k: int,
) -> tuple[pd.DataFrame, float, str, float]:
    t0 = time.perf_counter()
    q = l2_normalize(query_vec.reshape(1, -1))[0]
    sims = gallery_feats @ q  # karena keduanya L2-normalized -> Cosine Similarity
    top_indices = np.argsort(sims)[::-1][:top_k]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    results = gallery_meta.iloc[top_indices].copy().reset_index(drop=True)
    results["similarity"] = sims[top_indices]
    results["similarity_pct"] = np.clip(results["similarity"] * 100.0, 0.0, 100.0)
    results["rank"] = np.arange(1, len(results) + 1)

    # Prediksi kelas dominan berdasarkan voting berbobot skor similarity pada Top-K
    class_scores = results.groupby("label")["similarity"].sum()
    dominant_label = str(class_scores.idxmax())
    dominant_share = float((results["label"] == dominant_label).mean() * 100.0)
    return results, elapsed_ms, dominant_label, dominant_share


def sim_badge_class(pct: float) -> str:
    if pct >= 75:
        return "sim-high"
    if pct >= 55:
        return "sim-mid"
    return "sim-low"


def load_metrics_tables() -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Muat metrik dari web/metrics/ bila lengkap; jika tidak, gunakan data resmi paper."""
    req_d2 = [
        "rekap_hasil_skenario_1_sekunder.csv",
        "rekap_hasil_skenario_2_sekunder.csv",
        "rekap_hasil_skenario_3_sekunder.csv",
    ]
    d2_paths = [METRICS_DIR / f for f in req_d2]

    if all(p.exists() for p in d2_paths):
        frames = []
        scen_labels = [
            "Skenario 1 (Original)",
            "Skenario 2 (Augmentasi)",
            "Skenario 3 (CLAHE + Aug.)",
        ]
        model_map = {
            "Model 1 (CNN Sederhana)": "Model 1 (CNN Sederhana)",
            "Model 2 (Dropout)": "Model 2 (CNN + Dropout)",
            "Model 3 (BatchNorm)": "Model 3 (CNN + BatchNorm)",
        }
        for p, s_label in zip(d2_paths, scen_labels):
            df = pd.read_csv(p)
            df = df.copy()
            df["Skenario"] = s_label
            df["Model"] = df["Model"].map(lambda x: model_map.get(str(x).strip(), str(x).strip()))
            df = df.rename(
                columns={
                    "Precision@1 (%)": "P@1",
                    "Precision@5 (%)": "P@5",
                    "Precision@10 (%)": "P@10",
                    "Recall@5 (%)": "R@5",
                    "Recall@10 (%)": "R@10",
                    "mAP (%)": "mAP",
                    "Accuracy (%)": "Accuracy",
                    "F1-Score (%)": "F1-Score",
                }
            )
            cols = ["Skenario", "Model", "P@1", "P@5", "P@10", "R@5", "R@10", "mAP", "Accuracy", "F1-Score"]
            frames.append(df[cols])
        df_d2 = pd.concat(frames, ignore_index=True)
        source_note = "CSV lokal (`web/metrics/rekap_hasil_skenario_*_sekunder.csv`) — selaras Tabel II Paper"
    else:
        df_d2 = pd.DataFrame(OFFICIAL_DATASET2)
        source_note = "Angka Resmi Paper IEEE (Tabel II & III)"

    df_d1 = pd.DataFrame(OFFICIAL_DATASET1)
    return df_d2, df_d1, source_note


def render_retrieval_grid(results: pd.DataFrame, ground_truth: str | None = None) -> None:
    n_cols = 5 if len(results) >= 5 else max(1, len(results))
    for start in range(0, len(results), n_cols):
        cols = st.columns(n_cols, gap="medium")
        chunk = results.iloc[start : start + n_cols]
        for col, (_, row) in zip(cols, chunk.iterrows()):
            with col:
                thumb_full = BASE_DIR / row["thumb_path"]
                st.markdown('<div class="result-card">', unsafe_allow_html=True)
                if thumb_full.exists():
                    st.image(str(thumb_full), use_container_width=True)
                else:
                    st.warning("Thumbnail tidak ditemukan")

                sim_pct = float(row["similarity_pct"])
                badge_cls = sim_badge_class(sim_pct)
                match_html = ""
                if ground_truth is not None:
                    if row["label"] == ground_truth:
                        match_html = '<div class="match-tag">✓ Relevan (kelas cocok)</div>'
                    else:
                        match_html = '<div class="mismatch-tag">✕ Beda kelas</div>'

                st.markdown(
                    f"""
                    <div style="font-size:0.78rem; color:#64748b; font-weight:600;">#{int(row['rank'])} • {row['orig_name'][:20]}</div>
                    <div style="font-size:0.86rem; color:#0f172a; font-weight:700; min-height:2.2rem;">{row['label']}</div>
                    <span class="sim-pill {badge_cls}">Cosine: {sim_pct:.2f}%</span>
                    {match_html}
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown("</div>", unsafe_allow_html=True)


# ==============================================================================
# HEADER & SIDEBAR
# ==============================================================================
st.markdown(
    """
    <div class="hero-card">
        <span class="badge">CBIR • Deep Features CNN</span>
        <span class="badge">12 Kelas Alat Musik</span>
        <span class="badge">Model 2: CNN + Dropout 0.5</span>
        <h1>Sistem Temu Kembali Citra Alat Musik Tradisional Indonesia</h1>
        <p>Pencarian kemiripan citra berbasis ekstraksi fitur mendalam (256-dimensi, normalisasi L2) dan Cosine Similarity pada dataset alat musik tradisional Indonesia.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### ⚙️ Pengaturan Pencarian")
    top_k = st.slider(
        "Jumlah Hasil Teratas (Top-K)",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
        help="Menentukan berapa banyak citra paling mirip yang ditampilkan.",
    )
    st.divider()
    st.markdown("### 📌 Ringkasan Model Live")
    st.markdown(
        """
        - **Dataset:** Dataset 2 (12 kelas)
        - **Skenario:** Skenario 1 (Original)
        - **Arsitektur:** Model 2 (CNN + Dropout 0.5)
        - **Input:** `224 × 224 × 3`, `[0, 1]`
        - **Layer Fitur:** `feature_vector_layer` (256-dim)
        - **Similarity:** L2 + Cosine Similarity
        """
    )
    c1, c2 = st.columns(2)
    c1.metric("P@1", "83.50%")
    c2.metric("mAP", "50.31%")
    c3, c4 = st.columns(2)
    c3.metric("P@5", "76.55%")
    c4.metric("Acc", "79.13%")
    st.divider()
    st.caption("Universitas Muhammadiyah Malang • 2026")


# ==============================================================================
# VERIFIKASI INDEKS
# ==============================================================================
index_ready = (
    (INDEX_DIR / "s1_m2_gallery_features.npy").exists()
    and (INDEX_DIR / "gallery_meta.csv").exists()
    and (INDEX_DIR / "s1_m2_sample_features.npy").exists()
    and (INDEX_DIR / "sample_meta.csv").exists()
)

if index_ready:
    gallery_feats, gallery_meta = load_gallery_index()
    sample_feats, sample_meta = load_sample_index()
else:
    gallery_feats, gallery_meta = None, None
    sample_feats, sample_meta = None, None


# ==============================================================================
# TABS UTAMA
# ==============================================================================
tab1, tab2, tab3 = st.tabs(
    [
        "🔍 Demo Retrieval (CBIR)",
        "📊 Evaluasi & Perbandingan",
        "ℹ️ Tentang Penelitian",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: DEMO RETRIEVAL (CBIR)
# ------------------------------------------------------------------------------
with tab1:
    if not index_ready:
        st.error(
            "File indeks belum tersedia di `web/index/`. "
            "Jalankan `python web/build_index.py` terlebih dahulu."
        )
    else:
        mode = st.radio(
            "Pilih Mode Demo:",
            options=[
                "Pilih Contoh Gambar Uji (Instan)",
                "Upload Gambar Sendiri (Live Model)",
            ],
            horizontal=True,
            help="Mode Instan memakai fitur precomputed (.npy) tanpa perlu download model. "
                 "Mode Upload mengunduh model `.keras` sekali lalu mengekstrak fitur secara langsung.",
        )

        st.markdown("---")

        # === MODE A: CONTOH GAMBAR UJI (INSTAN) ===
        if mode == "Pilih Contoh Gambar Uji (Instan)":
            col_q, col_info = st.columns([1, 2], gap="large")
            with col_q:
                selected_label = st.selectbox(
                    "Pilih Kelas Contoh Gambar Uji:",
                    options=sample_meta["label"].tolist(),
                    index=0,
                )
                row_q = sample_meta[sample_meta["label"] == selected_label].iloc[0]
                q_idx = int(sample_meta.index[sample_meta["label"] == selected_label][0])
                q_path = BASE_DIR / row_q["query_path"]
                if q_path.exists():
                    st.image(str(q_path), caption=f"Query Uji: {selected_label}", use_container_width=True)
                st.caption(f"File asli: `{row_q['orig_name']}`")

            results, elapsed_ms, dom_label, dom_share = retrieve_top_k(
                sample_feats[q_idx], gallery_feats, gallery_meta, top_k
            )
            relevant_count = int((results["label"] == selected_label).sum())
            precision_k = relevant_count / len(results) * 100.0

            with col_info:
                st.markdown("#### Ringkasan Hasil Pencarian Instan")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Kelas Dominan (Top-K)", dom_label.split(" - ")[-1], delta=f"{dom_share:.0f}% porsi")
                m2.metric("Prediksi Softmax", str(row_q["pred_label"]).split(" - ")[-1], delta=f"{row_q['pred_conf']:.1f}% conf")
                m3.metric(f"Precision@{top_k}", f"{precision_k:.1f}%", delta=f"{relevant_count}/{len(results)} relevan")
                m4.metric("Waktu Pencarian", f"{elapsed_ms:.2f} ms")

                st.markdown(
                    f"""
                    <div class="kpi-box">
                        <div class="kpi-label">Kelas Asli vs Prediksi Dominan</div>
                        <div class="kpi-value" style="font-size:1.05rem;">
                            Asli: <b>{selected_label}</b> &nbsp;|&nbsp; Dominan Top-{top_k}: <b>{dom_label}</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.info(
                    "Mode ini menggunakan vektor fitur 256-dimensi hasil pra-komputasi (`s1_m2_sample_features.npy`) "
                    "sehingga tidak perlu mengunduh model `.keras`."
                )

            st.markdown(f"#### Top-{top_k} Citra Paling Mirip dari Galeri (`{len(gallery_meta)}` citra train)")
            render_retrieval_grid(results, ground_truth=selected_label)

        # === MODE B: UPLOAD GAMBAR SENDIRI (LIVE MODEL) ===
        else:
            st.caption(
                "Saat pertama kali digunakan di sesi ini, model `.keras` (~295 MB) akan diunduh sekali "
                "dari GitHub Releases lalu di-cache dengan `@st.cache_resource`."
            )
            uploaded_file = st.file_uploader(
                "Unggah gambar alat musik tradisional (JPG, JPEG, PNG, WEBP):",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
            )

            if uploaded_file is not None:
                try:
                    query_img = Image.open(uploaded_file)
                except Exception as exc:
                    st.error(f"File gambar tidak dapat dibaca: {exc}")
                    st.stop()

                col_q, col_info = st.columns([1, 2], gap="large")
                with col_q:
                    st.image(query_img, caption=f"Gambar Query: {uploaded_file.name}", use_container_width=True)

                model_url = get_model_url()
                with st.spinner("Memuat model CNN (unduhan pertama mungkin memerlukan beberapa detik)..."):
                    try:
                        model, feature_extractor = load_cbir_model(model_url)
                    except Exception as exc:
                        st.error(f"Gagal memuat model live: {exc}")
                        st.stop()

                t_extract_start = time.perf_counter()
                x = preprocess_image(query_img)
                raw_feat = feature_extractor.predict(x, verbose=0)
                probs = model.predict(x, verbose=0)[0]
                extract_ms = (time.perf_counter() - t_extract_start) * 1000.0

                pred_idx = int(np.argmax(probs))
                class_names = sorted(gallery_meta["label"].unique().tolist())
                pred_label = class_names[pred_idx]
                pred_conf = float(probs[pred_idx]) * 100.0

                results, search_ms, dom_label, dom_share = retrieve_top_k(
                    raw_feat[0], gallery_feats, gallery_meta, top_k
                )

                with col_info:
                    st.markdown("#### Ringkasan Hasil Pencarian Live")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Kelas Dominan (Top-K)", dom_label.split(" - ")[-1], delta=f"{dom_share:.0f}% porsi")
                    m2.metric("Prediksi Softmax", pred_label.split(" - ")[-1], delta=f"{pred_conf:.1f}% conf")
                    m3.metric("Ekstraksi Fitur", f"{extract_ms:.0f} ms")
                    m4.metric("Waktu Pencarian", f"{search_ms:.2f} ms")

                    st.markdown(
                        f"""
                        <div class="kpi-box">
                            <div class="kpi-label">Prediksi Kelas Model & Dominan Top-{top_k}</div>
                            <div class="kpi-value" style="font-size:1.05rem;">
                                Softmax: <b>{pred_label}</b> ({pred_conf:.2f}%) &nbsp;|&nbsp;
                                Dominan Top-{top_k}: <b>{dom_label}</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Grafik probabilitas Top-5 kelas dari softmax
                    top5_idx = np.argsort(probs)[::-1][:5]
                    df_prob = pd.DataFrame(
                        {
                            "Kelas": [class_names[i] for i in top5_idx],
                            "Probabilitas (%)": [float(probs[i]) * 100.0 for i in top5_idx],
                        }
                    ).sort_values("Probabilitas (%)", ascending=True)
                    fig_prob = px.bar(
                        df_prob,
                        x="Probabilitas (%)",
                        y="Kelas",
                        orientation="h",
                        title="Top-5 Probabilitas Klasifikasi (Softmax)",
                        text_auto=".2f",
                        color="Probabilitas (%)",
                        color_continuous_scale="Teal",
                    )
                    fig_prob.update_layout(
                        height=240,
                        margin=dict(l=10, r=10, t=35, b=10),
                        showlegend=False,
                        coloraxis_showscale=False,
                    )
                    st.plotly_chart(fig_prob, use_container_width=True)

                st.markdown(f"#### Top-{top_k} Citra Paling Mirip dari Galeri (`{len(gallery_meta)}` citra train)")
                render_retrieval_grid(results)
            else:
                st.info("Silakan unggah gambar alat musik tradisional untuk memulai pencarian langsung.")


# ------------------------------------------------------------------------------
# TAB 2: EVALUASI & PERBANDINGAN
# ------------------------------------------------------------------------------
with tab2:
    df_d2, df_d1, source_note = load_metrics_tables()
    st.markdown("### Evaluasi & Perbandingan Performa Model")
    st.caption(f"Sumber data Dataset 2: {source_note}")

    sub_d2, sub_d1 = st.tabs(
        ["Dataset 2 — 12 Kelas (Eksperimen Utama)", "Dataset 1 — 302 Kelas (Eksplorasi Awal)"]
    )

    with sub_d2:
        # Highlight model terbaik
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Model Terbaik (mAP & P@1)", "S1 — Model 2", delta="CNN + Dropout")
        b2.metric("Precision@1 Terbaik", "83.50%", delta="S1 Model 2")
        b3.metric("mAP Terbaik", "50.31%", delta="S1 Model 2")
        b4.metric("Akurasi Terbaik", "80.83%", delta="S1 Model 1")

        metric_choice = st.selectbox(
            "Pilih Metrik untuk Grafik Perbandingan (Dataset 2):",
            options=["P@1", "P@5", "P@10", "mAP", "Accuracy", "F1-Score", "R@5", "R@10"],
            index=0,
        )

        fig_d2 = px.bar(
            df_d2,
            x="Skenario",
            y=metric_choice,
            color="Model",
            barmode="group",
            text_auto=".2f",
            title=f"Perbandingan {metric_choice} (%) — Dataset 2 (12 Kelas)",
            color_discrete_sequence=["#0f766e", "#2563eb", "#f59e0b"],
        )
        fig_d2.update_layout(
            height=420,
            yaxis_title=f"{metric_choice} (%)",
            legend_title="Arsitektur",
            margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig_d2, use_container_width=True)

        # Heatmap perbandingan ringkas
        df_d2_hm = df_d2.copy()
        df_d2_hm["Konfigurasi"] = df_d2_hm["Skenario"].str.replace("Skenario ", "S") + " • " + df_d2_hm["Model"].str.extract(r"(Model \d)")[0]
        hm_cols = ["P@1", "P@5", "P@10", "mAP", "Accuracy", "F1-Score"]
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=df_d2_hm[hm_cols].values,
                x=hm_cols,
                y=df_d2_hm["Konfigurasi"].tolist(),
                text=np.round(df_d2_hm[hm_cols].values, 2),
                texttemplate="%{text:.2f}",
                colorscale="Tealgrn",
            )
        )
        fig_hm.update_layout(
            title="Heatmap Metrik Utama — Dataset 2 (12 Kelas, %)",
            height=380,
            margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

        st.markdown("#### Tabel Lengkap Evaluasi Dataset 2 (12 Kelas, %)")
        st.dataframe(
            df_d2.style.highlight_max(
                subset=["P@1", "P@5", "P@10", "R@5", "R@10", "mAP", "Accuracy", "F1-Score"],
                color="#d1fae5",
            ).format(
                {c: "{:.2f}" for c in ["P@1", "P@5", "P@10", "R@5", "R@10", "mAP", "Accuracy", "F1-Score"]}
            ),
            use_container_width=True,
            hide_index=True,
        )

    with sub_d1:
        st.info(
            "Dataset 1 (302 kelas) digunakan sebagai eksplorasi awal. Karena jumlah kelas sangat besar "
            "dengan sampel per kelas terbatas, performa retrieval jauh lebih rendah dibanding Dataset 2 (12 kelas)."
        )
        metric_d1 = st.selectbox(
            "Pilih Metrik untuk Grafik Perbandingan (Dataset 1):",
            options=["P@1", "P@5", "R@5", "mAP", "Accuracy", "F1-Score"],
            index=0,
        )
        fig_d1 = px.bar(
            df_d1,
            x="Skenario",
            y=metric_d1,
            color="Model",
            barmode="group",
            text_auto=".2f",
            title=f"Perbandingan {metric_d1} (%) — Dataset 1 (302 Kelas)",
            color_discrete_sequence=["#0f766e", "#2563eb", "#f59e0b"],
        )
        fig_d1.update_layout(
            height=380,
            yaxis_title=f"{metric_d1} (%)",
            legend_title="Arsitektur",
            margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(fig_d1, use_container_width=True)

        st.markdown("#### Tabel Lengkap Evaluasi Dataset 1 (302 Kelas, %)")
        st.dataframe(
            df_d1.style.highlight_max(
                subset=["P@1", "P@5", "R@5", "mAP", "Accuracy", "F1-Score"],
                color="#d1fae5",
            ).format({c: "{:.2f}" for c in ["P@1", "P@5", "R@5", "mAP", "Accuracy", "F1-Score"]}),
            use_container_width=True,
            hide_index=True,
        )


# ------------------------------------------------------------------------------
# TAB 3: TENTANG PENELITIAN
# ------------------------------------------------------------------------------
with tab3:
    col_l, col_r = st.columns([1.15, 1], gap="large")
    with col_l:
        st.markdown("### Informasi Penelitian")
        st.markdown(
            """
            **Judul:**  
            *Sistem Temu Kembali Citra Alat Musik Tradisional Indonesia Menggunakan Extracted Deep Features CNN Berbasis Data Augmentation*

            **Tim Peneliti:**
            - **Zaki Almukhtarom** — `202310370311055`
            - **Muhammad Alfriansyah** — `202310370311092`

            **Dosen Pembimbing:**
            - **Dr. Ir. Agus Eko Minarno, S.Kom., M.Kom., IPM., SMIEEE** (`aguseko@umm.ac.id`)

            **Institusi:**  
            Program Studi Teknik Informatika, Universitas Muhammadiyah Malang (2026)
            """
        )

        st.markdown("### Metodologi & Pipeline CBIR")
        st.markdown(
            """
            1. **Praproses Citra:** Resize ke **`224 × 224 × 3`** (RGB, koreksi EXIF) dan normalisasi piksel **`[0, 255] → [0, 1]`**.
            2. **Arsitektur Model Aktif:** **Model 2 (CNN + Dropout 0.5)** pada **Skenario 1 (Original, 12 Kelas)**:
               - 3 blok `Conv2D (32, 64, 128, kernel 3×3, padding='same', ReLU)` + `MaxPooling2D (2×2)`
               - `Flatten` → `Dropout (0.5)` → `Dense(256, ReLU, name='feature_vector_layer')` → `Dense(12, Softmax)`
            3. **Ekstraksi Fitur:** Mengambil output vektor **256-dimensi** dari layer `feature_vector_layer`.
            4. **Normalisasi & Kemiripan:** Normalisasi **L2** (`v / ||v||₂`), lalu perhitungan **Cosine Similarity** (dot product) terhadap indeks galeri `train/`.
            5. **Evaluasi:** Precision@K (K=1, 5, 10), Recall@K, mAP, Accuracy, dan F1-Score.
            """
        )

    with col_r:
        st.markdown("### Daftar 12 Kelas Alat Musik (Dataset 2)")
        class_rows = []
        for idx, cls_name in enumerate(TWELVE_CLASSES, start=1):
            parts = cls_name.split(" - ")
            count_in_gal = (
                int((gallery_meta["label"] == cls_name).sum()) if gallery_meta is not None else 0
            )
            class_rows.append(
                {
                    "No": idx,
                    "Asal Daerah": parts[0] if len(parts) > 0 else "-",
                    "Jenis": parts[1] if len(parts) > 1 else "-",
                    "Nama Alat Musik": parts[2] if len(parts) > 2 else cls_name,
                    "Citra Galeri": count_in_gal,
                }
            )
        st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)

        st.markdown("### Tautan Deployment")
        st.markdown(
            f"""
            - **Repository GitHub:** [ZakiAl45/CBIR_streamlit](https://github.com/ZakiAl45/CBIR_streamlit)
            - **Model Release:** [v1.0 — model_sekunder_skenario_1_model_2.keras]({DEFAULT_MODEL_URL})
            """
        )
