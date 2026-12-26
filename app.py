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
    page_icon="🎼",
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
# CUSTOM CSS — ADAPTIF UNTUK DARK MODE & LIGHT MODE
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Spacing halaman utama */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(125deg, #0b1220 0%, #112a46 52%, #0d6e6e 100%);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 18px;
        padding: 1.85rem 2.1rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 14px 36px rgba(2, 6, 23, 0.28);
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.75rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #f1f5f9;
        padding: 0.22rem 0.72rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .hero-title {
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 800;
        line-height: 1.25;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        color: #cbd5e1;
        font-size: 0.95rem;
        line-height: 1.5;
        margin: 0;
        max-width: 820px;
    }

    /* Summary Callout (adaptif dark & light mode) */
    .summary-strip {
        background: rgba(13, 148, 136, 0.12);
        border: 1px solid rgba(20, 184, 166, 0.35);
        border-left: 4px solid #14b8a6;
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        margin: 0.65rem 0 0.9rem 0;
    }
    .summary-label {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #14b8a6;
        margin-bottom: 0.25rem;
    }
    .summary-value {
        font-size: 0.96rem;
        font-weight: 500;
        color: var(--text-color);
        line-height: 1.45;
    }

    /* Card Metadata di bawah gambar Top-K (adaptif dark & light) */
    .card-meta {
        margin-top: 0.45rem;
    }
    .card-top-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.35rem;
        margin-bottom: 0.28rem;
    }
    .rank-chip {
        background: rgba(20, 184, 166, 0.18);
        border: 1px solid rgba(20, 184, 166, 0.42);
        color: #2dd4bf;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
    }
    .file-caption {
        font-size: 0.72rem;
        color: #94a3b8;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .card-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: var(--text-color);
        line-height: 1.3;
        margin: 0.15rem 0 0.12rem 0;
    }
    .card-sub {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-bottom: 0.48rem;
        line-height: 1.3;
    }
    .sim-bar-bg {
        width: 100%;
        height: 6px;
        background: rgba(148, 163, 184, 0.22);
        border-radius: 999px;
        overflow: hidden;
        margin-bottom: 0.35rem;
    }
    .sim-bar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .sim-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .sim-high { color: #34d399; }
    .sim-mid  { color: #fbbf24; }
    .sim-low  { color: #f87171; }
    .bar-high { background: linear-gradient(90deg, #10b981, #34d399); }
    .bar-mid  { background: linear-gradient(90deg, #d97706, #fbbf24); }
    .bar-low  { background: linear-gradient(90deg, #dc2626, #f87171); }

    .status-ok {
        font-size: 0.73rem;
        font-weight: 600;
        color: #34d399;
        margin-top: 0.25rem;
    }
    .status-miss {
        font-size: 0.73rem;
        font-weight: 600;
        color: #fbbf24;
        margin-top: 0.25rem;
    }

    /* Native Tabs styling */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
        padding-top: 0.65rem;
        padding-bottom: 0.65rem;
    }

    /* Responsive KPI Grid (tanpa overflow / elipsis) */
    .kpi-grid-4 {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
        gap: 0.7rem;
        margin-bottom: 0.85rem;
    }
    .kpi-grid-2 {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.55rem;
        margin-bottom: 0.65rem;
    }
    .kpi-tile {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.75rem 0.85rem;
        min-width: 0;
    }
    .kpi-tile-sm {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 10px;
        padding: 0.55rem 0.65rem;
        min-width: 0;
    }
    .kpi-tile-label {
        font-size: 0.70rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #94a3b8;
        margin-bottom: 0.28rem;
        line-height: 1.2;
    }
    .kpi-tile-val {
        font-size: 1.32rem;
        font-weight: 700;
        color: var(--text-color);
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
        word-break: break-word;
    }
    .kpi-tile-sm .kpi-tile-val {
        font-size: 1.08rem;
    }
    .kpi-tile-sub {
        display: inline-block;
        margin-top: 0.35rem;
        font-size: 0.71rem;
        font-weight: 600;
        color: #34d399;
        background: rgba(16, 185, 129, 0.14);
        padding: 0.12rem 0.48rem;
        border-radius: 999px;
        line-height: 1.3;
    }
    .kpi-tile-sub.neutral {
        color: #94a3b8;
        background: rgba(148, 163, 184, 0.14);
    }

    /* Compact fallback untuk st.metric */
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 12px;
        padding: 0.65rem 0.75rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.25rem !important;
    }

    /* Sidebar polish */
    .sidebar-spec {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 0.95rem;
        font-size: 0.83rem;
        line-height: 1.65;
        margin-bottom: 0.85rem;
    }

    /* Info Box */
    .section-heading {
        font-size: 1.12rem;
        font-weight: 700;
        color: var(--text-color);
        margin: 1.15rem 0 0.65rem 0;
        letter-spacing: -0.01em;
    }
    .footer-note {
        font-size: 0.8rem;
        color: #94a3b8;
        text-align: center;
        padding-top: 1.5rem;
        margin-top: 1.5rem;
        border-top: 1px solid rgba(148, 163, 184, 0.20);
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

    local_dev_model = BASE_DIR.parent / "results" / MODEL_FILENAME
    if not model_path.exists() and local_dev_model.exists():
        load_target = local_dev_model
    else:
        if not model_path.exists():
            if "drive.google.com" in model_url:
                gdown.download(url=model_url, output=str(model_path), quiet=False)
            else:
                import requests
                with requests.get(model_url, stream=True, timeout=300, allow_redirects=True) as r:
                    r.raise_for_status()
                    with open(model_path, "wb") as f:
                        for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                            if chunk:
                                f.write(chunk)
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
    sims = gallery_feats @ q
    top_indices = np.argsort(sims)[::-1][:top_k]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    results = gallery_meta.iloc[top_indices].copy().reset_index(drop=True)
    results["similarity"] = sims[top_indices]
    results["similarity_pct"] = np.clip(results["similarity"] * 100.0, 0.0, 100.0)
    results["rank"] = np.arange(1, len(results) + 1)

    class_scores = results.groupby("label")["similarity"].sum()
    dominant_label = str(class_scores.idxmax())
    dominant_share = float((results["label"] == dominant_label).mean() * 100.0)
    return results, elapsed_ms, dominant_label, dominant_share


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12),
        margin=dict(l=12, r=12, t=46, b=16),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148, 163, 184, 0.16)", zeroline=False)
    return fig


def load_metrics_tables() -> tuple[pd.DataFrame, pd.DataFrame, str]:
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
            df = pd.read_csv(p).copy()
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
        source_note = "CSV lokal (web/metrics/rekap_hasil_skenario_*_sekunder.csv)"
    else:
        df_d2 = pd.DataFrame(OFFICIAL_DATASET2)
        source_note = "Data Evaluasi Resmi Penelitian (Tabel II & III)"

    df_d1 = pd.DataFrame(OFFICIAL_DATASET1)
    return df_d2, df_d1, source_note


def split_label(label: str) -> tuple[str, str]:
    """Pisahkan 'Maluku - Tiup - Tahuri' menjadi ('Tahuri', 'Maluku • Tiup')."""
    parts = [p.strip() for p in str(label).split(" - ")]
    if len(parts) >= 3:
        return parts[2], f"{parts[0]} • {parts[1]}"
    return str(label), ""


def render_retrieval_grid(results: pd.DataFrame, ground_truth: str | None = None) -> None:
    """Gunakan st.container(border=True) agar kartu rapi tanpa div kosong terpisah."""
    n_cols = 5 if len(results) >= 5 else max(1, len(results))
    for start in range(0, len(results), n_cols):
        cols = st.columns(n_cols, gap="medium")
        chunk = results.iloc[start : start + n_cols]
        for col, (_, row) in zip(cols, chunk.iterrows()):
            with col:
                with st.container(border=True):
                    thumb_full = BASE_DIR / row["thumb_path"]
                    if thumb_full.exists():
                        st.image(str(thumb_full), width="stretch")
                    else:
                        st.warning("Thumbnail tidak tersedia")

                    sim_pct = float(row["similarity_pct"])
                    if sim_pct >= 75:
                        text_cls, bar_cls = "sim-high", "bar-high"
                    elif sim_pct >= 55:
                        text_cls, bar_cls = "sim-mid", "bar-mid"
                    else:
                        text_cls, bar_cls = "sim-low", "bar-low"

                    inst_name, region_type = split_label(row["label"])
                    short_file = str(row["orig_name"])[:18]

                    status_html = ""
                    if ground_truth is not None:
                        if row["label"] == ground_truth:
                            status_html = '<div class="status-ok">Relevan (kelas cocok)</div>'
                        else:
                            status_html = '<div class="status-miss">Berbeda kelas</div>'

                    st.markdown(
                        f"""
                        <div class="card-meta">
                            <div class="card-top-row">
                                <span class="rank-chip">#{int(row['rank'])}</span>
                                <span class="file-caption" title="{row['orig_name']}">{short_file}</span>
                            </div>
                            <div class="card-title">{inst_name}</div>
                            <div class="card-sub">{region_type}</div>
                            <div class="sim-bar-bg">
                                <div class="sim-bar-fill {bar_cls}" style="width: {sim_pct:.1f}%;"></div>
                            </div>
                            <div class="sim-row">
                                <span style="color:#94a3b8;">Cosine Similarity</span>
                                <span class="{text_cls}">{sim_pct:.2f}%</span>
                            </div>
                            {status_html}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ==============================================================================
# HERO HEADER & SIDEBAR
# ==============================================================================
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badges">
            <span class="hero-badge">CBIR • Deep Features CNN</span>
            <span class="hero-badge">Dataset 2 • 12 Kelas</span>
            <span class="hero-badge">Skenario 1 • Model 2 (Dropout 0.5)</span>
        </div>
        <h1 class="hero-title">Sistem Temu Kembali Citra Alat Musik Tradisional Indonesia</h1>
        <p class="hero-subtitle">
            Pencarian kemiripan visual berbasis ekstraksi vektor fitur mendalam 256-dimensi
            (normalisasi L2) dan Cosine Similarity pada koleksi citra alat musik Nusantara.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Pengaturan Pencarian")
    top_k = st.slider(
        "Jumlah Hasil Teratas (Top-K)",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
        help="Menentukan jumlah citra galeri paling mirip yang ditampilkan.",
    )

    st.markdown("### Spesifikasi Model Live")
    st.markdown(
        """
        <div class="sidebar-spec">
            <b>Dataset:</b> 2 (12 kelas)<br>
            <b>Skenario:</b> 1 — Original<br>
            <b>Arsitektur:</b> Model 2 (CNN + Dropout 0.5)<br>
            <b>Input:</b> <code>224 × 224 × 3</code>, <code>[0, 1]</code><br>
            <b>Layer Fitur:</b> <code>feature_vector_layer</code><br>
            <b>Dimensi:</b> 256 (L2 + Cosine)
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="kpi-grid-2">
            <div class="kpi-tile-sm">
                <div class="kpi-tile-label">P@1</div>
                <div class="kpi-tile-val">83.50%</div>
            </div>
            <div class="kpi-tile-sm">
                <div class="kpi-tile-label">mAP</div>
                <div class="kpi-tile-val">50.31%</div>
            </div>
            <div class="kpi-tile-sm">
                <div class="kpi-tile-label">P@5</div>
                <div class="kpi-tile-val">76.55%</div>
            </div>
            <div class="kpi-tile-sm">
                <div class="kpi-tile-label">Accuracy</div>
                <div class="kpi-tile-val">79.13%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
        "Demo Retrieval (CBIR)",
        "Evaluasi & Perbandingan",
        "Tentang Penelitian",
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
            "Pilih Mode Pencarian:",
            options=[
                "Pilih Contoh Gambar Uji (Instan)",
                "Upload Gambar Sendiri (Live Model)",
            ],
            horizontal=True,
            help="Mode Instan memakai fitur precomputed (.npy) tanpa mengunduh model. "
                 "Mode Upload mengunduh model .keras sekali lalu mengekstrak fitur secara langsung.",
        )

        # === MODE A: CONTOH GAMBAR UJI (INSTAN) ===
        if mode == "Pilih Contoh Gambar Uji (Instan)":
            col_q, col_info = st.columns([1, 2.2], gap="large")
            with col_q:
                with st.container(border=True):
                    selected_label = st.selectbox(
                        "Kelas Contoh Gambar Uji",
                        options=sample_meta["label"].tolist(),
                        index=0,
                    )
                    row_q = sample_meta[sample_meta["label"] == selected_label].iloc[0]
                    q_idx = int(sample_meta.index[sample_meta["label"] == selected_label][0])
                    q_path = BASE_DIR / row_q["query_path"]
                    if q_path.exists():
                        st.image(str(q_path), caption=selected_label, width="stretch")
                    st.caption(f"File uji: `{row_q['orig_name']}`")

            results, elapsed_ms, dom_label, dom_share = retrieve_top_k(
                sample_feats[q_idx], gallery_feats, gallery_meta, top_k
            )
            relevant_count = int((results["label"] == selected_label).sum())
            precision_k = relevant_count / len(results) * 100.0

            with col_info:
                st.markdown('<div class="section-heading">Ringkasan Hasil Pencarian Instan</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""
                    <div class="kpi-grid-4">
                        <div class="kpi-tile">
                            <div class="kpi-tile-label">Dominan (Top-{top_k})</div>
                            <div class="kpi-tile-val">{split_label(dom_label)[0]}</div>
                            <span class="kpi-tile-sub">{dom_share:.0f}% porsi</span>
                        </div>
                        <div class="kpi-tile">
                            <div class="kpi-tile-label">Prediksi Softmax</div>
                            <div class="kpi-tile-val">{split_label(row_q["pred_label"])[0]}</div>
                            <span class="kpi-tile-sub">{row_q["pred_conf"]:.1f}% conf</span>
                        </div>
                        <div class="kpi-tile">
                            <div class="kpi-tile-label">Precision@{top_k}</div>
                            <div class="kpi-tile-val">{precision_k:.1f}%</div>
                            <span class="kpi-tile-sub">{relevant_count}/{len(results)} relevan</span>
                        </div>
                        <div class="kpi-tile">
                            <div class="kpi-tile-label">Waktu Pencarian</div>
                            <div class="kpi-tile-val">{elapsed_ms:.2f} ms</div>
                            <span class="kpi-tile-sub neutral">indeks .npy</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"""
                    <div class="summary-strip">
                        <div class="summary-label">Perbandingan Kelas Asli & Dominan Retrieval</div>
                        <div class="summary-value">
                            <b>Asli:</b> {selected_label} &nbsp;&nbsp;|&nbsp;&nbsp;
                            <b>Dominan Top-{top_k}:</b> {dom_label}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.info(
                    "Mode ini menggunakan vektor fitur 256-dimensi pra-komputasi "
                    "(`s1_m2_sample_features.npy`) sehingga respons bersifat instan tanpa unduhan model."
                )

            st.markdown(
                f'<div class="section-heading">Top-{top_k} Citra Paling Mirip ({len(gallery_meta):,} citra galeri)</div>',
                unsafe_allow_html=True,
            )
            render_retrieval_grid(results, ground_truth=selected_label)

        # === MODE B: UPLOAD GAMBAR SENDIRI (LIVE MODEL) ===
        else:
            uploaded_file = st.file_uploader(
                "Unggah gambar alat musik tradisional (JPG, JPEG, PNG, WEBP, BMP)",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
                help="Model .keras (~295 MB) hanya diunduh sekali pada penggunaan pertama sesi.",
            )

            if uploaded_file is not None:
                try:
                    query_img = Image.open(uploaded_file)
                except Exception as exc:
                    st.error(f"File gambar tidak dapat dibaca: {exc}")
                    st.stop()

                col_q, col_info = st.columns([1, 2.2], gap="large")
                with col_q:
                    with st.container(border=True):
                        st.image(query_img, caption=f"Query: {uploaded_file.name}", width="stretch")

                model_url = get_model_url()
                with st.spinner("Memuat model CNN (unduhan pertama memerlukan waktu beberapa saat)..."):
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
                    st.markdown('<div class="section-heading">Ringkasan Hasil Pencarian Live</div>', unsafe_allow_html=True)
                    st.markdown(
                        f"""
                        <div class="kpi-grid-4">
                            <div class="kpi-tile">
                                <div class="kpi-tile-label">Dominan (Top-{top_k})</div>
                                <div class="kpi-tile-val">{split_label(dom_label)[0]}</div>
                                <span class="kpi-tile-sub">{dom_share:.0f}% porsi</span>
                            </div>
                            <div class="kpi-tile">
                                <div class="kpi-tile-label">Prediksi Softmax</div>
                                <div class="kpi-tile-val">{split_label(pred_label)[0]}</div>
                                <span class="kpi-tile-sub">{pred_conf:.1f}% conf</span>
                            </div>
                            <div class="kpi-tile">
                                <div class="kpi-tile-label">Ekstraksi Fitur</div>
                                <div class="kpi-tile-val">{extract_ms:.0f} ms</div>
                                <span class="kpi-tile-sub neutral">CNN 256-dim</span>
                            </div>
                            <div class="kpi-tile">
                                <div class="kpi-tile-label">Waktu Pencarian</div>
                                <div class="kpi-tile-val">{search_ms:.2f} ms</div>
                                <span class="kpi-tile-sub neutral">cosine sim</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.markdown(
                        f"""
                        <div class="summary-strip">
                            <div class="summary-label">Prediksi Model & Dominan Retrieval Top-{top_k}</div>
                            <div class="summary-value">
                                <b>Softmax:</b> {pred_label} ({pred_conf:.2f}%) &nbsp;&nbsp;|&nbsp;&nbsp;
                                <b>Dominan Top-{top_k}:</b> {dom_label}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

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
                        color_continuous_scale=["#0f766e", "#14b8a6", "#5eead4"],
                    )
                    fig_prob.update_layout(showlegend=False, coloraxis_showscale=False)
                    style_plotly(fig_prob, height=250)
                    st.plotly_chart(fig_prob, width="stretch")

                st.markdown(
                    f'<div class="section-heading">Top-{top_k} Citra Paling Mirip ({len(gallery_meta):,} citra galeri)</div>',
                    unsafe_allow_html=True,
                )
                render_retrieval_grid(results)
            else:
                st.info("Unggah satu gambar alat musik tradisional untuk memulai pencarian langsung.")


# ------------------------------------------------------------------------------
# TAB 2: EVALUASI & PERBANDINGAN
# ------------------------------------------------------------------------------
with tab2:
    df_d2, df_d1, source_note = load_metrics_tables()
    st.markdown('<div class="section-heading">Evaluasi & Perbandingan Performa Model</div>', unsafe_allow_html=True)
    st.caption(f"Sumber data Dataset 2: {source_note}")

    sub_d2, sub_d1 = st.tabs(
        ["Dataset 2 — 12 Kelas (Utama)", "Dataset 1 — 302 Kelas (Eksplorasi Awal)"]
    )

    with sub_d2:
        st.markdown(
            """
            <div class="kpi-grid-4">
                <div class="kpi-tile">
                    <div class="kpi-tile-label">Model Terbaik (P@1 & mAP)</div>
                    <div class="kpi-tile-val">S1 — Model 2</div>
                    <span class="kpi-tile-sub">CNN + Dropout</span>
                </div>
                <div class="kpi-tile">
                    <div class="kpi-tile-label">Precision@1 Terbaik</div>
                    <div class="kpi-tile-val">83.50%</div>
                    <span class="kpi-tile-sub">S1 Model 2</span>
                </div>
                <div class="kpi-tile">
                    <div class="kpi-tile-label">mAP Terbaik</div>
                    <div class="kpi-tile-val">50.31%</div>
                    <span class="kpi-tile-sub">S1 Model 2</span>
                </div>
                <div class="kpi-tile">
                    <div class="kpi-tile-label">Akurasi Terbaik</div>
                    <div class="kpi-tile-val">80.83%</div>
                    <span class="kpi-tile-sub">S1 Model 1</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        metric_choice = st.selectbox(
            "Pilih Metrik Grafik (Dataset 2):",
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
            color_discrete_sequence=["#14b8a6", "#3b82f6", "#f59e0b"],
        )
        fig_d2.update_layout(yaxis_title=f"{metric_choice} (%)", legend_title="Arsitektur")
        style_plotly(fig_d2, height=400)
        st.plotly_chart(fig_d2, width="stretch")

        df_d2_hm = df_d2.copy()
        df_d2_hm["Konfigurasi"] = (
            df_d2_hm["Skenario"].str.replace("Skenario ", "S")
            + " • "
            + df_d2_hm["Model"].str.extract(r"(Model \d)")[0]
        )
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
        fig_hm.update_layout(title="Heatmap Metrik Utama — Dataset 2 (12 Kelas, %)")
        style_plotly(fig_hm, height=370)
        st.plotly_chart(fig_hm, width="stretch")

        st.markdown('<div class="section-heading">Tabel Evaluasi Lengkap — Dataset 2 (%)</div>', unsafe_allow_html=True)
        st.dataframe(
            df_d2.style.format(
                {c: "{:.2f}" for c in ["P@1", "P@5", "P@10", "R@5", "R@10", "mAP", "Accuracy", "F1-Score"]}
            ),
            width="stretch",
            hide_index=True,
        )

    with sub_d1:
        st.info(
            "Dataset 1 (302 kelas) digunakan sebagai eksplorasi awal. Rasio sampel per kelas yang kecil "
            "(±11–15 citra/kelas) membatasi performa retrieval secara signifikan dibanding Dataset 2 (12 kelas)."
        )
        metric_d1 = st.selectbox(
            "Pilih Metrik Grafik (Dataset 1):",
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
            color_discrete_sequence=["#14b8a6", "#3b82f6", "#f59e0b"],
        )
        fig_d1.update_layout(yaxis_title=f"{metric_d1} (%)", legend_title="Arsitektur")
        style_plotly(fig_d1, height=370)
        st.plotly_chart(fig_d1, width="stretch")

        st.markdown('<div class="section-heading">Tabel Evaluasi Lengkap — Dataset 1 (%)</div>', unsafe_allow_html=True)
        st.dataframe(
            df_d1.style.format({c: "{:.2f}" for c in ["P@1", "P@5", "R@5", "mAP", "Accuracy", "F1-Score"]}),
            width="stretch",
            hide_index=True,
        )


# ------------------------------------------------------------------------------
# TAB 3: TENTANG PENELITIAN
# ------------------------------------------------------------------------------
with tab3:
    col_l, col_r = st.columns([1.15, 1], gap="large")
    with col_l:
        with st.container(border=True):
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

        with st.container(border=True):
            st.markdown("### Metodologi & Pipeline CBIR")
            st.markdown(
                """
                1. **Praproses Citra:** Resize ke `224 × 224 × 3` (RGB, koreksi EXIF) dan normalisasi piksel `[0, 255] → [0, 1]`.
                2. **Arsitektur Aktif:** **Model 2 (CNN + Dropout 0.5)** pada **Skenario 1 (Original, 12 Kelas)**:
                   - 3 blok `Conv2D (32, 64, 128, 3×3, same, ReLU)` + `MaxPooling2D (2×2)`
                   - `Flatten` → `Dropout (0.5)` → `Dense(256, ReLU, name='feature_vector_layer')` → `Dense(12, Softmax)`
                3. **Ekstraksi Fitur:** Output vektor **256-dimensi** dari `feature_vector_layer`.
                4. **Normalisasi & Kemiripan:** Normalisasi **L2** (`v / ||v||₂`), lalu **Cosine Similarity** (dot product) terhadap galeri `train/`.
                5. **Evaluasi:** Precision@K (K=1, 5, 10), Recall@K, mAP, Accuracy, dan F1-Score.
                """
            )

    with col_r:
        with st.container(border=True):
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
            st.dataframe(pd.DataFrame(class_rows), width="stretch", hide_index=True)

        with st.container(border=True):
            st.markdown("### Tautan Deployment")
            st.markdown(
                f"""
                - **Repository GitHub:** [ZakiAl45/CBIR_streamlit](https://github.com/ZakiAl45/CBIR_streamlit)
                - **Model Release:** [v1.0 — model_sekunder_skenario_1_model_2.keras]({DEFAULT_MODEL_URL})
                """
            )

st.markdown(
    '<div class="footer-note">CBIR Alat Musik Tradisional Indonesia • Universitas Muhammadiyah Malang (2026)</div>',
    unsafe_allow_html=True,
)