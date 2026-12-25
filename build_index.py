"""
Skrip sekali jalan (di lokal) untuk membangun indeks fitur CBIR, thumbnail galeri,
dan contoh query uji dari model terbaik Skenario 1 Sekunder Model 2.

Penggunaan:
    python web/build_index.py
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import tensorflow as tf


IMG_SIZE = (224, 224)
BATCH_SIZE = 64
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FEATURE_LAYER_NAME = "feature_vector_layer"


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (vectors / norms).astype(np.float32)


def preprocess_pil(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img).convert("RGB")
    img_resized = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img_resized, dtype=np.float32) / 255.0
    return arr


def build_feature_extractor(model: tf.keras.Model) -> tf.keras.Model:
    # Pastikan graph Sequential terinisialisasi pada Keras 3
    if not getattr(model, "built", False):
        model.build((None, IMG_SIZE[0], IMG_SIZE[1], 3))
    try:
        inputs = model.inputs if model.inputs else model.layers[0].input
        feature_output = model.get_layer(FEATURE_LAYER_NAME).output
        return tf.keras.Model(inputs=inputs, outputs=feature_output)
    except Exception:
        # Fallback aman untuk Keras 3 Sequential
        sub_layers = []
        for layer in model.layers:
            sub_layers.append(layer)
            if layer.name == FEATURE_LAYER_NAME:
                break
        return tf.keras.Sequential(sub_layers)


def extract_batches(
    model: tf.keras.Model,
    feature_extractor: tf.keras.Model,
    image_paths: list[Path],
) -> tuple[np.ndarray, np.ndarray]:
    all_feats = []
    all_probs = []
    for start in range(0, len(image_paths), BATCH_SIZE):
        batch_paths = image_paths[start : start + BATCH_SIZE]
        batch_arr = []
        for p in batch_paths:
            with Image.open(p) as im:
                batch_arr.append(preprocess_pil(im))
        x = np.stack(batch_arr, axis=0)
        feats = feature_extractor.predict(x, verbose=0)
        probs = model.predict(x, verbose=0)
        all_feats.append(feats)
        all_probs.append(probs)

    feats_np = l2_normalize(np.vstack(all_feats))
    probs_np = np.vstack(all_probs).astype(np.float32)
    return feats_np, probs_np


def main() -> None:
    web_dir = Path(__file__).resolve().parent
    repo_root = web_dir.parent

    model_path = repo_root / "results" / "model_sekunder_skenario_1_model_2.keras"
    train_dir = repo_root / "data" / "dataset_sekunder" / "train"
    valid_dir = repo_root / "data" / "dataset_sekunder" / "valid"
    test_dir = repo_root / "data" / "dataset_sekunder" / "test"

    index_dir = web_dir / "index"
    thumbs_dir = web_dir / "gallery_thumbs"
    queries_dir = web_dir / "sample_queries"
    metrics_dir = web_dir / "metrics"

    for d in (index_dir, thumbs_dir, queries_dir, metrics_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model tidak ditemukan di: {model_path}")
    if not train_dir.exists():
        raise FileNotFoundError(f"Folder train tidak ditemukan di: {train_dir}")

    print(f"[INFO] Memuat model: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)
    feature_extractor = build_feature_extractor(model)

    class_names = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    print(f"[INFO] Jumlah kelas terdeteksi: {len(class_names)}")

    # 1. Proses Galeri (train/) -> thumbnail 224x224 + fitur 256-dim L2-normalized
    gallery_records = []
    gallery_paths: list[Path] = []
    global_idx = 0

    for cls_name in class_names:
        cls_train_dir = train_dir / cls_name
        cls_thumb_dir = thumbs_dir / cls_name
        cls_thumb_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(
            [p for p in cls_train_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
        )
        for p in files:
            item_id = f"gal_{global_idx:05d}"
            thumb_file = cls_thumb_dir / f"{item_id}.jpg"
            with Image.open(p) as im:
                im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                im_thumb = im_rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
                im_thumb.save(thumb_file, format="JPEG", quality=80, optimize=True)

            rel_thumb = f"gallery_thumbs/{cls_name}/{item_id}.jpg"
            gallery_records.append(
                {
                    "id": item_id,
                    "label": cls_name,
                    "orig_name": p.name,
                    "thumb_path": rel_thumb,
                }
            )
            gallery_paths.append(p)
            global_idx += 1

    print(f"[INFO] Mengekstrak fitur galeri ({len(gallery_paths)} gambar)...")
    gallery_feats, _ = extract_batches(model, feature_extractor, gallery_paths)
    np.save(index_dir / "s1_m2_gallery_features.npy", gallery_feats)
    pd.DataFrame(gallery_records).to_csv(index_dir / "gallery_meta.csv", index=False, encoding="utf-8-sig")
    print(f"[SUKSES] Fitur galeri disimpan: {gallery_feats.shape}")

    # 2. Proses Contoh Query Uji (1 gambar per kelas dari valid/, fallback test/)
    sample_records = []
    sample_paths: list[Path] = []

    for cls_idx, cls_name in enumerate(class_names):
        chosen_file = None
        for candidate_root in (valid_dir, test_dir):
            cls_dir = candidate_root / cls_name
            if cls_dir.exists():
                files = sorted(
                    [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS]
                )
                if files:
                    chosen_file = files[0]
                    break
        if chosen_file is None:
            raise FileNotFoundError(f"Tidak ditemukan gambar valid/test untuk kelas: {cls_name}")

        cls_q_dir = queries_dir / cls_name
        cls_q_dir.mkdir(parents=True, exist_ok=True)
        sample_id = f"qry_{cls_idx:02d}"
        out_q_file = cls_q_dir / f"{sample_id}.jpg"

        with Image.open(chosen_file) as im:
            im_rgb = ImageOps.exif_transpose(im).convert("RGB")
            im_resized = im_rgb.resize(IMG_SIZE, Image.Resampling.BILINEAR)
            im_resized.save(out_q_file, format="JPEG", quality=85, optimize=True)

        rel_query = f"sample_queries/{cls_name}/{sample_id}.jpg"
        sample_records.append(
            {
                "id": sample_id,
                "label": cls_name,
                "orig_name": chosen_file.name,
                "query_path": rel_query,
            }
        )
        sample_paths.append(chosen_file)

    print(f"[INFO] Mengekstrak fitur sample queries ({len(sample_paths)} gambar)...")
    sample_feats, sample_probs = extract_batches(model, feature_extractor, sample_paths)

    for i, rec in enumerate(sample_records):
        pred_idx = int(np.argmax(sample_probs[i]))
        rec["pred_label"] = class_names[pred_idx]
        rec["pred_conf"] = round(float(sample_probs[i, pred_idx]) * 100.0, 2)

    np.save(index_dir / "s1_m2_sample_features.npy", sample_feats)
    df_sample = pd.DataFrame(sample_records)
    df_sample.to_csv(index_dir / "sample_meta.csv", index=False, encoding="utf-8-sig")
    print("[SUKSES] Fitur sample queries disimpan:")
    print(df_sample[["id", "label", "pred_label", "pred_conf"]].to_string(index=False))

    # 3. Salin seluruh file rekap_hasil_*.csv dari results/
    copied = 0
    for csv_file in (repo_root / "results").rglob("rekap_hasil_*.csv"):
        dest = metrics_dir / csv_file.name
        dest.write_bytes(csv_file.read_bytes())
        copied += 1
    print(f"[INFO] Menyalin {copied} file metrik CSV ke {metrics_dir}")


if __name__ == "__main__":
    main()
