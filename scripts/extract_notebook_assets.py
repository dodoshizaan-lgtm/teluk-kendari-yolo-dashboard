"""
Ekstraktor aset autentik dari notebook Colab:
Analisis Komparatif Detektor Satu Tahap YOLO Berbasis NMS dan NMS-Free
untuk Deteksi Kapal Nelayan Beroklusi di Teluk Kendari.
"""

from __future__ import annotations

import base64
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = Path(
    r"C:/Users/ramad/.gemini/antigravity/brain/dad8e0d5-370a-43e7-93ee-f57906d5ac25/.user_uploaded/media_1797387699898_168dfd31.ipynb"
)
FIGURES_DIR = ROOT_DIR / "assets" / "figures"
SAMPLES_DIR = ROOT_DIR / "assets" / "samples"
DATA_DIR = ROOT_DIR / "data"

FIGURE_MAPPING: list[tuple[int, int, str]] = [
    (2, 1, "cell01_pratinjau_sumber_data.png"),
    (4, 1, "cell02_contact_sheet_test.png"),
    (6, 4, "cell03a_deduplikasi_dhash.png"),
    (6, 5, "cell03b_pratinjau_autolabel.png"),
    (9, 3, "cell04_eda_dataset.png"),
    (11, 1, "cell05_yolo11n_curves_cm.png"),
    (13, 1, "cell06_yolov10n_curves_cm.png"),
    (14, 0, "cell06_yolov10n_hd_curves.png"),
    (14, 1, "cell06_yolov10n_cm_norm.png"),
    (16, 1, "cell07_komparasi_training.png"),
    (16, 2, "cell07_yolo11n_hd_curves.png"),
    (16, 3, "cell07_yolov10n_hd_curves.png"),
    (17, 0, "cell07_best_epoch.png"),
    (19, 4, "cell08_evaluasi_sensitivitas_iou.png"),
    (21, 2, "cell09_profiling_fps_latensi.png"),
    (21, 3, "cell09_bukti_oklusi_1.png"),
    (21, 4, "cell09_bukti_oklusi_2.png"),
    (21, 5, "cell09_bukti_oklusi_3.png"),
    (21, 6, "cell09_bukti_oklusi_4.png"),
    (21, 7, "cell09_bukti_oklusi_5.png"),
    (23, 1, "cell10_klasifikasi_deteksi_segmentasi.png"),
    (25, 1, "cell11_grid_dan_iou_manual.png"),
    (27, 1, "cell12_before_after_nms.png"),
]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
EPOCH_RE = re.compile(
    r"^\s*(\d+)/120\s+([\d.]+)G\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s+640:"
)
VAL_RE = re.compile(
    r"^\s*all\s+88\s+909\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$"
)


def extract_figures(nb: dict) -> list[Path]:
    """Ekstrak seluruh 23 gambar PNG tertanam ke assets/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for cell_idx, out_idx, filename in FIGURE_MAPPING:
        out = nb["cells"][cell_idx]["outputs"][out_idx]
        b64_data = out["data"]["image/png"]
        raw_bytes = base64.b64decode(b64_data)
        dest = FIGURES_DIR / filename
        dest.write_bytes(raw_bytes)
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        saved.append(dest)
    return saved


def _contiguous_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Temukan rentang indeks kontigu bernilai True dengan panjang minimum."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, val in enumerate(mask):
        if val and start is None:
            start = idx
        elif not val and start is not None:
            if idx - start >= min_len:
                runs.append((start, idx))
            start = None
    if start is not None and len(mask) - start >= min_len:
        runs.append((start, len(mask)))
    return runs


def extract_sample_frames() -> list[Path]:
    """Potong 3 frame sampel bersih dari contact sheet Cell 2 ke assets/samples/."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    contact_path = FIGURES_DIR / "cell02_contact_sheet_test.png"
    img = Image.open(contact_path).convert("RGB")
    arr = np.array(img)
    # Mask piksel bukan putih bersih (latar matplotlib adalah ~255)
    non_white = np.any(arr < 245, axis=2)

    # Deteksi 2 baris dan 4 kolom panel citra (abaikan judul teks yang tipis)
    row_fraction = non_white.mean(axis=1)
    row_bands = _contiguous_runs(row_fraction > 0.40, min_len=150)

    col_fraction = non_white.mean(axis=0)
    col_bands = _contiguous_runs(col_fraction > 0.25, min_len=250)

    if len(row_bands) < 2 or len(col_bands) < 4:
        raise RuntimeError(
            f"Gagal mendeteksi grid 2x4 pada contact sheet: rows={row_bands}, cols={col_bands}"
        )

    # Pilih 3 panel representatif: Frame #00 (row0, col0), Frame #21 (row0, col3), Frame #44 (row1, col2)
    picks = [
        (0, 0, "teluk_kendari_sample_1.jpg"),
        (0, 3, "teluk_kendari_sample_2.jpg"),
        (1, 2, "teluk_kendari_sample_3.jpg"),
    ]
    saved_samples: list[Path] = []
    for r_idx, c_idx, out_name in picks:
        y0, y1 = row_bands[r_idx]
        x0, x1 = col_bands[c_idx]
        crop = img.crop((x0 + 2, y0 + 2, x1 - 2, y1 - 2))
        out_path = SAMPLES_DIR / out_name
        crop.save(out_path, quality=95)
        saved_samples.append(out_path)
    return saved_samples


def parse_training_log(cell: dict) -> pd.DataFrame:
    """Parse metrik per epoch (train loss & val mAP/P/R) dari output teks Ultralytics."""
    raw_text = "".join("".join(o.get("text", [])) for o in cell.get("outputs", []))
    clean_text = ANSI_RE.sub("", raw_text)
    lines = re.split(r"[\r\n]+", clean_text)

    records_by_epoch: dict[int, dict] = {}
    current_epoch: dict | None = None

    for line in lines:
        m_ep = EPOCH_RE.match(line)
        if m_ep:
            ep = int(m_ep.group(1))
            current_epoch = {
                "epoch": ep,
                "gpu_mem_gb": float(m_ep.group(2)),
                "box_loss": float(m_ep.group(3)),
                "cls_loss": float(m_ep.group(4)),
                "dfl_loss": float(m_ep.group(5)),
                "instances": int(m_ep.group(6)),
            }
            continue

        if current_epoch is not None:
            m_val = VAL_RE.match(line)
            if m_val:
                precision = float(m_val.group(1))
                recall = float(m_val.group(2))
                map50 = float(m_val.group(3))
                map50_95 = float(m_val.group(4))
                fitness = round(0.1 * map50 + 0.9 * map50_95, 6)
                current_epoch.update(
                    {
                        "precision": precision,
                        "recall": recall,
                        "map50": map50,
                        "map50_95": map50_95,
                        "fitness": fitness,
                    }
                )
                records_by_epoch[current_epoch["epoch"]] = current_epoch
                current_epoch = None

    df = pd.DataFrame(sorted(records_by_epoch.values(), key=lambda x: x["epoch"]))
    return df


def write_structured_datasets(nb: dict) -> None:
    """Tulis seluruh CSV dan JSON hasil penelitian terverifikasi ke folder data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Training epoch-by-epoch logs
    df_yolo11 = parse_training_log(nb["cells"][11])
    df_yolov10 = parse_training_log(nb["cells"][13])
    assert len(df_yolo11) == 108, f"YOLO11n harus 108 epoch, dapat {len(df_yolo11)}"
    assert len(df_yolov10) == 94, f"YOLOv10n harus 94 epoch, dapat {len(df_yolov10)}"
    df_yolo11.to_csv(DATA_DIR / "training_yolo11n.csv", index=False)
    df_yolov10.to_csv(DATA_DIR / "training_yolov10n.csv", index=False)

    # 2. Statistik dataset (Cell 9)
    df_stats = pd.DataFrame(
        [
            {
                "Split": "train",
                "Label Tampilan": "Train (Latih)",
                "Jumlah Gambar": 349,
                "perahu_kecil": 1436,
                "kapal_besar": 1857,
                "Total Kapal": 3293,
                "Rata-rata/Gambar": 9.44,
                "Background Kosong": 1,
            },
            {
                "Split": "valid",
                "Label Tampilan": "Validasi",
                "Jumlah Gambar": 88,
                "perahu_kecil": 419,
                "kapal_besar": 490,
                "Total Kapal": 909,
                "Rata-rata/Gambar": 10.33,
                "Background Kosong": 1,
            },
            {
                "Split": "test",
                "Label Tampilan": "Test Total",
                "Jumlah Gambar": 52,
                "perahu_kecil": 132,
                "kapal_besar": 199,
                "Total Kapal": 331,
                "Rata-rata/Gambar": 6.37,
                "Background Kosong": 0,
            },
            {
                "Split": "test_renggang",
                "Label Tampilan": "Subset Renggang",
                "Jumlah Gambar": 19,
                "perahu_kecil": 39,
                "kapal_besar": 52,
                "Total Kapal": 91,
                "Rata-rata/Gambar": 4.79,
                "Background Kosong": 0,
            },
            {
                "Split": "test_beroklusi",
                "Label Tampilan": "Subset Beroklusi",
                "Jumlah Gambar": 33,
                "perahu_kecil": 93,
                "kapal_besar": 147,
                "Total Kapal": 240,
                "Rata-rata/Gambar": 7.27,
                "Background Kosong": 0,
            },
        ]
    )
    df_stats.to_csv(DATA_DIR / "statistik_dataset.csv", index=False)

    # 3. Ringkasan training & validasi (Cells 11, 13, 16)
    df_train_summary = pd.DataFrame(
        [
            {
                "Model": "YOLO11n (NMS-Based)",
                "Paradigma": "One-to-Many + NMS",
                "Fused Layers": 101,
                "Parameter (Fused)": 2597294,
                "GFLOPs (Fused)": 6.4,
                "Ukuran Bobot (MB)": 5.5,
                "Total Epoch": 108,
                "Best Epoch (Fitness)": 88,
                "Durasi Training (Jam)": 0.080,
                "Fitness": 0.4661,
                "Val Precision": 0.6465,
                "Val Recall": 0.6674,
                "Val mAP@0.5": 0.6727,
                "Val mAP@0.5:0.95": 0.4431,
                "Val AP50 perahu_kecil": 0.722,
                "Val AP50 kapal_besar": 0.625,
                "Val AP50-95 perahu_kecil": 0.504,
                "Val AP50-95 kapal_besar": 0.381,
            },
            {
                "Model": "YOLOv10n (NMS-Free)",
                "Paradigma": "Dual Label Assignment (End-to-End)",
                "Fused Layers": 100,
                "Parameter (Fused)": 2280310,
                "GFLOPs (Fused)": 6.7,
                "Ukuran Bobot (MB)": 5.8,
                "Total Epoch": 94,
                "Best Epoch (Fitness)": 74,
                "Durasi Training (Jam)": 0.086,
                "Fitness": 0.4597,
                "Val Precision": 0.6460,
                "Val Recall": 0.6660,
                "Val mAP@0.5": 0.6696,
                "Val mAP@0.5:0.95": 0.4364,
                "Val AP50 perahu_kecil": 0.720,
                "Val AP50 kapal_besar": 0.618,
                "Val AP50-95 perahu_kecil": 0.502,
                "Val AP50-95 kapal_besar": 0.372,
            },
        ]
    )
    df_train_summary.to_csv(DATA_DIR / "ringkasan_training_validasi.csv", index=False)

    # 4. Validasi pemilihan NMS IoU tanpa data leakage (Cell 19)
    df_val_iou = pd.DataFrame(
        [
            {"NMS IoU": 0.30, "Precision": 0.672, "Recall": 0.660, "mAP@0.5": 0.6677, "mAP@0.5:0.95": 0.430, "Terpilih": False},
            {"NMS IoU": 0.45, "Precision": 0.676, "Recall": 0.666, "mAP@0.5": 0.6834, "mAP@0.5:0.95": 0.442, "Terpilih": False},
            {"NMS IoU": 0.60, "Precision": 0.663, "Recall": 0.669, "mAP@0.5": 0.6850, "mAP@0.5:0.95": 0.447, "Terpilih": True},
            {"NMS IoU": 0.70, "Precision": 0.647, "Recall": 0.667, "mAP@0.5": 0.6737, "mAP@0.5:0.95": 0.444, "Terpilih": False},
        ]
    )
    df_val_iou.to_csv(DATA_DIR / "validasi_iou_tuning.csv", index=False)

    # 5. Hasil evaluasi lengkap (15 baris, Cell 19)
    df_eval = pd.DataFrame(
        [
            {"Subset": "Test Total", "Model": "YOLO11n (NMS)", "NMS IoU": "0.3", "mAP@0.5 (conf=0.001)": 0.3027, "mAP@0.5:0.95 (conf=0.001)": 0.1187, "Precision (conf=0.25)": 0.3879, "Recall (conf=0.25)": 0.2971, "F1-Score (conf=0.25)": 0.3365, "AP50 perahu_kecil": 0.3262, "AP50 kapal_besar": 0.2791},
            {"Subset": "Test Total", "Model": "YOLO11n (NMS)", "NMS IoU": "0.45", "mAP@0.5 (conf=0.001)": 0.3091, "mAP@0.5:0.95 (conf=0.001)": 0.1208, "Precision (conf=0.25)": 0.3811, "Recall (conf=0.25)": 0.2996, "F1-Score (conf=0.25)": 0.3354, "AP50 perahu_kecil": 0.3299, "AP50 kapal_besar": 0.2883},
            {"Subset": "Test Total", "Model": "YOLO11n (NMS)", "NMS IoU": "0.6", "mAP@0.5 (conf=0.001)": 0.3006, "mAP@0.5:0.95 (conf=0.001)": 0.1249, "Precision (conf=0.25)": 0.3636, "Recall (conf=0.25)": 0.3034, "F1-Score (conf=0.25)": 0.3307, "AP50 perahu_kecil": 0.3227, "AP50 kapal_besar": 0.2785},
            {"Subset": "Test Total", "Model": "YOLO11n (NMS)", "NMS IoU": "0.7", "mAP@0.5 (conf=0.001)": 0.2848, "mAP@0.5:0.95 (conf=0.001)": 0.1269, "Precision (conf=0.25)": 0.3297, "Recall (conf=0.25)": 0.3034, "F1-Score (conf=0.25)": 0.3160, "AP50 perahu_kecil": 0.3035, "AP50 kapal_besar": 0.2661},
            {"Subset": "Test Total", "Model": "YOLOv10n (NMS-Free)", "NMS IoU": "N/A", "mAP@0.5 (conf=0.001)": 0.3124, "mAP@0.5:0.95 (conf=0.001)": 0.1337, "Precision (conf=0.25)": 0.4377, "Recall (conf=0.25)": 0.3031, "F1-Score (conf=0.25)": 0.3582, "AP50 perahu_kecil": 0.3246, "AP50 kapal_besar": 0.3002},
            {"Subset": "Subset Renggang", "Model": "YOLO11n (NMS)", "NMS IoU": "0.3", "mAP@0.5 (conf=0.001)": 0.3007, "mAP@0.5:0.95 (conf=0.001)": 0.1117, "Precision (conf=0.25)": 0.3662, "Recall (conf=0.25)": 0.2949, "F1-Score (conf=0.25)": 0.3267, "AP50 perahu_kecil": 0.3224, "AP50 kapal_besar": 0.2790},
            {"Subset": "Subset Renggang", "Model": "YOLO11n (NMS)", "NMS IoU": "0.45", "mAP@0.5 (conf=0.001)": 0.3119, "mAP@0.5:0.95 (conf=0.001)": 0.1126, "Precision (conf=0.25)": 0.3525, "Recall (conf=0.25)": 0.2949, "F1-Score (conf=0.25)": 0.3211, "AP50 perahu_kecil": 0.3408, "AP50 kapal_besar": 0.2829},
            {"Subset": "Subset Renggang", "Model": "YOLO11n (NMS)", "NMS IoU": "0.6", "mAP@0.5 (conf=0.001)": 0.2898, "mAP@0.5:0.95 (conf=0.001)": 0.1209, "Precision (conf=0.25)": 0.3280, "Recall (conf=0.25)": 0.2949, "F1-Score (conf=0.25)": 0.3105, "AP50 perahu_kecil": 0.3084, "AP50 kapal_besar": 0.2711},
            {"Subset": "Subset Renggang", "Model": "YOLO11n (NMS)", "NMS IoU": "0.7", "mAP@0.5 (conf=0.001)": 0.2723, "mAP@0.5:0.95 (conf=0.001)": 0.1194, "Precision (conf=0.25)": 0.2833, "Recall (conf=0.25)": 0.2949, "F1-Score (conf=0.25)": 0.2890, "AP50 perahu_kecil": 0.2866, "AP50 kapal_besar": 0.2579},
            {"Subset": "Subset Renggang", "Model": "YOLOv10n (NMS-Free)", "NMS IoU": "N/A", "mAP@0.5 (conf=0.001)": 0.2611, "mAP@0.5:0.95 (conf=0.001)": 0.1173, "Precision (conf=0.25)": 0.3603, "Recall (conf=0.25)": 0.2660, "F1-Score (conf=0.25)": 0.3061, "AP50 perahu_kecil": 0.2580, "AP50 kapal_besar": 0.2641},
            {"Subset": "Subset Beroklusi", "Model": "YOLO11n (NMS)", "NMS IoU": "0.3", "mAP@0.5 (conf=0.001)": 0.3098, "mAP@0.5:0.95 (conf=0.001)": 0.1277, "Precision (conf=0.25)": 0.3971, "Recall (conf=0.25)": 0.2986, "F1-Score (conf=0.25)": 0.3409, "AP50 perahu_kecil": 0.3324, "AP50 kapal_besar": 0.2872},
            {"Subset": "Subset Beroklusi", "Model": "YOLO11n (NMS)", "NMS IoU": "0.45", "mAP@0.5 (conf=0.001)": 0.3161, "mAP@0.5:0.95 (conf=0.001)": 0.1307, "Precision (conf=0.25)": 0.3929, "Recall (conf=0.25)": 0.3020, "F1-Score (conf=0.25)": 0.3415, "AP50 perahu_kecil": 0.3328, "AP50 kapal_besar": 0.2995},
            {"Subset": "Subset Beroklusi", "Model": "YOLO11n (NMS)", "NMS IoU": "0.6", "mAP@0.5 (conf=0.001)": 0.3104, "mAP@0.5:0.95 (conf=0.001)": 0.1321, "Precision (conf=0.25)": 0.3783, "Recall (conf=0.25)": 0.3073, "F1-Score (conf=0.25)": 0.3391, "AP50 perahu_kecil": 0.3302, "AP50 kapal_besar": 0.2906},
            {"Subset": "Subset Beroklusi", "Model": "YOLO11n (NMS)", "NMS IoU": "0.7", "mAP@0.5 (conf=0.001)": 0.2959, "mAP@0.5:0.95 (conf=0.001)": 0.1351, "Precision (conf=0.25)": 0.3502, "Recall (conf=0.25)": 0.3073, "F1-Score (conf=0.25)": 0.3274, "AP50 perahu_kecil": 0.3126, "AP50 kapal_besar": 0.2792},
            {"Subset": "Subset Beroklusi", "Model": "YOLOv10n (NMS-Free)", "NMS IoU": "N/A", "mAP@0.5 (conf=0.001)": 0.3502, "mAP@0.5:0.95 (conf=0.001)": 0.1511, "Precision (conf=0.25)": 0.4545, "Recall (conf=0.25)": 0.3187, "F1-Score (conf=0.25)": 0.3747, "AP50 perahu_kecil": 0.3581, "AP50 kapal_besar": 0.3423},
        ]
    )
    df_eval.to_csv(DATA_DIR / "hasil_evaluasi_lengkap.csv", index=False)

    # 6. Classification report per kelas + Confusion Matrix (Cell 28)
    df_per_kelas = pd.DataFrame(
        [
            {"Model": "YOLO11n (NMS, IoU=0.6)", "Kelas": "perahu_kecil", "AP@0.5 (%)": 32.27, "AP@0.5:0.95 (%)": 10.98, "Precision@0.25 (%)": 37.80, "Recall@0.25 (%)": 23.48, "F1@0.25 (%)": 28.97, "CM Benar (%)": 14.39, "CM Tertukar (%)": 43.94, "CM Terlewat/BG (%)": 41.67},
            {"Model": "YOLO11n (NMS, IoU=0.6)", "Kelas": "kapal_besar", "AP@0.5 (%)": 27.85, "AP@0.5:0.95 (%)": 14.00, "Precision@0.25 (%)": 34.91, "Recall@0.25 (%)": 37.19, "F1@0.25 (%)": 36.01, "CM Benar (%)": 32.16, "CM Tertukar (%)": 11.06, "CM Terlewat/BG (%)": 56.78},
            {"Model": "YOLOv10n (NMS-Free)", "Kelas": "perahu_kecil", "AP@0.5 (%)": 32.46, "AP@0.5:0.95 (%)": 13.52, "Precision@0.25 (%)": 53.12, "Recall@0.25 (%)": 12.88, "F1@0.25 (%)": 20.73, "CM Benar (%)": 3.79, "CM Tertukar (%)": 50.76, "CM Terlewat/BG (%)": 45.45},
            {"Model": "YOLOv10n (NMS-Free)", "Kelas": "kapal_besar", "AP@0.5 (%)": 30.02, "AP@0.5:0.95 (%)": 13.23, "Precision@0.25 (%)": 34.42, "Recall@0.25 (%)": 47.74, "F1@0.25 (%)": 40.00, "CM Benar (%)": 46.73, "CM Tertukar (%)": 0.50, "CM Terlewat/BG (%)": 52.76},
        ]
    )
    df_per_kelas.to_csv(DATA_DIR / "classification_report_per_kelas.csv", index=False)

    # 7. Evaluasi Class-Agnostic (Cell 28)
    df_agnostic = pd.DataFrame(
        [
            {"Model": "YOLO11n (NMS, IoU=0.6)", "2-Kelas mAP@0.5": 0.3006, "1-Kelas (Agnostic) mAP@0.5": 0.5380, "Selisih mAP@0.5": 0.2374, "2-Kelas mAP@0.5:0.95": 0.1249, "1-Kelas (Agnostic) mAP@0.5:0.95": 0.2329},
            {"Model": "YOLOv10n (NMS-Free)", "2-Kelas mAP@0.5": 0.3124, "1-Kelas (Agnostic) mAP@0.5": 0.5345, "Selisih mAP@0.5": 0.2221, "2-Kelas mAP@0.5:0.95": 0.1337, "1-Kelas (Agnostic) mAP@0.5:0.95": 0.2133},
        ]
    )
    df_agnostic.to_csv(DATA_DIR / "evaluasi_class_agnostic.csv", index=False)

    # 8. Profiling video penuh (Cell 21)
    df_video = pd.DataFrame(
        [
            {"Model": "YOLO11n (NMS IoU=0.6)", "Preprocess (ms)": 1.77, "Inference (ms)": 11.02, "Postprocess (ms)": 1.46, "Total Latensi (ms)": 14.25, "Rata-rata FPS": 70.17, "Rata-rata Deteksi/Frame": 5.68, "Total Frame": 5343, "Durasi Video (s)": 178.6, "Resolusi": "1920x1080"},
            {"Model": "YOLOv10n (NMS-Free)", "Preprocess (ms)": 1.64, "Inference (ms)": 9.15, "Postprocess (ms)": 1.36, "Total Latensi (ms)": 12.15, "Rata-rata FPS": 82.29, "Rata-rata Deteksi/Frame": 4.76, "Total Frame": 5343, "Durasi Video (s)": 178.6, "Resolusi": "1920x1080"},
        ]
    )
    df_video.to_csv(DATA_DIR / "ringkasan_latensi_video.csv", index=False)

    # 9. Kasus Hitungan Manual IoU (Cell 25)
    iou_cases = [
        {
            "id": "pasangan_1",
            "judul": "Pasangan 1: Ground Truth vs Prediksi YOLO11n",
            "deskripsi": "Mengukur akurasi lokalisasi kotak prediksi terhadap label Ground Truth pada kapal nelayan di tepi frame.",
            "label_a": "Box A (Ground Truth)",
            "label_b": "Box B (Prediksi YOLO11n)",
            "box_a": [1835.9, 355.7, 1919.4, 410.8],
            "box_b": [1843.3, 356.6, 1920.0, 409.7],
            "luas_a": 4601.2,
            "luas_b": 4068.9,
            "irisan": [1843.3, 356.6, 1919.4, 409.7],
            "luas_irisan": 4037.1,
            "luas_gabungan": 4633.0,
            "iou": 0.8714,
        },
        {
            "id": "pasangan_2",
            "judul": "Pasangan 2: Oklusi Antar 2 Kapal Ground Truth",
            "deskripsi": "Dua kapal berhimpitan nyata pada gambar. Jika detektor berbasis NMS memakai ambang IoU < 0.36, salah satu kapal berisiko terhapus keliru oleh NMS.",
            "label_a": "Box A (Kapal Belakang)",
            "label_b": "Box B (Kapal Depan)",
            "box_a": [1167.3, 348.1, 1312.3, 407.4],
            "box_b": [1167.3, 385.5, 1308.4, 407.4],
            "luas_a": 8591.9,
            "luas_b": 3101.9,
            "irisan": [1167.3, 385.5, 1308.4, 407.4],
            "luas_irisan": 3093.1,
            "luas_gabungan": 8600.7,
            "iou": 0.3596,
        },
    ]
    (DATA_DIR / "iou_manual_cases.json").write_text(
        json.dumps(iou_cases, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 10. Log Manual NMS (Cell 27)
    nms_log = {
        "total_kandidat_mentah": 27,
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
        "total_tersisa": 6,
        "iterasi": [
            {"Iterasi": 1, "Kandidat Dipilih": "#11", "Kelas": "kapal_besar", "Confidence": 0.666, "Kotak Dibuang": 9, "IoU Maks Dibuang": 0.990},
            {"Iterasi": 2, "Kandidat Dipilih": "#9", "Kelas": "kapal_besar", "Confidence": 0.464, "Kotak Dibuang": 6, "IoU Maks Dibuang": 0.910},
            {"Iterasi": 3, "Kandidat Dipilih": "#26", "Kelas": "kapal_besar", "Confidence": 0.364, "Kotak Dibuang": 1, "IoU Maks Dibuang": 0.916},
            {"Iterasi": 4, "Kandidat Dipilih": "#3", "Kelas": "kapal_besar", "Confidence": 0.355, "Kotak Dibuang": 3, "IoU Maks Dibuang": 0.900},
            {"Iterasi": 5, "Kandidat Dipilih": "#25", "Kelas": "kapal_besar", "Confidence": 0.324, "Kotak Dibuang": 0, "IoU Maks Dibuang": 0.000},
            {"Iterasi": 6, "Kandidat Dipilih": "#18", "Kelas": "perahu_kecil", "Confidence": 0.302, "Kotak Dibuang": 2, "IoU Maks Dibuang": 0.898},
        ],
    }
    (DATA_DIR / "nms_manual_log.json").write_text(
        json.dumps(nms_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> None:
    if not NOTEBOOK_PATH.exists():
        raise FileNotFoundError(f"Notebook tidak ditemukan: {NOTEBOOK_PATH}")
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    figs = extract_figures(nb)
    samples = extract_sample_frames()
    write_structured_datasets(nb)
    print(f"Berhasil ekstrak {len(figs)} gambar ke {FIGURES_DIR}")
    print(f"Berhasil potong {len(samples)} gambar sampel ke {SAMPLES_DIR}")
    print(f"Seluruh dataset terstruktur ditulis ke {DATA_DIR}")


if __name__ == "__main__":
    main()
