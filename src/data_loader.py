"""Utilitas pemuatan dataset terverifikasi dan aset gambar secara ter-cache."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
FIGURES_DIR = ROOT_DIR / "assets" / "figures"
SAMPLES_DIR = ROOT_DIR / "assets" / "samples"
VIDEO_DIR = ROOT_DIR / "assets" / "video"
WEIGHTS_DIR = ROOT_DIR / "weights"


def get_figure_path(filename: str) -> Path:
    """Kembalikan path absolut ke gambar figur hasil notebook."""
    return FIGURES_DIR / filename


def get_sample_paths() -> list[Path]:
    """Kembalikan daftar path gambar sampel Teluk Kendari yang tersedia."""
    if not SAMPLES_DIR.exists():
        return []
    return sorted(SAMPLES_DIR.glob("*.jpg")) + sorted(SAMPLES_DIR.glob("*.png"))


def get_demo_video_path() -> Path | None:
    """Kembalikan path video demo side-by-side jika sudah ditempatkan di assets/video/."""
    if not VIDEO_DIR.exists():
        return None
    for candidate in ["demo_side_by_side_kendari_h264.mp4", "demo_side_by_side_kendari.mp4"]:
        path = VIDEO_DIR / candidate
        if path.exists():
            return path
    mp4s = sorted(VIDEO_DIR.glob("*.mp4"))
    return mp4s[0] if mp4s else None


@st.cache_data
def load_statistik_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "statistik_dataset.csv")


@st.cache_data
def load_training_summary() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "ringkasan_training_validasi.csv")


@st.cache_data
def load_training_curves() -> tuple[pd.DataFrame, pd.DataFrame]:
    df11 = pd.read_csv(DATA_DIR / "training_yolo11n.csv")
    df10 = pd.read_csv(DATA_DIR / "training_yolov10n.csv")
    return df11, df10


@st.cache_data
def load_validation_iou_tuning() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "validasi_iou_tuning.csv")


@st.cache_data
def load_evaluation_results() -> pd.DataFrame:
    return pd.read_csv(
        DATA_DIR / "hasil_evaluasi_lengkap.csv",
        dtype={"NMS IoU": str},
        keep_default_na=False,
    )


@st.cache_data
def load_classification_report() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "classification_report_per_kelas.csv")


@st.cache_data
def load_class_agnostic_eval() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "evaluasi_class_agnostic.csv")


@st.cache_data
def load_video_latency_summary() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "ringkasan_latensi_video.csv")


@st.cache_data
def load_video_profiling_per_frame() -> pd.DataFrame | None:
    path = DATA_DIR / "profiling_video_teluk_kendari.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def get_model_status() -> dict:
    """Kembalikan status keberadaan dan ukuran aset biner Drive (bobot .pt, video, profiling CSV)."""
    y11_path = WEIGHTS_DIR / "yolo11n_nms_best.pt"
    v10_path = WEIGHTS_DIR / "yolov10n_nmsfree_best.pt"
    vid_path = get_demo_video_path()
    pf_path = DATA_DIR / "profiling_video_teluk_kendari.csv"
    return {
        "yolo11n_exists": y11_path.exists(),
        "yolo11n_mb": round(y11_path.stat().st_size / (1024 * 1024), 2) if y11_path.exists() else 0.0,
        "yolov10n_exists": v10_path.exists(),
        "yolov10n_mb": round(v10_path.stat().st_size / (1024 * 1024), 2) if v10_path.exists() else 0.0,
        "video_exists": vid_path is not None,
        "video_mb": round(vid_path.stat().st_size / (1024 * 1024), 2) if vid_path is not None else 0.0,
        "profiling_exists": pf_path.exists(),
    }


def get_active_weight_paths(session_state: dict) -> tuple[str | None, str | None, bool]:
    """Kembalikan path bobot aktif (prioritas unggahan kustom jika valid, default bobot Drive lokal)."""
    custom_y11 = session_state.get("custom_y11_path")
    custom_v10 = session_state.get("custom_v10_path")
    local_y11 = WEIGHTS_DIR / "yolo11n_nms_best.pt"
    local_v10 = WEIGHTS_DIR / "yolov10n_nmsfree_best.pt"

    y11 = custom_y11 if custom_y11 and Path(custom_y11).exists() else (str(local_y11) if local_y11.exists() else None)
    v10 = custom_v10 if custom_v10 and Path(custom_v10).exists() else (str(local_v10) if local_v10.exists() else None)
    is_custom = bool((custom_y11 and Path(custom_y11).exists()) or (custom_v10 and Path(custom_v10).exists()))
    return y11, v10, is_custom


@st.cache_data
def load_iou_manual_cases() -> list[dict]:
    return json.loads((DATA_DIR / "iou_manual_cases.json").read_text(encoding="utf-8"))


@st.cache_data
def load_nms_manual_log() -> dict:
    return json.loads((DATA_DIR / "nms_manual_log.json").read_text(encoding="utf-8"))
