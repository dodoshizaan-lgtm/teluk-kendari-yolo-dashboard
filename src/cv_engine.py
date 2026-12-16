"""Mesin inferensi Computer Vision, analisis oklusi (IoU/IoMin), diagnostik NMS, dan pemrosesan video."""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "ultralytics_kendari_cfg"))

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch

CLASS_COLORS_RGB = {
    0: (37, 99, 235),     # perahu_kecil: Biru Kobalt
    1: (217, 119, 6),     # kapal_besar: Amber Tua
}
OCCLUSION_COLOR_RGB = (185, 28, 28)   # Crimson
SUPPRESSED_COLOR_RGB = (220, 38, 38)  # Merah terang untuk kandidat yang dibuang NMS


@st.cache_resource(show_spinner=False)
def load_yolo_model(weight_path: str):
    """Muat model Ultralytics YOLO sekali per path bobot."""
    from ultralytics import YOLO

    return YOLO(weight_path)


def compute_iou(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    """Hitung Intersection over Union (IoU) antara dua kotak [x1, y1, x2, y2]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def compute_iomin(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    """Hitung Intersection over Minimum Area (IoMin) untuk deteksi oklusi kapal."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    min_area = min(area_a, area_b)
    return float(inter / min_area) if min_area > 0.0 else 0.0


def analyze_occlusions(detections: list[dict], iomin_thr: float = 0.20) -> dict:
    """Audit pasangan kotak yang saling beroklusi memakai kriteria penelitian IoMin >= iomin_thr."""
    pairs: list[dict] = []
    max_iomin = 0.0
    max_iou = 0.0

    for i in range(len(detections)):
        for j in range(i + 1, len(detections)):
            da, db = detections[i], detections[j]
            iou_val = compute_iou(da["box"], db["box"])
            iomin_val = compute_iomin(da["box"], db["box"])
            max_iomin = max(max_iomin, iomin_val)
            max_iou = max(max_iou, iou_val)
            if iomin_val >= iomin_thr:
                ba, bb = da["box"], db["box"]
                union_box = [
                    min(ba[0], bb[0]),
                    min(ba[1], bb[1]),
                    max(ba[2], bb[2]),
                    max(ba[3], bb[3]),
                ]
                pairs.append(
                    {
                        "id_a": da["id"],
                        "id_b": db["id"],
                        "label_a": da["label"],
                        "label_b": db["label"],
                        "conf_a": da["conf"],
                        "conf_b": db["conf"],
                        "iou": round(iou_val, 4),
                        "iomin": round(iomin_val, 4),
                        "union_box": union_box,
                    }
                )

    pairs.sort(key=lambda x: x["iomin"], reverse=True)
    return {
        "status": "Beroklusi" if len(pairs) > 0 else "Renggang",
        "pair_count": len(pairs),
        "max_iomin": round(max_iomin, 4),
        "max_iou": round(max_iou, 4),
        "pairs": pairs,
    }


def run_detector(
    model,
    img_bgr: np.ndarray,
    conf: float = 0.25,
    iou: float | None = 0.60,
    imgsz: int = 640,
) -> dict:
    """Jalankan inferensi satu detektor dan kembalikan deteksi terstruktur serta latensi."""
    kwargs = {"conf": conf, "imgsz": imgsz, "verbose": False}
    if iou is not None:
        kwargs["iou"] = iou

    t0 = time.perf_counter()
    results = model.predict(img_bgr, **kwargs)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    res = results[0]
    speed = getattr(res, "speed", {}) or {}
    pre_ms = float(speed.get("preprocess", 0.0))
    inf_ms = float(speed.get("inference", 0.0))
    post_ms = float(speed.get("postprocess", 0.0))
    total_ms = pre_ms + inf_ms + post_ms
    if total_ms <= 0.0:
        total_ms = wall_ms
    fps = 1000.0 / total_ms if total_ms > 0.0 else 0.0

    detections: list[dict] = []
    counts = {"perahu_kecil": 0, "kapal_besar": 0}
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for idx, (box, c_val, cls_id) in enumerate(zip(xyxy, confs, clss), start=1):
            x1, y1, x2, y2 = [float(v) for v in box]
            label = model.names.get(int(cls_id), str(cls_id))
            if label in counts:
                counts[label] += 1
            detections.append(
                {
                    "id": idx,
                    "cls_id": int(cls_id),
                    "label": label,
                    "conf": round(float(c_val), 4),
                    "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "area": round(max(0.0, x2 - x1) * max(0.0, y2 - y1), 1),
                }
            )

    return {
        "detections": detections,
        "count": len(detections),
        "counts": counts,
        "pre_ms": round(pre_ms, 2),
        "inf_ms": round(inf_ms, 2),
        "post_ms": round(post_ms, 2),
        "total_ms": round(total_ms, 2),
        "fps": round(fps, 2),
    }


def _draw_dashed_rect(img: np.ndarray, pt1: tuple[int, int], pt2: tuple[int, int], color: tuple[int, int, int], thickness: int = 2, dash_len: int = 10) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash_len * 2):
        cv2.line(img, (x, y1), (min(x + dash_len, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y2), (min(x + dash_len, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash_len * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash_len, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2, min(y + dash_len, y2)), color, thickness, cv2.LINE_AA)


def draw_clean_detections(
    img_rgb: np.ndarray,
    detections: list[dict],
    occluded_pairs: list[dict] | None = None,
    show_grid: bool = False,
    grid_cells: int = 20,
    title_bar: str | None = None,
    override_color: tuple[int, int, int] | None = None,
    hide_labels: bool = False,
) -> np.ndarray:
    """Gambar kotak deteksi bersih dengan skala proporsional, opsional sorotan oklusi & grid YOLO."""
    canvas = img_rgb.copy()
    h, w = canvas.shape[:2]
    scale = max(0.45, min(1.05, max(w, h) / 1100.0))
    box_thick = max(2, int(round(2.4 * scale)))
    font_scale = max(0.40, 0.52 * scale)
    font_thick = max(1, int(round(1.3 * scale)))

    if show_grid and grid_cells > 1:
        for g in range(1, grid_cells):
            gx = int(round(g * w / grid_cells))
            gy = int(round(g * h / grid_cells))
            cv2.line(canvas, (gx, 0), (gx, h), (226, 232, 240), 1)
            cv2.line(canvas, (0, gy), (w, gy), (226, 232, 240), 1)

    if occluded_pairs:
        for pair in occluded_pairs:
            ux1, uy1, ux2, uy2 = [int(round(v)) for v in pair["union_box"]]
            pad = max(3, int(round(4 * scale)))
            _draw_dashed_rect(
                canvas,
                (max(0, ux1 - pad), max(0, uy1 - pad)),
                (min(w - 1, ux2 + pad), min(h - 1, uy2 + pad)),
                OCCLUSION_COLOR_RGB,
                thickness=max(2, box_thick),
                dash_len=max(6, int(round(10 * scale))),
            )

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["box"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        color = override_color or CLASS_COLORS_RGB.get(det.get("cls_id", 0), (37, 99, 235))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thick, cv2.LINE_AA)

        if not hide_labels:
            short_cls = "perahu" if det["label"] == "perahu_kecil" else "kapal"
            txt = f"#{det['id']} {short_cls} {det['conf']:.2f}"
            (tw, th), baseline = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
            pad_x, pad_y = 4, 3
            ly2 = y1 if y1 - (th + pad_y * 2) >= 0 else min(h - 1, y1 + th + pad_y * 2)
            ly1 = max(0, ly2 - (th + pad_y * 2))
            lx1 = max(0, min(x1, w - tw - pad_x * 2 - 1))
            lx2 = min(w - 1, lx1 + tw + pad_x * 2)
            cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), color, -1)
            cv2.putText(
                canvas,
                txt,
                (lx1 + pad_x, ly2 - pad_y - baseline // 2 + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                font_thick,
                cv2.LINE_AA,
            )

    if title_bar:
        bar_h = max(28, int(round(34 * scale)))
        header = np.full((bar_h, w, 3), 248, dtype=np.uint8)
        cv2.line(header, (0, bar_h - 1), (w, bar_h - 1), (203, 213, 225), 1)
        cv2.putText(
            header,
            title_bar,
            (10, int(bar_h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.48, 0.60 * scale),
            (15, 23, 42),
            max(1, font_thick),
            cv2.LINE_AA,
        )
        canvas = np.vstack([header, canvas])

    return canvas


def crop_occlusion_region(img_rgb: np.ndarray, union_box: list[float], pad_ratio: float = 0.35) -> np.ndarray:
    """Potong area zoom-in di sekitar pasangan kapal beroklusi."""
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = union_box
    bw = max(20.0, x2 - x1)
    bh = max(20.0, y2 - y1)
    cx1 = max(0, min(w - 2, int(round(x1 - bw * pad_ratio))))
    cy1 = max(0, min(h - 2, int(round(y1 - bh * pad_ratio))))
    cx2 = min(w, max(cx1 + 2, int(round(x2 + bw * pad_ratio))))
    cy2 = min(h, max(cy1 + 2, int(round(y2 + bh * pad_ratio))))
    return img_rgb[cy1:cy2, cx1:cx2]


def _greedy_nms_with_trace(candidates: list[dict], iou_thr: float) -> tuple[list[dict], pd.DataFrame]:
    """Jalankan Class-Aware Greedy NMS pada daftar kandidat mentah dan catat setiap iterasinya."""
    pool = sorted(candidates, key=lambda d: d["conf"], reverse=True)
    kept: list[dict] = []
    trace: list[dict] = []
    step = 1

    while pool:
        best = pool.pop(0)
        kept.append(best)
        surviving = []
        suppressed = 0
        max_iou_dropped = 0.0
        for other in pool:
            iou_val = compute_iou(best["box"], other["box"])
            if best["cls_id"] == other["cls_id"] and iou_val >= iou_thr:
                suppressed += 1
                max_iou_dropped = max(max_iou_dropped, iou_val)
            else:
                surviving.append(other)
        trace.append(
            {
                "Iterasi": step,
                "Kandidat": f"#{best['id']}",
                "Kelas": best["label"],
                "Confidence": best["conf"],
                "Kotak Dibuang": suppressed,
                "IoU Maks Dibuang": round(max_iou_dropped, 3),
            }
        )
        pool = surviving
        step += 1

    # Re-index ID rapi untuk visualisasi sesudah NMS
    kept_clean = []
    for idx, item in enumerate(kept, start=1):
        copy_item = dict(item)
        copy_item["id"] = idx
        kept_clean.append(copy_item)

    return kept_clean, pd.DataFrame(trace)


def extract_before_after_nms_live(
    model_y11,
    img_rgb: np.ndarray,
    conf: float = 0.25,
    iou_thr: float = 0.45,
    imgsz: int = 640,
) -> dict:
    """Ekstrak prediksi mentah YOLO11n sebelum NMS dan bandingkan langkah-demi-langkah sesudah NMS."""
    h, w = img_rgb.shape[:2]
    raw_candidates: list[dict] = []

    try:
        param = next(model_y11.model.parameters())
        device = param.device
        img_res = cv2.resize(img_rgb, (imgsz, imgsz))
        tensor = torch.from_numpy(img_res).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        if param.dtype == torch.float16:
            tensor = tensor.half()

        model_y11.model.eval()
        with torch.no_grad():
            raw_out = model_y11.model(tensor)
        raw_t = raw_out[0] if isinstance(raw_out, (list, tuple)) else raw_out
        raw_np = raw_t[0].float().cpu().numpy()
        if raw_np.shape[0] < raw_np.shape[1]:
            raw_np = raw_np.T

        cx, cy, bw, bh = raw_np[:, 0], raw_np[:, 1], raw_np[:, 2], raw_np[:, 3]
        cls_probs = raw_np[:, 4:]
        scores = cls_probs.max(axis=1)
        cls_ids = cls_probs.argmax(axis=1)
        mask = scores >= conf

        sx, sy = w / float(imgsz), h / float(imgsz)
        idxs = np.where(mask)[0]
        for k, idx in enumerate(idxs, start=1):
            x1 = max(0.0, float((cx[idx] - bw[idx] / 2.0) * sx))
            y1 = max(0.0, float((cy[idx] - bh[idx] / 2.0) * sy))
            x2 = min(float(w), float((cx[idx] + bw[idx] / 2.0) * sx))
            y2 = min(float(h), float((cy[idx] + bh[idx] / 2.0) * sy))
            cid = int(cls_ids[idx])
            raw_candidates.append(
                {
                    "id": k,
                    "cls_id": cid,
                    "label": model_y11.names.get(cid, str(cid)),
                    "conf": round(float(scores[idx]), 4),
                    "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "area": round(max(0.0, x2 - x1) * max(0.0, y2 - y1), 1),
                }
            )
    except Exception:
        # Fallback aman jika bentuk tensor internal berbeda
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        fallback = run_detector(model_y11, img_bgr, conf=conf, iou=0.99, imgsz=imgsz)
        raw_candidates = fallback["detections"]

    kept, trace_df = _greedy_nms_with_trace(raw_candidates, iou_thr=iou_thr)
    return {
        "raw_detections": raw_candidates,
        "kept_detections": kept,
        "raw_count": len(raw_candidates),
        "kept_count": len(kept),
        "suppressed_count": max(0, len(raw_candidates) - len(kept)),
        "trace_df": trace_df,
    }


def run_live_iou_sweep(
    model_y11,
    model_v10,
    img_bgr: np.ndarray,
    conf: float = 0.25,
    imgsz: int = 640,
    iomin_thr: float = 0.20,
) -> pd.DataFrame:
    """Uji sensitivitas ambang NMS IoU (0.30, 0.45, 0.60, 0.70) vs YOLOv10n pada gambar aktif."""
    rows: list[dict] = []
    for iou_val in (0.30, 0.45, 0.60, 0.70):
        res = run_detector(model_y11, img_bgr, conf=conf, iou=iou_val, imgsz=imgsz)
        occ = analyze_occlusions(res["detections"], iomin_thr=iomin_thr)
        rows.append(
            {
                "Model": "YOLO11n (NMS)",
                "NMS IoU": f"{iou_val:.2f}",
                "IoU Numerik": iou_val,
                "Total Deteksi": res["count"],
                "perahu_kecil": res["counts"]["perahu_kecil"],
                "kapal_besar": res["counts"]["kapal_besar"],
                "Pasangan Oklusi": occ["pair_count"],
                "Total Latensi (ms)": res["total_ms"],
            }
        )

    res_v10 = run_detector(model_v10, img_bgr, conf=conf, iou=None, imgsz=imgsz)
    occ_v10 = analyze_occlusions(res_v10["detections"], iomin_thr=iomin_thr)
    rows.append(
        {
            "Model": "YOLOv10n (NMS-Free)",
            "NMS IoU": "N/A",
            "IoU Numerik": None,
            "Total Deteksi": res_v10["count"],
            "perahu_kecil": res_v10["counts"]["perahu_kecil"],
            "kapal_besar": res_v10["counts"]["kapal_besar"],
            "Pasangan Oklusi": occ_v10["pair_count"],
            "Total Latensi (ms)": res_v10["total_ms"],
        }
    )
    return pd.DataFrame(rows)


def process_video_comparative(
    video_path: str,
    model_y11,
    model_v10,
    conf: float = 0.25,
    iou_thr: float = 0.60,
    imgsz: int = 640,
    max_frames: int = 120,
    frame_stride: int = 2,
    iomin_thr: float = 0.20,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[str, pd.DataFrame]:
    """Proses video input pengguna secara komparatif dan hasilkan video H.264 side-by-side + log per frame."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Gagal membuka berkas video.")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    half_w = 640
    half_h = max(240, int(round(src_h * (half_w / max(1, src_w)))))
    if half_h % 2 != 0:
        half_h += 1

    out_dir = Path(tempfile.gettempdir()) / "kendari_cv_video_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_dir / "temp_raw_sbs.mp4"
    final_mp4 = out_dir / f"kendari_sbs_{int(time.time())}.mp4"

    bar_h = 34
    out_h = half_h + bar_h
    if out_h % 2 != 0:
        out_h += 1
    out_fps = max(1.0, src_fps / max(1, frame_stride))

    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (half_w * 2, out_h))
    logs: list[dict] = []

    frame_idx = 0
    processed = 0
    est_target = max(1, min(max_frames, total_src_frames // max(1, frame_stride)) if total_src_frames > 0 else max_frames)

    try:
        while cap.isOpened() and processed < max_frames:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            if frame_idx % frame_stride != 0:
                frame_idx += 1
                continue

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res11 = run_detector(model_y11, frame_bgr, conf=conf, iou=iou_thr, imgsz=imgsz)
            res10 = run_detector(model_v10, frame_bgr, conf=conf, iou=None, imgsz=imgsz)
            occ11 = analyze_occlusions(res11["detections"], iomin_thr=iomin_thr)
            occ10 = analyze_occlusions(res10["detections"], iomin_thr=iomin_thr)

            vis11 = draw_clean_detections(
                frame_rgb,
                res11["detections"],
                occluded_pairs=occ11["pairs"],
                title_bar=f"YOLO11n (NMS {iou_thr:.2f}) | {res11['count']} det | {res11['total_ms']} ms",
            )
            vis10 = draw_clean_detections(
                frame_rgb,
                res10["detections"],
                occluded_pairs=occ10["pairs"],
                title_bar=f"YOLOv10n (NMS-Free) | {res10['count']} det | {res10['total_ms']} ms",
            )

            vis11_r = cv2.resize(vis11, (half_w, out_h))
            vis10_r = cv2.resize(vis10, (half_w, out_h))
            divider = np.full((out_h, 2, 3), 203, dtype=np.uint8)
            sbs_rgb = np.hstack([vis11_r[:, :-1], divider, vis10_r[:, 1:]])
            writer.write(cv2.cvtColor(sbs_rgb, cv2.COLOR_RGB2BGR))

            processed += 1
            logs.append(
                {
                    "frame_asli": frame_idx + 1,
                    "frame_uji": processed,
                    "detik": round(frame_idx / src_fps, 2),
                    "nms_det": res11["count"],
                    "free_det": res10["count"],
                    "nms_oklusi": occ11["pair_count"],
                    "free_oklusi": occ10["pair_count"],
                    "nms_tot_ms": res11["total_ms"],
                    "free_tot_ms": res10["total_ms"],
                }
            )
            if progress_cb is not None:
                progress_cb(min(1.0, processed / est_target), f"Memproses frame {processed}/{est_target}...")
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    # Transcode ke H.264 agar dapat diputar mulus di seluruh browser modern
    output_path = raw_mp4
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(raw_mp4),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 0:
            output_path = final_mp4
            raw_mp4.unlink(missing_ok=True)
    except Exception:
        pass

    return str(output_path), pd.DataFrame(logs)
