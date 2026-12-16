"""Workspace 1: Deteksi & Analisis Oklusi Kapal (Input Gambar Tunggal, Kamera, Batch, dan Diagnostik NMS Live)."""

from __future__ import annotations

import hashlib
import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.charts import make_batch_comparison_chart, make_live_iou_sweep_chart
from src.cv_engine import (
    OCCLUSION_COLOR_RGB,
    analyze_occlusions,
    crop_occlusion_region,
    draw_clean_detections,
    extract_before_after_nms_live,
    load_yolo_model,
    run_detector,
    run_live_iou_sweep,
)
from src.data_loader import WEIGHTS_DIR, get_active_weight_paths, get_model_status, get_sample_paths
from src.styles import render_class_legend, render_page_header, render_stat_box, render_tech_note


def _save_temp_weight(uploaded_file, prefix: str) -> str:
    tmp_dir = Path(tempfile.gettempdir()) / "kendari_wb_weights"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    dst = tmp_dir / f"{prefix}_{uploaded_file.name}"
    dst.write_bytes(uploaded_file.getvalue())
    return str(dst)


_SAMPLE_OPTIONS = [
    ("Pelabuhan 1", "teluk_kendari_pelabuhan_1.jpg"),
    ("Pelabuhan 2", "teluk_kendari_pelabuhan_2.jpg"),
    ("Pelabuhan 3", "teluk_kendari_pelabuhan_3.jpg"),
    ("Teluk 1", "teluk_kendari_sample_1.jpg"),
    ("Teluk 2", "teluk_kendari_sample_2.jpg"),
    ("Teluk 3", "teluk_kendari_sample_3.jpg"),
]


def _render_single_image_tab(y11_path: str, v10_path: str) -> None:
    sample_paths = sorted(
        get_sample_paths(),
        key=lambda p: (0 if "pelabuhan" in p.name else 1, p.name),
    )
    sample_map = {p.name: p for p in sample_paths}
    label_to_file = {lbl: fn for lbl, fn in _SAMPLE_OPTIONS if fn in sample_map}
    for fn in sample_map:
        if fn not in label_to_file.values():
            label_to_file[fn] = fn
    sample_labels = list(label_to_file.keys())

    selected_pil: Image.Image | None = None
    selected_name = "input.jpg"

    with st.container(border=True):
        c_src, c_ctrl = st.columns([1.05, 1.50], gap="large")
        with c_src:
            src_mode = st.radio(
                "Sumber Citra Uji",
                options=["Unggah Gambar", "Sampel Teluk Kendari", "Kamera"],
                index=1 if sample_paths else 0,
                horizontal=True,
                key="wb_src_mode",
            )
            if src_mode == "Unggah Gambar":
                up_file = st.file_uploader(
                    "Pilih berkas citra kapal/pelabuhan (JPG, PNG, WEBP)",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="single_img_upload",
                )
                if up_file is not None:
                    try:
                        selected_pil = Image.open(up_file).convert("RGB")
                        selected_name = up_file.name
                    except Exception as exc:
                        st.error(f"Gagal membaca gambar unggahan: {exc}")
                        return
            elif src_mode == "Sampel Teluk Kendari" and sample_paths:
                default_lbl = st.session_state.get("active_sample_label", sample_labels[0])
                if default_lbl not in label_to_file:
                    default_lbl = sample_labels[0]
                choice_lbl = st.radio(
                    "Pilih Citra Sampel Lapangan",
                    options=sample_labels,
                    index=sample_labels.index(default_lbl),
                    horizontal=True,
                    key="single_sample_radio",
                )
                st.session_state["active_sample_label"] = choice_lbl
                choice_name = label_to_file[choice_lbl]
                choice_path = sample_map[choice_name]
                selected_pil = Image.open(choice_path).convert("RGB")
                selected_name = choice_path.name
                st.caption(f"Sampel aktif: `{selected_name}`")
            else:
                cam_file = st.camera_input("Ambil Foto Langsung", key="single_cam_input")
                if cam_file is not None:
                    try:
                        selected_pil = Image.open(cam_file).convert("RGB")
                        selected_name = "kamera_capture.jpg"
                    except Exception as exc:
                        st.error(f"Gagal membaca tangkapan kamera: {exc}")
                        return

        with c_ctrl:
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                conf_thr = st.slider("Confidence", 0.05, 0.90, 0.25, 0.05, key="wb_conf")
            with p2:
                iou_thr = st.slider("NMS IoU", 0.10, 0.90, 0.60, 0.05, key="wb_iou")
            with p3:
                iomin_thr = st.slider("IoMin Oklusi", 0.10, 0.60, 0.20, 0.05, key="wb_iomin")
            with p4:
                imgsz = st.select_slider("Resolusi", options=[320, 480, 640], value=640, key="wb_imgsz")

            o1, o2, o3 = st.columns([1.2, 0.9, 0.9])
            with o1:
                grid_mode = st.selectbox(
                    "Overlay Grid YOLO",
                    options=["Nonaktif", "Grid P5 (20×20)", "Grid P4 (40×40)"],
                    index=0,
                    key="wb_grid_mode",
                )
            with o2:
                show_occ_box = st.checkbox("Sorot Oklusi", value=True, key="wb_show_occ")
            with o3:
                hide_lbl = st.checkbox("Sembunyikan Label", value=False, key="wb_hide_lbl")

    if selected_pil is None:
        st.info("Unggah gambar atau pilih sampel Teluk Kendari untuk memulai deteksi komparatif.")
        return

    img_rgb = np.array(selected_pil)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_hash = hashlib.md5(img_rgb.tobytes()).hexdigest()[:12]
    cache_key = (img_hash, y11_path, v10_path, conf_thr, iou_thr, imgsz, iomin_thr)

    model_y11 = load_yolo_model(y11_path)
    model_v10 = load_yolo_model(v10_path)

    if st.session_state.get("single_cache_key") != cache_key:
        with st.spinner(f"Mendeteksi kapal pada {selected_name}..."):
            res11 = run_detector(model_y11, img_bgr, conf=conf_thr, iou=iou_thr, imgsz=imgsz)
            res10 = run_detector(model_v10, img_bgr, conf=conf_thr, iou=None, imgsz=imgsz)
            occ11 = analyze_occlusions(res11["detections"], iomin_thr=iomin_thr)
            occ10 = analyze_occlusions(res10["detections"], iomin_thr=iomin_thr)
        st.session_state["single_cache_key"] = cache_key
        st.session_state["single_cache_val"] = (res11, res10, occ11, occ10)
    else:
        res11, res10, occ11, occ10 = st.session_state["single_cache_val"]

    # Simpan deteksi terbaru untuk dipakai di halaman Inspektor IoU
    st.session_state["last_detections"] = {
        "image_name": selected_name,
        "width": img_rgb.shape[1],
        "height": img_rgb.shape[0],
        "y11": res11["detections"],
        "v10": res10["detections"],
    }

    show_grid = grid_mode != "Nonaktif"
    grid_cells = 20 if "20" in grid_mode else 40

    ann11 = draw_clean_detections(
        img_rgb,
        res11["detections"],
        occluded_pairs=occ11["pairs"] if show_occ_box else None,
        show_grid=show_grid,
        grid_cells=grid_cells,
        hide_labels=hide_lbl,
    )
    ann10 = draw_clean_detections(
        img_rgb,
        res10["detections"],
        occluded_pairs=occ10["pairs"] if show_occ_box else None,
        show_grid=show_grid,
        grid_cells=grid_cells,
        hide_labels=hide_lbl,
    )

    # Ringkasan Status Komparatif Atas
    overall_status = "Beroklusi (Padat)" if (occ11["pair_count"] > 0 or occ10["pair_count"] > 0) else "Renggang"
    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        render_stat_box("Citra Input", f"{img_rgb.shape[1]}×{img_rgb.shape[0]} px", selected_name, "slate")
    with s2:
        render_stat_box("Kondisi Perairan", overall_status, f"Kriteria IoMin >= {iomin_thr:.2f}", "red" if overall_status.startswith("Beroklusi") else "teal")
    with s3:
        render_stat_box("YOLO11n (NMS)", f"{res11['count']} kapal", f"perahu: {res11['counts']['perahu_kecil']} | kapal: {res11['counts']['kapal_besar']} | {res11['total_ms']} ms", "blue")
    with s4:
        render_stat_box("YOLOv10n (NMS-Free)", f"{res10['count']} kapal", f"perahu: {res10['counts']['perahu_kecil']} | kapal: {res10['counts']['kapal_besar']} | {res10['total_ms']} ms", "teal")
    with s5:
        render_stat_box("Pasangan Oklusi", f"{occ11['pair_count']} vs {occ10['pair_count']}", f"Maks IoMin: {max(occ11['max_iomin'], occ10['max_iomin']):.3f}", "amber")

    st.markdown('<div class="section-title">Perbandingan Visual Deteksi Side-by-Side</div>', unsafe_allow_html=True)
    render_class_legend()
    col_l, col_r = st.columns(2, gap="large")
    with col_l:
        st.caption(f"YOLO11n (NMS IoU={iou_thr:.2f}) — {res11['count']} objek | {res11['total_ms']} ms ({res11['fps']} FPS)")
        st.image(ann11, width="stretch")
    with col_r:
        st.caption(f"YOLOv10n (NMS-Free) — {res10['count']} objek | {res10['total_ms']} ms ({res10['fps']} FPS)")
        st.image(ann10, width="stretch")

    # Ekspor hasil perbandingan & tabel
    exp1, exp2, exp3 = st.columns(3)
    with exp1:
        export_11 = draw_clean_detections(img_rgb, res11["detections"], occ11["pairs"] if show_occ_box else None, title_bar=f"YOLO11n (NMS {iou_thr:.2f}) | {res11['count']} det")
        export_10 = draw_clean_detections(img_rgb, res10["detections"], occ10["pairs"] if show_occ_box else None, title_bar=f"YOLOv10n (NMS-Free) | {res10['count']} det")
        combined = np.hstack([export_11, export_10])
        buf_png = io.BytesIO()
        Image.fromarray(combined).save(buf_png, format="PNG")
        st.download_button(
            "Unduh Perbandingan Side-by-Side (PNG)",
            data=buf_png.getvalue(),
            file_name=f"komparasi_{Path(selected_name).stem}.png",
            mime="image/png",
            width="stretch",
        )

    det_cols = ["Model", "id", "cls_id", "label", "conf", "box", "area"]
    det_rows = (
        [{"Model": "YOLO11n (NMS)", **d} for d in res11["detections"]]
        + [{"Model": "YOLOv10n (NMS-Free)", **d} for d in res10["detections"]]
    )
    df_all_det = pd.DataFrame(det_rows) if det_rows else pd.DataFrame(columns=det_cols)
    with exp2:
        st.download_button(
            "Unduh Koordinat Deteksi (CSV)",
            data=df_all_det.to_csv(index=False).encode("utf-8"),
            file_name=f"deteksi_{Path(selected_name).stem}.csv",
            mime="text/csv",
            width="stretch",
        )

    # Panel Analisis Lanjutan pada Gambar Ini
    st.markdown('<div class="section-title">Diagnostik Lanjutan pada Gambar Ini</div>', unsafe_allow_html=True)
    diag_t1, diag_t2, diag_t3, diag_t4 = st.tabs(
        [
            "Inspeksi Zoom-In Oklusi",
            "Before / After NMS Live",
            "Uji Sensitivitas IoU Live",
            "Tabel Koordinat Bounding Box",
        ]
    )

    with diag_t1:
        all_pairs = [("YOLOv10n", p) for p in occ10["pairs"]] + [("YOLO11n", p) for p in occ11["pairs"]]
        if not all_pairs:
            st.info(
                f"Tidak ditemukan pasangan kotak dengan IoMin >= {iomin_thr:.2f} pada gambar ini (skenario Renggang). "
                "Turunkan ambang IoMin atau Confidence jika ingin menginspeksi kotak yang berdekatan."
            )
        else:
            pair_labels = [
                f"[{mdl}] #{p['id_a']} ({p['label_a']}) vs #{p['id_b']} ({p['label_b']}) — IoMin={p['iomin']:.3f}, IoU={p['iou']:.3f}"
                for mdl, p in all_pairs
            ]
            pick_idx = st.selectbox(
                "Pilih Pasangan Oklusi untuk Zoom-In",
                options=list(range(len(all_pairs))),
                format_func=lambda i: pair_labels[i],
                key=f"occ_pair_{img_hash}_{len(all_pairs)}",
            )
            if pick_idx is None or pick_idx >= len(all_pairs):
                pick_idx = 0
            _, chosen_pair = all_pairs[pick_idx]
            z1, z2 = st.columns(2, gap="large")
            with z1:
                st.caption("Zoom Area Oklusi — YOLO11n (NMS)")
                st.image(crop_occlusion_region(ann11, chosen_pair["union_box"]), width="stretch")
            with z2:
                st.caption("Zoom Area Oklusi — YOLOv10n (NMS-Free)")
                st.image(crop_occlusion_region(ann10, chosen_pair["union_box"]), width="stretch")

            df_pairs = pd.DataFrame(
                [
                    {
                        "Detektor": mdl,
                        "Pasangan": f"#{p['id_a']} vs #{p['id_b']}",
                        "Kelas": f"{p['label_a']} / {p['label_b']}",
                        "IoU": p["iou"],
                        "IoMin": p["iomin"],
                    }
                    for mdl, p in all_pairs
                ]
            )
            st.dataframe(df_pairs, width="stretch", hide_index=True)

    with diag_t2:
        st.caption(
            f"Ekstraksi kandidat mentah langsung dari forward-pass YOLO11n sebelum NMS (conf >= {conf_thr:.2f}), "
            f"lalu dibandingkan terhadap Greedy NMS (IoU={iou_thr:.2f}) dan keluaran end-to-end YOLOv10n."
        )
        nms_cache_key = (img_hash, y11_path, conf_thr, iou_thr, imgsz)
        if st.session_state.get("nms_diag_key") != nms_cache_key:
            nms_diag = extract_before_after_nms_live(model_y11, img_rgb, conf=conf_thr, iou_thr=iou_thr, imgsz=imgsz)
            st.session_state["nms_diag_key"] = nms_cache_key
            st.session_state["nms_diag_val"] = nms_diag
        else:
            nms_diag = st.session_state["nms_diag_val"]
        before_vis = draw_clean_detections(img_rgb, nms_diag["raw_detections"], override_color=OCCLUSION_COLOR_RGB, hide_labels=True)
        after_vis = draw_clean_detections(img_rgb, nms_diag["kept_detections"], hide_labels=False)

        d1, d2, d3 = st.columns(3)
        with d1:
            st.caption(f"1. Before NMS — {nms_diag['raw_count']} kandidat mentah")
            st.image(before_vis, width="stretch")
        with d2:
            st.caption(f"2. After NMS (IoU={iou_thr:.2f}) — {nms_diag['kept_count']} tersisa ({nms_diag['suppressed_count']} dibuang)")
            st.image(after_vis, width="stretch")
        with d3:
            st.caption(f"3. YOLOv10n (NMS-Free) — {res10['count']} deteksi langsung")
            st.image(ann10, width="stretch")

        if not nms_diag["trace_df"].empty:
            st.markdown("**Log Iterasi Greedy NMS pada Gambar Input:**")
            st.dataframe(nms_diag["trace_df"], width="stretch", hide_index=True)

    with diag_t3:
        if st.button("Jalankan Sweep IoU (0.30, 0.45, 0.60, 0.70) pada Gambar Ini", key="run_live_sweep_btn"):
            st.session_state["live_sweep_df"] = run_live_iou_sweep(
                model_y11, model_v10, img_bgr, conf=conf_thr, imgsz=imgsz, iomin_thr=iomin_thr
            )
            st.session_state["live_sweep_key"] = (img_hash, conf_thr, imgsz)

        if st.session_state.get("live_sweep_key") == (img_hash, conf_thr, imgsz) and "live_sweep_df" in st.session_state:
            df_sw = st.session_state["live_sweep_df"]
            sw_l, sw_r = st.columns([1.15, 1.0], gap="large")
            with sw_l:
                st.plotly_chart(make_live_iou_sweep_chart(df_sw), width="stretch", theme=None)
            with sw_r:
                st.dataframe(df_sw.drop(columns=["IoU Numerik"]), width="stretch", hide_index=True)
        else:
            st.info("Klik tombol di atas untuk menguji bagaimana perubahan ambang NMS IoU mengubah jumlah deteksi kapal pada gambar ini.")

    with diag_t4:
        t_left, t_right = st.columns(2, gap="large")
        with t_left:
            st.markdown("**Deteksi YOLO11n (NMS)**")
            st.dataframe(pd.DataFrame(res11["detections"]), width="stretch", hide_index=True)
        with t_right:
            st.markdown("**Deteksi YOLOv10n (NMS-Free)**")
            st.dataframe(pd.DataFrame(res10["detections"]), width="stretch", hide_index=True)


def _render_batch_tab(y11_path: str, v10_path: str) -> None:
    st.write("Uji banyak citra sekaligus untuk membandingkan konsistensi deteksi, status oklusi (`IoMin >= 0,20`), dan latensi.")
    b1, b2, b3 = st.columns(3)
    with b1:
        b_conf = st.slider("Confidence Batch", 0.05, 0.90, 0.25, 0.05, key="batch_conf")
    with b2:
        b_iou = st.slider("NMS IoU Batch", 0.10, 0.90, 0.60, 0.05, key="batch_iou")
    with b3:
        b_iomin = st.slider("Ambang Oklusi IoMin", 0.10, 0.60, 0.20, 0.05, key="batch_iomin")

    up_files = st.file_uploader(
        "Unggah Banyak Citra Sekaligus (JPG/PNG/WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    col_btn1, col_btn2 = st.columns(2)
    run_uploaded = col_btn1.button("Jalankan Uji Batch pada Berkas Unggahan", type="primary", width="stretch", disabled=not up_files)
    run_samples = col_btn2.button("Jalankan Uji Batch pada Semua Sampel Teluk Kendari", width="stretch")

    images_to_run: list[tuple[str, Image.Image]] = []
    if run_uploaded and up_files:
        for f in up_files:
            try:
                images_to_run.append((f.name, Image.open(f).convert("RGB")))
            except Exception as exc:
                st.warning(f"Berkas '{f.name}' dilewati karena gagal dibuka: {exc}")
    elif run_samples:
        images_to_run = [(p.name, Image.open(p).convert("RGB")) for p in get_sample_paths()]

    if images_to_run:
        m11 = load_yolo_model(y11_path)
        m10 = load_yolo_model(v10_path)
        prog = st.progress(0.0, text="Memulai pengujian batch...")
        batch_rows = []
        previews = []
        for idx, (fname, pil_img) in enumerate(images_to_run, start=1):
            rgb = np.array(pil_img)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            r11 = run_detector(m11, bgr, conf=b_conf, iou=b_iou, imgsz=640)
            r10 = run_detector(m10, bgr, conf=b_conf, iou=None, imgsz=640)
            o11 = analyze_occlusions(r11["detections"], iomin_thr=b_iomin)
            o10 = analyze_occlusions(r10["detections"], iomin_thr=b_iomin)
            skenario = "Beroklusi" if (o11["pair_count"] > 0 or o10["pair_count"] > 0) else "Renggang"
            batch_rows.append(
                {
                    "Nama Berkas": fname,
                    "Skenario": skenario,
                    "Deteksi YOLO11n": r11["count"],
                    "Deteksi YOLOv10n": r10["count"],
                    "Selisih (v10 - v11)": r10["count"] - r11["count"],
                    "Oklusi YOLO11n": o11["pair_count"],
                    "Oklusi YOLOv10n": o10["pair_count"],
                    "Latensi YOLO11n (ms)": r11["total_ms"],
                    "Latensi YOLOv10n (ms)": r10["total_ms"],
                }
            )
            vis11 = draw_clean_detections(rgb, r11["detections"], o11["pairs"], title_bar=f"YOLO11n: {r11['count']} det")
            vis10 = draw_clean_detections(rgb, r10["detections"], o10["pairs"], title_bar=f"YOLOv10n: {r10['count']} det")
            previews.append((fname, skenario, np.hstack([vis11, vis10])))
            prog.progress(idx / len(images_to_run), text=f"Memproses {idx}/{len(images_to_run)}: {fname}")

        st.session_state["batch_df"] = pd.DataFrame(batch_rows)
        st.session_state["batch_previews"] = previews

    if "batch_df" in st.session_state:
        df_b = st.session_state["batch_df"]
        if not df_b.empty:
            st.dataframe(df_b, width="stretch", hide_index=True)
            st.plotly_chart(make_batch_comparison_chart(df_b), width="stretch", theme=None)
            st.download_button(
                "Unduh Hasil Uji Batch (CSV)",
                data=df_b.to_csv(index=False).encode("utf-8"),
                file_name="hasil_uji_batch_teluk_kendari.csv",
                mime="text/csv",
            )
            with st.expander("Pratinjau Visual Hasil Batch", expanded=False):
                for fname, sken, img_sbs in st.session_state.get("batch_previews", []):
                    st.caption(f"{fname} — Skenario: {sken}")
                    st.image(img_sbs, width="stretch")


def _render_weights_tab() -> None:
    st.write("Secara default sistem memakai bobot hasil fine-tuning eksperimen Teluk Kendari di folder `weights/`.")
    st_info = get_model_status()
    w1, w2 = st.columns(2)
    with w1:
        render_stat_box(
            "Model A: YOLO11n (NMS-Based)",
            f"{st_info['yolo11n_mb']:.2f} MB" if st_info["yolo11n_exists"] else "Tidak ada",
            "weights/yolo11n_nms_best.pt (2 kelas: perahu_kecil, kapal_besar)",
            "blue",
        )
    with w2:
        render_stat_box(
            "Model B: YOLOv10n (NMS-Free)",
            f"{st_info['yolov10n_mb']:.2f} MB" if st_info["yolov10n_exists"] else "Tidak ada",
            "weights/yolov10n_nmsfree_best.pt (2 kelas: perahu_kecil, kapal_besar)",
            "teal",
        )

    st.markdown('<div class="section-title">Ganti Bobot Model Sementara (.pt)</div>', unsafe_allow_html=True)
    u1, u2 = st.columns(2)
    with u1:
        up11 = st.file_uploader("Unggah Checkpoint YOLO11 Alternatif (.pt)", type=["pt"], key="alt_y11")
        if up11 is not None:
            st.session_state["custom_y11_path"] = _save_temp_weight(up11, "y11")
            st.success(f"Bobot YOLO11 aktif diganti ke: {up11.name}")
    with u2:
        up10 = st.file_uploader("Unggah Checkpoint YOLOv10 Alternatif (.pt)", type=["pt"], key="alt_v10")
        if up10 is not None:
            st.session_state["custom_v10_path"] = _save_temp_weight(up10, "v10")
            st.success(f"Bobot YOLOv10 aktif diganti ke: {up10.name}")

    if st.session_state.get("custom_y11_path") or st.session_state.get("custom_v10_path"):
        if st.button("Kembalikan ke Bobot Default Teluk Kendari"):
            st.session_state.pop("custom_y11_path", None)
            st.session_state.pop("custom_v10_path", None)
            st.rerun()


def render() -> None:
    render_page_header(
        kicker="Workbench Inferensi & Diagnostik Oklusi",
        title="Deteksi Kapal Nelayan Beroklusi: YOLO11n (NMS) vs YOLOv10n (NMS-Free)",
        subtitle=(
            "Uji langsung kedua model hasil fine-tuning Teluk Kendari pada citra tunggal, kamera, atau batch multi-gambar, "
            "lengkap dengan inspeksi zoom-in oklusi (IoMin >= 0,20) dan penelusuran Before/After NMS secara real-time."
        ),
    )

    y11_path, v10_path, is_custom = get_active_weight_paths(st.session_state)
    if not y11_path or not v10_path:
        st.error("Bobot model `yolo11n_nms_best.pt` atau `yolov10n_nmsfree_best.pt` belum tersedia. Unggah bobot pada tab Pengaturan Bobot Model.")
        _render_weights_tab()
        return

    if is_custom:
        render_tech_note("Sedang menggunakan bobot kustom unggahan pengguna untuk sesi ini.", tone="amber")

    tab_single, tab_batch, tab_weights = st.tabs(
        [
            "Gambar Tunggal / Kamera",
            "Uji Batch Multi-Gambar",
            "Pengaturan Bobot Model",
        ]
    )
    with tab_single:
        _render_single_image_tab(y11_path, v10_path)
    with tab_batch:
        _render_batch_tab(y11_path, v10_path)
    with tab_weights:
        _render_weights_tab()
