"""Workspace 4: Inspektor Geometri IoU/IoMin, Audit Dataset, dan Perbandingan Tugas CV."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import make_dataset_eda_charts, make_iou_geometry_chart
from src.data_loader import (
    get_figure_path,
    load_iou_manual_cases,
    load_nms_manual_log,
    load_statistik_dataset,
)
from src.styles import render_page_header, render_stat_box, render_tech_note


def _render_iou_inspector_tab() -> None:
    st.write(
        "Analisis metrik **IoU** (evaluasi lokalisasi & kriteria supresi NMS) dan **IoMin** "
        "(kriteria pemisahan skenario oklusi `IoMin >= 0,20`) menggunakan pasangan kotak dari gambar yang baru Anda uji, "
        "preset penelitian Cell 11, atau koordinat kustom."
    )

    iou_cases = load_iou_manual_cases()
    last_det = st.session_state.get("last_detections")

    mode_opts = [
        "Preset 1 Notebook: Ground Truth vs Prediksi (IoU = 0,8714)",
        "Preset 2 Notebook: Oklusi 2 Kapal GT (IoU = 0,3596)",
        "Koordinat Kustom (Geser Manual)",
    ]
    has_live_pair = False
    if last_det is not None:
        pool = last_det.get("v10", []) if len(last_det.get("v10", [])) >= 2 else last_det.get("y11", [])
        if len(pool) >= 2:
            has_live_pair = True
            mode_opts.insert(0, f"Ambil dari Gambar Uji Terakhir ({last_det['image_name']})")

    choice = st.radio("Sumber Pasangan Bounding Box", options=mode_opts, horizontal=False, key="insp_box_source")

    if has_live_pair and choice.startswith("Ambil dari Gambar"):
        mdl_choice = st.radio("Pilih Detektor dari Gambar Terakhir", ["YOLOv10n (NMS-Free)", "YOLO11n (NMS)"], horizontal=True, key="insp_mdl_choice")
        dets = last_det["v10"] if mdl_choice.startswith("YOLOv10n") else last_det["y11"]
        if len(dets) < 2:
            dets = last_det["v10"] if len(last_det["v10"]) >= 2 else last_det["y11"]
        labels_opt = [f"#{d['id']} {d['label']} ({d['conf']:.2f}) {d['box']}" for d in dets]
        c_a, c_b = st.columns(2)
        img_tag = f"{last_det['image_name']}_{len(dets)}"
        idx_a = c_a.selectbox("Kotak A", list(range(len(dets))), index=0, format_func=lambda i: labels_opt[i], key=f"live_box_a_{img_tag}")
        idx_b = c_b.selectbox("Kotak B", list(range(len(dets))), index=min(1, len(dets) - 1), format_func=lambda i: labels_opt[i], key=f"live_box_b_{img_tag}")
        if idx_a is None or idx_a >= len(dets):
            idx_a = 0
        if idx_b is None or idx_b >= len(dets):
            idx_b = min(1, len(dets) - 1)
        box_a = tuple(dets[idx_a]["box"])
        box_b = tuple(dets[idx_b]["box"])
        lbl_a = f"Kotak #{dets[idx_a]['id']} ({dets[idx_a]['label']})"
        lbl_b = f"Kotak #{dets[idx_b]['id']} ({dets[idx_b]['label']})"
    elif choice.startswith("Preset 1"):
        box_a = tuple(iou_cases[0]["box_a"])
        box_b = tuple(iou_cases[0]["box_b"])
        lbl_a, lbl_b = iou_cases[0]["label_a"], iou_cases[0]["label_b"]
    elif choice.startswith("Preset 2"):
        box_a = tuple(iou_cases[1]["box_a"])
        box_b = tuple(iou_cases[1]["box_b"])
        lbl_a, lbl_b = iou_cases[1]["label_a"], iou_cases[1]["label_b"]
    else:
        c1, c2 = st.columns(2)
        with c1:
            ax1 = st.slider("Box A x1", 0.0, 260.0, 100.0, 2.0)
            ay1 = st.slider("Box A y1", 0.0, 200.0, 80.0, 2.0)
            aw = st.slider("Box A Lebar", 20.0, 180.0, 120.0, 2.0)
            ah = st.slider("Box A Tinggi", 20.0, 140.0, 70.0, 2.0)
            box_a = (ax1, ay1, ax1 + aw, ay1 + ah)
        with c2:
            bx1 = st.slider("Box B x1", 0.0, 260.0, 145.0, 2.0)
            by1 = st.slider("Box B y1", 0.0, 200.0, 95.0, 2.0)
            bw = st.slider("Box B Lebar", 20.0, 180.0, 120.0, 2.0)
            bh = st.slider("Box B Tinggi", 20.0, 140.0, 70.0, 2.0)
            box_b = (bx1, by1, bx1 + bw, by1 + bh)
        lbl_a, lbl_b = "Box A", "Box B"

    nms_thr = st.slider("Uji Ambang Supresi NMS (IoU)", 0.10, 0.90, 0.45, 0.05, key="insp_nms_thr")
    fig_iou, stats = make_iou_geometry_chart(box_a, box_b, lbl_a, lbl_b)
    st.plotly_chart(fig_iou, width="stretch", theme=None)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Luas A", f"{stats['area_a']:.1f} px²")
    m2.metric("Luas B", f"{stats['area_b']:.1f} px²")
    m3.metric("Luas Irisan", f"{stats['inter_area']:.1f} px²")
    m4.metric("Skor IoU", f"{stats['iou']:.4f}")
    m5.metric("Skor IoMin", f"{stats['iomin']:.4f}")

    verdict_nms = "DITEKAN / DIHAPUS jika kelas sama" if stats["iou"] >= nms_thr else "DIPERTAHANKAN terpisah"
    verdict_occ = "BEROKLUSI (IoMin >= 0,20)" if stats["iomin"] >= 0.20 else "RENGGANG (IoMin < 0,20)"
    render_tech_note(
        f"<strong>Keputusan Geometri:</strong> Status NMS pada IoU={nms_thr:.2f}: <strong>{verdict_nms}</strong> • "
        f"Klasifikasi Subset Oklusi: <strong>{verdict_occ}</strong>.",
        tone="blue" if stats["iou"] < nms_thr else "amber",
    )

    with st.expander("Referensi Visual Cell 11 & Log NMS Manual Cell 12 Notebook", expanded=False):
        st.image(str(get_figure_path("cell11_grid_dan_iou_manual.png")), width="stretch")
        nms_log = load_nms_manual_log()
        st.dataframe(pd.DataFrame(nms_log["iterasi"]), width="stretch", hide_index=True)
        st.image(str(get_figure_path("cell12_before_after_nms.png")), width="stretch")


def _render_dataset_audit_tab() -> None:
    df_stats = load_statistik_dataset()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_box("Sumber Mentah", "613 foto", "Koleksi lapangan Teluk Kendari", "slate")
    with c2:
        render_stat_box("Deduplikasi dHash <= 6", "176 dibuang", "437 foto unik bebas leakage (train/valid)", "amber")
    with c3:
        render_stat_box("Frame Video Uji", "52 frame", "33 Beroklusi (7,27/gbr) | 19 Renggang (4,79/gbr)", "blue")
    with c4:
        render_stat_box("Total Anotasi", "4.533 kapal", "1.987 perahu_kecil | 2.546 kapal_besar", "teal")

    g1, g2 = st.columns(2, gap="large")
    fig_cls, fig_dens = make_dataset_eda_charts(df_stats)
    with g1:
        st.plotly_chart(fig_cls, width="stretch", theme=None)
    with g2:
        st.plotly_chart(fig_dens, width="stretch", theme=None)

    st.dataframe(df_stats, width="stretch", hide_index=True)
    st.download_button(
        "Unduh statistik_dataset.csv",
        data=df_stats.to_csv(index=False).encode("utf-8"),
        file_name="statistik_dataset_teluk_kendari.csv",
        mime="text/csv",
    )

    with st.expander("Bukti Visual Deduplikasi dHash & Auto-Labeling (Cell 2 – Cell 4)", expanded=False):
        t1, t2, t3 = st.tabs(["Deduplikasi dHash", "Auto-Label YOLO11l+CLIP", "Contact Sheet 52 Frame Uji"])
        with t1:
            st.image(str(get_figure_path("cell03a_deduplikasi_dhash.png")), width="stretch")
        with t2:
            st.image(str(get_figure_path("cell03b_pratinjau_autolabel.png")), width="stretch")
        with t3:
            st.image(str(get_figure_path("cell02_contact_sheet_test.png")), width="stretch")


def _render_task_comparison_tab() -> None:
    df_tasks = pd.DataFrame(
        [
            {
                "Tugas Computer Vision": "Klasifikasi Gambar",
                "Model Uji": "YOLO11n-cls (ImageNet)",
                "Output": "1 label global untuk seluruh frame",
                "Kesimpulan di Kasus Kapal": "Tidak mampu menghitung jumlah kapal maupun memisahkan oklusi.",
            },
            {
                "Tugas Computer Vision": "Deteksi Objek (Fokus Utama)",
                "Model Uji": "YOLO11n & YOLOv10n (Fine-Tuned)",
                "Output": "Bounding box [x1,y1,x2,y2], kelas, skor",
                "Kesimpulan di Kasus Kapal": "Memisahkan tiap perahu_kecil & kapal_besar secara real-time (70–82 FPS).",
            },
            {
                "Tugas Computer Vision": "Segmentasi Instans",
                "Model Uji": "YOLO11n-seg (COCO 'boat')",
                "Output": "Bounding box + mask kontur piksel",
                "Kesimpulan di Kasus Kapal": "Presisi siluet bodi kapal namun beban komputasi lebih tinggi.",
            },
        ]
    )
    st.dataframe(df_tasks, width="stretch", hide_index=True)
    st.image(
        str(get_figure_path("cell10_klasifikasi_deteksi_segmentasi.png")),
        caption="Perbandingan langsung Klasifikasi vs Deteksi Objek vs Segmentasi Instans pada frame Teluk Kendari (Cell 10).",
        width="stretch",
    )


def render() -> None:
    render_page_header(
        kicker="Inspektor Geometri & Audit Data",
        title="Inspektor IoU/IoMin, Audit Dataset & Perbandingan Tugas CV",
        subtitle=(
            "Hitung metrik tumpang-tindih IoU/IoMin langsung dari bounding box gambar yang baru diuji, "
            "audit kurasi dataset 489 citra, serta pelajari batas arsitektural tugas Computer Vision."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Kalkulator Geometri IoU & IoMin",
            "Audit Dataset & Deduplikasi dHash",
            "Klasifikasi vs Deteksi vs Segmentasi",
        ]
    )
    with tab1:
        _render_iou_inspector_tab()
    with tab2:
        _render_dataset_audit_tab()
    with tab3:
        _render_task_comparison_tab()
