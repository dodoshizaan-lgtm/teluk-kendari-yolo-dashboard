"""Workspace 2: Pemrosesan Video Input Pengguna & Profiling Video Teluk Kendari (5.343 Frame)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.charts import (
    make_per_frame_video_chart,
    make_user_video_timeseries,
    make_video_profiling_charts,
)
from src.cv_engine import load_yolo_model, process_video_comparative
from src.data_loader import (
    get_active_weight_paths,
    get_demo_video_path,
    get_figure_path,
    load_video_latency_summary,
    load_video_profiling_per_frame,
)
from src.styles import render_page_header, render_stat_box, render_tech_note


def _render_user_video_tab() -> None:
    st.write(
        "Unggah video perairan atau lalu lintas kapal Anda sendiri (`.mp4`, `.mov`, `.avi`) untuk diproses oleh "
        "**YOLO11n (NMS)** dan **YOLOv10n (NMS-Free)** serta menghasilkan video perbandingan H.264 side-by-side dan log latensi per frame."
    )

    y11_path, v10_path, _ = get_active_weight_paths(st.session_state)
    if not y11_path or not v10_path:
        st.error("Bobot model `yolo11n_nms_best.pt` atau `yolov10n_nmsfree_best.pt` belum tersedia di folder `weights/`.")
        return

    up_vid = st.file_uploader("Unggah Berkas Video (.mp4, .mov, .avi)", type=["mp4", "mov", "avi"], key="user_vid_upload")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        max_frames = st.slider("Maksimal Frame Diproses", 20, 300, 90, 10, key="vid_max_frames")
    with c2:
        frame_stride = st.slider("Frame Stride (Ambil tiap ke-N)", 1, 10, 2, 1, key="vid_stride")
    with c3:
        v_conf = st.slider("Confidence", 0.05, 0.90, 0.25, 0.05, key="vid_conf")
    with c4:
        v_iou = st.slider("NMS IoU (YOLO11n)", 0.10, 0.90, 0.60, 0.05, key="vid_iou")

    if up_vid is None:
        render_tech_note(
            "<strong>Tip Uji Cepat:</strong> Jika ingin menguji alur pemrosesan video tanpa menyiapkan berkas eksternal, "
            "Anda dapat berpindah ke tab <strong>Rekaman Uji Teluk Kendari (5.343 Frame)</strong> untuk melihat hasil penuh 178,6 detik, "
            "atau unggah klip pendek 5–15 detik di sini.",
            tone="blue",
        )
        return

    if st.button("Proses Video Komparatif (YOLO11n vs YOLOv10n)", type="primary"):
        try:
            tmp_dir = Path(tempfile.gettempdir()) / "kendari_wb_video_in"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            in_path = tmp_dir / up_vid.name
            in_path.write_bytes(up_vid.getvalue())

            m11 = load_yolo_model(y11_path)
            m10 = load_yolo_model(v10_path)
            prog = st.progress(0.0, text="Menyiapkan pemrosesan video...")

            def _cb(frac: float, msg: str) -> None:
                prog.progress(frac, text=msg)

            out_mp4, df_log = process_video_comparative(
                video_path=str(in_path),
                model_y11=m11,
                model_v10=m10,
                conf=v_conf,
                iou_thr=v_iou,
                imgsz=640,
                max_frames=max_frames,
                frame_stride=frame_stride,
                progress_cb=_cb,
            )
            prog.progress(1.0, text="Selesai mengodekan video H.264.")
            st.session_state["user_vid_result"] = (out_mp4, df_log, up_vid.name)
        except Exception as exc:
            st.error(f"Gagal memproses video: {exc}")

    if "user_vid_result" in st.session_state:
        out_mp4, df_log, orig_name = st.session_state["user_vid_result"]
        if df_log.empty:
            st.warning("Tidak ada frame yang berhasil dibaca dari berkas video tersebut.")
        elif Path(out_mp4).exists():
            avg_ms11 = df_log["nms_tot_ms"].mean()
            avg_ms10 = df_log["free_tot_ms"].mean()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Frame Diproses", f"{len(df_log)}")
            m2.metric("Rata-rata Latensi YOLO11n", f"{avg_ms11:.2f} ms")
            m3.metric("Rata-rata Latensi YOLOv10n", f"{avg_ms10:.2f} ms")
            m4.metric("Rata-rata Deteksi (v11 vs v10)", f"{df_log['nms_det'].mean():.1f} vs {df_log['free_det'].mean():.1f}")

            st.video(out_mp4)
            dl1, dl2 = st.columns(2)
            with dl1:
                st.download_button(
                    "Unduh Video Side-by-Side (.mp4)",
                    data=Path(out_mp4).read_bytes(),
                    file_name=f"komparasi_{Path(orig_name).stem}.mp4",
                    mime="video/mp4",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    "Unduh Log Per-Frame (CSV)",
                    data=df_log.to_csv(index=False).encode("utf-8"),
                    file_name=f"log_video_{Path(orig_name).stem}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            v_metric = st.radio(
                "Metrik Log Per-Frame Video Input",
                options=["Jumlah Deteksi", "Latensi (ms)", "Pasangan Oklusi"],
                horizontal=True,
                key="vid_user_metric",
            )
            st.plotly_chart(make_user_video_timeseries(df_log, v_metric), width="stretch", theme=None)


def _render_kendari_benchmark_tab() -> None:
    df_vid = load_video_latency_summary()

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_stat_box("YOLOv10n (NMS-Free)", "82,29 FPS", "12,15 ms/frame (+17,27% lebih cepat)", "teal")
    with s2:
        render_stat_box("YOLO11n (NMS IoU=0,6)", "70,17 FPS", "14,25 ms/frame (termasuk langkah NMS)", "blue")
    with s3:
        render_stat_box("Rata-rata Deteksi", "5,68 vs 4,76", "Objek/frame sepanjang 5.343 frame", "slate")
    with s4:
        render_stat_box("Spesifikasi Rekaman", "1920×1080 px", "178,6 detik • 29,9 FPS • Teluk Kendari", "amber")

    col_a, col_b = st.columns(2, gap="large")
    fig_lat, fig_fps = make_video_profiling_charts(df_vid)
    with col_a:
        st.plotly_chart(fig_lat, width="stretch", theme=None)
    with col_b:
        st.plotly_chart(fig_fps, width="stretch", theme=None)

    df_pf = load_video_profiling_per_frame()
    if df_pf is not None:
        st.markdown('<div class="section-title">Analisis Time-Series 5.343 Frame (profiling_video_teluk_kendari.csv)</div>', unsafe_allow_html=True)
        p1, p2 = st.columns([1.4, 1.0])
        with p1:
            pf_metric = st.selectbox(
                "Metrik Time-Series",
                options=["Total Latensi (ms)", "Kecepatan Sesaat (FPS)", "Jumlah Deteksi / Frame"],
                index=0,
                key="vid_pf_metric",
            )
        with p2:
            pf_smooth = st.slider("Smoothing Moving Average (Frame)", 1, 150, 30, 5, key="vid_pf_smooth")
        st.plotly_chart(make_per_frame_video_chart(df_pf, pf_metric, smooth_window=pf_smooth), width="stretch", theme=None)

    demo_path = get_demo_video_path()
    if demo_path is not None:
        st.markdown('<div class="section-title">Video Demo Side-by-Side (178,6 Detik Full HD)</div>', unsafe_allow_html=True)
        st.video(str(demo_path))

    st.markdown('<div class="section-title">5 Bukti Frame Oklusi Lapangan dari Rekaman Teluk Kendari</div>', unsafe_allow_html=True)
    tabs = st.tabs([f"Bukti #{i}" for i in range(1, 6)])
    captions = [
        "Bukti #1 (t = 139,8 dtk | selisih = 4): Ground Truth vs YOLO11n (NMS) vs YOLOv10n (NMS-Free).",
        "Bukti #2 (t = 80,3 dtk | selisih = 3): Kapal saling bertumpuk di perairan pelabuhan.",
        "Bukti #3 (t = 89,2 dtk | selisih = 3): Pemisahan kotak pada kondisi kapal berhimpitan.",
        "Bukti #4 (t = 92,2 dtk | selisih = 3): Kombinasi perahu_kecil dan kapal_besar berdekatan.",
        "Bukti #5 (t = 104,1 dtk | selisih = 3): Kasus oklusi beruntun yang menantang supresi NMS.",
    ]
    for tab, idx, cap in zip(tabs, range(1, 6), captions):
        with tab:
            st.image(str(get_figure_path(f"cell09_bukti_oklusi_{idx}.png")), caption=cap, width="stretch")


def render() -> None:
    render_page_header(
        kicker="Workbench Video & Profiling Real-Time",
        title="Analisis & Profiling Video Komparatif",
        subtitle=(
            "Jalankan pemrosesan video langsung pada rekaman Anda sendiri atau telusuri hasil profiling penuh "
            "5.343 frame (1920×1080) di perairan Teluk Kendari."
        ),
    )

    tab1, tab2 = st.tabs(
        [
            "Proses Video Input Sendiri (Live)",
            "Rekaman Uji Teluk Kendari (5.343 Frame)",
        ]
    )
    with tab1:
        _render_user_video_tab()
    with tab2:
        _render_kendari_benchmark_tab()
