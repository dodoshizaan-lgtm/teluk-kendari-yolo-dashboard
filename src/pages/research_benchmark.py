"""Workspace 3: Evaluasi Kuantitatif Eksperimen Teluk Kendari (Benchmark, Subset Oklusi, Class-Agnostic, Training)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.charts import (
    make_class_agnostic_chart,
    make_confusion_breakdown_chart,
    make_iou_sensitivity_chart,
    make_radar_comparison,
    make_subset_comparison_chart,
    make_teluk_kendari_map,
    make_training_loss_chart,
    make_training_metrics_chart,
    make_val_iou_selection_chart,
)
from src.data_loader import (
    get_figure_path,
    load_class_agnostic_eval,
    load_classification_report,
    load_evaluation_results,
    load_training_curves,
    load_training_summary,
    load_validation_iou_tuning,
)
from src.styles import render_page_header, render_stat_box, render_tech_note


def render() -> None:
    render_page_header(
        kicker="Benchmark Penelitian & Evaluasi Empiris",
        title="Evaluasi Eksperimen Teluk Kendari (YOLO11n NMS vs YOLOv10n NMS-Free)",
        subtitle=(
            "Rangkuman hasil uji kuantitatif dari 489 citra beranotasi (4.533 kapal), seleksi ambang NMS IoU tanpa "
            "data leakage pada split validasi, pengujian Subset Renggang vs Beroklusi, serta dinamika training 108 vs 94 epoch."
        ),
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Ringkasan & Spesifikasi",
            "Evaluasi Subset & Sensitivitas IoU",
            "Analisis Kelas & Class-Agnostic",
            "Dinamika Training & Kurva PR/F1",
        ]
    )

    # TAB 1: Ringkasan & Spesifikasi
    with tab1:
        s1, s2, s3, s4, s5 = st.columns(5)
        with s1:
            render_stat_box("mAP@0.5 Beroklusi", "0,3502 vs 0,3104", "YOLOv10n unggul +3,98% saat kapal berhimpitan", "teal")
        with s2:
            render_stat_box("F1-Score Beroklusi", "0,3747 vs 0,3391", "YOLOv10n unggul +3,56% (conf=0,25)", "teal")
        with s3:
            render_stat_box("mAP@0.5 Renggang", "0,3119 vs 0,2611", "YOLO11n (IoU=0,45) unggul pada perairan jarang", "blue")
        with s4:
            render_stat_box("mAP@0.5 Test Total", "0,3124 vs 0,3006", "52 frame uji video (331 instansi kapal)", "slate")
        with s5:
            render_stat_box("Class-Agnostic", "0,5380 / 0,5345", "Lonjakan +22–24 poin saat 2 kelas digabung", "amber")

        render_tech_note(
            "<strong>Kesimpulan Eksperimen:</strong> Penghapusan NMS lewat <em>Dual Label Assignment</em> pada YOLOv10n "
            "terbukti efektif mencegah terhapusnya kapal berdekatan pada <strong>Subset Beroklusi</strong> (33 frame, kepadatan 7,27 kapal/frame) "
            "sekaligus memangkas latensi video penuh 17,27% (82,29 vs 70,17 FPS). Pada skenario terpisah (<strong>Subset Renggang</strong>, 19 frame), "
            "detektor berbasis NMS (YOLO11n) masih mempertahankan sensitivitas lebih tinggi.",
            tone="teal",
        )

        c_rad, c_map = st.columns([1.0, 1.15], gap="large")
        with c_rad:
            st.plotly_chart(make_radar_comparison(), width="stretch", theme=None)
        with c_map:
            st.plotly_chart(make_teluk_kendari_map(), width="stretch", theme=None)

        st.markdown('<div class="section-title">Spesifikasi Arsitektur & Ringkasan Validasi</div>', unsafe_allow_html=True)
        df_sum = load_training_summary()
        st.dataframe(
            df_sum[
                [
                    "Model",
                    "Paradigma",
                    "Fused Layers",
                    "Parameter (Fused)",
                    "GFLOPs (Fused)",
                    "Ukuran Bobot (MB)",
                    "Total Epoch",
                    "Best Epoch (Fitness)",
                    "Fitness",
                    "Val mAP@0.5",
                    "Val mAP@0.5:0.95",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

        with st.expander("Alur Eksperimen 12 Cell Notebook Google Colab", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Tahap": "Persiapan (Cell 1–2)", "Ringkasan": "Ekstraksi 52 frame uji video (interval 3,5 dtk) + GPU NVIDIA L4"},
                        {"Tahap": "Dataset (Cell 3–4)", "Ringkasan": "Deduplikasi dHash <= 6 (613 -> 437 unik), auto-label YOLO11l+CLIP, split IoMin >= 0,2"},
                        {"Tahap": "Training (Cell 5–7)", "Ringkasan": "YOLO11n (stop ep 108, best ep 88) & YOLOv10n (stop ep 94, best ep 74)"},
                        {"Tahap": "Evaluasi (Cell 8 & 13)", "Ringkasan": "Seleksi NMS IoU=0,60 pada Validasi, uji Total/Renggang/Beroklusi & Class-Agnostic"},
                        {"Tahap": "Video & Materi (Cell 9–12)", "Ringkasan": "Profiling 5.343 frame video 1080p, 5 bukti oklusi, Grid/IoU & Before/After NMS"},
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    # TAB 2: Evaluasi Subset & Sensitivitas IoU
    with tab2:
        df_val_iou = load_validation_iou_tuning()
        df_eval = load_evaluation_results()

        f1, f2, f3 = st.columns(3)
        with f1:
            subset_choice = st.selectbox("Subset Uji", ["Subset Beroklusi", "Test Total", "Subset Renggang"], index=0, key="rb_subset")
        with f2:
            metric_choice = st.selectbox(
                "Metrik Evaluasi",
                ["mAP@0.5 (conf=0.001)", "mAP@0.5:0.95 (conf=0.001)", "F1-Score (conf=0.25)", "Precision (conf=0.25)", "Recall (conf=0.25)"],
                index=0,
                key="rb_metric",
            )
        with f3:
            iou_ref = st.selectbox("IoU Referensi YOLO11n", ["0.6", "0.45", "0.3", "0.7"], index=0, key="rb_iou_ref")

        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.plotly_chart(make_iou_sensitivity_chart(df_eval, subset_choice, metric_choice), width="stretch", theme=None)
        with g2:
            st.plotly_chart(make_subset_comparison_chart(df_eval, metric_choice, yolo11_iou=iou_ref), width="stretch", theme=None)

        with st.expander("Seleksi NMS IoU pada Split Validasi (Anti Data Leakage)", expanded=False):
            v1, v2 = st.columns([1.15, 1.0])
            with v1:
                st.plotly_chart(make_val_iou_selection_chart(df_val_iou), width="stretch", theme=None)
            with v2:
                st.dataframe(df_val_iou, width="stretch", hide_index=True)

        st.markdown('<div class="section-title">Tabel Lengkap 15 Skenario Uji</div>', unsafe_allow_html=True)
        st.dataframe(df_eval, width="stretch", hide_index=True)
        st.download_button(
            "Unduh hasil_evaluasi_lengkap.csv",
            data=df_eval.to_csv(index=False).encode("utf-8"),
            file_name="hasil_evaluasi_lengkap.csv",
            mime="text/csv",
        )

    # TAB 3: Analisis Kelas & Class-Agnostic
    with tab3:
        df_cls = load_classification_report()
        df_agn = load_class_agnostic_eval()

        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.plotly_chart(make_confusion_breakdown_chart(df_cls), width="stretch", theme=None)
        with c2:
            st.plotly_chart(make_class_agnostic_chart(df_agn), width="stretch", theme=None)

        render_tech_note(
            "<strong>Mengapa Angka 2-Kelas (0,30–0,31) Melonjak ke 0,53+ pada Class-Agnostic?</strong><br>"
            "Sebanyak <strong>43,94% (YOLO11n)</strong> hingga <strong>50,76% (YOLOv10n)</strong> instansi <code>perahu_kecil</code> "
            "pada frame video tertukar klasifikasinya menjadi <code>kapal_besar</code> karena perbedaan perspektif jarak antara foto latih statis "
            "dan video lapangan. Ketika seluruh kapal digabung menjadi 1 kelas (<code>single_cls=True</code>), mAP@0.5 naik ke "
            "<strong>0,5380</strong> dan <strong>0,5345</strong>—membuktikan kemampuan lokalisasi kedua model sudah kuat.",
            tone="amber",
        )

        t_cls, t_agn = st.columns(2, gap="large")
        with t_cls:
            st.markdown("**Laporan Per Kelas & Confusion Matrix**")
            st.dataframe(df_cls, width="stretch", hide_index=True)
        with t_agn:
            st.markdown("**Perbandingan 2-Kelas vs 1-Kelas Class-Agnostic**")
            st.dataframe(df_agn, width="stretch", hide_index=True)

    # TAB 4: Dinamika Training & Kurva PR/F1
    with tab4:
        df11, df10 = load_training_curves()
        ctrl1, ctrl2, ctrl3 = st.columns([1.1, 1.8, 1.0])
        with ctrl1:
            smooth = st.slider("Smoothing (Epoch)", 1, 15, 3, 1, key="rb_smooth")
        with ctrl2:
            metrics = st.multiselect(
                "Metrik Validasi",
                options=["map50", "map50_95", "precision", "recall", "fitness"],
                default=["map50", "map50_95", "precision", "recall"],
                key="rb_metrics",
            )
        with ctrl3:
            show_best = st.checkbox("Tandai Best Epoch (88 & 74)", value=True, key="rb_best")

        st.plotly_chart(make_training_loss_chart(df11, df10, smooth_window=smooth), width="stretch", theme=None)
        if metrics:
            st.plotly_chart(make_training_metrics_chart(df11, df10, metrics, smooth_window=smooth, show_best_markers=show_best), width="stretch", theme=None)

        with st.expander("Kurva PR, F1, dan Confusion Matrix Asli Ultralytics", expanded=False):
            p11_pr = get_figure_path("yolo11n_BoxPR_curve.png")
            p10_pr = get_figure_path("yolov10n_BoxPR_curve.png")
            p11_f1 = get_figure_path("yolo11n_BoxF1_curve.png")
            p10_f1 = get_figure_path("yolov10n_BoxF1_curve.png")
            if all(p.exists() for p in (p11_pr, p10_pr, p11_f1, p10_f1)):
                k1, k2 = st.columns(2, gap="large")
                with k1:
                    st.image(str(p11_pr), caption="YOLO11n — Precision-Recall Curve", width="stretch")
                    st.image(str(p11_f1), caption="YOLO11n — F1-Confidence Curve", width="stretch")
                with k2:
                    st.image(str(p10_pr), caption="YOLOv10n — Precision-Recall Curve", width="stretch")
                    st.image(str(p10_f1), caption="YOLOv10n — F1-Confidence Curve", width="stretch")
            st.image(str(get_figure_path("cell07_komparasi_training.png")), caption="Ringkasan 4 Panel Konvergensi (Cell 7)", width="stretch")
