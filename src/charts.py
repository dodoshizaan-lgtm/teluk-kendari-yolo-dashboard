"""Pembuat grafik Plotly bergaya publikasi ilmiah terang untuk workbench dan evaluasi."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.styles import (
    COLOR_ACCENT_AMBER,
    COLOR_ACCENT_GREEN,
    COLOR_ACCENT_ROSE,
    COLOR_NEUTRAL,
    COLOR_YOLO11,
    COLOR_YOLOV10,
)

PLOTLY_BASE_LAYOUT = dict(
    paper_bgcolor="#F2F8FC",
    plot_bgcolor="#E5F1F8",
    font=dict(family="IBM Plex Sans, sans-serif", color="#09233D", size=12),
    margin=dict(l=48, r=24, t=46, b=42),
    legend=dict(
        bgcolor="rgba(242, 248, 252, 0.94)",
        bordercolor="#9EC0D8",
        borderwidth=1,
        font=dict(size=11, color="#09233D"),
    ),
    hoverlabel=dict(bgcolor="#F2F8FC", bordercolor="#15437E", font_color="#09233D", font_size=12),
)


def _apply_grid(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(showgrid=True, gridcolor="#C2D9EA", linecolor="#9EC0D8", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#C2D9EA", linecolor="#9EC0D8", zeroline=False)
    return fig


def make_teluk_kendari_map() -> go.Figure:
    """Peta geospasial interaktif zona pemantauan kapal di Perairan Teluk Kendari."""
    zones = [
        {
            "nama": "Jembatan Teluk Kendari (Koridor Utama)",
            "lat": -3.9742,
            "lon": 122.5678,
            "kategori": "Landmark & Jalur Lintasan",
            "detail": "Koridor keluar-masuk kapal besar dan perahu nelayan menuju Laut Banda",
            "warna": "#D97706",
            "ukuran": 16,
        },
        {
            "nama": "Pelabuhan Perikanan Samudera (PPS) Kendari",
            "lat": -3.9788,
            "lon": 122.5425,
            "kategori": "Zona Padat / Beroklusi",
            "detail": "Tambatan rapat kapal ikan; karakter Subset Beroklusi (7,27 kapal/frame)",
            "warna": COLOR_ACCENT_ROSE,
            "ukuran": 17,
        },
        {
            "nama": "Pelabuhan Nusantara & Teluk Dalam",
            "lat": -3.9685,
            "lon": 122.5565,
            "kategori": "Zona Aktivitas Campuran",
            "detail": "Lalu lintas perahu_kecil (jolor/katinting) bersilangan dengan kapal_besar",
            "warna": COLOR_YOLO11,
            "ukuran": 15,
        },
        {
            "nama": "Pesisir Utara / Kendari Beach",
            "lat": -3.9648,
            "lon": 122.5365,
            "kategori": "Zona Renggang",
            "detail": "Perairan relatif terbuka; karakter Subset Renggang (4,79 kapal/frame)",
            "warna": COLOR_YOLOV10,
            "ukuran": 14,
        },
    ]
    df_z = pd.DataFrame(zones)

    fig = go.Figure()
    for _, row in df_z.iterrows():
        fig.add_trace(
            go.Scattermap(
                lat=[row["lat"]],
                lon=[row["lon"]],
                mode="markers+text",
                marker=dict(size=row["ukuran"], color=row["warna"]),
                text=[row["nama"].split(" (")[0]],
                textposition="top center",
                textfont=dict(size=11, color="#0B253A"),
                name=row["kategori"],
                customdata=[[row["nama"], row["detail"]]],
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Kategori: %{fullData.name}<br>"
                    "%{customdata[1]}<br>"
                    "Koordinat: %{lat:.4f}, %{lon:.4f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        paper_bgcolor="#F2F8FC",
        font=dict(family="IBM Plex Sans, sans-serif", color="#09233D", size=12),
        margin=dict(l=8, r=8, t=42, b=8),
        title=dict(text="Peta Zona Pemantauan Lalu Lintas Kapal — Perairan Teluk Kendari", x=0.01, font=dict(size=13)),
        map=dict(
            style="open-street-map",
            center=dict(lat=-3.9722, lon=122.5520),
            zoom=12.6,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255, 255, 255, 0.92)",
            bordercolor="#CBDCE8",
            borderwidth=1,
            font=dict(size=10),
        ),
        height=390,
    )
    return fig


def make_live_iou_sweep_chart(df_sweep: pd.DataFrame) -> go.Figure:
    """Grafik sensitivitas ambang NMS IoU langsung pada gambar yang diunggah pengguna."""
    y11 = df_sweep[df_sweep["Model"] == "YOLO11n (NMS)"].sort_values("IoU Numerik")
    v10_det = int(df_sweep[df_sweep["Model"] == "YOLOv10n (NMS-Free)"]["Total Deteksi"].iloc[0])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y11["IoU Numerik"],
            y=y11["Total Deteksi"],
            mode="lines+markers+text",
            name="YOLO11n (NMS)",
            line=dict(color=COLOR_YOLO11, width=2.8),
            marker=dict(size=9),
            text=[str(v) for v in y11["Total Deteksi"]],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.30, 0.70],
            y=[v10_det, v10_det],
            mode="lines",
            name=f"YOLOv10n (NMS-Free) = {v10_det} objek",
            line=dict(color=COLOR_YOLOV10, width=2.5, dash="dash"),
        )
    )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text="Pengaruh Ambang NMS IoU terhadap Jumlah Deteksi pada Gambar Input", x=0.01, font=dict(size=13)),
        xaxis_title="Ambang NMS IoU (YOLO11n)",
        yaxis_title="Jumlah Objek Terdeteksi",
        xaxis=dict(tickvals=[0.30, 0.45, 0.60, 0.70]),
        height=330,
    )
    _apply_grid(fig)
    return fig


def make_batch_comparison_chart(df_batch: pd.DataFrame) -> go.Figure:
    """Bandingkan jumlah deteksi YOLO11n vs YOLOv10n pada batch gambar unggahan pengguna."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="YOLO11n (NMS)",
            x=df_batch["Nama Berkas"],
            y=df_batch["Deteksi YOLO11n"],
            marker_color=COLOR_YOLO11,
            text=df_batch["Deteksi YOLO11n"],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="YOLOv10n (NMS-Free)",
            x=df_batch["Nama Berkas"],
            y=df_batch["Deteksi YOLOv10n"],
            marker_color=COLOR_YOLOV10,
            text=df_batch["Deteksi YOLOv10n"],
            textposition="outside",
        )
    )
    max_y = max(1, int(max(df_batch["Deteksi YOLO11n"].max(), df_batch["Deteksi YOLOv10n"].max())) + 3)
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        barmode="group",
        title=dict(text="Perbandingan Jumlah Deteksi per Citra (Batch Uji Pengguna)", x=0.01, font=dict(size=13)),
        yaxis_title="Jumlah Deteksi",
        yaxis_range=[0, max_y],
        height=350,
    )
    _apply_grid(fig)
    return fig


def make_user_video_timeseries(df_log: pd.DataFrame, metric_col: str) -> go.Figure:
    """Grafik log per-frame untuk video yang baru diproses pengguna."""
    fig = go.Figure()
    if metric_col == "Jumlah Deteksi":
        c11, c10, y_lbl = "nms_det", "free_det", "Objek Terdeteksi / Frame"
    elif metric_col == "Latensi (ms)":
        c11, c10, y_lbl = "nms_tot_ms", "free_tot_ms", "Total Latensi (ms)"
    else:
        c11, c10, y_lbl = "nms_oklusi", "free_oklusi", "Pasangan Oklusi (IoMin >= thr)"

    fig.add_trace(go.Scatter(x=df_log["detik"], y=df_log[c11], mode="lines+markers", name="YOLO11n (NMS)", line=dict(color=COLOR_YOLO11, width=2.2)))
    fig.add_trace(go.Scatter(x=df_log["detik"], y=df_log[c10], mode="lines+markers", name="YOLOv10n (NMS-Free)", line=dict(color=COLOR_YOLOV10, width=2.2)))
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text=f"Profil Video Input Pengguna: {metric_col}", x=0.01, font=dict(size=13)),
        xaxis_title="Waktu Video (detik)",
        yaxis_title=y_lbl,
        height=340,
        hovermode="x unified",
    )
    _apply_grid(fig)
    return fig


def make_radar_comparison() -> go.Figure:
    """Radar komparatif 6-sumbu antara YOLO11n (NMS IoU=0.6) dan YOLOv10n (NMS-Free)."""
    categories = [
        "mAP@0.5 Beroklusi",
        "mAP@0.5:0.95 Beroklusi",
        "F1-Score Beroklusi",
        "Kecepatan (FPS)",
        "mAP@0.5 Renggang",
        "mAP@0.5 Validasi",
    ]
    y11_raw = [0.3104, 0.1321, 0.3391, 70.17, 0.2898, 0.6727]
    v10_raw = [0.3502, 0.1511, 0.3747, 82.29, 0.2611, 0.6696]
    max_refs = [0.40, 0.18, 0.45, 90.0, 0.40, 0.80]

    y11_norm = [round(v / m * 100, 1) for v, m in zip(y11_raw, max_refs)]
    v10_norm = [round(v / m * 100, 1) for v, m in zip(v10_raw, max_refs)]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=y11_norm + [y11_norm[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name="YOLO11n (NMS IoU=0.6)",
            line=dict(color=COLOR_YOLO11, width=2.4),
            fillcolor="rgba(29, 78, 216, 0.12)",
            customdata=y11_raw + [y11_raw[0]],
            hovertemplate="%{theta}<br>Skor Relatif: %{r:.1f}%<br>Nilai Asli: %{customdata:.4f}<extra>YOLO11n</extra>",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=v10_norm + [v10_norm[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name="YOLOv10n (NMS-Free)",
            line=dict(color=COLOR_YOLOV10, width=2.4),
            fillcolor="rgba(15, 118, 110, 0.15)",
            customdata=v10_raw + [v10_raw[0]],
            hovertemplate="%{theta}<br>Skor Relatif: %{r:.1f}%<br>Nilai Asli: %{customdata:.4f}<extra>YOLOv10n</extra>",
        )
    )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text="Profil Komparatif 6-Dimensi (Skala Relatif)", x=0.01, font=dict(size=13)),
        polar=dict(
            bgcolor="#F8FAFC",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#CBD5E1", tickfont=dict(size=9, color="#475569")),
            angularaxis=dict(gridcolor="#CBD5E1", tickfont=dict(size=11, color="#0F172A")),
        ),
        height=390,
    )
    return fig


def make_dataset_eda_charts(df_stats: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Grafik EDA dataset Teluk Kendari: sebaran kelas & kepadatan per gambar."""
    fig_cls = go.Figure()
    fig_cls.add_trace(
        go.Bar(
            name="perahu_kecil (Kelas 0)",
            x=df_stats["Label Tampilan"],
            y=df_stats["perahu_kecil"],
            marker_color=COLOR_YOLO11,
            text=df_stats["perahu_kecil"],
            textposition="outside",
        )
    )
    fig_cls.add_trace(
        go.Bar(
            name="kapal_besar (Kelas 1)",
            x=df_stats["Label Tampilan"],
            y=df_stats["kapal_besar"],
            marker_color=COLOR_ACCENT_AMBER,
            text=df_stats["kapal_besar"],
            textposition="outside",
        )
    )
    fig_cls.update_layout(
        **PLOTLY_BASE_LAYOUT,
        barmode="group",
        title=dict(text="Sebaran Anotasi per Kelas pada Setiap Split & Subset", x=0.01, font=dict(size=13)),
        yaxis_title="Jumlah Anotasi (Kotak)",
        height=360,
    )
    _apply_grid(fig_cls)

    colors_dens = [COLOR_NEUTRAL, COLOR_NEUTRAL, "#64748B", COLOR_ACCENT_GREEN, COLOR_ACCENT_ROSE]
    fig_dens = go.Figure(
        go.Bar(
            x=df_stats["Label Tampilan"],
            y=df_stats["Rata-rata/Gambar"],
            marker_color=colors_dens,
            text=[f"{v:.2f}" for v in df_stats["Rata-rata/Gambar"]],
            textposition="outside",
        )
    )
    fig_dens.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text="Kepadatan Rata-rata Kapal per Gambar (Renggang vs Beroklusi)", x=0.01, font=dict(size=13)),
        yaxis_title="Rata-rata Kapal / Gambar",
        yaxis_range=[0, 12.2],
        height=360,
    )
    _apply_grid(fig_dens)
    return fig_cls, fig_dens


def make_training_loss_chart(df11: pd.DataFrame, df10: pd.DataFrame, smooth_window: int = 1) -> go.Figure:
    """Kurva loss training (box, cls, dfl) antara YOLO11n dan YOLOv10n."""
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Train Box Loss", "Train Cls Loss", "Train DFL Loss"),
        horizontal_spacing=0.07,
    )
    for col_name, col_idx in [("box_loss", 1), ("cls_loss", 2), ("dfl_loss", 3)]:
        y11 = df11[col_name].rolling(smooth_window, min_periods=1).mean()
        y10 = df10[col_name].rolling(smooth_window, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(x=df11["epoch"], y=y11, mode="lines", name="YOLO11n (NMS)", line=dict(color=COLOR_YOLO11, width=2.2), showlegend=(col_idx == 1), legendgroup="y11"),
            row=1,
            col=col_idx,
        )
        fig.add_trace(
            go.Scatter(x=df10["epoch"], y=y10, mode="lines", name="YOLOv10n (NMS-Free)", line=dict(color=COLOR_YOLOV10, width=2.2), showlegend=(col_idx == 1), legendgroup="y10"),
            row=1,
            col=col_idx,
        )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text=f"Penurunan Loss Selama Training (Smoothing = {smooth_window} epoch)", x=0.01, font=dict(size=13)),
        height=340,
        hovermode="x unified",
    )
    for idx in (1, 2, 3):
        fig.update_xaxes(title_text="Epoch", row=1, col=idx)
    _apply_grid(fig)
    return fig


def make_training_metrics_chart(
    df11: pd.DataFrame,
    df10: pd.DataFrame,
    selected_metrics: list[str],
    smooth_window: int = 1,
    show_best_markers: bool = True,
) -> go.Figure:
    """Kurva konvergensi metrik validasi per epoch."""
    metric_labels = {
        "map50": "Val mAP@0.5",
        "map50_95": "Val mAP@0.5:0.95",
        "precision": "Val Precision",
        "recall": "Val Recall",
        "fitness": "Fitness (0.1·mAP50 + 0.9·mAP50:95)",
    }
    n_plots = max(1, len(selected_metrics))
    cols = 2 if n_plots > 1 else 1
    rows = (n_plots + cols - 1) // cols

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=[metric_labels[m] for m in selected_metrics],
        horizontal_spacing=0.08,
        vertical_spacing=0.14,
    )

    for i, m in enumerate(selected_metrics):
        r = i // cols + 1
        c = i % cols + 1
        y11 = df11[m].rolling(smooth_window, min_periods=1).mean()
        y10 = df10[m].rolling(smooth_window, min_periods=1).mean()

        fig.add_trace(
            go.Scatter(x=df11["epoch"], y=y11, mode="lines", name="YOLO11n (Stop Ep 108)", line=dict(color=COLOR_YOLO11, width=2.2), showlegend=(i == 0), legendgroup="y11"),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatter(x=df10["epoch"], y=y10, mode="lines", name="YOLOv10n (Stop Ep 94)", line=dict(color=COLOR_YOLOV10, width=2.2), showlegend=(i == 0), legendgroup="y10"),
            row=r,
            col=c,
        )
        if show_best_markers:
            b11 = df11.loc[df11["epoch"] == 88]
            b10 = df10.loc[df10["epoch"] == 74]
            if not b11.empty:
                fig.add_trace(
                    go.Scatter(x=[88], y=[float(b11[m].iloc[0])], mode="markers", marker=dict(color=COLOR_YOLO11, size=9, symbol="star"), name="Best YOLO11n (Ep 88)", showlegend=(i == 0), legendgroup="b11"),
                    row=r,
                    col=c,
                )
            if not b10.empty:
                fig.add_trace(
                    go.Scatter(x=[74], y=[float(b10[m].iloc[0])], mode="markers", marker=dict(color=COLOR_YOLOV10, size=9, symbol="diamond"), name="Best YOLOv10n (Ep 74)", showlegend=(i == 0), legendgroup="b10"),
                    row=r,
                    col=c,
                )

    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text="Kurva Konvergensi Metrik Validasi (88 Citra, 909 Instansi)", x=0.01, font=dict(size=13)),
        height=320 * rows + 40,
        hovermode="x unified",
    )
    _apply_grid(fig)
    return fig


def make_val_iou_selection_chart(df_val_iou: pd.DataFrame) -> go.Figure:
    """Grafik pemilihan ambang NMS IoU pada split validasi (tanpa data leakage)."""
    colors = [COLOR_ACCENT_GREEN if sel else COLOR_YOLO11 for sel in df_val_iou["Terpilih"]]
    fig = go.Figure(
        go.Bar(
            x=[f"IoU = {v:.2f}" for v in df_val_iou["NMS IoU"]],
            y=df_val_iou["mAP@0.5"],
            marker_color=colors,
            text=[f"{v:.4f}" + (" (Terpilih)" if s else "") for v, s in zip(df_val_iou["mAP@0.5"], df_val_iou["Terpilih"])],
            textposition="outside",
        )
    )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text="Seleksi NMS IoU pada Split Validasi (Anti Data Leakage)", x=0.01, font=dict(size=13)),
        yaxis_title="Validation mAP@0.5",
        yaxis_range=[0.64, 0.705],
        height=330,
    )
    _apply_grid(fig)
    return fig


def make_iou_sensitivity_chart(df_eval: pd.DataFrame, subset_name: str, metric_col: str) -> go.Figure:
    """Sensitivitas ambang NMS IoU YOLO11n vs baseline YOLOv10n NMS-Free."""
    sub = df_eval[df_eval["Subset"] == subset_name]
    y11 = sub[sub["Model"] == "YOLO11n (NMS)"].copy()
    y11["iou_num"] = pd.to_numeric(y11["NMS IoU"], errors="coerce")
    y11 = y11.sort_values("iou_num")
    v10_val = float(sub[sub["Model"] == "YOLOv10n (NMS-Free)"][metric_col].iloc[0])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y11["iou_num"],
            y=y11[metric_col],
            mode="lines+markers+text",
            name="YOLO11n (NMS-Based)",
            line=dict(color=COLOR_YOLO11, width=2.8),
            marker=dict(size=9),
            text=[f"{v:.4f}" for v in y11[metric_col]],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.30, 0.70],
            y=[v10_val, v10_val],
            mode="lines",
            name=f"YOLOv10n (NMS-Free) = {v10_val:.4f}",
            line=dict(color=COLOR_YOLOV10, width=2.6, dash="dash"),
        )
    )
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text=f"Sensitivitas NMS IoU — {subset_name} ({metric_col})", x=0.01, font=dict(size=13)),
        xaxis_title="Ambang NMS IoU (YOLO11n)",
        yaxis_title=metric_col,
        xaxis=dict(tickvals=[0.30, 0.45, 0.60, 0.70]),
        height=360,
    )
    _apply_grid(fig)
    return fig


def make_subset_comparison_chart(df_eval: pd.DataFrame, metric_col: str, yolo11_iou: str = "0.6") -> go.Figure:
    """Komparasi skor antar subset (Test Total, Renggang, Beroklusi)."""
    subsets = ["Test Total", "Subset Renggang", "Subset Beroklusi"]
    target_iou = float(yolo11_iou)
    y11_vals, v10_vals = [], []
    for s in subsets:
        sub = df_eval[df_eval["Subset"] == s]
        y11_sub = sub[sub["Model"] == "YOLO11n (NMS)"].copy()
        y11_sub["_iou_num"] = pd.to_numeric(y11_sub["NMS IoU"], errors="coerce")
        y11_match = y11_sub[(y11_sub["_iou_num"] - target_iou).abs() < 1e-6]
        y11_vals.append(float(y11_match[metric_col].iloc[0]))
        v10_vals.append(float(sub[sub["Model"] == "YOLOv10n (NMS-Free)"][metric_col].iloc[0]))

    fig = go.Figure()
    fig.add_trace(go.Bar(name=f"YOLO11n (IoU={yolo11_iou})", x=subsets, y=y11_vals, marker_color=COLOR_YOLO11, text=[f"{v:.4f}" for v in y11_vals], textposition="outside"))
    fig.add_trace(go.Bar(name="YOLOv10n (NMS-Free)", x=subsets, y=v10_vals, marker_color=COLOR_YOLOV10, text=[f"{v:.4f}" for v in v10_vals], textposition="outside"))
    max_y = max(y11_vals + v10_vals) * 1.18
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        barmode="group",
        title=dict(text=f"Komparasi Antar Subset Uji ({metric_col})", x=0.01, font=dict(size=13)),
        yaxis_title=metric_col,
        yaxis_range=[0, max_y],
        height=360,
    )
    _apply_grid(fig)
    return fig


def make_confusion_breakdown_chart(df_cls: pd.DataFrame) -> go.Figure:
    """Distribusi Confusion Matrix per kelas & model."""
    labels = [f"{r['Model']} | {r['Kelas']}" for _, r in df_cls.iterrows()]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Benar (TP)", y=labels, x=df_cls["CM Benar (%)"], orientation="h", marker_color=COLOR_ACCENT_GREEN, text=[f"{v:.1f}%" for v in df_cls["CM Benar (%)"]], textposition="inside"))
    fig.add_trace(go.Bar(name="Tertukar Kelas", y=labels, x=df_cls["CM Tertukar (%)"], orientation="h", marker_color=COLOR_ACCENT_AMBER, text=[f"{v:.1f}%" for v in df_cls["CM Tertukar (%)"]], textposition="inside"))
    fig.add_trace(go.Bar(name="Terlewat / BG", y=labels, x=df_cls["CM Terlewat/BG (%)"], orientation="h", marker_color=COLOR_ACCENT_ROSE, text=[f"{v:.1f}%" for v in df_cls["CM Terlewat/BG (%)"]], textposition="inside"))
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        barmode="stack",
        title=dict(text="Breakdown Confusion Matrix per Kelas (Test Total, conf=0,25)", x=0.01, font=dict(size=13)),
        xaxis_title="Persentase Ground Truth (%)",
        xaxis_range=[0, 102],
        height=330,
    )
    _apply_grid(fig)
    return fig


def make_class_agnostic_chart(df_agn: pd.DataFrame) -> go.Figure:
    """Bandingkan mAP@0.5 skema 2-kelas vs 1-kelas (class-agnostic)."""
    fig = go.Figure()
    fig.add_trace(go.Bar(name="2-Kelas (perahu vs kapal)", x=df_agn["Model"], y=df_agn["2-Kelas mAP@0.5"], marker_color=COLOR_ACCENT_ROSE, text=[f"{v:.4f}" for v in df_agn["2-Kelas mAP@0.5"]], textposition="outside"))
    fig.add_trace(go.Bar(name="1-Kelas Class-Agnostic", x=df_agn["Model"], y=df_agn["1-Kelas (Agnostic) mAP@0.5"], marker_color=COLOR_ACCENT_GREEN, text=[f"{v:.4f}" for v in df_agn["1-Kelas (Agnostic) mAP@0.5"]], textposition="outside"))
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        barmode="group",
        title=dict(text="Lonjakan mAP@0.5 pada Evaluasi Class-Agnostic", x=0.01, font=dict(size=13)),
        yaxis_title="mAP@0.5 (Test Total)",
        yaxis_range=[0, 0.65],
        height=330,
    )
    _apply_grid(fig)
    return fig


def make_video_profiling_charts(df_vid: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Grafik stacked latensi per frame (ms) dan perbandingan FPS rata-rata."""
    fig_lat = go.Figure()
    for comp, col_hex in [
        ("Preprocess (ms)", "#64748B"),
        ("Inference (ms)", COLOR_YOLO11),
        ("Postprocess (ms)", COLOR_YOLOV10),
    ]:
        fig_lat.add_trace(go.Bar(name=comp, x=df_vid["Model"], y=df_vid[comp], marker_color=col_hex, text=[f"{v:.2f} ms" for v in df_vid[comp]], textposition="inside"))
    fig_lat.update_layout(
        **PLOTLY_BASE_LAYOUT,
        barmode="stack",
        title=dict(text="Rincian Latensi per Frame (5.343 Frame, 1080p)", x=0.01, font=dict(size=13)),
        yaxis_title="Waktu (ms)",
        yaxis_range=[0, 17],
        height=340,
    )
    _apply_grid(fig_lat)

    fig_fps = go.Figure(
        go.Bar(x=df_vid["Model"], y=df_vid["Rata-rata FPS"], marker_color=[COLOR_YOLO11, COLOR_YOLOV10], text=[f"{v:.2f} FPS" for v in df_vid["Rata-rata FPS"]], textposition="outside")
    )
    fig_fps.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text="Throughput Inferensi Video Penuh (+17,27% Lebih Cepat)", x=0.01, font=dict(size=13)),
        yaxis_title="Frame per Detik (FPS)",
        yaxis_range=[0, 96],
        height=340,
    )
    _apply_grid(fig_fps)
    return fig_lat, fig_fps


def make_per_frame_video_chart(df_pf: pd.DataFrame, metric_mode: str, smooth_window: int = 25) -> go.Figure:
    """Grafik deret waktu 5.343 frame video Teluk Kendari."""
    df_plot = df_pf.copy()
    if metric_mode == "Total Latensi (ms)":
        y11 = df_plot["nms_tot_ms"].rolling(smooth_window, min_periods=1).mean()
        y10 = df_plot["free_tot_ms"].rolling(smooth_window, min_periods=1).mean()
        y_title = "Latensi Total (ms)"
        title_txt = f"Latensi Total per Frame (5.343 Frame, Moving Avg = {smooth_window})"
    elif metric_mode == "Kecepatan Sesaat (FPS)":
        y11 = (1000.0 / df_plot["nms_tot_ms"].clip(lower=0.1)).rolling(smooth_window, min_periods=1).mean()
        y10 = (1000.0 / df_plot["free_tot_ms"].clip(lower=0.1)).rolling(smooth_window, min_periods=1).mean()
        y_title = "FPS Sesaat"
        title_txt = f"Stabilitas Throughput FPS (5.343 Frame, Moving Avg = {smooth_window})"
    else:
        y11 = df_plot["nms_det"].rolling(smooth_window, min_periods=1).mean()
        y10 = df_plot["free_det"].rolling(smooth_window, min_periods=1).mean()
        y_title = "Jumlah Deteksi / Frame"
        title_txt = f"Jumlah Deteksi Kapal per Frame (5.343 Frame, Moving Avg = {smooth_window})"

    step = max(1, len(df_plot) // 1100)
    x_frames = df_plot["frame"].iloc[::step]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_frames, y=y11.iloc[::step], mode="lines", name="YOLO11n (NMS IoU=0,6)", line=dict(color=COLOR_YOLO11, width=2.0)))
    fig.add_trace(go.Scatter(x=x_frames, y=y10.iloc[::step], mode="lines", name="YOLOv10n (NMS-Free)", line=dict(color=COLOR_YOLOV10, width=2.0)))
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text=title_txt, x=0.01, font=dict(size=13)),
        xaxis_title="Indeks Frame Video (1 – 5.343)",
        yaxis_title=y_title,
        height=350,
        hovermode="x unified",
    )
    _apply_grid(fig)
    return fig


def make_iou_geometry_chart(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
    label_a: str,
    label_b: str,
) -> tuple[go.Figure, dict]:
    """Visualisasi interaktif dua bounding box + irisan dan hitung IoU serta IoMin eksak."""
    ax1, ax2 = min(box_a[0], box_a[2]), max(box_a[0], box_a[2])
    ay1, ay2 = min(box_a[1], box_a[3]), max(box_a[1], box_a[3])
    bx1, bx2 = min(box_b[0], box_b[2]), max(box_b[0], box_b[2])
    by1, by2 = min(box_b[1], box_b[3]), max(box_b[1], box_b[3])

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    min_area = min(area_a, area_b)
    iou = inter_area / union_area if union_area > 0 else 0.0
    iomin = inter_area / min_area if min_area > 0 else 0.0

    fig = go.Figure()
    fig.add_shape(type="rect", x0=ax1, y0=ay1, x1=ax2, y1=ay2, line=dict(color=COLOR_YOLO11, width=2.5), fillcolor="rgba(29, 78, 216, 0.14)")
    fig.add_shape(type="rect", x0=bx1, y0=by1, x1=bx2, y1=by2, line=dict(color=COLOR_YOLOV10, width=2.5), fillcolor="rgba(15, 118, 110, 0.14)")
    if inter_area > 0:
        fig.add_shape(type="rect", x0=ix1, y0=iy1, x1=ix2, y1=iy2, line=dict(color=COLOR_ACCENT_ROSE, width=2, dash="dot"), fillcolor="rgba(185, 28, 28, 0.25)")

    fig.add_trace(go.Scatter(x=[(ax1 + ax2) / 2], y=[(ay1 + ay2) / 2], mode="markers", marker=dict(color=COLOR_YOLO11, size=9), name=label_a))
    fig.add_trace(go.Scatter(x=[(bx1 + bx2) / 2], y=[(by1 + by2) / 2], mode="markers", marker=dict(color=COLOR_YOLOV10, size=9), name=label_b))
    if inter_area > 0:
        fig.add_trace(go.Scatter(x=[(ix1 + ix2) / 2], y=[(iy1 + iy2) / 2], mode="markers", marker=dict(color=COLOR_ACCENT_ROSE, size=9), name=f"Irisan ({inter_area:.1f} px²)"))

    pad = 15
    fig.update_layout(
        **PLOTLY_BASE_LAYOUT,
        title=dict(text=f"Geometri Kotak — IoU = {iou:.4f} | IoMin = {iomin:.4f}", x=0.01, font=dict(size=13)),
        xaxis=dict(range=[min(ax1, bx1) - pad, max(ax2, bx2) + pad], title="Koordinat X (piksel)"),
        yaxis=dict(range=[max(ay2, by2) + pad, min(ay1, by1) - pad], title="Koordinat Y (piksel)", scaleanchor="x", scaleratio=1),
        height=350,
    )
    _apply_grid(fig)

    return fig, {
        "area_a": area_a,
        "area_b": area_b,
        "inter_area": inter_area,
        "union_area": union_area,
        "iou": iou,
        "iomin": iomin,
    }
