"""Entry point utama Sistem Pemantauan Kapal Nelayan Beroklusi — Perairan Teluk Kendari."""

from __future__ import annotations

from pathlib import Path
from PIL import Image
import streamlit as st

_LOGO_FILE = Path(__file__).resolve().parent / "assets" / "branding" / "logo_kota_kendari.png"
_PAGE_ICON = None
if _LOGO_FILE.exists():
    try:
        _PAGE_ICON = Image.open(_LOGO_FILE)
    except Exception:
        _PAGE_ICON = None

st.set_page_config(
    page_title="Pemantauan Kapal Teluk Kendari — YOLO NMS vs NMS-Free",
    page_icon=_PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.data_loader import get_model_status
from src.pages import cv_inspector, research_benchmark, workbench_image, workbench_video
from src.styles import get_logo_base64, inject_custom_css

WORKSPACES = {
    "Deteksi & Analisis Oklusi": workbench_image.render,
    "Analisis & Profiling Video": workbench_video.render,
    "Evaluasi Eksperimen Teluk Kendari": research_benchmark.render,
    "Inspektor IoU, Grid & Dataset": cv_inspector.render,
}


def main() -> None:
    inject_custom_css()
    logo_b64 = get_logo_base64()
    logo_tag = (
        f'<div style="background:rgba(242,248,252,0.96);border:1.5px solid #EAB308;border-radius:8px;padding:4px 5px;flex-shrink:0;">'
        f'<img src="data:image/png;base64,{logo_b64}" alt="Logo Kota Kendari" style="width:46px;height:auto;display:block;"/></div>'
        if logo_b64
        else ""
    )

    with st.sidebar:
        brand_html = "\n".join(
            line.strip()
            for line in f"""
            <div style="display:flex; align-items:center; gap:0.65rem; padding:0.15rem 0 0.62rem 0; border-bottom:2px solid rgba(234,179,8,0.55); margin-bottom:0.55rem;">
                {logo_tag}
                <div>
                    <div style="font-family:'IBM Plex Mono', monospace; font-size:0.68rem; font-weight:700; color:#FDE047; text-transform:uppercase; letter-spacing:0.05em;">
                        Kota Kendari &bull; Sultra
                    </div>
                    <div style="font-size:1.03rem; font-weight:700; color:#FFFFFF; line-height:1.2; margin-top:0.1rem;">
                        Teluk Kendari CV
                    </div>
                    <div style="font-size:0.75rem; color:#BAE6FD; margin-top:0.1rem;">
                        YOLO NMS vs NMS-Free
                    </div>
                </div>
            </div>
            """.splitlines()
            if line.strip()
        )
        st.markdown(brand_html, unsafe_allow_html=True)

        selected_ws = st.radio(
            "Ruang Kerja",
            options=list(WORKSPACES.keys()),
            index=0,
            key="nav_page",
        )

        st.divider()
        asset_st = get_model_status()
        y11_txt = f"Siap ({asset_st['yolo11n_mb']} MB)" if asset_st["yolo11n_exists"] else "Belum ada"
        v10_txt = f"Siap ({asset_st['yolov10n_mb']} MB)" if asset_st["yolov10n_exists"] else "Belum ada"
        vid_txt = f"Siap ({asset_st['video_mb']} MB)" if asset_st["video_exists"] else "Belum ada"
        pf_txt = "Siap (5.343 frame)" if asset_st["profiling_exists"] else "Belum ada"

        status_html = "\n".join(
            line.strip()
            for line in f"""
            <div class="sidebar-status-card">
                <div style="font-weight:700; color:#FDE047; margin-bottom:0.25rem;">Status Model & Aset Lokal</div>
                <div>YOLO11n <code>best.pt</code>: <span style="font-family:'IBM Plex Mono',monospace; color:#BAE6FD;">{y11_txt}</span></div>
                <div>YOLOv10n <code>best.pt</code>: <span style="font-family:'IBM Plex Mono',monospace; color:#7DD3FC;">{v10_txt}</span></div>
                <div>Video Uji H.264: <span style="font-family:'IBM Plex Mono',monospace; color:#E2EEF6;">{vid_txt}</span></div>
                <div>Log Profiling: <span style="font-family:'IBM Plex Mono',monospace; color:#E2EEF6;">{pf_txt}</span></div>
                <div style="font-weight:700; color:#FDE047; margin-top:0.45rem; margin-bottom:0.15rem;">Parameter Wilayah</div>
                <div>Lokasi: <code>03&deg;58'S 122&deg;33'E</code></div>
                <div>Kelas: <code>perahu_kecil</code>, <code>kapal_besar</code></div>
                <div>Oklusi: <code>IoMin &ge; 0,20</code></div>
            </div>
            """.splitlines()
            if line.strip()
        )
        st.markdown(status_html, unsafe_allow_html=True)

    WORKSPACES[selected_ws]()


if __name__ == "__main__":
    main()
