"""Tema maritim Kota Kendari & Teluk Kendari: palet biru laut dalam, aksen emas & merah pita lambang."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
LOGO_PATH = ROOT_DIR / "assets" / "branding" / "logo_kota_kendari.png"

COLOR_YOLO11 = "#15437E"        # Biru Perisai Kota Kendari: YOLO11n (NMS-Based)
COLOR_YOLOV10 = "#0E7490"       # Teal Teluk Kendari: YOLOv10n (NMS-Free)
COLOR_GOLD = "#D97706"          # Emas Kubah & Padi Lambang Kendari
COLOR_ACCENT_GREEN = "#15803D"  # Hijau Verifikasi
COLOR_ACCENT_AMBER = "#B45309"  # Amber Gelap
COLOR_ACCENT_ROSE = "#B91C1C"   # Merah Pita Kota Kendari / Oklusi
COLOR_NEUTRAL = "#334155"       # Slate Maritim
COLOR_ALERT = COLOR_ACCENT_ROSE


@st.cache_data
def get_logo_base64() -> str:
    """Kembalikan string base64 PNG transparan Logo Kota Kendari jika tersedia."""
    if not LOGO_PATH.exists():
        return ""
    return base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")


def inject_custom_css() -> None:
    """Suntikkan CSS bertema maritim Kota Kendari yang kaya warna pesisir (tidak putih polos)."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            color: #09233D;
        }

        /* Kanvas utama bernuansa biru pesisir Teluk Kendari dengan motif gelombang halus */
        [data-testid="stAppViewContainer"] {
            background-color: #D8E8F4;
            background-image:
                url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='220' height='64' viewBox='0 0 220 64'%3E%3Cpath d='M0 32 Q 55 18, 110 32 T 220 32' fill='none' stroke='%239EC0D8' stroke-width='1' stroke-opacity='0.28'/%3E%3Cpath d='M0 52 Q 55 38, 110 52 T 220 52' fill='none' stroke='%239EC0D8' stroke-width='0.8' stroke-opacity='0.20'/%3E%3C/svg%3E"),
                linear-gradient(180deg, #CFE3F2 0%, #DFECF6 52%, #E8F2F9 100%);
        }

        /* Header bar atas bernuansa Navy Kota Kendari + garis emas */
        [data-testid="stHeader"] {
            background-color: #071E36;
            border-bottom: 2px solid #EAB308;
            height: 2.85rem;
        }
        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg {
            color: #F1F7FC !important;
            fill: #F1F7FC !important;
        }

        .block-container {
            padding-top: 3.55rem !important;
            padding-left: 2.1rem !important;
            padding-right: 2.1rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 100% !important;
        }

        /* Sidebar Deep Royal Navy Kota Kendari */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #071E36 0%, #0D355B 58%, #0D4D66 100%);
            border-right: 3px solid #EAB308;
        }

        section[data-testid="stSidebar"] > div:first-child {
            padding-top: 0.75rem;
        }

        section[data-testid="stSidebar"] * {
            color: #EEF6FC;
        }

        section[data-testid="stSidebar"] code {
            background-color: rgba(255, 255, 255, 0.14);
            color: #FDE047;
            padding: 0.08rem 0.32rem;
            border-radius: 4px;
        }

        section[data-testid="stSidebar"] hr {
            border-color: rgba(234, 179, 8, 0.38);
            margin: 0.55rem 0;
        }

        /* Label "Ruang Kerja" tanpa kotak — hanya teks kecil rapi */
        section[data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stWidgetLabel"] p {
            font-size: 0.71rem !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #93C5FD !important;
            margin-bottom: 0.35rem;
        }

        /* Item radio sidebar seragam penuh lebar & menonjolkan item aktif */
        section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {
            gap: 0.30rem;
            width: 100%;
        }

        section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label {
            width: 100% !important;
            box-sizing: border-box;
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(186, 230, 253, 0.18);
            border-radius: 7px;
            padding: 0.42rem 0.65rem;
            margin: 0 !important;
            transition: background 0.15s ease, border-color 0.15s ease;
        }

        section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:hover {
            background: rgba(250, 204, 21, 0.14);
            border-color: #FACC15;
        }

        section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
            background: rgba(234, 179, 8, 0.20) !important;
            border-color: #FACC15 !important;
            border-left: 4px solid #FACC15 !important;
        }

        section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label p {
            font-size: 0.85rem !important;
            font-weight: 600 !important;
            line-height: 1.25 !important;
        }

        /* Masthead Teluk Kendari dengan siluet Jembatan Teluk Kendari & trim emas-merah Kota Kendari */
        .kendari-masthead {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #071E36 0%, #143D73 54%, #0E5A6F 100%);
            border: 1px solid #0B3A57;
            border-top: 3px solid #B91C1C;
            border-bottom: 4px solid #EAB308;
            border-radius: 10px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1.05rem;
            box-shadow: 0 6px 18px rgba(7, 30, 54, 0.18);
        }

        .masthead-grid {
            position: relative;
            z-index: 2;
            display: flex;
            align-items: center;
            gap: 1.1rem;
        }

        .masthead-logo-wrap {
            flex: 0 0 auto;
            background: rgba(242, 248, 252, 0.96);
            border: 2px solid #EAB308;
            border-radius: 10px;
            padding: 0.38rem 0.45rem;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22);
        }

        .masthead-logo-wrap img {
            width: 58px;
            height: auto;
            display: block;
        }

        .masthead-text {
            flex: 1 1 auto;
            max-width: 820px;
        }

        .kendari-masthead .masthead-kicker {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.72rem !important;
            font-weight: 700 !important;
            color: #FDE047 !important;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }

        .kendari-masthead .masthead-title {
            font-size: 1.42rem !important;
            font-weight: 700 !important;
            color: #FFFFFF !important;
            line-height: 1.28 !important;
            margin: 0 !important;
        }

        .kendari-masthead .masthead-subtitle {
            font-size: 0.87rem !important;
            color: #E2EEF6 !important;
            line-height: 1.45 !important;
            margin: 0.32rem 0 0 0 !important;
        }

        .masthead-coord {
            display: inline-block;
            margin-top: 0.45rem;
            font-family: 'IBM Plex Mono', monospace;
            font-size: 0.71rem;
            color: #BAE6FD;
            background: rgba(7, 30, 54, 0.60);
            border: 1px solid rgba(250, 204, 21, 0.42);
            padding: 0.16rem 0.58rem;
            border-radius: 4px;
        }

        .masthead-bridge-svg {
            position: absolute;
            right: 0.75rem;
            bottom: 0;
            width: 340px;
            height: 112px;
            opacity: 0.28;
            z-index: 1;
            pointer-events: none;
        }

        /* Kartu metrik pesisir bernuansa biru-es lembut (anti putih polos) */
        .stat-box {
            background: linear-gradient(180deg, #F4F9FD 0%, #E9F3FA 100%);
            border: 1px solid #9EC0D8;
            border-left: 4px solid #15437E;
            border-radius: 8px;
            padding: 0.72rem 0.90rem;
            height: 100%;
            box-shadow: 0 2px 6px rgba(7, 30, 54, 0.06);
        }

        .stat-box.teal { border-left-color: #0E7490; }
        .stat-box.blue { border-left-color: #15437E; }
        .stat-box.red { border-left-color: #B91C1C; }
        .stat-box.amber { border-left-color: #D97706; }
        .stat-box.slate { border-left-color: #334155; }

        .stat-label {
            font-size: 0.73rem;
            font-weight: 700;
            color: #334E68;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }

        .stat-value {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.28rem;
            font-weight: 600;
            color: #09233D;
            margin: 0.18rem 0 0.12rem 0;
        }

        .stat-note {
            font-size: 0.78rem;
            color: #334E68;
            line-height: 1.35;
        }

        /* Strip legenda kelas & zona oklusi */
        .legend-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 1.15rem;
            align-items: center;
            background: #EDF5FB;
            border: 1px solid #9EC0D8;
            border-radius: 7px;
            padding: 0.45rem 0.85rem;
            margin: 0.45rem 0 0.65rem 0;
            font-size: 0.81rem;
            color: #09233D;
        }

        .legend-item {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            font-weight: 500;
        }

        .swatch {
            width: 12px;
            height: 12px;
            border-radius: 3px;
            display: inline-block;
        }

        .swatch.dashed {
            background: transparent;
            border: 2px dashed #B91C1C;
        }

        /* Judul sub-bagian */
        .section-title {
            font-size: 1.03rem;
            font-weight: 700;
            color: #071E36;
            margin: 1rem 0 0.55rem 0;
            padding: 0.24rem 0 0.30rem 0.62rem;
            border-left: 4px solid #EAB308;
            border-bottom: 1px solid #A9C7DC;
            background: rgba(242, 248, 252, 0.55);
            border-radius: 0 5px 0 0;
        }

        /* Catatan teknis */
        .tech-note {
            background-color: #EDF5FB;
            border: 1px solid #9EC0D8;
            border-left: 4px solid #334155;
            border-radius: 7px;
            padding: 0.75rem 0.95rem;
            font-size: 0.86rem;
            color: #09233D;
            line-height: 1.5;
            margin: 0.5rem 0 0.9rem 0;
        }

        .tech-note.blue { border-left-color: #15437E; background-color: #E3EFFA; border-color: #93B8DC; }
        .tech-note.teal { border-left-color: #0E7490; background-color: #E1F4F7; border-color: #8FD2DE; }
        .tech-note.amber { border-left-color: #D97706; background-color: #FEF5E0; border-color: #F5C97A; }

        /* Tab bernuansa maritim dengan tab aktif Navy & aksen emas */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.38rem;
            border-bottom: 2px solid #9EC0D8;
            padding-bottom: 0.18rem;
        }

        .stTabs [data-baseweb="tab"] {
            padding: 0.46rem 0.92rem;
            font-weight: 600;
            font-size: 0.87rem;
            color: #0B3558;
            background-color: #E8F2F9;
            border: 1px solid #B0CCE0;
            border-radius: 6px 6px 0 0;
        }

        .stTabs [aria-selected="true"] {
            background-color: #0B3558 !important;
            color: #FFFFFF !important;
            border-color: #0B3558 !important;
            border-bottom: 3px solid #EAB308 !important;
        }

        /* Kartu metrik & expander di area utama */
        [data-testid="stMetric"] {
            background-color: #EEF6FC;
            border: 1px solid #9EC0D8;
            border-radius: 7px;
            padding: 0.55rem 0.75rem;
        }

        [data-testid="stMetricValue"] {
            font-family: 'IBM Plex Mono', monospace;
            font-size: 1.28rem;
            color: #09233D;
        }

        [data-testid="stExpander"] {
            background-color: #EDF5FB;
            border: 1px solid #9EC0D8;
            border-radius: 8px;
        }

        /* Panel kontrol berbingkai di area utama */
        [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: rgba(242, 248, 252, 0.90);
            border: 1px solid #9EC0D8 !important;
            border-radius: 10px !important;
            box-shadow: 0 2px 6px rgba(7, 30, 54, 0.05);
        }

        /* Kotak status sidebar transparan & ringkas */
        .sidebar-status-card {
            background: rgba(7, 30, 54, 0.54);
            border: 1px solid rgba(186, 230, 253, 0.25);
            border-left: 3px solid #EAB308;
            border-radius: 8px;
            padding: 0.52rem 0.68rem;
            font-size: 0.74rem;
            line-height: 1.50;
            color: #E2EEF6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


_BRIDGE_SVG = (
    '<svg class="masthead-bridge-svg" viewBox="0 0 360 120" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M95 104 L105 16 L115 104" stroke="#E2EEF6" stroke-width="2.4" fill="none"/>'
    '<path d="M245 104 L255 16 L265 104" stroke="#E2EEF6" stroke-width="2.4" fill="none"/>'
    '<line x1="105" y1="22" x2="35" y2="82" stroke="#E2EEF6" stroke-width="1"/>'
    '<line x1="105" y1="22" x2="62" y2="82" stroke="#E2EEF6" stroke-width="1"/>'
    '<line x1="105" y1="22" x2="148" y2="82" stroke="#E2EEF6" stroke-width="1"/>'
    '<line x1="105" y1="22" x2="176" y2="82" stroke="#E2EEF6" stroke-width="1"/>'
    '<line x1="255" y1="22" x2="184" y2="82" stroke="#E2EEF6" stroke-width="1"/>'
    '<line x1="255" y1="22" x2="212" y2="82" stroke="#E2EEF6" stroke-width="1"/>'
    '<line x1="255" y1="22" x2="298" y2="82" stroke="#E2EEF6" stroke-width="1"/>'
    '<line x1="255" y1="22" x2="325" y2="82" stroke="#E2EEF6" stroke-width="1"/>'
    '<line x1="8" y1="82" x2="352" y2="82" stroke="#FDE047" stroke-width="2.6"/>'
    '<path d="M0 102 Q 45 94, 90 102 T 180 102 T 270 102 T 360 102" stroke="#BAE6FD" stroke-width="1.6" fill="none"/>'
    '<path d="M0 112 Q 45 105, 90 112 T 180 112 T 270 112 T 360 112" stroke="#7DD3FC" stroke-width="1.3" fill="none"/>'
    "</svg>"
)


def _render_html(snippet: str) -> None:
    """Kirim HTML rapat tanpa indentasi 4 spasi agar CommonMark tidak menganggapnya blok kode."""
    compact = "\n".join(line.strip() for line in snippet.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def render_page_header(kicker: str, title: str, subtitle: str, show_bridge_svg: bool = True) -> None:
    """Render masthead maritim Teluk Kendari beserta Logo Kota Kendari dan siluet Jembatan Teluk Kendari."""
    logo_b64 = get_logo_base64()
    logo_html = (
        f'<div class="masthead-logo-wrap"><img src="data:image/png;base64,{logo_b64}" alt="Logo Kota Kendari"/></div>'
        if logo_b64
        else ""
    )
    svg_html = _BRIDGE_SVG if show_bridge_svg else ""

    _render_html(
        f"""
        <div class="kendari-masthead">
            {svg_html}
            <div class="masthead-grid">
                {logo_html}
                <div class="masthead-text">
                    <div class="masthead-kicker">{html.escape(kicker)}</div>
                    <div class="masthead-title">{html.escape(title)}</div>
                    <p class="masthead-subtitle">{html.escape(subtitle)}</p>
                    <span class="masthead-coord">03&deg;58'S 122&deg;33'E &bull; Perairan Teluk Kendari, Kota Kendari, Sulawesi Tenggara</span>
                </div>
            </div>
        </div>
        """
    )


def render_class_legend() -> None:
    """Render strip legenda warna kotak deteksi dan zona oklusi."""
    _render_html(
        """
        <div class="legend-strip">
            <span style="font-weight:700; color:#09233D;">Legenda Visualisasi:</span>
            <span class="legend-item"><span class="swatch" style="background:#2563EB;"></span><code>perahu_kecil</code> (Perahu Nelayan / Jolor)</span>
            <span class="legend-item"><span class="swatch" style="background:#D97706;"></span><code>kapal_besar</code> (Kapal Ikan / Niaga)</span>
            <span class="legend-item"><span class="swatch dashed"></span>Zona Oklusi Terukur (<code>IoMin &ge; ambang</code>)</span>
        </div>
        """
    )


def render_stat_box(label: str, value: str, note: str, tone: str = "blue") -> None:
    """Render kartu metrik pesisir."""
    _render_html(
        f"""
        <div class="stat-box {html.escape(tone)}">
            <div class="stat-label">{html.escape(label)}</div>
            <div class="stat-value">{html.escape(value)}</div>
            <div class="stat-note">{html.escape(note)}</div>
        </div>
        """
    )


def render_tech_note(body_html: str, tone: str = "slate") -> None:
    """Render blok catatan teknis bersih."""
    cls = f"tech-note {tone}".strip()
    _render_html(f'<div class="{cls}">{body_html}</div>')
