"""Shared UI Components, Styling and Helper Functions for Traffic ML Studio (v1.6.4).

Modern Traffic Analytics Dashboard:
- Professional, Minimalist, Clean, Data-driven, Consistent.
- Palette: Primary Navy (#142D4E), Primary Blue (#2563EB), Secondary Blue (#3B82F6),
  Teal (#0F9D91), Background (#F4F7FB), Surface (#FFFFFF), Text Primary (#172B4D),
  Text Secondary (#64748B), Border (#E2E8F0), Success (#16A34A), Warning (#D97706), Danger (#DC2626).
"""

from pathlib import Path
import json
import textwrap
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# =============================================================================
# APPLICATION METADATA CONSTANTS (Single Source of Truth across UI & Exports)
# =============================================================================
APP_VERSION = "v1.6.5"
CORE_ENGINE_VERSION = "v1.6.5"
VERIFIED_TEST_COUNT = 255
VERIFIED_TEST_LABEL = f"{VERIFIED_TEST_COUNT} / {VERIFIED_TEST_COUNT} Tests (100%)"

# =============================================================================
# COLOR PALETTE CONSTANTS
# =============================================================================
COLOR_NAVY = "#142D4E"
COLOR_BLUE_PRIMARY = "#2563EB"
COLOR_BLUE_SECONDARY = "#3B82F6"
COLOR_TEAL = "#0F9D91"
COLOR_BG = "#F8FAFC"
COLOR_SURFACE = "#FFFFFF"
COLOR_TEXT_PRIMARY = "#172B4D"
COLOR_TEXT_SECONDARY = "#64748B"
COLOR_BORDER = "#E5E7EB"
COLOR_SUCCESS = "#16A34A"
COLOR_WARNING = "#D97706"
COLOR_DANGER = "#DC2626"
COLOR_GRID = "#F1F5F9"

# Algorithm-specific colors
COLOR_RF = "#2563EB"          # Random Forest: Primary Blue
COLOR_XGB = "#0F9D91"         # XGBoost: Teal
COLOR_BASELINE = "#64748B"    # Baseline: Muted Slate Gray
COLOR_OPTIMIZED = "#2563EB"   # Optimized: Accent Blue
COLOR_REGRESSION = "#DC2626"  # Negative / Regression: Red
COLOR_PARETO = "#0F9D91"      # Pareto non-dominated: Teal

CHART_COLORS = {
    "rf": COLOR_RF,
    "xgb": COLOR_XGB,
    "baseline": COLOR_BASELINE,
    "optimized": COLOR_OPTIMIZED,
    "regression": COLOR_REGRESSION,
    "pareto": COLOR_PARETO,
    "success": COLOR_SUCCESS,
    "warning": COLOR_WARNING,
    "danger": COLOR_DANGER,
}

# Semantic badge color constants for render_page_header
BADGE_PRIMARY = "#2563EB"
BADGE_SUCCESS = "#16A34A"
BADGE_INFO = "#0F9D91"
BADGE_NAVY = "#142D4E"
BADGE_WARNING = "#D97706"
BADGE_SLATE = "#475569"



def apply_custom_css():
    """Inject global CSS rules to enforce the Modern Traffic Analytics Dashboard design system."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Global typography and background */
        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: {COLOR_TEXT_PRIMARY};
        }}

        .stApp {{
            background-color: {COLOR_BG};
        }}

        /* Header & Breadcrumb Container — Calm & Minimalist */
        .traffic-header-box {{
            background: {COLOR_SURFACE};
            border: 1px solid {COLOR_BORDER};
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 14px;
        }}

        .traffic-breadcrumb {{
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.7px;
            color: {COLOR_TEXT_SECONDARY};
            margin-bottom: 4px;
        }}

        .traffic-header-title {{
            font-size: 1.42rem;
            font-weight: 700;
            color: {COLOR_NAVY};
            margin: 0;
            line-height: 1.25;
            letter-spacing: -0.25px;
        }}

        .traffic-header-desc {{
            font-size: 0.88rem;
            color: {COLOR_TEXT_SECONDARY};
            margin: 6px 0 0 0;
            line-height: 1.5;
            max-width: 78ch;
        }}

        /* Subtle single-line academic disclaimer strip */
        .traffic-disclaimer-strip {{
            background: #F1F5F9;
            border: 1px solid {COLOR_BORDER};
            border-radius: 8px;
            padding: 8px 14px;
            font-size: 0.8rem;
            color: {COLOR_TEXT_SECONDARY};
            margin-bottom: 16px;
            line-height: 1.45;
        }}

        /* Calm explanation box beneath diagrams */
        .traffic-explanation-card {{
            background: #F8FAFC;
            border: 1px solid {COLOR_BORDER};
            border-left: 3px solid {COLOR_BLUE_PRIMARY};
            border-radius: 8px;
            padding: 10px 14px;
            font-size: 0.84rem;
            color: #334155;
            line-height: 1.55;
            margin: 8px 0 12px 0;
        }}

        /* Guided quick-start step card */
        .traffic-step-card {{
            background: {COLOR_SURFACE};
            border: 1px solid {COLOR_BORDER};
            border-radius: 10px;
            padding: 16px 18px;
            min-height: 118px;
            margin-bottom: 8px;
        }}

        .traffic-step-num {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: {COLOR_BLUE_PRIMARY};
            margin-bottom: 4px;
        }}

        .traffic-step-title {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {COLOR_NAVY};
            margin-bottom: 4px;
        }}

        .traffic-step-desc {{
            font-size: 0.82rem;
            color: {COLOR_TEXT_SECONDARY};
            line-height: 1.45;
        }}

        /* Clean sidebar navigation buttons */
        section[data-testid="stSidebar"] button[kind="secondary"] {{
            text-align: left !important;
            justify-content: flex-start !important;
            border: 1px solid transparent !important;
            background: transparent !important;
            color: {COLOR_TEXT_PRIMARY} !important;
            font-weight: 500 !important;
            font-size: 0.86rem !important;
            padding: 0.42rem 0.75rem !important;
            border-radius: 8px !important;
        }}

        section[data-testid="stSidebar"] button[kind="secondary"]:hover {{
            background: #F1F5F9 !important;
            border-color: {COLOR_BORDER} !important;
        }}

        section[data-testid="stSidebar"] button[kind="primary"] {{
            text-align: left !important;
            justify-content: flex-start !important;
            background-color: #EFF6FF !important;
            border: 1px solid #BFDBFE !important;
            color: #1D4ED8 !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            padding: 0.42rem 0.75rem !important;
            border-radius: 8px !important;
            box-shadow: none !important;
        }}

        /* Reusable Card */
        .traffic-card {{
            background: {COLOR_SURFACE};
            border: 1px solid {COLOR_BORDER};
            border-radius: 10px;
            padding: 18px 20px;
            margin-bottom: 16px;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
        }}

        /* KPI Card */
        .traffic-kpi-box {{
            background: {COLOR_SURFACE};
            border: 1px solid {COLOR_BORDER};
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03);
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            height: 100%;
        }}

        .traffic-kpi-label {{
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: {COLOR_TEXT_SECONDARY};
            margin-bottom: 6px;
        }}

        .traffic-kpi-value-row {{
            display: flex;
            align-items: baseline;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 4px;
        }}

        .traffic-kpi-value {{
            font-size: 1.48rem;
            font-weight: 700;
            color: {COLOR_NAVY};
            line-height: 1.15;
            white-space: nowrap;
        }}

        .traffic-kpi-unit {{
            font-size: 0.88rem;
            font-weight: 500;
            color: {COLOR_TEXT_SECONDARY};
        }}

        .traffic-kpi-caption {{
            font-size: 0.76rem;
            color: {COLOR_TEXT_SECONDARY};
            margin-top: 4px;
        }}

        .traffic-kpi-delta-good {{
            display: inline-flex;
            align-items: center;
            font-size: 0.75rem;
            font-weight: 600;
            color: {COLOR_SUCCESS};
            background: #F0FDF4;
            padding: 2px 8px;
            border-radius: 4px;
            border: 1px solid #DCFCE7;
        }}

        .traffic-kpi-delta-bad {{
            display: inline-flex;
            align-items: center;
            font-size: 0.75rem;
            font-weight: 600;
            color: {COLOR_DANGER};
            background: #FEF2F2;
            padding: 2px 8px;
            border-radius: 4px;
            border: 1px solid #FEE2E2;
        }}

        .traffic-kpi-delta-info {{
            display: inline-flex;
            align-items: center;
            font-size: 0.75rem;
            font-weight: 600;
            color: {COLOR_BLUE_PRIMARY};
            background: #EFF6FF;
            padding: 2px 8px;
            border-radius: 4px;
            border: 1px solid #DBEAFE;
        }}

        /* Subtle Section Titles */
        .traffic-section-header {{
            font-size: 1.1rem;
            font-weight: 700;
            color: {COLOR_NAVY};
            margin: 20px 0 12px 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        /* Clean Callouts */
        .traffic-callout-info {{
            background: #F8FAFC;
            border-left: 4px solid {COLOR_BLUE_PRIMARY};
            padding: 12px 16px;
            border-radius: 0 8px 8px 0;
            font-size: 0.85rem;
            color: {COLOR_TEXT_PRIMARY};
            margin-bottom: 14px;
        }}

        .traffic-callout-warning {{
            background: #FFFBEB;
            border-left: 4px solid {COLOR_WARNING};
            padding: 12px 16px;
            border-radius: 0 8px 8px 0;
            font-size: 0.85rem;
            color: #92400E;
            margin-bottom: 14px;
        }}

        /* Custom buttons styling */
        button[kind="primary"] {{
            background-color: {COLOR_BLUE_PRIMARY} !important;
            border-color: {COLOR_BLUE_PRIMARY} !important;
            color: white !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            transition: all 0.15s ease-in-out !important;
        }}

        button[kind="primary"]:hover {{
            background-color: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.25) !important;
        }}

        /* Streamlit metric overrides */
        [data-testid="stMetric"] {{
            background-color: {COLOR_SURFACE};
            border: 1px solid {COLOR_BORDER};
            padding: 12px 16px;
            border-radius: 8px;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
        }}

        [data-testid="stMetricLabel"] {{
            font-size: 0.78rem !important;
            text-transform: uppercase !important;
            letter-spacing: 0.5px !important;
            font-weight: 600 !important;
            color: {COLOR_TEXT_SECONDARY} !important;
        }}

        [data-testid="stMetricValue"] {{
            font-size: 1.7rem !important;
            font-weight: 700 !important;
            color: {COLOR_NAVY} !important;
        }}

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {{
            background-color: #FFFFFF;
            border-right: 1px solid {COLOR_BORDER};
        }}

        /* Dataframe styling */
        .stDataFrame {{
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid {COLOR_BORDER};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def validate_badges(
    badges: Optional[Any],
    caller_name: str = "Unknown Page",
) -> List[Tuple[str, str, str]]:
    """Validate and normalize badge parameter for render_page_header.

    Supported badge contracts:
    1. 2-tuple: (text: str, bg_color: str) -> text_color defaults to "#FFFFFF"
    2. 3-tuple: (text: str, bg_color: str, text_color: str)
    3. dict: {"text": str, "bg_color": str, optional "text_color": str}
       (also accepts aliases 'label' for 'text' and 'bg'/'color' for 'bg_color')

    Empty badges (None or empty list/tuple) are valid and return [].

    Raises:
        ValueError: If format is invalid, containing caller name, bad index,
                    expected format, and actual value received.
    """
    if badges is None:
        return []
    if not isinstance(badges, (list, tuple)):
        raise ValueError(
            f"[render_page_header] Caller '{caller_name}': 'badges' must be a list or tuple, "
            f"but received {type(badges).__name__}: {badges!r}"
        )

    normalized: List[Tuple[str, str, str]] = []
    for idx, b in enumerate(badges):
        if isinstance(b, (list, tuple)):
            if len(b) == 2:
                text, bg_color = b
                text_color = "#FFFFFF"
            elif len(b) == 3:
                text, bg_color, text_color = b
            else:
                raise ValueError(
                    f"[render_page_header] Caller '{caller_name}': Badge at index {idx} has invalid length {len(b)}. "
                    f"Expected 2-tuple (text, bg_color) or 3-tuple (text, bg_color, text_color). "
                    f"Actual value received: {b!r}"
                )
            if not isinstance(text, str) or not isinstance(bg_color, str) or not isinstance(text_color, str):
                raise ValueError(
                    f"[render_page_header] Caller '{caller_name}': Badge elements at index {idx} must be strings. "
                    f"Actual types: text={type(text).__name__}, bg_color={type(bg_color).__name__}, text_color={type(text_color).__name__}. "
                    f"Actual value: {b!r}"
                )
            normalized.append((str(text), str(bg_color), str(text_color)))

        elif isinstance(b, dict):
            text = b.get("text") or b.get("label")
            bg_color = b.get("bg_color") or b.get("bg") or b.get("color")
            text_color = b.get("text_color", "#FFFFFF")

            if text is None or bg_color is None:
                raise ValueError(
                    f"[render_page_header] Caller '{caller_name}': Badge dict at index {idx} is missing required keys. "
                    f"Expected keys 'text'/'label' and 'bg_color'/'bg'/'color'. "
                    f"Actual keys found: {list(b.keys())}. Actual value received: {b!r}"
                )
            if not isinstance(text, str) or not isinstance(bg_color, str) or not isinstance(text_color, str):
                raise ValueError(
                    f"[render_page_header] Caller '{caller_name}': Badge dict values at index {idx} must be strings. "
                    f"Actual types: text={type(text).__name__}, bg_color={type(bg_color).__name__}, text_color={type(text_color).__name__}. "
                    f"Actual value: {b!r}"
                )
            normalized.append((str(text), str(bg_color), str(text_color)))

        else:
            raise ValueError(
                f"[render_page_header] Caller '{caller_name}': Badge item at index {idx} has invalid type '{type(b).__name__}'. "
                f"Expected tuple (text, bg_color) or dict {{'text': ..., 'bg_color': ...}}. "
                f"Actual value received: {b!r}"
            )

    return normalized


def render_page_header(
    category: str,
    menu_number: int,
    title: str,
    description: str,
    badges: Optional[Any] = None,
):
    """Render a calm, minimalist, and uncluttered page header."""
    caller_info = f"Menu {menu_number} - {title}"
    valid_badges = validate_badges(badges, caller_name=caller_info)

    # Tampilkan maksimal 2 tag halus agar kepala halaman tetap tenang dan tidak ramai
    badge_spans = []
    for text, _, _ in valid_badges[:2]:
        badge_spans.append(
            f"<span style='background:#F1F5F9; color:#475569; font-size:0.72rem; "
            f"font-weight:600; padding:3px 10px; border-radius:999px; border:1px solid #E2E8F0;'>{text}</span>"
        )
    badges_html = "".join(badge_spans)

    header_html = (
        f'<div class="traffic-header-box">'
        f'<div style="display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:10px;">'
        f'<div>'
        f'<div class="traffic-breadcrumb">TRAFFIC ML STUDIO › {category.upper()}</div>'
        f'<h1 class="traffic-header-title">{menu_number}. {title}</h1>'
        f'<p class="traffic-header-desc">{description}</p>'
        f'</div>'
        f'<div style="display:flex; align-items:center; gap:6px; margin-top:4px;">'
        f'{badges_html}'
        f'</div>'
        f'</div>'
        f'</div>'
    )

    st.markdown(header_html, unsafe_allow_html=True)


def render_kpi_card(
    label: str = "",
    value: Any = "-",
    unit: str = "",
    caption: str = "",
    delta: Optional[str] = None,
    delta_type: str = "success",  # "success", "danger", "info", "neutral"
    border_accent: Optional[str] = None,
    # Compatibility aliases
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    accent_color: Optional[str] = None,
    delta_text: Optional[str] = None,
    delta_positive: Optional[bool] = None,
):
    """Render a clean, responsive KPI metric card."""
    card_label = title if title is not None else label
    card_caption = subtitle if subtitle is not None else caption
    card_border = accent_color if accent_color is not None else border_accent
    card_delta = delta_text if delta_text is not None else delta
    if delta_positive is not None:
        card_delta_type = "success" if delta_positive else "danger"
    else:
        card_delta_type = delta_type

    accent_style = f"border-top: 3px solid {card_border};" if card_border else ""

    delta_html = ""
    if card_delta:
        if card_delta_type == "success":
            delta_class = "traffic-kpi-delta-good"
            icon = "↓ " if "Reduksi" in str(card_delta) or "reduction" in str(card_delta).lower() or "-" in str(card_delta) or "penurunan" in str(card_delta).lower() else "↑ "
        elif card_delta_type == "danger":
            delta_class = "traffic-kpi-delta-bad"
            icon = "↑ " if "+" in str(card_delta) else "↓ "
        else:
            delta_class = "traffic-kpi-delta-info"
            icon = ""
        delta_html = f"<div style='margin-top:4px;'><span class='{delta_class}'>{icon}{card_delta}</span></div>"

    caption_html = f"<div class='traffic-kpi-caption'>{card_caption}</div>" if card_caption else ""

    card_html = (
        f'<div class="traffic-kpi-box" style="{accent_style}">'
        f'<div>'
        f'<div class="traffic-kpi-label">{card_label}</div>'
        f'<div class="traffic-kpi-value-row">'
        f'<span class="traffic-kpi-value">{value}</span>'
        f'<span class="traffic-kpi-unit">{unit}</span>'
        f'</div>'
        f'{delta_html}'
        f'</div>'
        f'{caption_html}'
        f'</div>'
    )

    st.markdown(card_html, unsafe_allow_html=True)


def apply_plotly_theme(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 360,
    show_legend: bool = True,
    barmode: Optional[str] = None,
) -> go.Figure:
    """Apply unified Modern Traffic Analytics styling to any Plotly figure."""
    layout_updates: Dict[str, Any] = {
        "template": "plotly_white",
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "height": height,
        "font": dict(
            family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif",
            size=12,
            color=COLOR_TEXT_PRIMARY,
        ),
        "xaxis": dict(
            title=dict(text=xaxis_title, font=dict(size=12, color=COLOR_TEXT_SECONDARY)),
            gridcolor=COLOR_GRID,
            zerolinecolor=COLOR_BORDER,
            linecolor=COLOR_BORDER,
            tickfont=dict(size=11, color=COLOR_TEXT_SECONDARY),
        ),
        "yaxis": dict(
            title=dict(text=yaxis_title, font=dict(size=12, color=COLOR_TEXT_SECONDARY)),
            gridcolor=COLOR_GRID,
            zerolinecolor=COLOR_BORDER,
            linecolor=COLOR_BORDER,
            tickfont=dict(size=11, color=COLOR_TEXT_SECONDARY),
        ),
        "margin": dict(l=20, r=20, t=44 if title else 20, b=20),
        "showlegend": show_legend,
    }

    if title:
        layout_updates["title"] = dict(
            text=f"<b>{title}</b>",
            font=dict(size=13, color=COLOR_NAVY),
            x=0.01,
            y=0.96,
        )

    if show_legend:
        layout_updates["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(255,255,255,0.85)",
            font=dict(size=11, color=COLOR_TEXT_PRIMARY),
        )

    if barmode:
        layout_updates["barmode"] = barmode

    fig.update_layout(**layout_updates)
    return fig


def render_header():
    """Backward-compatible header stub.

    Individual pages now call render_page_header(...) for clean, contextual titles.
    """
    pass


def render_disclaimer_banner():
    """Render a calm, single-line scientific integrity note without cluttering the viewport."""
    banner_html = textwrap.dedent("""
        <div class="traffic-disclaimer-strip">
            ℹ️ <b>Catatan Ilmiah:</b> Model bawaan menggunakan data simulasi sintetis (<code>dummy_traffic.csv</code>, Webster & Akcelik) — bukan validasi empiris lapangan. Unggah dataset Anda sendiri untuk melatih dan mengevaluasi model secara terpisah di sesi Anda.
        </div>
    """).strip()
    st.markdown(banner_html, unsafe_allow_html=True)


# Guided 2-group navigation registry (keeps all 12 menus accessible without overwhelming newcomers)
PRIMARY_MENU_ITEMS: List[Tuple[str, str]] = [
    ("1. Gambaran Umum", "🏠 Beranda"),
    ("2. Penjelajah Kumpulan Data", "📂 Unggah & Cek Data"),
    ("9. Prediksi Batch & Riwayat", "⚡ Latih & Prediksi Data"),
    ("12. Diagram Pohon Keputusan", "🌳 Pohon Keputusan"),
    ("5. Evaluasi Model", "📊 Evaluasi Akurasi"),
    ("10. Laporan Ekspor", "📥 Unduh Laporan"),
]

ADVANCED_MENU_ITEMS: List[Tuple[str, str]] = [
    ("3. Prediksi Lalu Lintas", "🔮 Prediksi 1 Simpang"),
    ("4. Perbandingan Model", "⚖️ Bandingkan RF vs XGB"),
    ("6. Penyetelan Hyperparameter", "🎛️ Tuning Parameter"),
    ("7. Optimasi Sinyal", "🚦 Optimasi Lampu Hijau"),
    ("8. Garis Depan Pareto", "📈 Kurva Pareto"),
    ("11. Simulasi Lalu Lintas SUMO", "🚗 Simulasi 3D & 2D"),
]


def navigate_to_page(page_id: str) -> None:
    """Programmatically navigate to any menu page (used by Beranda quick-start buttons)."""
    st.session_state["active_page"] = page_id


def render_sidebar() -> str:
    """Render calm, beginner-friendly 2-group sidebar navigation keeping all 12 menus accessible."""
    if "active_page" not in st.session_state or not st.session_state["active_page"]:
        st.session_state["active_page"] = "1. Gambaran Umum"

    active_page: str = st.session_state["active_page"]
    advanced_ids = {pid for pid, _ in ADVANCED_MENU_ITEMS}

    with st.sidebar:
        header_html = textwrap.dedent(f"""
            <div style="padding: 2px 0 12px 0; border-bottom: 1px solid {COLOR_BORDER}; margin-bottom: 12px;">
                <div style="display:flex; align-items:center; gap:10px;">
                    <div style="background:{COLOR_NAVY}; color:white; width:34px; height:34px; border-radius:8px; display:flex; align-items:center; justify-content:center; font-size:1.15rem;">
                        🚦
                    </div>
                    <div>
                        <div style="font-size:1.0rem; font-weight:700; color:{COLOR_NAVY}; line-height:1.2;">Traffic ML Studio</div>
                        <div style="font-size:0.72rem; color:{COLOR_TEXT_SECONDARY};">Analisis Simpang Bersinyal</div>
                    </div>
                </div>
            </div>
        """).strip()
        st.markdown(header_html, unsafe_allow_html=True)

        st.markdown(
            f"<div style='font-size:0.7rem; font-weight:700; text-transform:uppercase; letter-spacing:0.7px; color:{COLOR_TEXT_SECONDARY}; margin:2px 0 6px 2px;'>Menu Utama</div>",
            unsafe_allow_html=True,
        )

        for page_id, friendly_label in PRIMARY_MENU_ITEMS:
            is_active = active_page == page_id
            if st.button(
                friendly_label,
                key=f"nav_btn_{page_id}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                if active_page != page_id:
                    st.session_state["active_page"] = page_id
                    st.rerun()

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

        with st.expander("Fitur Lanjutan & Simulasi", expanded=(active_page in advanced_ids)):
            for page_id, friendly_label in ADVANCED_MENU_ITEMS:
                is_active = active_page == page_id
                if st.button(
                    friendly_label,
                    key=f"nav_btn_{page_id}",
                    type="primary" if is_active else "secondary",
                    use_container_width=True,
                ):
                    if active_page != page_id:
                        st.session_state["active_page"] = page_id
                        st.rerun()

        st.markdown(f"<div style='border-top:1px solid {COLOR_BORDER}; margin:14px 0 10px 0;'></div>", unsafe_allow_html=True)

        # Ringkasan versi minimal di bagian bawah sidebar
        footer_html = textwrap.dedent(f"""
            <div style="font-size:0.73rem; color:{COLOR_TEXT_SECONDARY}; line-height:1.55; padding:0 2px;">
                <span style="color:{COLOR_SUCCESS};">●</span> <b>{APP_VERSION} Studio</b> • {VERIFIED_TEST_COUNT} Tests<br>
                Studi: Kota Kupang, NTT
            </div>
        """).strip()
        st.markdown(footer_html, unsafe_allow_html=True)

    return st.session_state["active_page"]


def render_stage2_placeholder(page_title: str, description: str, planned_features: List[str]):
    """Render honest, informative placeholder for pages scheduled for Stage 2."""
    st.markdown(f"## {page_title}")
    st.markdown(
        f"""
        <div class="traffic-callout-info">
            <p style="margin: 0; font-size: 0.95rem; color: #334155;">
                {description}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("### 📋 Rencana Fitur")
        for feat in planned_features:
            st.markdown(f"- ⏳ **{feat}**")

    with col2:
        st.markdown("### ⚙️ Modul Backend Terkait")
        st.info(
            "Modul yang siap dihubungkan:\n"
            "- `prediction/prediction_engine.py`\n"
            "- `optimization/signal_optimizer.py`\n"
            "- `optimization/objective_functions.py`\n"
            "- `evaluation/evaluation.py`",
            icon="📦",
        )


@st.cache_data
def load_artifact_df(relative_path: str) -> Optional[pd.DataFrame]:
    """Safely load a CSV artifact relative to project root."""
    full_path = PROJECT_ROOT / relative_path
    if not full_path.exists():
        return None
    try:
        return pd.read_csv(full_path)
    except Exception as e:
        st.error(f"Gagal memuat artefak `{relative_path}`: {e}")
        return None


def get_available_datasets_info() -> List[Dict[str, Any]]:
    """Scan and return information about actual dataset files on disk."""
    datasets = []
    dataset_dir = PROJECT_ROOT / "dataset"
    if dataset_dir.exists():
        for csv_file in dataset_dir.glob("*.csv"):
            try:
                df = pd.read_csv(csv_file)
                source_tag = "Sintetis (Utama)" if "dummy" in csv_file.name.lower() else "Konfigurasi Simpang (Sample)"
                datasets.append({
                    "Filename": csv_file.name,
                    "Relative_Path": str(csv_file.relative_to(PROJECT_ROOT)),
                    "Rows": len(df),
                    "Columns": len(df.columns),
                    "Source_Type": source_tag,
                    "Column_List": list(df.columns),
                })
            except Exception:
                continue
    return datasets


def get_saved_models_summary() -> List[Dict[str, Any]]:
    """Scan saved_models/ and extract verified metadata without unpickling heavy objects.

    Iterates over all saved .joblib model files and safely attaches metadata from
    corresponding .json companion files if available. Gracefully handles legacy models
    without metadata by assigning explicit empty values (no invented numbers).
    """
    models_info = []
    models_dir = PROJECT_ROOT / "saved_models"
    if not models_dir.exists():
        return models_info

    for joblib_file in sorted(models_dir.glob("*.joblib")):
        stem = joblib_file.stem
        json_file = joblib_file.with_suffix(".json")
        has_json = json_file.exists()

        meta: Dict[str, Any] = {}
        if has_json:
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
            except Exception:
                meta = {}

        # 1. Determine Algorithm
        algo = meta.get("model_name")
        if not algo:
            algo = "Random Forest" if ("random_forest" in stem.lower() or "rf" in stem.lower()) else "XGBoost"

        # 2. Determine Target
        target = meta.get("target_name")
        if not target:
            target = "Delay" if "delay" in stem.lower() else ("Queue_Length" if "queue" in stem.lower() else "-")

        # 3. Determine Variant
        if "opt" in stem.lower() or "tune" in stem.lower():
            variant = "Optimized (Tuned)"
        elif not has_json or stem.startswith(("random_forest_", "xgboost_")):
            variant = "Legacy" if not has_json else "Baseline"
        else:
            variant = "Baseline"

        # 4. Determine Source Type
        source = meta.get("source_type")
        if not source:
            if stem.startswith("synthetic"):
                source = "synthetic"
            elif stem.startswith("external"):
                source = "external"
            else:
                source = "unknown"

        # 5. Determine Dataset
        dataset = meta.get("training_dataset") or meta.get("dataset_name") or "-"

        # 6. Extract Test Metrics safely from evaluation_metrics (baseline) or test_metrics (optimized)
        metrics_block = meta.get("test_metrics") or meta.get("evaluation_metrics")
        if isinstance(metrics_block, dict):
            test_rmse = metrics_block.get("RMSE")
            test_r2 = metrics_block.get("R2")
        else:
            test_rmse = None
            test_r2 = None

        # 7. Training Date
        train_date = meta.get("training_date", "-")
        if train_date and len(train_date) > 19:
            train_date = train_date[:19]

        models_info.append({
            "Model_Name": algo,
            "Joblib_File": joblib_file.name,
            "Algorithm": algo,
            "Target": target,
            "Type": variant,
            "Variant": variant,
            "Dataset": dataset,
            "Source": source,
            "Metadata_Status": "Available" if has_json else "Missing",
            "Test_RMSE": test_rmse,
            "Test_R2": test_r2,
            "Train_Date": train_date,
        })

    return models_info


def compute_derived_signal_features(
    cycle_time: float,
    effective_green: float,
    lost_time: float = 4.5,
) -> Tuple[float, float, bool, Optional[str]]:
    """Compute Red_Time and Green_Ratio consistently with physical balance C = g + r + L.

    Engineering Basis:
    - Generator data sintetis (dataset/generate_dataset.py) menggunakan persamaan:
      Cycle_Time = Effective_Green_Time + Red_Time + Lost_Time,
      sehingga Red_Time = Cycle_Time - Effective_Green_Time - Lost_Time.
    - Pada dataset sintetis (dataset/dummy_traffic.csv), Lost_Time bervariasi antara 3.0 s.d. 6.0 detik
      (rata-rata 4.468 detik, median 4.5 detik).

    Parameters
    ----------
    cycle_time : float
        Total signal cycle time in seconds.
    effective_green : float
        Effective green time in seconds.
    lost_time : float
        Total lost time per cycle in seconds (default: 4.5s).

    Returns
    -------
    (red_time, green_ratio, is_valid, error_message) : tuple
    """
    if cycle_time <= 0:
        return 0.0, 0.0, False, "Waktu siklus (Cycle_Time) harus lebih besar dari 0 detik."
    if effective_green <= 0:
        return 0.0, 0.0, False, "Waktu hijau efektif (Effective_Green_Time) harus lebih besar dari 0 detik."
    if lost_time < 0:
        return 0.0, 0.0, False, "Waktu hilang (Lost_Time) tidak boleh negatif."

    if (effective_green + lost_time) >= cycle_time:
        return 0.0, 0.0, False, (
            f"Kombinasi waktu tidak valid: Waktu hijau ({effective_green:.1f}s) + "
            f"Waktu hilang ({lost_time:.1f}s) = {effective_green + lost_time:.1f}s "
            f"melebihi atau sama dengan Waktu siklus ({cycle_time:.1f}s), sehingga waktu merah bernilai negatif atau nol."
        )

    red_time = round(float(cycle_time - effective_green - lost_time), 1)
    green_ratio = round(float(effective_green / cycle_time), 3)
    return red_time, green_ratio, True, None


# =============================================================================
# SHARED MULTIUSER-SAFE ENGINE & UPLOAD VALIDATION HELPERS
# =============================================================================
MAX_UPLOAD_SIZE_MB = 10
MAX_UPLOAD_ROWS = 50_000
ALLOWED_UPLOAD_EXTENSIONS = {".csv", ".xlsx", ".xls"}


@st.cache_resource
def get_shared_prediction_engine():
    """Return a single shared read-only TrafficPredictionEngine across all menus.

    Prevents loading duplicate Random Forest / XGBoost artifacts into memory
    across multiple views, keeping RAM usage within cloud hosting limits while
    remaining thread-safe and read-only across concurrent user sessions.
    """
    from prediction.prediction_engine import TrafficPredictionEngine

    return TrafficPredictionEngine(
        models_dir=PROJECT_ROOT / "saved_models",
        output_dir=PROJECT_ROOT / "results" / "predictions_output",
    )


def get_user_session_workspace():
    """Return strictly per-session isolated UserSessionWorkspace from st.session_state.

    Shared across Menu 2 (Dataset Explorer), Menu 9 (Batch Prediction & Training),
    Menu 5 (Model Evaluation), and Menu 10 (Export Report) within the SAME user
    browser session, while remaining 100% isolated between concurrent users.
    """
    from dataset.user_dataset_pipeline import UserSessionWorkspace

    if "user_workspace" not in st.session_state or not isinstance(
        st.session_state["user_workspace"], UserSessionWorkspace
    ):
        st.session_state["user_workspace"] = UserSessionWorkspace()
    return st.session_state["user_workspace"]


def reset_user_session_workspace():
    """Clear only the active user's session workspace and related batch UI state."""
    workspace = get_user_session_workspace()
    workspace.clear()
    for key in (
        "batch_sample_mode",
        "last_batch_result",
        "batch_history",
        "explorer_dataset_sig",
        "siklus2_dual_source",
        "menu2_excel_sheet",
        "menu9_excel_sheet",
        "menu12_excel_sheet",
        "tree_trained_dataset_sig",
    ):
        if key in st.session_state:
            if key == "batch_history":
                st.session_state[key] = []
            elif key in (
                "siklus2_dual_source",
                "menu2_excel_sheet",
                "menu9_excel_sheet",
                "menu12_excel_sheet",
                "tree_trained_dataset_sig",
            ):
                del st.session_state[key]
            else:
                st.session_state[key] = None
    return workspace


def inspect_excel_sheets(
    uploaded_file: Any,
    max_size_mb: int = MAX_UPLOAD_SIZE_MB,
) -> Tuple[List[str], Optional[str]]:
    """Inspect sheet names of an uploaded Excel file strictly in memory.

    Returns
    -------
    (sheet_names, error_message) : tuple
        List of available sheet names and None on success, or ([], user-friendly error).
    """
    import io

    if uploaded_file is None:
        return [], "Belum ada berkas yang diunggah."

    filename = str(getattr(uploaded_file, "name", "") or "").strip()
    ext = Path(filename).suffix.lower()
    if ext not in (".xlsx", ".xls"):
        return [], None

    try:
        file_bytes = uploaded_file.getvalue()
    except Exception as exc:
        return [], f"Gagal membaca isi berkas Excel `{filename}`: {exc}"

    if not file_bytes:
        return [], f"Berkas Excel `{filename}` kosong (0 byte). Pastikan berkas berisi data tabel yang valid."

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        return [], (
            f"Ukuran berkas `{filename}` ({size_mb:.2f} MB) melebihi batas maksimal hosting sebesar "
            f"{max_size_mb} MB."
        )

    try:
        engine = "openpyxl" if ext == ".xlsx" else None
        with pd.ExcelFile(io.BytesIO(file_bytes), engine=engine) as xls:
            sheets = [str(s) for s in xls.sheet_names]
    except ImportError:
        return [], (
            f"Format Excel lama `{ext}` pada `{filename}` membutuhkan pustaka `xlrd` yang tidak tersedia. "
            "Silakan simpan ulang berkas sebagai `.xlsx` atau `.csv`."
        )
    except Exception as exc:
        return [], (
            f"Berkas Excel `{filename}` rusak, terenkripsi, atau tidak sesuai format Excel yang valid: {exc}"
        )

    if not sheets:
        return [], f"Berkas Excel `{filename}` tidak memiliki lembar kerja (sheet) yang dapat dibaca."
    return sheets, None


def validate_and_load_uploaded_dataframe(
    uploaded_file: Any,
    allowed_extensions: Optional[Tuple[str, ...]] = None,
    max_size_mb: int = MAX_UPLOAD_SIZE_MB,
    max_rows: int = MAX_UPLOAD_ROWS,
    sheet_name: Any = 0,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Safely validate and parse an uploaded CSV/Excel file strictly in memory.

    Enforces extension whitelist, size limit, row limit, multi-encoding fallback,
    and empty/corrupted payload handling without writing user files to disk or
    executing uploaded content.

    Returns
    -------
    (df, error_message) : tuple
        Loaded DataFrame and None on success, or (None, user-friendly error message).
    """
    import io

    if uploaded_file is None:
        return None, "Belum ada berkas yang diunggah."

    filename = str(getattr(uploaded_file, "name", "") or "").strip()
    ext = Path(filename).suffix.lower()
    allowed = {e.lower() for e in (allowed_extensions or ALLOWED_UPLOAD_EXTENSIONS)}

    if ext not in allowed:
        allowed_str = ", ".join(sorted(allowed))
        return None, f"Format berkas `{ext or '(tanpa ekstensi)'}` tidak didukung. Gunakan format: {allowed_str}."

    try:
        file_bytes = uploaded_file.getvalue()
    except Exception as exc:
        return None, f"Gagal membaca isi berkas yang diunggah: {exc}"

    if not file_bytes:
        return None, f"Berkas `{filename}` kosong (0 byte). Pastikan berkas berisi data tabel yang valid."

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        size_mb = len(file_bytes) / (1024 * 1024)
        return None, (
            f"Ukuran berkas `{filename}` ({size_mb:.2f} MB) melebihi batas maksimal hosting sebesar "
            f"{max_size_mb} MB. Silakan perkecil dataset atau bagi menjadi beberapa batch."
        )

    df: Optional[pd.DataFrame] = None
    if ext == ".csv":
        last_err: Optional[Exception] = None
        for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
            try:
                # Deterministic header-first delimiter detection (prevents comma-decimals
                # in data rows from tricking csv.Sniffer on Indonesian Excel ';' CSVs)
                first_line = ""
                for raw_line in file_bytes.splitlines():
                    decoded_line = raw_line.decode(enc).strip()
                    if decoded_line:
                        first_line = decoded_line
                        break

                n_semi = first_line.count(";")
                n_comma = first_line.count(",")
                n_tab = first_line.count("\t")

                if n_semi > n_comma and n_semi >= 1:
                    chosen_sep = ";"
                elif n_tab > max(n_comma, n_semi) and n_tab >= 1:
                    chosen_sep = "\t"
                elif n_comma >= 1:
                    chosen_sep = ","
                else:
                    chosen_sep = None

                if chosen_sep is not None:
                    df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc, sep=chosen_sep)
                else:
                    df = pd.read_csv(io.BytesIO(file_bytes), encoding=enc, sep=None, engine="python")

                # Normalize text-stored numeric columns (e.g. Indonesian comma decimals '0,850', '850,0')
                # strictly when every non-empty cell in the column is validly numeric (preserves text columns)
                from preprocessing.preprocessing import coerce_numeric_series

                for col in df.columns:
                    if df[col].dtype == object or str(df[col].dtype) == "string":
                        num_ser, coerced, unparseable = coerce_numeric_series(df[col])
                        if coerced > 0 and unparseable == 0:
                            df[col] = num_ser

                last_err = None
                break
            except UnicodeDecodeError as exc:
                last_err = exc
                continue
            except Exception as exc:
                return None, f"Berkas CSV `{filename}` rusak atau tidak sesuai format tabel: {exc}"
        if df is None:
            return None, f"Gagal mendekode karakter berkas CSV `{filename}`: {last_err}"
    else:
        try:
            engine = "openpyxl" if ext == ".xlsx" else None
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name, engine=engine)
            # Normalize text-stored numeric columns in Excel (e.g. '0,850' stored as text)
            # strictly when every non-empty cell is validly numeric (preserves text metadata columns)
            from preprocessing.preprocessing import coerce_numeric_series

            for col in df.columns:
                if df[col].dtype == object or str(df[col].dtype) == "string":
                    num_ser, coerced, unparseable = coerce_numeric_series(df[col])
                    if coerced > 0 and unparseable == 0:
                        df[col] = num_ser
        except ImportError:
            return None, (
                f"Format Excel lama `{ext}` pada `{filename}` membutuhkan pustaka `xlrd` yang tidak tersedia. "
                "Silakan simpan ulang berkas sebagai `.xlsx` atau `.csv`."
            )
        except ValueError as exc:
            return None, f"Sheet Excel yang dipilih pada `{filename}` tidak ditemukan atau tidak valid: {exc}"
        except Exception as exc:
            return None, f"Berkas Excel `{filename}` rusak atau tidak dapat dibaca: {exc}"

    if df.empty or len(df.columns) == 0:
        return None, f"Berkas `{filename}` tidak memiliki baris data atau kolom yang valid."

    if len(df) > max_rows:
        return None, (
            f"Jumlah baris pada `{filename}` ({len(df):,} baris) melebihi batas pemrosesan sesi "
            f"({max_rows:,} baris) untuk menjaga kestabilan memori server."
        )

    return df, None


