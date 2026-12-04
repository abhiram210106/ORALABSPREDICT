"""
theme.py
--------
Centralized design tokens, Google Fonts + CSS injection, shared Plotly paper
layout, aligned HTML scientific table helper, and shared page chrome/footer
for OralAbsPredict.
"""

from typing import Any, Dict, Iterable, List, Optional
import html
import math
import streamlit as st
import plotly.graph_objects as go


PALETTE: Dict[str, str] = {
    "bg": "#F6F4EF",
    "surface": "#FFFFFF",
    "surface_subtle": "#EFECE4",
    "ink": "#1B1F23",
    "muted": "#5E6670",
    "border": "#D9D5CC",
    "accent": "#0F5C5C",
    "accent_dark": "#0A3F3F",
    "accent_mid": "#4E8585",
    "accent_light": "#7FA8A8",
    "high": "#2F6B4F",
    "low": "#B2412E",
    "muted_bar": "#8D959E",
    "track": "#E7E3DA",
}


THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600;8..60,700&display=swap');

:root {
    --oap-bg: #F6F4EF;
    --oap-surface: #FFFFFF;
    --oap-ink: #1B1F23;
    --oap-muted: #5E6670;
    --oap-border: #D9D5CC;
    --oap-accent: #0F5C5C;
    --oap-high: #2F6B4F;
    --oap-low: #B2412E;
    --primary-color: #0F5C5C;
    --oap-serif: 'Source Serif 4', Georgia, Cambria, 'Times New Roman', serif;
    --oap-sans: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --oap-mono: 'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

html, body, .stApp, [class*="css"] {
    font-family: var(--oap-sans);
    background-color: var(--oap-bg);
    color: var(--oap-ink);
    font-size: 16px;
    line-height: 1.55;
    font-variant-numeric: tabular-nums;
    letter-spacing: normal;
    accent-color: var(--oap-accent);
}

a, a:visited {
    color: var(--oap-accent) !important;
}

[data-testid="stSpinner"] i,
[data-testid="stSpinner"] svg,
[data-testid="stSpinner"] > div > div {
    border-top-color: var(--oap-accent) !important;
    color: var(--oap-accent) !important;
}

[data-testid="InputInstructions"] {
    color: var(--oap-muted) !important;
    font-size: 12px !important;
}

/* Main container width & spacing scale (8px multiples), clearing top navbar */
[data-testid="stMainBlockContainer"],
.main .block-container {
    max-width: 1100px !important;
    padding-top: 4.5rem !important;
    padding-bottom: 2rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

/* Top header & navigation bar: subtle accent underline instead of heavy pill box */
header[data-testid="stHeader"] {
    background-color: var(--oap-bg) !important;
    border-bottom: 1px solid var(--oap-border) !important;
}

[data-testid="stTopNavLinkContainer"] {
    background: transparent !important;
}

[data-testid="stTopNavLink"],
[data-testid="stTopNavLink"]:hover,
[data-testid="stTopNavLink"]:focus,
[data-testid="stTopNavLink"][aria-current="page"] {
    font-family: var(--oap-sans) !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    background: transparent !important;
    background-color: transparent !important;
    border-radius: 0 !important;
    border: none !important;
    border-bottom: 2px solid transparent !important;
    box-shadow: none !important;
    padding: 6px 4px !important;
    margin: 0 10px !important;
    color: var(--oap-muted) !important;
}

[data-testid="stTopNavLink"]:hover,
[data-testid="stTopNavLink"]:hover * {
    color: var(--oap-accent) !important;
}

[data-testid="stTopNavLink"][aria-current="page"] {
    color: var(--oap-accent) !important;
    border-bottom: 2px solid var(--oap-accent) !important;
    font-weight: 600 !important;
}

[data-testid="stTopNavLink"][aria-current="page"] * {
    color: var(--oap-accent) !important;
}

/* Typography hierarchy */
h1, h2, h3,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    font-family: var(--oap-serif) !important;
    color: var(--oap-ink) !important;
    font-weight: 600 !important;
    letter-spacing: -0.015em !important;
    text-align: left !important;
}

h1, .stMarkdown h1 {
    font-size: 2.25rem !important;
    line-height: 1.18 !important;
    margin-bottom: 0.75rem !important;
}

h2, .stMarkdown h2 {
    font-size: 1.75rem !important;
    line-height: 1.24 !important;
    margin-top: 0 !important;
    margin-bottom: 0.5rem !important;
}

h3, .stMarkdown h3 {
    font-size: 1.25rem !important;
    line-height: 1.3 !important;
    margin-top: 0.5rem !important;
    margin-bottom: 0.5rem !important;
}

h4, .stMarkdown h4 {
    font-family: var(--oap-sans) !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
    color: var(--oap-muted) !important;
    margin-top: 0.5rem !important;
    margin-bottom: 0.5rem !important;
}

p, li, .stMarkdown p, .stMarkdown li {
    color: var(--oap-ink);
    font-size: 1rem;
    line-height: 1.6;
    text-align: left;
}

.stCaption, [data-testid="stCaptionContainer"] p {
    font-size: 0.85rem !important;
    color: var(--oap-muted) !important;
}

code, pre, .oap-mono, .oap-num {
    font-family: var(--oap-mono) !important;
    font-variant-numeric: tabular-nums !important;
}

code {
    background-color: #ECE8DF !important;
    color: var(--oap-ink) !important;
    padding: 0.1rem 0.35rem !important;
    border-radius: 3px !important;
    font-size: 0.88em !important;
}

/* Keyboard focus visibility */
button:focus-visible,
a:focus-visible,
input:focus-visible,
select:focus-visible,
[tabindex]:focus-visible,
[role="tab"]:focus-visible,
[role="radio"]:focus-visible {
    outline: 2px solid var(--oap-accent) !important;
    outline-offset: 2px !important;
}

/* Hairline dividers */
hr, .oap-hr {
    border: none !important;
    border-top: 1px solid var(--oap-border) !important;
    margin: 24px 0 !important;
}

/* Buttons: solid deep teal primary, crisp paper secondary, zero glow/gradients */
.stButton > button,
[data-testid="stFormSubmitButton"] > button {
    font-family: var(--oap-sans) !important;
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    border-radius: 4px !important;
    padding: 0.45rem 1rem !important;
    min-height: 38px !important;
    box-shadow: none !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}

.stButton > button[kind^="primary"],
[data-testid^="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] > button[kind^="primary"],
[data-testid="stFormSubmitButton"] button[data-testid^="stBaseButton-primary"] {
    background: var(--oap-accent) !important;
    color: #FFFFFF !important;
    border: 1px solid var(--oap-accent) !important;
}

.stButton > button[kind^="primary"] *,
[data-testid^="stBaseButton-primary"] *,
[data-testid="stFormSubmitButton"] > button[kind^="primary"] *,
[data-testid="stFormSubmitButton"] button[data-testid^="stBaseButton-primary"] * {
    color: #FFFFFF !important;
}

.stButton > button[kind^="primary"]:hover,
[data-testid^="stBaseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] > button[kind^="primary"]:hover,
[data-testid="stFormSubmitButton"] button[data-testid^="stBaseButton-primary"]:hover {
    background: #0B4747 !important;
    border-color: #0B4747 !important;
}

.stButton > button[kind^="secondary"],
[data-testid^="stBaseButton-secondary"],
[data-testid="stFormSubmitButton"] > button[kind^="secondary"] {
    background: var(--oap-surface) !important;
    color: var(--oap-ink) !important;
    border: 1px solid var(--oap-border) !important;
}

.stButton > button[kind^="secondary"] *,
[data-testid^="stBaseButton-secondary"] * {
    color: inherit !important;
}

.stButton > button[kind^="secondary"]:hover,
[data-testid^="stBaseButton-secondary"]:hover,
[data-testid="stFormSubmitButton"] > button[kind^="secondary"]:hover,
.stButton > button[kind^="secondary"]:focus,
[data-testid^="stBaseButton-secondary"]:focus {
    background: #EFECE4 !important;
    border-color: var(--oap-accent) !important;
    color: var(--oap-accent) !important;
    box-shadow: none !important;
}

/* Text input & select boxes */
.stTextInput > div > div {
    border-color: var(--oap-border) !important;
    box-shadow: none !important;
}

.stTextInput > div > div > input {
    background-color: var(--oap-surface) !important;
    color: var(--oap-ink) !important;
    border: 1px solid var(--oap-border) !important;
    border-radius: 4px !important;
    font-family: var(--oap-mono) !important;
    font-size: 0.95rem !important;
    padding: 0.55rem 0.75rem !important;
    box-shadow: none !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--oap-accent) !important;
    box-shadow: 0 0 0 1px var(--oap-accent) !important;
}

[data-baseweb="select"] > div {
    background-color: var(--oap-surface) !important;
    border-color: var(--oap-border) !important;
    border-radius: 4px !important;
    box-shadow: none !important;
}

/* Segmented control: teal active border/text, wrap cleanly at 800px */
[data-baseweb="button-group"] {
    flex-wrap: wrap !important;
    width: 100% !important;
}

[data-baseweb="button-group"] button {
    font-family: var(--oap-sans) !important;
    font-size: 0.88rem !important;
    color: var(--oap-ink) !important;
    border-color: var(--oap-border) !important;
}

[data-baseweb="button-group"] button[aria-checked="true"],
[data-baseweb="button-group"] button[aria-pressed="true"] {
    color: var(--oap-accent) !important;
    border-color: var(--oap-accent) !important;
    background-color: #EBF2F1 !important;
}

.st-key-overview_3d_selector [data-baseweb="button-group"] button {
    flex: 1 1 auto !important;
    justify-content: center !important;
}

/* Tabs */
[data-baseweb="tab-list"] {
    border-bottom: 1px solid var(--oap-border) !important;
    gap: 24px !important;
}

[data-baseweb="tab"] {
    font-family: var(--oap-sans) !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    color: var(--oap-muted) !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
}

[data-baseweb="tab"][aria-selected="true"] {
    color: var(--oap-accent) !important;
    font-weight: 600 !important;
}

[data-baseweb="tab-highlight"] {
    background-color: var(--oap-accent) !important;
    height: 2px !important;
}

/* Segmented control */
[data-baseweb="button-group"] button {
    font-family: var(--oap-sans) !important;
    font-size: 0.88rem !important;
}

/* Sidebar fallback styling */
[data-testid="stSidebar"] {
    background-color: var(--oap-bg) !important;
    border-right: 1px solid var(--oap-border) !important;
}

/* Small-caps label helper */
.oap-label {
    font-family: var(--oap-sans);
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--oap-muted);
    line-height: 1.3;
    margin: 0;
}

/* Overview & Performance hairline stat strips (NOT cards) */
.oap-stat-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border-top: 1px solid var(--oap-border);
    border-bottom: 1px solid var(--oap-border);
    padding: 16px 0;
    margin-top: 24px;
}

.oap-stat-strip--eight {
    grid-template-columns: repeat(8, minmax(0, 1fr));
}

.oap-stat-cell {
    padding: 0 16px;
    border-right: 1px solid var(--oap-border);
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    gap: 6px;
}

.oap-stat-cell .oap-label {
    min-height: 1.4em;
    white-space: nowrap;
}

.oap-stat-cell:first-child {
    padding-left: 0;
}

.oap-stat-cell:last-child {
    border-right: none;
    padding-right: 0;
}

.oap-stat-val {
    font-family: var(--oap-sans);
    font-variant-numeric: tabular-nums;
    letter-spacing: normal;
    font-size: 1.45rem;
    font-weight: 600;
    color: var(--oap-ink);
    margin-top: 2px;
    line-height: 1.2;
}

@media (max-width: 960px) {
    .oap-stat-strip--eight {
        grid-template-columns: repeat(4, minmax(0, 1fr));
        row-gap: 16px;
    }
    .oap-stat-strip--eight .oap-stat-cell:nth-child(4n) {
        border-right: none;
    }
    .oap-stat-strip--eight .oap-stat-cell:nth-child(4n+1) {
        padding-left: 0;
    }
    .oap-stat-cell .oap-label {
        white-space: normal;
        min-height: 2.3em;
    }
    [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 8px !important;
    }
    [data-testid="stHorizontalBlock"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 155px !important;
        flex: 1 1 45% !important;
    }
    .st-key-overview_3d_selector [data-baseweb="button-group"] button {
        flex: 1 1 46% !important;
    }
}

@media (max-width: 720px) {
    .oap-stat-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        row-gap: 16px;
    }
    .oap-stat-cell:nth-child(2n) {
        border-right: none;
    }
    .oap-stat-cell:nth-child(2n+1) {
        padding-left: 0;
    }
}

/* Four-step horizontal workflow (Overview & About) */
.oap-steps-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border-top: 1px solid var(--oap-border);
    border-bottom: 1px solid var(--oap-border);
    padding: 20px 0;
    margin: 24px 0 8px 0;
}

.oap-step-item {
    padding: 0 18px;
    border-right: 1px solid var(--oap-border);
}

.oap-step-item:first-child {
    padding-left: 0;
}

.oap-step-item:last-child {
    border-right: none;
    padding-right: 0;
}

.oap-step-num {
    font-family: var(--oap-sans);
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    font-weight: 600;
    color: var(--oap-accent);
    letter-spacing: 0.04em;
}

.oap-step-title {
    font-family: var(--oap-serif);
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--oap-ink);
    margin: 4px 0;
}

.oap-step-desc {
    font-size: 0.88rem;
    color: var(--oap-muted);
    line-height: 1.45;
    margin: 0;
}

@media (max-width: 820px) {
    .oap-steps-row {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        row-gap: 16px;
    }
    .oap-step-item:nth-child(2n) {
        border-right: none;
    }
    .oap-step-item:nth-child(2n+1) {
        padding-left: 0;
    }
}

/* Prediction result card ONLY */
.oap-pred-card {
    background: var(--oap-surface);
    border: 1px solid var(--oap-border);
    border-radius: 6px;
    padding: 20px 24px;
    margin-bottom: 16px;
}

.oap-pred-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 10px;
}

.oap-verdict-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 16px;
    margin-bottom: 6px;
}

.oap-verdict-word {
    font-family: var(--oap-serif);
    font-size: 2rem;
    font-weight: 700;
    line-height: 1.1;
}

.oap-prob-big {
    font-family: var(--oap-sans);
    font-variant-numeric: tabular-nums;
    letter-spacing: normal;
    font-size: 2rem;
    font-weight: 600;
    color: var(--oap-ink);
    line-height: 1.1;
}

.oap-pred-sub {
    font-size: 0.88rem;
    color: var(--oap-muted);
    margin-bottom: 14px;
}

.oap-bar-track {
    width: 100%;
    height: 6px;
    background: #E7E3DA;
    border-radius: 2px;
    overflow: hidden;
    margin-bottom: 8px;
}

.oap-bar-fill {
    height: 100%;
    border-radius: 2px;
}

.oap-pred-meta {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    padding-top: 10px;
    border-top: 1px solid var(--oap-border);
    font-size: 0.82rem;
    color: var(--oap-muted);
}

/* Quiet inline notes */
.oap-note {
    background: var(--oap-surface);
    border: 1px solid var(--oap-border);
    border-left: 3px solid var(--oap-accent);
    border-radius: 4px;
    padding: 12px 16px;
    font-size: 0.9rem;
    color: var(--oap-ink);
    line-height: 1.55;
    margin: 12px 0 16px 0;
}

.oap-note-title {
    font-weight: 600;
    color: var(--oap-ink);
    margin-right: 4px;
}

/* Definition list for Properties & Global SHAP notes */
.oap-deflist {
    border-top: 1px solid var(--oap-border);
    margin: 8px 0 16px 0;
}

.oap-defrow {
    display: grid;
    grid-template-columns: minmax(170px, 34%) 1fr;
    gap: 16px;
    padding: 12px 0;
    border-bottom: 1px solid var(--oap-border);
    align-items: baseline;
}

.oap-defkey {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--oap-muted);
}

.oap-defval {
    font-size: 0.95rem;
    color: var(--oap-ink);
    word-break: break-word;
}

/* Shared scientific tables */
.oap-table-wrap {
    width: 100%;
    background: var(--oap-surface);
    border-top: 1.5px solid var(--oap-ink);
    border-bottom: 1px solid var(--oap-border);
    margin: 8px 0 16px 0;
    overflow: hidden;
}

.oap-table {
    width: 100%;
    border-collapse: collapse;
    table-layout: fixed;
    background: var(--oap-surface);
    font-family: var(--oap-sans);
    font-size: 0.88rem;
}

.oap-table thead th {
    font-family: var(--oap-sans);
    font-size: 11.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--oap-muted);
    padding: 10px 10px;
    border-bottom: 1px solid var(--oap-ink);
    white-space: nowrap;
}

.oap-table tbody td {
    padding: 9px 10px;
    border-bottom: 1px solid var(--oap-border);
    color: var(--oap-ink);
    vertical-align: middle;
    overflow-wrap: anywhere;
}

.oap-table tbody tr:last-child td {
    border-bottom: none;
}

.oap-table th.num,
.oap-table td.num {
    text-align: right;
    font-family: var(--oap-sans);
    font-variant-numeric: tabular-nums;
    letter-spacing: normal;
    white-space: nowrap;
}

.oap-table th.txt,
.oap-table td.txt {
    text-align: left;
}

.oap-table td.mono {
    font-family: var(--oap-mono);
    font-variant-numeric: tabular-nums;
    font-size: 0.84rem;
}

.oap-table td.bit-id {
    font-family: var(--oap-mono);
    font-variant-numeric: tabular-nums;
    text-align: right;
    white-space: nowrap;
    font-size: 0.84rem;
}

.oap-table td.best {
    font-weight: 700;
    color: var(--oap-ink);
}

.oap-table tr.selected-row td:first-child {
    border-left: 3px solid var(--oap-accent);
    font-weight: 600;
}

/* Equal-height side panel beside Confusion Matrix */
.oap-panel-box {
    background: var(--oap-surface);
    border: 1px solid var(--oap-border);
    border-radius: 4px;
    padding: 20px 22px;
    min-height: 360px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}

/* Footer */
.oap-footer {
    margin-top: 32px;
    padding-top: 16px;
    border-top: 1px solid var(--oap-border);
    font-size: 0.82rem;
    color: var(--oap-muted);
    text-align: left;
}
</style>
""".strip()


def inject_theme() -> None:
    """Injects the centralized paper theme CSS once per page render."""
    if hasattr(st, "html"):
        st.html(THEME_CSS)
    else:
        st.markdown(THEME_CSS, unsafe_allow_html=True)


def render_html_block(markup: str) -> None:
    """Renders raw HTML cleanly via st.html with st.markdown fallback."""
    if hasattr(st, "html"):
        st.html(markup)
    else:
        st.markdown(markup, unsafe_allow_html=True)


def render_footer() -> None:
    """Renders the uniform minimal footer on every page."""
    render_html_block(
        '<div class="oap-footer">OralAbsPredict &middot; B.Tech CSE Project, KMCE</div>'
    )


def style_plotly_figure(
    fig: go.Figure,
    height: int = 380,
    margin: Optional[Dict[str, int]] = None,
) -> go.Figure:
    """Applies consistent paper theme styling to any Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="IBM Plex Sans, -apple-system, BlinkMacSystemFont, sans-serif",
            color=PALETTE["ink"],
            size=13,
        ),
        height=height,
        margin=margin or dict(l=20, r=28, t=44, b=36),
        hoverlabel=dict(
            bgcolor=PALETTE["surface"],
            bordercolor=PALETTE["border"],
            font=dict(
                family="IBM Plex Sans, sans-serif",
                color=PALETTE["ink"],
                size=12,
            ),
        ),
    )
    return fig


def _format_cell(value: Any, fmt: str) -> str:
    """Formats a cell string with exact numeric precision and escaping."""
    if fmt in ("score4", "signed4", "pct2"):
        try:
            num = float(value)
            if not math.isfinite(num):
                return "&mdash;"
            if fmt == "score4":
                return f"{num:.4f}"
            if fmt == "signed4":
                return f"{num:+.4f}"
            return f"{num:.2f}%"
        except (TypeError, ValueError):
            return html.escape(str(value))
    return html.escape(str(value))


def render_scientific_table(
    rows: Iterable[Dict[str, Any]],
    columns: List[Dict[str, Any]],
    selected_row_key: Optional[str] = None,
    selected_row_value: Optional[str] = None,
    highlight_best_cols: Optional[List[str]] = None,
) -> None:
    """
    Renders an aligned, full-width scientific HTML table with fixed column widths,
    right-aligned tabular figures, small-caps headers, 1px hairline separators,
    and optional bold emphasis for best metric cells.
    """
    row_list = list(rows)
    best_cols = set(highlight_best_cols or [])

    max_by_col: Dict[str, float] = {}
    for col_key in best_cols:
        vals: List[float] = []
        for row in row_list:
            try:
                num = float(row.get(col_key))
                if math.isfinite(num):
                    vals.append(num)
            except (TypeError, ValueError):
                continue
        if vals:
            max_by_col[col_key] = max(vals)

    colgroup_parts: List[str] = []
    th_parts: List[str] = []
    for col in columns:
        width = col.get("width", "auto")
        colgroup_parts.append(f'<col style="width: {html.escape(str(width))};">')
        align_cls = "num" if col.get("align") == "right" else "txt"
        th_parts.append(f'<th class="{align_cls}">{html.escape(str(col["label"]))}</th>')

    tr_parts: List[str] = []
    for row in row_list:
        is_selected = (
            selected_row_key is not None
            and selected_row_value is not None
            and str(row.get(selected_row_key, "")) == str(selected_row_value)
        )
        tr_cls = ' class="selected-row"' if is_selected else ""
        td_parts: List[str] = []
        for col in columns:
            key = col["key"]
            fmt = col.get("fmt", "text")
            align_cls = "num" if col.get("align") == "right" else "txt"
            classes = [align_cls]
            if fmt == "mono":
                classes = ["txt", "mono"] if align_cls == "txt" else ["bit-id"]
            elif fmt in ("score4", "signed4", "pct2", "num_text"):
                classes = ["num"]

            raw_val = row.get(key, "")
            is_best = False
            if key in max_by_col:
                try:
                    num = float(raw_val)
                    if math.isfinite(num) and abs(num - max_by_col[key]) <= 1e-9:
                        is_best = True
                except (TypeError, ValueError):
                    pass

            if is_best:
                classes.append("best")

            extra_color = ""
            if fmt == "signed4":
                try:
                    s_num = float(raw_val)
                    if math.isfinite(s_num):
                        extra_color = f' style="color: {PALETTE["high"] if s_num >= 0 else PALETTE["low"]};"'
                except (TypeError, ValueError):
                    pass

            formatted = _format_cell(raw_val, fmt)
            td_parts.append(f'<td class="{" ".join(classes)}"{extra_color}>{formatted}</td>')

        tr_parts.append(f"<tr{tr_cls}>{''.join(td_parts)}</tr>")

    table_html = (
        '<div class="oap-table-wrap">'
        '<table class="oap-table">'
        f'<colgroup>{"".join(colgroup_parts)}</colgroup>'
        f'<thead><tr>{"".join(th_parts)}</tr></thead>'
        f'<tbody>{"".join(tr_parts)}</tbody>'
        '</table>'
        '</div>'
    )
    render_html_block(table_html)
