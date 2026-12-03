"""
metric_cards.py
---------------
Minimalist paper-styled prediction result cards for HIA and HOB endpoints.
Cards are used exclusively for these two primary prediction outputs.
"""

from typing import Dict, Any
import html
import streamlit as st

try:
    from app.components.theme import PALETTE, render_html_block
except (ModuleNotFoundError, ImportError):
    from components.theme import PALETTE, render_html_block


def render_prediction_badge(prediction_data: Dict[str, Any], endpoint_name: str) -> None:
    """
    Renders a single prediction result card showing endpoint small-caps header,
    serif verdict word with semantic color + text label, large tabular probability,
    solid single-color horizontal bar, and model/threshold metadata line.
    """
    is_high = prediction_data.get("prediction_class", 0) == 1
    short_label = html.escape(str(prediction_data.get("short_label", "Unknown")))
    full_label = html.escape(str(prediction_data.get("label", "")))
    prob_high = float(prediction_data.get("probability_high", 0.5))
    prob_low = float(prediction_data.get("probability_low", 0.5))
    model_name = html.escape(str(prediction_data.get("model_name", "CatBoost")))

    accent_color = PALETTE["high"] if is_high else PALETTE["low"]
    class_tag = "Class 1 &middot; High" if is_high else "Class 0 &middot; Low"

    pct_high = round(prob_high * 100.0, 1)
    pct_low = round(prob_low * 100.0, 1)
    primary_pct = pct_high if is_high else pct_low

    card_html = (
        f'<div class="oap-pred-card" style="border-top: 3px solid {accent_color};">'
        f'<div class="oap-pred-header">'
        f'<span class="oap-label">{html.escape(endpoint_name)}</span>'
        f'<span class="oap-label" style="color: {accent_color};">{class_tag}</span>'
        f'</div>'
        f'<div class="oap-verdict-row">'
        f'<span class="oap-verdict-word" style="color: {accent_color};">{short_label}</span>'
        f'<span class="oap-prob-big">{primary_pct:.1f}%</span>'
        f'</div>'
        f'<div class="oap-pred-sub">{full_label}</div>'
        f'<div class="oap-bar-track">'
        f'<div class="oap-bar-fill" style="width: {pct_high:.1f}%; background: {accent_color};"></div>'
        f'</div>'
        f'<div class="oap-pred-meta">'
        f'<span>Model: <strong style="color: {PALETTE["ink"]};">{model_name}</strong> &middot; Threshold: <span class="oap-num">0.50</span></span>'
        f'<span class="oap-num">High {pct_high:.1f}% &middot; Low {pct_low:.1f}%</span>'
        f'</div>'
        f'</div>'
    )
    render_html_block(card_html)
