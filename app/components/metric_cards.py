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
    short dataset-consistent definition line, single-color horizontal bar, and
    model/threshold metadata footer.
    """
    is_high = prediction_data.get("prediction_class", 0) == 1
    short_label = html.escape(str(prediction_data.get("short_label", "Unknown")))
    prob_high = float(prediction_data.get("probability_high", 0.5))
    prob_low = float(prediction_data.get("probability_low", 0.5))
    model_name = html.escape(str(prediction_data.get("model_name", "CatBoost")))

    accent_color = PALETTE["high"] if is_high else PALETTE["low"]
    primary_pct = round((prob_high if is_high else prob_low) * 100.0, 1)

    is_hia = "Intestinal" in endpoint_name or "HIA" in endpoint_name
    if is_hia:
        definition_line = "Absorbed fraction at least 30%" if is_high else "Absorbed fraction below 30%"
    else:
        definition_line = "Bioavailability at least 30%" if is_high else "Bioavailability below 30%"

    card_html = (
        f'<div class="oap-pred-card" style="border-top: 3px solid {accent_color};">'
        f'<div class="oap-pred-header">'
        f'<span class="oap-label">{html.escape(endpoint_name)}</span>'
        f'</div>'
        f'<div class="oap-verdict-row">'
        f'<span class="oap-verdict-word" style="color: {accent_color};">{short_label}</span>'
        f'<span class="oap-prob-big">{primary_pct:.1f}%</span>'
        f'</div>'
        f'<div class="oap-pred-sub">{definition_line}</div>'
        f'<div class="oap-bar-track">'
        f'<div class="oap-bar-fill" style="width: {primary_pct:.1f}%; background: {accent_color};"></div>'
        f'</div>'
        f'<div class="oap-pred-meta">'
        f'<span>Model: <strong style="color: {PALETTE["ink"]};">{model_name}</strong> &middot; Threshold: 0.50</span>'
        f'</div>'
        f'</div>'
    )
    render_html_block(card_html)
