"""
explainability.py
-----------------
Global Explainable AI (XAI) page for OralAbsPredict.
Visualizes precomputed full-dataset mean |SHAP| feature importance rankings
using a single deep-teal accent ramp, an aligned scientific table, and an
endpoint-filtered pharmacological interpretation list.
"""

from typing import Any, Dict, List, Optional
import json
import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from app.components.theme import (
        PALETTE,
        render_html_block,
        render_scientific_table,
        style_plotly_figure,
    )
except (ModuleNotFoundError, ImportError):
    from components.theme import (
        PALETTE,
        render_html_block,
        render_scientific_table,
        style_plotly_figure,
    )


@st.cache_data(show_spinner=False)
def load_global_shap(filepath: str) -> Optional[Dict[str, Any]]:
    """Loads precomputed global SHAP feature importance data from JSON."""
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _select_endpoint() -> str:
    options = ["Human Intestinal Absorption (HIA)", "Human Oral Bioavailability (HOB)"]
    if hasattr(st, "segmented_control"):
        choice = st.segmented_control(
            "Endpoint for global analysis",
            options=options,
            default=options[0],
            key="xai_endpoint_ctrl",
        )
        return choice or options[0]
    return st.radio(
        "Endpoint for global analysis",
        options=options,
        horizontal=True,
        key="xai_endpoint_radio",
    )


def _relevant_pharmacological_notes(top15_raw: set) -> List[Dict[str, str]]:
    """Returns only pharmacological entries relevant to the active endpoint's top 15 features."""
    notes: List[Dict[str, str]] = []

    if "FormalCharge" in top15_raw:
        notes.append({
            "title": "Formal Charge & Ionization",
            "body": (
                "Net formal charge introduces strong solvation and desolvation penalties that impede passive "
                "transcellular diffusion across the enterocyte lipid bilayer; neutral molecules typically absorb more readily."
            ),
        })

    if top15_raw & {"TPSA", "Veber_Compliant", "NumHDonors", "Mordred_nHBDon", "Mordred_nO"}:
        notes.append({
            "title": "Polar Surface Area (TPSA) & H-Bonding",
            "body": (
                "Topological polar surface area (oxygen/nitrogen surfaces) and hydrogen-bond donor count quantify "
                "polarity; lower values (e.g., Veber limit TPSA <= 140 Å²) reduce the desolvation barrier to membrane entry."
            ),
        })

    if "LogP" in top15_raw:
        notes.append({
            "title": "Lipophilicity (Wildman-Crippen LogP)",
            "body": (
                "Moderate lipophilicity supports membrane partitioning without sacrificing aqueous dissolution in intestinal "
                "luminal fluid; extremes at either end often restrict absorption."
            ),
        })

    if top15_raw & {"MolWt", "Mordred_C1SP3", "Mordred_apol", "Mordred_nAtom", "MolMR", "LabuteASA"}:
        notes.append({
            "title": "Molecular Size & Saturation (MolWt, C1SP3)",
            "body": (
                "Overall molecular weight, surface area, and sp3 carbon connectivity reflect bulk steric size and saturation, "
                "influencing both passive permeability and susceptibility to metabolic soft spots."
            ),
        })

    if any(str(name).startswith("Morgan_Bit_") for name in top15_raw):
        notes.append({
            "title": "Morgan Circular Fingerprints (ECFP4)",
            "body": (
                "Circular bit features capture local atomic environments and may reflect recurring functional groups or scaffolds; "
                "because 512-bit fingerprints are folded, individual bits can combine more than one structural motif."
            ),
        })

    return notes


def render_explainability_page() -> None:
    """Renders the Global Explainable AI (SHAP) page."""
    st.markdown("## Global Explainable AI (SHAP Analysis)")
    st.markdown(
        "Precomputed full-dataset mean |SHAP| attributions from TreeExplainer summarize which "
        "physicochemical descriptors and circular substructures drive HIA and HOB predictions overall."
    )

    endpoint_choice = _select_endpoint()
    is_hia = "Intestinal" in endpoint_choice
    shap_file = (
        "models/metadata/hia_global_shap.json"
        if is_hia
        else "models/metadata/hob_global_shap.json"
    )
    shap_data = load_global_shap(shap_file)

    if shap_data is None or not shap_data.get("features"):
        st.warning("Global SHAP data not found. Run `python -m src.compute_global_shap` first.")
        return

    n_samples = int(shap_data.get("n_samples", 0))
    df_all = (
        pd.DataFrame(shap_data["features"])
        .sort_values(by="mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    df_all["rank"] = range(1, len(df_all) + 1)

    top15 = df_all.head(15)
    # Ascending sort places the top rank at the top of the horizontal bar chart
    plot_df = top15.sort_values(by="mean_abs_shap", ascending=True).reset_index(drop=True)
    max_val = float(plot_df["mean_abs_shap"].max()) if not plot_df.empty else 0.0

    # Top 3 in darker deep teal, ranks 4-15 in muted teal (single accent family)
    bar_colors = [
        PALETTE["accent_dark"] if int(rank) <= 3 else PALETTE["accent_light"]
        for rank in plot_df["rank"]
    ]

    fig_global = go.Figure()
    fig_global.add_trace(go.Bar(
        x=plot_df["mean_abs_shap"],
        y=plot_df["clean_name"],
        orientation="h",
        marker=dict(color=bar_colors, line=dict(width=0)),
        text=[f"{v:.4f}" for v in plot_df["mean_abs_shap"]],
        textposition="outside",
        cliponaxis=False,
        textfont=dict(family="IBM Plex Mono, monospace", size=11.5, color=PALETTE["ink"]),
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
    ))

    style_plotly_figure(fig_global, height=470, margin=dict(l=20, r=64, t=48, b=40))
    fig_global.update_layout(
        title=dict(
            text=f"Global SHAP Importance (mean |SHAP value|, n={n_samples})",
            font=dict(family="Source Serif 4, Georgia, serif", size=17, color=PALETTE["ink"]),
            x=0.0,
        ),
        xaxis=dict(
            title=dict(text="Mean |SHAP value|", font=dict(size=12, color=PALETTE["muted"])),
            range=[0, max_val * 1.18] if max_val > 0 else [0, 1],
            showgrid=False,
            zeroline=True,
            zerolinecolor=PALETTE["border"],
            tickfont=dict(family="IBM Plex Mono, monospace", size=11, color=PALETTE["muted"]),
        ),
        yaxis=dict(
            showgrid=False,
            automargin=True,
            tickfont=dict(family="IBM Plex Sans, sans-serif", size=12, color=PALETTE["ink"]),
        ),
    )

    st.plotly_chart(fig_global, use_container_width=True, config={"displayModeBar": False})

    # Aligned Top-15 Table + Full Table Expander using the single shared helper
    st.markdown(f"### Top Global Features Table (n={n_samples})")
    columns = [
        {"key": "rank", "label": "Rank", "width": "10%", "align": "right", "fmt": "mono"},
        {"key": "clean_name", "label": "Feature", "width": "52%", "align": "left", "fmt": "text"},
        {"key": "mean_abs_shap", "label": "Mean |SHAP|", "width": "20%", "align": "right", "fmt": "score4"},
        {"key": "relative_pct", "label": "Share (%)", "width": "18%", "align": "right", "fmt": "pct2"},
    ]

    top15_rows = top15[["rank", "clean_name", "mean_abs_shap", "relative_pct"]].to_dict("records")
    render_scientific_table(
        top15_rows,
        columns,
        selected_row_key="rank",
        selected_row_value="1",
        highlight_best_cols=["mean_abs_shap"],
    )

    with st.expander(f"View Full Feature Importance Table ({len(df_all)} features)"):
        all_rows = df_all[["rank", "clean_name", "mean_abs_shap", "relative_pct"]].to_dict("records")
        render_scientific_table(
            all_rows,
            columns,
            selected_row_key="rank",
            selected_row_value="1",
            highlight_best_cols=["mean_abs_shap"],
        )

    st.markdown("---")

    # Endpoint-filtered Pharmacological Interpretation (short aligned list)
    st.markdown("### Pharmacological Interpretation (Top Features)")
    top15_raw = set(top15["raw_name"].astype(str).tolist())
    notes = _relevant_pharmacological_notes(top15_raw)

    rows_html = "".join(
        f'<div class="oap-defrow">'
        f'<div class="oap-defkey">{n["title"]}</div>'
        f'<div class="oap-defval">{n["body"]}</div>'
        f'</div>'
        for n in notes
    )
    render_html_block(f'<div class="oap-deflist">{rows_html}</div>')
