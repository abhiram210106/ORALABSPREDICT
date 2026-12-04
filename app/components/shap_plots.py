"""
shap_plots.py
-------------
Streamlit components for local SHAP diverging bar plots, session-cached
explanation lookup, and RDKit Morgan substructure attribution tables/SVGs
using the paper design system.
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.explainability import clean_feature_name, explain_prediction
from src.visualization import highlight_substructures_svg

try:
    from app.components.theme import (
        PALETTE,
        render_html_block,
        render_scientific_table,
        style_plotly_figure,
    )
    from app.components.molecular_viewer import render_svg_frame
except (ModuleNotFoundError, ImportError):
    from components.theme import (
        PALETTE,
        render_html_block,
        render_scientific_table,
        style_plotly_figure,
    )
    from components.molecular_viewer import render_svg_frame


def get_cached_explanation(
    model: Any,
    feature_names: List[str],
    feature_vector: Any,
    endpoint_name: str,
    explainer: Any = None,
    smiles: Optional[str] = None,
    top_n: int = 12,
) -> Dict[str, Any]:
    """
    Computes local SHAP explanation once per (canonical_smiles, endpoint_name)
    and caches it in st.session_state so tab and page switches stay instantaneous.
    """
    cache_key = f"{smiles or 'anon'}||{endpoint_name}"
    cache = st.session_state.get("last_shap_explanations") if hasattr(st, "session_state") else None
    if isinstance(cache, dict) and cache_key in cache:
        return cache[cache_key]

    explanation = explain_prediction(
        model=model,
        feature_names=feature_names,
        feature_vector=feature_vector,
        top_n=top_n,
        explainer=explainer,
        smiles=smiles,
    )
    if hasattr(st, "session_state"):
        if not isinstance(st.session_state.get("last_shap_explanations"), dict):
            st.session_state["last_shap_explanations"] = {}
        st.session_state["last_shap_explanations"][cache_key] = explanation
    return explanation


def build_local_shap_figure(explanation: Dict[str, Any], feature_names: Optional[List[str]] = None) -> Optional[go.Figure]:
    """
    Builds a crisp horizontal diverging bar chart sorted by signed SHAP value,
    positive in High green and negative in Low red, value labels outside bars,
    and no gridlines except a zero line.
    """
    shap_vals = explanation.get("shap_values")
    if shap_vals is None or len(shap_vals) == 0:
        return explanation.get("plotly_figure")

    sub_info = explanation.get("substructures") or {}
    bit_labels = sub_info.get("bit_labels", {})

    if feature_names is None or len(feature_names) != len(shap_vals):
        # Fallback to existing pos/neg frames if feature_names omitted
        pos_df = explanation.get("positive_features")
        neg_df = explanation.get("negative_features")
        frames = [df for df in (pos_df, neg_df) if df is not None and not df.empty]
        if not frames:
            return None
        combined = pd.concat(frames, ignore_index=True)
        combined["abs_shap"] = combined["shap_value"].abs()
        top_df = combined.sort_values(by="abs_shap", ascending=False).head(12)
    else:
        df_all = pd.DataFrame({
            "clean_name": [bit_labels.get(n, clean_feature_name(n)) for n in feature_names],
            "shap_value": np.asarray(shap_vals, dtype=float),
        })
        df_all["abs_shap"] = df_all["shap_value"].abs()
        top_df = df_all.sort_values(by="abs_shap", ascending=False).head(12)

    if top_df.empty:
        return None

    # Sort ascending by signed value: Plotly plots index 0 at bottom -> highest High at top
    plot_df = top_df.sort_values(by="shap_value", ascending=True).reset_index(drop=True)
    vals = plot_df["shap_value"].astype(float).tolist()
    labels = plot_df["clean_name"].astype(str).tolist()
    colors = [PALETTE["high"] if v >= 0 else PALETTE["low"] for v in vals]

    min_v = min(vals)
    max_v = max(vals)
    span = max(max_v - min_v, abs(max_v), abs(min_v), 0.1)
    x_min = min(0.0, min_v) - 0.22 * span
    x_max = max(0.0, max_v) + 0.22 * span

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=vals,
        y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v:+.3f}" for v in vals],
        textposition="outside",
        cliponaxis=False,
        textfont=dict(family="IBM Plex Sans, sans-serif", size=12, color=PALETTE["ink"]),
        hovertemplate="<b>%{y}</b><br>SHAP: %{x:+.4f}<extra></extra>",
    ))

    style_plotly_figure(fig, height=max(340, 30 * len(vals) + 90), margin=dict(l=20, r=64, t=44, b=40))
    fig.update_layout(
        title=dict(
            text="Local Feature Contributions (Top 12 by |SHAP|)",
            font=dict(family="Source Serif 4, Georgia, serif", size=17, color=PALETTE["ink"]),
            x=0.0,
        ),
        xaxis=dict(
            title=dict(text="SHAP value (High >= 0, Low < 0)", font=dict(size=12, color=PALETTE["muted"])),
            range=[x_min, x_max],
            showgrid=False,
            zeroline=True,
            zerolinecolor=PALETTE["ink"],
            zerolinewidth=1.5,
            tickfont=dict(family="IBM Plex Sans, sans-serif", size=11, color=PALETTE["muted"]),
        ),
        yaxis=dict(
            showgrid=False,
            automargin=True,
            tickfont=dict(family="IBM Plex Sans, sans-serif", size=12, color=PALETTE["ink"]),
        ),
    )
    return fig


def render_local_shap_tab(
    explanation: Dict[str, Any],
    endpoint_name: str,
    feature_names: Optional[List[str]] = None,
) -> None:
    """Renders the local SHAP horizontal bar plot and aligned attribution table."""
    st.markdown(f"#### Local Feature Attribution &mdash; {endpoint_name}")
    st.caption(
        "Sorted by signed SHAP value. Green bars push the prediction toward High; "
        "red bars push toward Low."
    )

    fig = build_local_shap_figure(explanation, feature_names=feature_names)
    if fig is not None:
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    exp_table = explanation.get("explanation_table")
    if exp_table is not None and not exp_table.empty:
        rows = []
        for _, row in exp_table.head(12).iterrows():
            raw_shap = str(row.get("SHAP Value", "0")).replace("+", "")
            try:
                shap_num = float(raw_shap)
            except ValueError:
                shap_num = 0.0
            rows.append({
                "feature": row.get("Feature", ""),
                "value": row.get("Observed Value", ""),
                "direction": "High (+)" if shap_num >= 0 else "Low (-)",
                "shap": shap_num,
                "context": row.get("Scientific Context", ""),
            })

        columns = [
            {"key": "feature", "label": "Feature", "width": "30%", "align": "left", "fmt": "text"},
            {"key": "value", "label": "Value", "width": "12%", "align": "right", "fmt": "num_text"},
            {"key": "direction", "label": "Effect", "width": "12%", "align": "left", "fmt": "text"},
            {"key": "shap", "label": "SHAP", "width": "14%", "align": "right", "fmt": "signed4"},
            {"key": "context", "label": "Context", "width": "32%", "align": "left", "fmt": "text"},
        ]
        render_scientific_table(rows, columns)


def _render_transparent_svg_box(svg_markup: str, max_width: str = "420px", height: int = 310) -> None:
    """Renders a transparent SVG directly onto the paper page background via clean iframe."""
    render_svg_frame(svg_markup, height=height, max_width=max_width)


def render_substructures_tab(
    explanation: Dict[str, Any],
    smiles: Optional[str],
    endpoint_name: str,
) -> None:
    """
    Renders RDKit substructure attribution for active Morgan bits:
    - Active endpoint header
    - Combined molecule highlighting ONLY top 3 fragments by |SHAP|
    - Folding disclaimer directly beneath the molecule
    - Interactive single-bit inspector beside the combined view
    - Full aligned substructure table underneath
    """
    st.markdown(f"#### Substructure Attribution &mdash; {endpoint_name}")
    sub_info = explanation.get("substructures")

    if not sub_info or not sub_info.get("valid", False):
        msg = (sub_info or {}).get("error", "Substructure mapping is unavailable for this input.")
        render_html_block(f'<div class="oap-note">{msg}</div>')
        return

    mapped_subs = sorted(
        sub_info.get("mapped_substructures", []),
        key=lambda item: abs(float(item.get("shap_value", 0.0))),
        reverse=True,
    )
    unmapped_bits = sub_info.get("unmapped_bits", [])

    if not mapped_subs:
        st.info(
            "No active Morgan fingerprint fragments ranked among the top SHAP contributors for this molecule "
            "(predictions are driven primarily by physicochemical descriptors or absent motifs)."
        )
    else:
        top3_subs = mapped_subs[:3]
        top3_svg = (
            highlight_substructures_svg(smiles, top3_subs, width=440, height=310)
            if smiles
            else sub_info.get("highlighted_svg")
        )

        col_map, col_detail = st.columns([1, 1], gap="large")
        with col_map:
            render_html_block('<div class="oap-label" style="margin-bottom: 6px;">Top 3 Active Fragments by |SHAP|</div>')
            if top3_svg:
                _render_transparent_svg_box(top3_svg, max_width="420px", height=300)
            st.caption(
                "Green atoms push toward High; red atoms push toward Low."
            )
            st.caption("Fingerprints are folded to 512 bits, so a bit can map to more than one fragment.")

        with col_detail:
            render_html_block('<div class="oap-label" style="margin-bottom: 6px;">Inspect Single Bit Mapping</div>')
            option_labels = [
                f"Bit {item['bit_id']} · {item['fragment_smiles']} (SHAP {item['shap_value']:+.4f})"
                for item in mapped_subs
            ]
            selected_idx = st.selectbox(
                "Select mapped bit:",
                options=list(range(len(mapped_subs))),
                format_func=lambda idx: option_labels[idx],
                key=f"substruct_select_{smiles or 'none'}_{endpoint_name}",
                label_visibility="collapsed",
            )
            selected = mapped_subs[selected_idx]

            frag_c1, frag_c2 = st.columns(2)
            with frag_c1:
                st.caption("On input molecule")
                if selected.get("highlighted_molecule_svg"):
                    _render_transparent_svg_box(selected["highlighted_molecule_svg"], max_width="240px", height=200)
            with frag_c2:
                st.caption("Isolated environment")
                if selected.get("fragment_svg"):
                    _render_transparent_svg_box(selected["fragment_svg"], max_width="200px", height=200)
                else:
                    st.caption(f"Fragment: `{selected.get('fragment_smiles', 'N/A')}`")

            st.markdown(selected["explanation"])

        st.markdown("#### Mapped Substructures Table")
        table_rows = []
        for item in mapped_subs:
            motif = item.get("motif_name")
            if not motif:
                desc = str(item.get("description", ""))
                motif = desc.split(" [")[0] if " [" in desc else (desc.split(" (")[0] if " (" in desc else desc)

            variants = item.get("fragment_variants") or [item.get("fragment_smiles", "")]
            smarts_text = ", ".join(str(v) for v in variants if v)
            atoms_list = item.get("atoms", [])
            atoms_str = f"{len(atoms_list)}: [{', '.join(str(a) for a in atoms_list)}]"
            table_rows.append({
                "fragment": motif,
                "smarts": smarts_text,
                "atoms": atoms_str,
                "bit": f"Bit {item['bit_id']}",
                "shap": float(item.get("shap_value", 0.0)),
            })

        columns = [
            {"key": "fragment", "label": "Fragment", "width": "31%", "align": "left", "fmt": "text"},
            {"key": "smarts", "label": "SMILES / SMARTS", "width": "21%", "align": "left", "fmt": "mono"},
            {"key": "atoms", "label": "Atoms", "width": "24%", "align": "left", "fmt": "text"},
            {"key": "bit", "label": "Bit", "width": "11%", "align": "right", "fmt": "mono"},
            {"key": "shap", "label": "SHAP", "width": "13%", "align": "right", "fmt": "signed4"},
        ]
        render_scientific_table(table_rows, columns)

    if unmapped_bits:
        absent_summary = ", ".join(
            f"Bit {b['bit_id']} (SHAP {b['shap_value']:+.4f})" for b in unmapped_bits[:4]
        )
        st.caption(
            f"Absent top Morgan bits (value = 0 on this molecule, no atoms mapped): {absent_summary}."
        )


def render_shap_explanation(
    model: Any,
    feature_names: List[str],
    feature_vector: Any,
    endpoint_name: str,
    explainer: Any = None,
    smiles: Optional[str] = None,
) -> None:
    """Backward-compatible wrapper rendering both SHAP attribution and substructures."""
    explanation = get_cached_explanation(
        model=model,
        feature_names=feature_names,
        feature_vector=feature_vector,
        endpoint_name=endpoint_name,
        explainer=explainer,
        smiles=smiles,
    )
    render_local_shap_tab(explanation, endpoint_name, feature_names=feature_names)
    st.markdown("---")
    render_substructures_tab(explanation, smiles=smiles, endpoint_name=endpoint_name)
