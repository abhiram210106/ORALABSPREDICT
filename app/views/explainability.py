"""
explainability.py
-----------------
Global Explainable AI (XAI) dashboard page for OralAbsPredict.
Visualizes global SHAP feature importance rankings and explains the
pharmacological mechanisms behind intestinal permeability and oral bioavailability.
"""

from typing import Dict, Any, Optional
import os
import json
import streamlit as st
import pandas as pd
import plotly.graph_objects as go


def load_global_shap(filepath: str) -> Optional[Dict[str, Any]]:
    """Loads precomputed global SHAP feature importance data from JSON."""
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def render_explainability_page():
    st.markdown("## Global Explainable AI (SHAP Analysis)")
    st.markdown(
        "To demystify black-box machine learning in drug discovery, **OralAbsPredict** integrates "
        "**SHAP (SHapley Additive exPlanations)** based on cooperative game theory. Below is the global "
        "feature importance distribution revealing the primary physicochemical drivers learned by the models."
    )

    endpoint_choice = st.radio(
        "Select Endpoint for Global Analysis:",
        options=["Human Intestinal Absorption (HIA)", "Human Oral Bioavailability (HOB)"],
        horizontal=True
    )

    shap_file = (
        "models/metadata/hia_global_shap.json"
        if "Intestinal" in endpoint_choice
        else "models/metadata/hob_global_shap.json"
    )
    shap_data = load_global_shap(shap_file)

    if shap_data is None or not shap_data.get("features"):
        st.warning("Global SHAP data not found. Please run `python -m src.compute_global_shap` first.")
        return

    n_samples = shap_data.get("n_samples", 0)
    df_all = pd.DataFrame(shap_data["features"]).sort_values(
        by="mean_abs_shap", ascending=False
    ).reset_index(drop=True)

    plot_df = df_all.head(15).sort_values(by="mean_abs_shap", ascending=True)
    max_val = float(plot_df["mean_abs_shap"].max()) if not plot_df.empty else 0.0

    fig_global = go.Figure()
    fig_global.add_trace(go.Bar(
        x=plot_df["mean_abs_shap"],
        y=plot_df["clean_name"],
        orientation="h",
        marker=dict(
            color=plot_df["mean_abs_shap"],
            colorscale="Viridis",
            line=dict(width=1, color="#334155")
        ),
        text=[f"{v:.4f}" for v in plot_df["mean_abs_shap"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>"
    ))

    xaxis_cfg: Dict[str, Any] = dict(
        title="Mean |SHAP value|",
        gridcolor="#1e293b",
        tickfont=dict(color="#94a3b8")
    )
    if max_val > 0:
        xaxis_cfg["range"] = [0, max_val * 1.15]

    fig_global.update_layout(
        title=dict(
            text=f"Global SHAP Importance (mean |SHAP value|, n={n_samples})",
            font=dict(size=16, color="#f8fafc")
        ),
        xaxis=xaxis_cfg,
        yaxis=dict(
            tickfont=dict(size=11, color="#e2e8f0")
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        margin=dict(l=220, r=60, t=50, b=50),
        height=450
    )

    st.markdown("### Top Global Feature Importances")
    st.plotly_chart(fig_global, use_container_width=True)

    # Detailed Mechanistic Breakdown
    st.markdown("### Pharmacological Interpretation of Top Chemical Features")

    col1, col2 = st.columns(2)

    with col1:
        c1_html = (
            '<div style="background: rgba(30, 41, 59, 0.6); border: 1px solid #334155; border-radius: 12px; padding: 18px; margin-bottom: 16px;">'
            '<div style="font-weight: 700; color: #38bdf8; font-size: 1rem; margin-bottom: 6px;">⚡ Formal Charge & Ionization</div>'
            '<div style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.55;">'
            'Fixed ionic charges create severe desolvation and hydration penalties, dramatically retarding passive transcellular permeation across the nonpolar hydrocarbon core of enterocyte apical membranes. Neutral species penetrate significantly faster.'
            '</div></div>'
        )
        if hasattr(st, "html"):
            st.html(c1_html)
        else:
            st.markdown(c1_html, unsafe_allow_html=True)

        c2_html = (
            '<div style="background: rgba(30, 41, 59, 0.6); border: 1px solid #334155; border-radius: 12px; padding: 18px; margin-bottom: 16px;">'
            '<div style="font-weight: 700; color: #38bdf8; font-size: 1rem; margin-bottom: 6px;">💧 Topological Polar Surface Area (TPSA)</div>'
            '<div style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.55;">'
            'TPSA represents the sum of surfaces from oxygen, nitrogen, and attached hydrogens. Veber\'s rule establishes that compounds with <strong>TPSA &le; 140 Å²</strong> possess markedly higher oral bioavailability due to lower hydrogen bonding barriers to lipid bilayer insertion.'
            '</div></div>'
        )
        if hasattr(st, "html"):
            st.html(c2_html)
        else:
            st.markdown(c2_html, unsafe_allow_html=True)

    with col2:
        c3_html = (
            '<div style="background: rgba(30, 41, 59, 0.6); border: 1px solid #334155; border-radius: 12px; padding: 18px; margin-bottom: 16px;">'
            '<div style="font-weight: 700; color: #38bdf8; font-size: 1rem; margin-bottom: 6px;">⚖️ Lipophilicity (Wildman-Crippen LogP)</div>'
            '<div style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.55;">'
            'Optimal oral absorption requires balanced lipophilicity (<strong>0 &lt; LogP &lt; 5</strong>). Insufficient lipophilicity hinders cell membrane entry, whereas excessive lipophilicity causes poor aqueous dissolution in intestinal fluid and rapid hepatic cytochrome P450 clearance.'
            '</div></div>'
        )
        if hasattr(st, "html"):
            st.html(c3_html)
        else:
            st.markdown(c3_html, unsafe_allow_html=True)

        c4_html = (
            '<div style="background: rgba(30, 41, 59, 0.6); border: 1px solid #334155; border-radius: 12px; padding: 18px; margin-bottom: 16px;">'
            '<div style="font-weight: 700; color: #38bdf8; font-size: 1rem; margin-bottom: 6px;">🧬 Morgan Circular Fingerprints (ECFP4)</div>'
            '<div style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.55;">'
            'Circular bit features capture specific functional group microenvironments (e.g. ester groups, sulfonamides, aromatic heterocycles). These substructures directly correlate with substrate susceptibility to intestinal efflux transporters (e.g., P-glycoprotein) and metabolic enzymes.'
            '</div></div>'
        )
        if hasattr(st, "html"):
            st.html(c4_html)
        else:
            st.markdown(c4_html, unsafe_allow_html=True)

    if hasattr(st, "html"):
        st.html("<div style='height: 12px;'></div>")
    else:
        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    with st.expander("View Full Global Feature Importance Table"):
        st.dataframe(
            df_all[["clean_name", "mean_abs_shap", "relative_pct"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "clean_name": st.column_config.TextColumn("Feature", width="large"),
                "mean_abs_shap": st.column_config.NumberColumn("Mean |SHAP|", format="%.4f"),
                "relative_pct": st.column_config.NumberColumn("Relative Share (%)", format="%.2f%%"),
            }
        )
