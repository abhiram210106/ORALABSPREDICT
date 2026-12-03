"""
shap_plots.py
--------------
Streamlit component for rendering SHAP local explanation waterfall/bar charts
and positive/negative feature contribution breakdowns.
"""

from typing import Dict, Any, List, Optional
import re
import streamlit as st
import streamlit.components.v1 as components
from src.explainability import explain_prediction


def _clean_svg(svg_text: Optional[str]) -> str:
    """Strips optional XML declaration and makes RDKit SVG responsive inside cards."""
    if not svg_text:
        return ""
    cleaned = re.sub(r"<\?xml[^>]*\?>\s*", "", svg_text).strip()
    cleaned = re.sub(
        r"(<svg\b[^>]*?)\s+width=['\"][^'\"]+['\"]\s+height=['\"][^'\"]+['\"]",
        r"\1 style='width:100%;max-width:100%;height:auto;display:block;border-radius:8px;'",
        cleaned,
        count=1,
    )
    return cleaned


def _render_svg_card(svg_text: Optional[str], height: int = 340, max_width: str = "100%"):
    """Renders an RDKit SVG diagram inside a dark-themed card."""
    cleaned = _clean_svg(svg_text)
    if not cleaned:
        return
    html_block = f"""
    <style>
        html, body {{ margin: 0; padding: 0; background: transparent; }}
        svg {{ max-width: 100%; height: auto; display: block; border-radius: 8px; }}
    </style>
    <div style="
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 12px;
        display: flex;
        justify-content: center;
        align-items: center;
        box-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.4);
    ">
        <div style="width: 100%; max-width: {max_width}; height: auto;">
            {cleaned}
        </div>
    </div>
    """
    components.html(html_block, height=height)


def render_shap_explanation(
    model: Any,
    feature_names: List[str],
    feature_vector: Any,
    endpoint_name: str,
    explainer: Any = None,
    smiles: Optional[str] = None,
):
    """
    Renders SHAP local contribution bar chart, RDKit molecular substructure
    highlighting, and structured explanation tables.
    """
    st.markdown(f"### Explainable AI: Feature Attribution for {endpoint_name}")
    st.caption(
        "SHAP (SHapley Additive exPlanations) computes the exact marginal contribution of each molecular feature "
        "toward pushing the prediction higher (High absorption/bioavailability) or lower (Low absorption/bioavailability)."
    )

    with st.spinner("Computing SHAP attribution values..."):
        explanation = explain_prediction(
            model=model,
            feature_names=feature_names,
            feature_vector=feature_vector,
            top_n=8,
            explainer=explainer,
            smiles=smiles,
        )

    fig = explanation.get("plotly_figure")
    if fig:
        st.plotly_chart(fig, use_container_width=True)

    # Breakdown by Positive and Negative Contributions
    col_pos, col_neg = st.columns(2)

    with col_pos:
        st.markdown("#### Top Positive Contributing Features (+)")
        st.caption("Features favoring high oral absorption / bioavailability:")
        pos_df = explanation.get("positive_features")
        if pos_df is not None and not pos_df.empty:
            for _, row in pos_df.head(5).iterrows():
                val_str = f"{row['feature_value']:.2f}" if isinstance(row['feature_value'], float) else str(row['feature_value'])
                pos_html = (
                    f'<div style="background: rgba(16, 185, 129, 0.12); border-left: 3px solid #10b981; padding: 10px 14px; border-radius: 6px; margin-bottom: 8px;">'
                    f'<div style="font-weight: 700; color: #f8fafc; font-size: 0.88rem;">{row["clean_name"]}</div>'
                    f'<div style="font-size: 0.78rem; color: #94a3b8; display: flex; justify-content: space-between; margin-top: 4px;">'
                    f'<span>Value: <strong>{val_str}</strong></span>'
                    f'<span style="color: #10b981; font-weight: 700;">SHAP: +{row["shap_value"]:.4f}</span>'
                    f'</div></div>'
                )
                if hasattr(st, "html"):
                    st.html(pos_html)
                else:
                    st.markdown(pos_html, unsafe_allow_html=True)
        else:
            st.info("No significant positive contributors.")

    with col_neg:
        st.markdown("#### Top Negative Contributing Features (-)")
        st.caption("Features favoring poor absorption or extensive clearance:")
        neg_df = explanation.get("negative_features")
        if neg_df is not None and not neg_df.empty:
            for _, row in neg_df.head(5).iterrows():
                val_str = f"{row['feature_value']:.2f}" if isinstance(row['feature_value'], float) else str(row['feature_value'])
                neg_html = (
                    f'<div style="background: rgba(244, 63, 94, 0.12); border-left: 3px solid #f43f5e; padding: 10px 14px; border-radius: 6px; margin-bottom: 8px;">'
                    f'<div style="font-weight: 700; color: #f8fafc; font-size: 0.88rem;">{row["clean_name"]}</div>'
                    f'<div style="font-size: 0.78rem; color: #94a3b8; display: flex; justify-content: space-between; margin-top: 4px;">'
                    f'<span>Value: <strong>{val_str}</strong></span>'
                    f'<span style="color: #f43f5e; font-weight: 700;">SHAP: {row["shap_value"]:.4f}</span>'
                    f'</div></div>'
                )
                if hasattr(st, "html"):
                    st.html(neg_html)
                else:
                    st.markdown(neg_html, unsafe_allow_html=True)
        else:
            st.info("No significant negative contributors.")

    # Molecular Substructure Attribution (RDKit + SHAP)
    sub_info = explanation.get("substructures")
    if sub_info is not None:
        st.markdown("---")
        st.markdown("#### Molecular Substructure Attribution (RDKit + SHAP)")
        if not sub_info.get("valid", False):
            st.info(sub_info.get("error", "Substructure mapping unavailable for this input."))
        else:
            mapped_subs = sub_info.get("mapped_substructures", [])
            unmapped_bits = sub_info.get("unmapped_bits", [])

            if mapped_subs:
                st.caption(
                    "Important Morgan fingerprint bits mapped to their exact atoms and bonds on the input molecule "
                    "(**Green** = pushes toward High; **Red** = pushes toward Low)."
                )
                col_map, col_detail = st.columns([1, 1])

                with col_map:
                    st.markdown("**Highlighted Input Molecule (Combined Top Fragments)**")
                    _render_svg_card(sub_info.get("highlighted_svg"), height=350)

                with col_detail:
                    st.markdown("**Inspect Individual Contributing Fragment**")
                    option_labels = [
                        f"{item['bit_label']} (SHAP {item['shap_value']:+.4f})"
                        for item in mapped_subs
                    ]
                    selected_idx = st.selectbox(
                        "Select mapped substructure:",
                        options=list(range(len(mapped_subs))),
                        format_func=lambda idx: option_labels[idx],
                        key=f"substruct_select_{endpoint_name}",
                    )
                    selected = mapped_subs[selected_idx]

                    frag_col1, frag_col2 = st.columns(2)
                    with frag_col1:
                        st.caption("Highlighted on Molecule")
                        _render_svg_card(selected.get("highlighted_molecule_svg"), height=290)
                    with frag_col2:
                        st.caption("Isolated Fragment Structure")
                        frag_svg = selected.get("fragment_svg")
                        if frag_svg:
                            _render_svg_card(frag_svg, height=290)
                        else:
                            st.info(f"Fragment SMILES: `{selected.get('fragment_smiles', 'N/A')}`")

                    st.markdown(selected["explanation"])
                    st.caption(
                        f"Fragment SMILES: `{selected['fragment_smiles']}` | "
                        f"Mapped atoms: `{selected['atoms']}` | Bonds: `{selected['bonds']}`"
                    )

                # Compact summary of all mapped active fragments
                for item in mapped_subs:
                    is_pos = item["shap_value"] >= 0
                    border_col = "#10b981" if is_pos else "#f43f5e"
                    bg_col = "rgba(16, 185, 129, 0.08)" if is_pos else "rgba(244, 63, 94, 0.08)"
                    frag_html = (
                        f'<div style="background: {bg_col}; border-left: 3px solid {border_col}; '
                        f'padding: 8px 12px; border-radius: 6px; margin-bottom: 6px;">'
                        f'<div style="display: flex; justify-content: space-between; color: #f8fafc; font-size: 0.85rem; font-weight: 600;">'
                        f'<span>{item["description"]}</span>'
                        f'<span style="color: {border_col};">SHAP: {item["shap_value"]:+.4f}</span>'
                        f'</div>'
                        f'<div style="font-size: 0.78rem; color: #cbd5e1; margin-top: 2px;">'
                        f'Fragment SMILES: <code>{item["fragment_smiles"]}</code> · {len(item["atoms"])} atoms mapped (Bit {item["bit_id"]})'
                        f'</div></div>'
                    )
                    if hasattr(st, "html"):
                        st.html(frag_html)
                    else:
                        st.markdown(frag_html, unsafe_allow_html=True)
            else:
                st.info(
                    "No active Morgan fingerprint fragments from the top SHAP features were present on this molecule "
                    "(contributions come primarily from physicochemical descriptors or absent motifs)."
                )

            if unmapped_bits:
                absent_summary = ", ".join(
                    f"Bit {b['bit_id']} (SHAP {b['shap_value']:+.4f})" for b in unmapped_bits[:3]
                )
                st.caption(
                    f"Absent / unmapped Morgan motifs among top SHAP contributors: {absent_summary} — "
                    "not present in this molecule (value = 0), so no atoms can be highlighted."
                )

    # Expandable detailed table
    with st.expander("View Full SHAP Feature Attribution Table"):
        exp_table = explanation.get("explanation_table")
        if exp_table is not None and not exp_table.empty:
            st.dataframe(exp_table, use_container_width=True, hide_index=True)
