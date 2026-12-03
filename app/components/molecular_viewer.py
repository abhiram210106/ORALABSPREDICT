"""
molecular_viewer.py
-------------------
Streamlit component for rendering 2D SVG molecular diagrams for OralAbsPredict.
"""

from typing import Dict, Any
import streamlit as st
import streamlit.components.v1 as components


def render_molecular_viewer(result: Dict[str, Any]):
    """
    Renders 2D molecular structure depiction and basic identifiers in Streamlit.
    """
    st.markdown("### Molecular Structure")

    svg_content = result.get("svg_2d")
    if svg_content:
        # Wrap SVG inside a styled card
        html_2d = f"""
        <style>
            html, body {{ margin: 0; padding: 0; background: transparent; }}
            svg {{ max-width: 100%; height: auto; display: block; border-radius: 8px; }}
        </style>
        <div style="
            background: #0f172a;
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 16px;
            display: flex;
            justify-content: center;
            align-items: center;
            box-shadow: inset 0 2px 4px 0 rgba(0, 0, 0, 0.4);
        ">
            <div style="width: 100%; max-width: 420px; height: auto;">
                {svg_content}
            </div>
        </div>
        """
        components.html(html_2d, height=360)
    else:
        st.warning("2D depiction could not be generated.")

    # Basic structural identifiers
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**Molecular Formula:** `{result.get('molecular_formula', 'N/A')}`")
    with col_b:
        can_smi = result.get("canonical_smiles", "")
        truncated_smi = can_smi[:35] + "..." if len(can_smi) > 35 else can_smi
        st.markdown(f"**Canonical SMILES:** `{truncated_smi}`")
