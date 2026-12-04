"""
overview.py
-----------
Landing (Overview) page for OralAbsPredict combining a concise editorial
introduction, metadata-backed dataset/model summary strip, interactive
3D conformer viewer, sample-molecule quick launch, and a four-step pipeline bar.
"""

from typing import Dict, Any, Optional
import json
import os
import streamlit as st

try:
    from app.components.theme import PALETTE, render_html_block
    from app.components.molecular_viewer import render_overview_3d_viewer
except (ModuleNotFoundError, ImportError):
    from components.theme import PALETTE, render_html_block
    from components.molecular_viewer import render_overview_3d_viewer


OVERVIEW_SAMPLES = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O", "Try aspirin"),
    ("Paracetamol", "CC(=O)Nc1ccc(O)cc1", "Try paracetamol"),
    ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "Try caffeine"),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "Try ibuprofen"),
]


@st.cache_data(show_spinner=False)
def _load_json_cached(filepath: str) -> Optional[Dict[str, Any]]:
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _switch_to_page(page_key: str) -> None:
    pages = st.session_state.get("_oap_pages") if hasattr(st, "session_state") else None
    if isinstance(pages, dict) and page_key in pages and hasattr(st, "switch_page"):
        st.switch_page(pages[page_key])


def render_overview_page() -> None:
    """Renders the Overview landing page."""
    hia_meta = _load_json_cached("models/metadata/hia_metadata.json") or {}
    hob_meta = _load_json_cached("models/metadata/hob_metadata.json") or {}

    feature_count = hia_meta.get("feature_count") or hob_meta.get("feature_count") or 0
    models_compared = len(hia_meta.get("validation_comparison", [])) or len(
        hob_meta.get("validation_comparison", [])
    )
    hia_total = hia_meta.get("dataset_size", 0)
    hob_total = hob_meta.get("dataset_size", 0)

    col_left, col_right = st.columns([1.15, 0.85], gap="large")

    with col_left:
        render_html_block(
            '<h1 style="margin-top: 0;">Predicting oral absorption from molecular structure</h1>'
        )
        st.markdown(
            "OralAbsPredict predicts Human Intestinal Absorption (HIA) and Human Oral Bioavailability "
            "(HOB) directly from SMILES strings using CatBoost classifiers trained on molecular descriptors "
            "and circular fingerprints. For each query compound, it attributes predictions to physicochemical "
            "properties and RDKit-mapped Morgan substructures via SHAP."
        )

        btn_c1, btn_c2 = st.columns([1, 1])
        with btn_c1:
            if st.button("Predict a molecule", type="primary", use_container_width=True):
                _switch_to_page("predict")
        with btn_c2:
            if st.button("See model results", type="secondary", use_container_width=True):
                _switch_to_page("performance")

        render_html_block(
            '<div class="oap-label" style="margin: 18px 0 8px 0;">Sample Molecules</div>'
        )
        sample_cols = st.columns(4)
        for col, (name, smi, btn_label) in zip(sample_cols, OVERVIEW_SAMPLES):
            with col:
                if st.button(btn_label, key=f"overview_sample_{name}", use_container_width=True):
                    if hasattr(st, "session_state"):
                        st.session_state["predict_smiles_input"] = smi
                        st.session_state["smiles_form_input"] = smi
                        st.session_state["auto_predict"] = True
                    _switch_to_page("predict")

        strip_html = (
            '<div class="oap-stat-strip">'
            '<div class="oap-stat-cell">'
            '<div class="oap-label">Features</div>'
            f'<div class="oap-stat-val">{feature_count}</div>'
            '</div>'
            '<div class="oap-stat-cell">'
            '<div class="oap-label">Models</div>'
            f'<div class="oap-stat-val">{models_compared}</div>'
            '</div>'
            '<div class="oap-stat-cell">'
            '<div class="oap-label">HIA Compounds</div>'
            f'<div class="oap-stat-val">{hia_total}</div>'
            '</div>'
            '<div class="oap-stat-cell">'
            '<div class="oap-label">HOB Compounds</div>'
            f'<div class="oap-stat-val">{hob_total}</div>'
            '</div>'
            '</div>'
        )
        render_html_block(strip_html)

    with col_right:
        render_html_block('<div class="oap-label" style="margin-bottom: 6px;">3D Conformer Preview</div>')
        sample_names = [s[0] for s in OVERVIEW_SAMPLES]
        sample_map = {s[0]: s[1] for s in OVERVIEW_SAMPLES}

        if hasattr(st, "segmented_control"):
            try:
                chosen_name = st.segmented_control(
                    "Sample structure",
                    options=sample_names,
                    default="Paracetamol",
                    key="overview_3d_selector",
                    label_visibility="collapsed",
                    width="stretch",
                    wrap=True,
                )
            except TypeError:
                chosen_name = st.segmented_control(
                    "Sample structure",
                    options=sample_names,
                    default="Paracetamol",
                    key="overview_3d_selector",
                    label_visibility="collapsed",
                    width="stretch",
                )
            if not chosen_name:
                chosen_name = "Paracetamol"
        else:
            chosen_name = st.selectbox(
                "Sample structure",
                options=sample_names,
                index=1,
                key="overview_3d_selector_sb",
                label_visibility="collapsed",
            )

        selected_smiles = sample_map.get(chosen_name, OVERVIEW_SAMPLES[1][1])
        render_overview_3d_viewer(selected_smiles, height=420)

    render_html_block(
        '<div style="margin-top: 24px;">'
        '<div class="oap-label" style="margin-bottom: 4px;">How It Works</div>'
        '<div class="oap-steps-row">'
        '<div class="oap-step-item">'
        '<div class="oap-step-num">01</div>'
        '<div class="oap-step-title">Structure</div>'
        '<p class="oap-step-desc">SMILES strings are validated, stripped of salts, and canonicalized with RDKit.</p>'
        '</div>'
        '<div class="oap-step-item">'
        '<div class="oap-step-num">02</div>'
        '<div class="oap-step-title">Descriptors</div>'
        f'<p class="oap-step-desc">Computes {feature_count} features: RDKit physicochemical rules, Mordred indices, and ECFP4 bits.</p>'
        '</div>'
        '<div class="oap-step-item">'
        '<div class="oap-step-num">03</div>'
        '<div class="oap-step-title">Model</div>'
        '<p class="oap-step-desc">Trained CatBoost classifiers return High/Low HIA and HOB probabilities.</p>'
        '</div>'
        '<div class="oap-step-item">'
        '<div class="oap-step-num">04</div>'
        '<div class="oap-step-title">Explanation</div>'
        '<p class="oap-step-desc">TreeExplainer SHAP attributes features and maps active bits onto molecule atoms.</p>'
        '</div>'
        '</div>'
        '</div>'
    )
