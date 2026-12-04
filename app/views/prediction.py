"""
prediction.py
-------------
Molecular ADME Prediction page for OralAbsPredict.
Provides an Enter-submittable SMILES form, example chips, session-persisted
prediction results across tab/page switches, and Explanation, Substructures,
and Properties tabs.
"""

from collections.abc import MutableMapping
from typing import Any, Dict, Optional
import streamlit as st

from src.predictor import OralAbsPredictor

try:
    from app.components.theme import PALETTE, render_html_block
    from app.components.metric_cards import render_prediction_badge
    from app.components.molecular_viewer import render_molecular_viewer
    from app.components.descriptor_table import render_descriptor_table
    from app.components.shap_plots import (
        get_cached_explanation,
        render_local_shap_tab,
        render_substructures_tab,
    )
except (ModuleNotFoundError, ImportError):
    from components.theme import PALETTE, render_html_block
    from components.metric_cards import render_prediction_badge
    from components.molecular_viewer import render_molecular_viewer
    from components.descriptor_table import render_descriptor_table
    from components.shap_plots import (
        get_cached_explanation,
        render_local_shap_tab,
        render_substructures_tab,
    )


EXAMPLE_CHIPS = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Paracetamol", "CC(=O)Nc1ccc(O)cc1"),
    ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
    ("Ethanol", "CCO"),
    ("Metformin", "CN(C)C(=N)NC(=N)N"),
    ("Atorvastatin", "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CC[C@@H](O)C[C@@H](O)CC(=O)O"),
]

DEFAULT_SMILES = "CC(=O)Nc1ccc(O)cc1"


def _has_real_state() -> bool:
    """Distinguishes real Streamlit SessionStateProxy/dict from unittest MagicMock."""
    if not hasattr(st, "session_state"):
        return False
    ss = st.session_state
    return isinstance(ss, MutableMapping) or type(ss).__name__ == "SessionStateProxy"


def _endpoint_selector(label: str, key: str) -> str:
    options = ["Human Intestinal Absorption (HIA)", "Human Oral Bioavailability (HOB)"]
    if hasattr(st, "segmented_control"):
        choice = st.segmented_control(
            label,
            options=options,
            default=options[0],
            key=key,
        )
        return choice or options[0]
    return st.radio(label, options=options, horizontal=True, key=f"{key}_radio")


def _select_example_chip(chip_smiles: str) -> None:
    """Updates session state cleanly before widgets re-instantiate on chip click."""
    if _has_real_state():
        st.session_state["smiles_form_input"] = chip_smiles
        st.session_state["predict_smiles_input"] = chip_smiles
        st.session_state["auto_predict"] = True


def render_prediction_page(
    predictor: OralAbsPredictor,
    hia_explainer: Any = None,
    hob_explainer: Any = None,
) -> None:
    """Renders the Predict workflow with persistent results and tabbed XAI/properties."""
    st.markdown("## Molecular ADME Prediction")
    st.markdown(
        "Enter a SMILES string and press Enter (or click Predict ADME) to evaluate "
        "Human Intestinal Absorption and Human Oral Bioavailability."
    )

    real_state = _has_real_state()
    if real_state:
        if "smiles_form_input" not in st.session_state:
            st.session_state["smiles_form_input"] = st.session_state.get(
                "predict_smiles_input", DEFAULT_SMILES
            )

    with st.form("predict_smiles_form", border=False):
        col_in, col_btn = st.columns([4.2, 1.0], gap="small")
        with col_in:
            if real_state:
                user_smiles = st.text_input(
                    "Enter SMILES string",
                    key="smiles_form_input",
                    placeholder="e.g. CC(=O)Nc1ccc(O)cc1",
                    label_visibility="collapsed",
                )
            else:
                user_smiles = st.text_input(
                    "Enter SMILES string",
                    value=DEFAULT_SMILES,
                    placeholder="e.g. CC(=O)Nc1ccc(O)cc1",
                    label_visibility="collapsed",
                )
        with col_btn:
            submitted = st.form_submit_button(
                "Predict ADME",
                type="primary",
                use_container_width=True,
            )

    render_html_block('<div class="oap-label" style="margin: 6px 0 6px 0;">Examples</div>')
    for row_start in range(0, len(EXAMPLE_CHIPS), 4):
        row_items = EXAMPLE_CHIPS[row_start : row_start + 4]
        chip_cols = st.columns(4, gap="small")
        for col, (chip_name, chip_smiles) in zip(chip_cols, row_items):
            with col:
                st.button(
                    chip_name,
                    key=f"chip_{chip_name}",
                    on_click=_select_example_chip,
                    args=(chip_smiles,),
                    use_container_width=True,
                )

    st.markdown("---")

    auto_predict = bool(st.session_state.pop("auto_predict", False)) if real_state else False
    last_pred: Optional[Dict[str, Any]] = (
        st.session_state.get("last_prediction") if real_state else None
    )
    last_error: Optional[str] = (
        st.session_state.get("last_prediction_error") if real_state else None
    )

    should_run = bool(submitted or auto_predict or (last_pred is None and last_error is None))
    if should_run:
        candidate_smiles = str(
            st.session_state.get("predict_smiles_input")
            if auto_predict and real_state
            else user_smiles
        ).strip()

        if not candidate_smiles:
            err_msg = "Please enter a non-empty SMILES string (for example, CCO for ethanol)."
            if real_state:
                st.session_state["last_prediction"] = None
                st.session_state["last_prediction_error"] = err_msg
            st.error(err_msg)
            return

        with st.spinner("Validating molecular graph and computing ADME predictions..."):
            result = predictor.predict_all(candidate_smiles)

        if not result.get("success", False):
            err_msg = result.get(
                "error",
                "The provided SMILES string could not be parsed as a valid chemical structure.",
            )
            friendly = f"{err_msg} Verify ring closures, parentheses, and atom symbols (e.g., CCO)."
            if real_state:
                st.session_state["last_prediction"] = None
                st.session_state["last_prediction_error"] = friendly
            st.error(friendly)
            return

        if real_state:
            st.session_state["last_prediction"] = result
            st.session_state["last_prediction_error"] = None
            st.session_state["predict_smiles_input"] = candidate_smiles
        last_pred = result
        last_error = None

    if last_error:
        st.error(last_error)
        return

    if not last_pred:
        return

    # Result Block: only place cards are used
    st.markdown("### Predicted Endpoints")
    pred_col1, pred_col2 = st.columns(2, gap="medium")
    hia_res = last_pred.get("hia")
    hob_res = last_pred.get("hob")

    with pred_col1:
        if hia_res:
            render_prediction_badge(hia_res, "Human Intestinal Absorption (HIA)")
        else:
            st.warning("HIA model is unavailable.")

    with pred_col2:
        if hob_res:
            render_prediction_badge(hob_res, "Human Oral Bioavailability (HOB)")
        else:
            st.warning("HOB model is unavailable.")

    can_smiles = last_pred.get("canonical_smiles")
    tab_exp, tab_sub, tab_prop = st.tabs(["Explanation", "Substructures", "Properties"])

    with tab_exp:
        ep_exp = _endpoint_selector("Endpoint for local SHAP explanation", key="predict_exp_ep")
        if "Intestinal" in ep_exp and hia_res and predictor.hia_model is not None:
            exp_data = get_cached_explanation(
                model=predictor.hia_model,
                feature_names=predictor.hia_features,
                feature_vector=hia_res["feature_vector"],
                endpoint_name="Human Intestinal Absorption (HIA)",
                explainer=hia_explainer,
                smiles=can_smiles,
            )
            render_local_shap_tab(
                exp_data,
                "Human Intestinal Absorption (HIA)",
                feature_names=predictor.hia_features,
            )
        elif hob_res and predictor.hob_model is not None:
            exp_data = get_cached_explanation(
                model=predictor.hob_model,
                feature_names=predictor.hob_features,
                feature_vector=hob_res["feature_vector"],
                endpoint_name="Human Oral Bioavailability (HOB)",
                explainer=hob_explainer,
                smiles=can_smiles,
            )
            render_local_shap_tab(
                exp_data,
                "Human Oral Bioavailability (HOB)",
                feature_names=predictor.hob_features,
            )
        else:
            st.info("Selected model is unavailable for local SHAP attribution.")

    with tab_sub:
        ep_sub = _endpoint_selector("Endpoint for substructure mapping", key="predict_sub_ep")
        render_html_block(
            f'<div class="oap-label" style="margin: 4px 0 8px 0; color: {PALETTE["accent"]};">'
            f'Endpoint shown: {ep_sub}'
            '</div>'
        )
        if "Intestinal" in ep_sub and hia_res and predictor.hia_model is not None:
            exp_sub = get_cached_explanation(
                model=predictor.hia_model,
                feature_names=predictor.hia_features,
                feature_vector=hia_res["feature_vector"],
                endpoint_name="Human Intestinal Absorption (HIA)",
                explainer=hia_explainer,
                smiles=can_smiles,
            )
            render_substructures_tab(
                exp_sub,
                smiles=can_smiles,
                endpoint_name="Human Intestinal Absorption (HIA)",
            )
        elif hob_res and predictor.hob_model is not None:
            exp_sub = get_cached_explanation(
                model=predictor.hob_model,
                feature_names=predictor.hob_features,
                feature_vector=hob_res["feature_vector"],
                endpoint_name="Human Oral Bioavailability (HOB)",
                explainer=hob_explainer,
                smiles=can_smiles,
            )
            render_substructures_tab(
                exp_sub,
                smiles=can_smiles,
                endpoint_name="Human Oral Bioavailability (HOB)",
            )
        else:
            st.info("Selected model is unavailable for substructure attribution.")

    with tab_prop:
        col_props, col_mol = st.columns([1.1, 0.9], gap="large")
        with col_props:
            st.markdown("#### Physicochemical & Drug-Likeness Rules")
            render_descriptor_table(last_pred)
        with col_mol:
            st.markdown("#### 2D Chemical Structure")
            render_molecular_viewer(last_pred)
