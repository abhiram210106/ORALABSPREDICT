"""
test_substructure.py
--------------------
Unit and integration tests for RDKit Morgan bit-to-substructure mapping,
highlighted SVG generation, SHAP substructure explanations (HIA & HOB),
invalid SMILES / unmapped bit handling, and simplified Streamlit page rendering.
"""

from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from src.fingerprints import get_morgan_bit_info, map_morgan_bit_to_substructure
from src.visualization import highlight_substructures_svg, draw_morgan_bit_svg
from src.explainability import explain_prediction, explain_morgan_substructures
from src.predictor import OralAbsPredictor


@pytest.fixture(scope="module")
def predictor():
    """Loads serialized HIA and HOB predictors once for substructure tests."""
    return OralAbsPredictor(models_dir="models")


def test_map_morgan_bit_to_substructure_present():
    """Active Morgan bit maps to exact atoms, bonds, fragment SMILES, and motif description."""
    smi = "CC(=O)Nc1ccc(O)cc1"  # Paracetamol
    fp, bit_info = get_morgan_bit_info(smi, radius=2, n_bits=512)
    assert fp[245] == 1

    mapping = map_morgan_bit_to_substructure(smi, bit_id=245, bit_info=bit_info)
    assert mapping["mapped"] is True
    assert mapping["bit_id"] == 245
    assert mapping["fragment_smiles"] == "CC(N)=O"
    assert len(mapping["atoms"]) > 1
    assert len(mapping["bonds"]) > 0
    assert "CC(N)=O" in mapping["description"]


def test_map_morgan_bit_radius_zero():
    """Radius-0 single-atom environments map cleanly without failing on empty bond lists."""
    smi = "CC(=O)Nc1ccc(O)cc1"
    _, bit_info = get_morgan_bit_info(smi, radius=2, n_bits=512)
    rad0_bits = [bit for bit, envs in bit_info.items() if any(rad == 0 for _, rad in envs)]
    assert len(rad0_bits) > 0

    mapping = map_morgan_bit_to_substructure(smi, bit_id=rad0_bits[0], bit_info=bit_info)
    assert mapping["mapped"] is True
    assert len(mapping["atoms"]) >= 1
    assert mapping["fragment_smiles"] is not None


def test_map_morgan_bit_absent_and_invalid():
    """Absent bits, out-of-range bits, and invalid SMILES fail gracefully with mapped=False."""
    smi = "CCO"
    fp, bit_info = get_morgan_bit_info(smi, radius=2, n_bits=512)
    absent_bit = int(np.where(fp == 0)[0][0])

    absent = map_morgan_bit_to_substructure(smi, bit_id=absent_bit, bit_info=bit_info)
    assert absent["mapped"] is False
    assert absent["atoms"] == []
    assert absent["bonds"] == []
    assert absent["reason"]

    out_of_range = map_morgan_bit_to_substructure(smi, bit_id=999, bit_info=bit_info)
    assert out_of_range["mapped"] is False

    invalid_smi = map_morgan_bit_to_substructure("NotAChemical!!@@", bit_id=10)
    assert invalid_smi["mapped"] is False
    assert "Invalid" in invalid_smi["reason"]

    empty_smi = map_morgan_bit_to_substructure("", bit_id=10)
    assert empty_smi["mapped"] is False


def test_hia_and_hob_substructure_explanations(predictor):
    """Both HIA and HOB SHAP explanations map important Morgan bits onto the molecule."""
    smi = "CC(=O)Nc1ccc(O)cc1"  # Paracetamol
    res = predictor.predict_all(smi)
    assert res["success"] is True

    for endpoint_key, model, feat_names in [
        ("hia", predictor.hia_model, predictor.hia_features),
        ("hob", predictor.hob_model, predictor.hob_features),
    ]:
        pred_res = res[endpoint_key]
        exp = explain_prediction(
            model=model,
            feature_names=feat_names,
            feature_vector=pred_res["feature_vector"],
            top_n=8,
            smiles=res["canonical_smiles"],
        )

        sub_info = exp["substructures"]
        assert sub_info is not None
        assert sub_info["valid"] is True
        assert len(sub_info["mapped_substructures"]) > 0
        assert exp["highlighted_svg"] is not None
        assert "<svg" in exp["highlighted_svg"]
        assert "<ellipse" in exp["highlighted_svg"]

        first_frag = sub_info["mapped_substructures"][0]
        assert first_frag["mapped"] is True
        assert first_frag["fragment_smiles"]
        assert len(first_frag["atoms"]) >= 1
        assert "<svg" in (first_frag["highlighted_molecule_svg"] or "")
        assert "<ellipse" in (first_frag["highlighted_molecule_svg"] or "")
        assert first_frag["fragment_smiles"] in first_frag["explanation"]


def test_explain_morgan_substructures_invalid_smiles():
    """Invalid SMILES handling in explain_morgan_substructures and highlight_substructures_svg."""
    res = explain_morgan_substructures(
        smiles="InvalidChem@@@",
        feature_names=["Morgan_Bit_245"],
        feature_vector=np.array([1.0], dtype=np.float32),
        shap_values=np.array([-0.3], dtype=float),
    )
    assert res["valid"] is False
    assert res["mapped_substructures"] == []
    assert res["highlighted_svg"] is None
    assert res["error"]

    assert highlight_substructures_svg("InvalidChem@@@", []) is None


def test_draw_morgan_bit_svg_handles_unmapped():
    """draw_morgan_bit_svg returns None safely for unmapped bits."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles("CCO")
    _, bit_info = get_morgan_bit_info(mol)
    assert draw_morgan_bit_svg(mol, bit_id=99999, bit_info=bit_info) is None


def test_app_pages_render_without_errors():
    """All five active Streamlit pages render cleanly without Home legacy page or Confidence line."""
    import app.app as main_app
    import app.components.theme as th
    import app.views.overview as ov_v
    import app.views.prediction as pred_v
    import app.views.performance as perf_v
    import app.views.explainability as exp_v
    import app.views.about as about_v
    import app.components.metric_cards as mc
    import app.components.molecular_viewer as mv
    import app.components.descriptor_table as dt
    import app.components.shap_plots as sp

    mock_st = MagicMock()
    mock_st.sidebar = MagicMock()
    mock_st.columns = lambda n, **kw: [MagicMock() for _ in (range(n) if isinstance(n, int) else n)]
    mock_st.tabs = lambda names: [MagicMock() for _ in names]
    mock_st.expander = lambda *a, **kw: MagicMock()
    mock_st.spinner = lambda *a, **kw: MagicMock()
    mock_st.form = lambda *a, **kw: MagicMock()
    mock_st.button.return_value = False
    mock_st.form_submit_button.return_value = True

    html_outputs = []
    mock_st.html = lambda h: html_outputs.append(h)

    predictor = OralAbsPredictor(models_dir="models")

    with (
        patch.object(th, "st", mock_st),
        patch.object(ov_v, "st", mock_st),
        patch.object(pred_v, "st", mock_st),
        patch.object(perf_v, "st", mock_st),
        patch.object(exp_v, "st", mock_st),
        patch.object(about_v, "st", mock_st),
        patch.object(mc, "st", mock_st),
        patch.object(mv, "st", mock_st),
        patch.object(mv, "components", MagicMock()),
        patch.object(dt, "st", mock_st),
        patch.object(sp, "st", mock_st),
    ):
        # 1. Overview
        mock_st.segmented_control.return_value = "Paracetamol"
        ov_v.render_overview_page()

        # 2. Predict (valid and invalid SMILES, both HIA and HOB tabs)
        mock_st.segmented_control.return_value = "Human Intestinal Absorption (HIA)"
        mock_st.text_input.return_value = "CC(=O)Nc1ccc(O)cc1"
        sp.st.selectbox.return_value = 0
        pred_v.render_prediction_page(predictor)

        mock_st.text_input.return_value = "InvalidSMILES!!!"
        pred_v.render_prediction_page(predictor)

        # 3. Model Performance (HIA & HOB)
        for ep in ["Human Intestinal Absorption (HIA)", "Human Oral Bioavailability (HOB)"]:
            mock_st.segmented_control.return_value = ep
            mock_st.radio.return_value = ep
            perf_v.render_performance_page()

        # 4. Explainable AI (HIA & HOB)
        for ep in ["Human Intestinal Absorption (HIA)", "Human Oral Bioavailability (HOB)"]:
            mock_st.segmented_control.return_value = ep
            mock_st.radio.return_value = ep
            exp_v.render_explainability_page()

        # 5. About & Methodology
        about_v.render_about_page()

    assert not any("Confidence:" in h for h in html_outputs)
    assert any("Threshold:" in h for h in html_outputs)
    assert not hasattr(main_app, "render_home_page")
