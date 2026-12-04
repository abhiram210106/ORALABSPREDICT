"""
about.py
--------
About & Methodology page for OralAbsPredict rendered as a clean scientific
document layout reading dataset counts and test metrics from models/metadata/*.json.
"""

from typing import Any, Dict, Optional
import json
import os
import streamlit as st

try:
    from app.components.theme import PALETTE, render_html_block, render_scientific_table
except (ModuleNotFoundError, ImportError):
    from components.theme import PALETTE, render_html_block, render_scientific_table


@st.cache_data(show_spinner=False)
def _load_meta(filepath: str) -> Dict[str, Any]:
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def render_about_page() -> None:
    """Renders the About & Methodology scientific document page."""
    hia_meta = _load_meta("models/metadata/hia_metadata.json")
    hob_meta = _load_meta("models/metadata/hob_metadata.json")

    hia_n = int(hia_meta.get("dataset_size", 578))
    hia_dist = hia_meta.get("class_distribution_raw", {"0": 78, "1": 500})
    hia_test = hia_meta.get("test_metrics", {})
    hia_test_n = int(hia_meta.get("test_samples", 116))
    hia_model = str(hia_meta.get("model_name", "CatBoost"))

    hob_n = int(hob_meta.get("dataset_size", 640))
    hob_dist = hob_meta.get("class_distribution_raw", {"0": 148, "1": 492})
    hob_test = hob_meta.get("test_metrics", {})
    hob_test_n = int(hob_meta.get("test_samples", 128))
    hob_model = str(hob_meta.get("model_name", "CatBoost"))
    hob_cm = hob_test.get("confusion_matrix") or [[8, 22], [11, 87]]
    hob_tn, hob_fp = int(hob_cm[0][0]), int(hob_cm[0][1])
    hob_test_high = int(hob_cm[1][0] + hob_cm[1][1])
    hob_test_base = (hob_test_high / hob_test_n * 100.0) if hob_test_n else 76.56

    feature_count = int(hia_meta.get("feature_count") or hob_meta.get("feature_count") or 706)
    val_models = [r.get("Model") for r in hia_meta.get("validation_comparison", []) if r.get("Model")]

    st.markdown("## About & Methodology")
    st.markdown(
        "**OralAbsPredict** predicts Human Intestinal Absorption (HIA) and Human Oral Bioavailability "
        "(HOB) directly from SMILES strings for early-stage in silico screening. Combining 18 RDKit "
        "2D physicochemical descriptors, 176 Mordred topological indices, and 512-bit Morgan circular "
        "fingerprints with CatBoost classifiers and TreeExplainer SHAP attribution, it pairs oral "
        "absorption predictions with fragment-level substructure explanations across five pages "
        "(Overview, Predict, Model Performance, Explainable AI, and About & Methodology)."
    )

    st.markdown("### Problem Statement")
    render_html_block(
        '<div class="oap-note">'
        'Poor oral absorption is a primary cause of candidate attrition in drug discovery, while '
        'experimental HIA and HOB assays remain slow and costly. OralAbsPredict addresses small '
        'datasets, class imbalance, and model opacity by benchmarking six imbalance-aware classifiers '
        'on 706 descriptors, ranking models on Balanced Accuracy and F1-Score, and explaining outputs '
        'with global mean |SHAP|, local SHAP, and RDKit substructure mapping.'
        '</div>'
    )

    # Horizontal 4-step HTML/CSS pipeline diagram
    st.markdown("### Pipeline Architecture")
    render_html_block(
        '<div class="oap-steps-row">'
        '<div class="oap-step-item">'
        '<div class="oap-step-num">STEP 01</div>'
        '<div class="oap-step-title">Structure Hygiene</div>'
        '<p class="oap-step-desc">RDKit SMILES validation, salt stripping, canonicalization, and conflict deduplication.</p>'
        '</div>'
        '<div class="oap-step-item">'
        '<div class="oap-step-num">STEP 02</div>'
        '<div class="oap-step-title">Feature Matrix</div>'
        f'<p class="oap-step-desc">{feature_count} features: 18 RDKit, 176 Mordred 2D indices, and 512-bit ECFP4 vectors.</p>'
        '</div>'
        '<div class="oap-step-item">'
        '<div class="oap-step-num">STEP 03</div>'
        '<div class="oap-step-title">CatBoost Classifiers</div>'
        f'<p class="oap-step-desc">Stratified train/val/test split; {hia_model} (HIA) and {hob_model} (HOB) retrained on train+val.</p>'
        '</div>'
        '<div class="oap-step-item">'
        '<div class="oap-step-num">STEP 04</div>'
        '<div class="oap-step-title">SHAP &amp; Substructures</div>'
        '<p class="oap-step-desc">TreeExplainer attribution, precomputed global mean |SHAP|, and RDKit bit-to-atom highlights.</p>'
        '</div>'
        '</div>'
    )

    st.markdown("### Benchmark Datasets")
    dataset_rows = [
        {
            "dataset": "HIA (Hou et al.)",
            "source": "TDC HIA_Hou",
            "total": str(hia_n),
            "low": str(hia_dist.get("0", 78)),
            "high": str(hia_dist.get("1", 500)),
            "definition": "Absorption >= 30% = High",
        },
        {
            "dataset": "HOB (Ma et al.)",
            "source": "TDC Bioavailability_Ma",
            "total": str(hob_n),
            "low": str(hob_dist.get("0", 148)),
            "high": str(hob_dist.get("1", 492)),
            "definition": "Bioavailability F >= 30% = High",
        },
    ]
    dataset_cols = [
        {"key": "dataset", "label": "Dataset", "width": "22%", "align": "left", "fmt": "text"},
        {"key": "source", "label": "Source", "width": "24%", "align": "left", "fmt": "text"},
        {"key": "total", "label": "Total", "width": "10%", "align": "right", "fmt": "num_text"},
        {"key": "low", "label": "Low (0)", "width": "11%", "align": "right", "fmt": "num_text"},
        {"key": "high", "label": "High (1)", "width": "11%", "align": "right", "fmt": "num_text"},
        {"key": "definition", "label": "Target Label", "width": "22%", "align": "left", "fmt": "text"},
    ]
    render_scientific_table(dataset_rows, dataset_cols)
    st.caption(
        "Auxiliary file data/raw/caco2_wang.csv is stored in the repository for reference and is not used by the HIA or HOB models."
    )

    st.markdown("### Candidate Models & Untouched Test Results")
    models_text = ", ".join(val_models) if val_models else (
        "Logistic Regression, Random Forest, Balanced Random Forest, Support Vector Machine, LightGBM, CatBoost"
    )
    st.markdown(f"Six benchmark algorithms evaluated on stratified validation splits: **{models_text}**.")

    test_summary_rows = [
        {
            "endpoint": f"HIA (N={hia_test_n})",
            "model": hia_model,
            "acc": hia_test.get("accuracy", 0.0) * 100.0,
            "bal_acc": hia_test.get("balanced_accuracy", 0.0) * 100.0,
            "f1": hia_test.get("f1", 0.0),
            "roc_auc": hia_test.get("roc_auc", 0.0),
            "pr_auc": hia_test.get("pr_auc", 0.0),
        },
        {
            "endpoint": f"HOB (N={hob_test_n})",
            "model": hob_model,
            "acc": hob_test.get("accuracy", 0.0) * 100.0,
            "bal_acc": hob_test.get("balanced_accuracy", 0.0) * 100.0,
            "f1": hob_test.get("f1", 0.0),
            "roc_auc": hob_test.get("roc_auc", 0.0),
            "pr_auc": hob_test.get("pr_auc", 0.0),
        },
    ]
    summary_cols = [
        {"key": "endpoint", "label": "Endpoint", "width": "22%", "align": "left", "fmt": "text"},
        {"key": "model", "label": "Selected Model", "width": "18%", "align": "left", "fmt": "text"},
        {"key": "acc", "label": "Test Acc.", "width": "12%", "align": "right", "fmt": "pct2"},
        {"key": "bal_acc", "label": "Bal. Acc.", "width": "12%", "align": "right", "fmt": "pct2"},
        {"key": "f1", "label": "F1-Score", "width": "12%", "align": "right", "fmt": "score4"},
        {"key": "roc_auc", "label": "ROC-AUC", "width": "12%", "align": "right", "fmt": "score4"},
        {"key": "pr_auc", "label": "PR-AUC", "width": "12%", "align": "right", "fmt": "score4"},
    ]
    render_scientific_table(test_summary_rows, summary_cols)

    st.markdown("---")
    st.markdown("### Honest Limitations")
    st.markdown(
        f"- **Weak HOB Generalization vs Majority Baseline**: On the untouched HOB test split (N={hob_test_n}), "
        f"CatBoost achieves **{hob_test.get('balanced_accuracy', 0.0) * 100:.2f}%** Balanced Accuracy "
        f"(ROC-AUC **{hob_test.get('roc_auc', 0.0):.4f}**), rejecting only **{hob_tn} of {hob_tn + hob_fp}** "
        f"Low-bioavailability compounds. Its raw test accuracy (**{hob_test.get('accuracy', 0.0) * 100:.2f}%**) falls "
        f"below the test majority-class baseline (**{hob_test_base:.2f}%**, {hob_test_high}/{hob_test_n} High).\n"
        "- **Folded 512-bit Fingerprints**: Morgan fingerprints are folded to 512 bits, so an active bit index can map to more than one chemical fragment (indicated in the Predict Substructures table).\n"
        "- **Small Clinical Dataset Scale**: Public human oral pharmacokinetic datasets contain only hundreds of compounds.\n"
        "- **In Vivo Metabolic & Transporter Complexity**: First-pass gut-wall and hepatic CYP3A4 metabolism as well as active efflux/uptake transporters (P-gp, OATP, PEPT1) are not directly encoded in 2D molecular graphs."
    )

    st.markdown("---")
    st.markdown("### Scientific References")
    st.markdown(
        "1. Hou, T. J., Wang, J. M., Shen, J. Y., Zhang, W., & Xu, X. J. (2007). ADME evaluation in drug discovery. 4. Prediction of oral absorption in humans based on molecular properties. *Journal of Chemical Information and Modeling*, 47(2), 460-463.\n"
        "2. Ma, C. Y., et al. (2008). Prediction models of human plasma protein binding rate and oral bioavailability based on support vector machines. *Journal of Chemical Information and Modeling*.\n"
        "3. Lipinski, C. A., Lombardo, F., Dominy, B. W., & Feeney, P. J. (2001). Experimental and computational approaches to estimate solubility and permeability. *Advanced Drug Delivery Reviews*, 46(1-3), 3-26.\n"
        "4. Veber, D. F., et al. (2002). Molecular properties that influence the oral bioavailability of drug candidates. *Journal of Medicinal Chemistry*, 45(12), 2615-2623.\n"
        "5. Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *NeurIPS*, 30.\n"
        "6. Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with categorical features. *NeurIPS*, 31."
    )

    render_html_block(
        '<div class="oap-note" style="margin-top: 20px;">'
        '<span class="oap-note-title">Non-Clinical Research Disclaimer:</span>'
        'OralAbsPredict is developed solely for computational screening, cheminformatics research, and academic demonstration. '
        'Predictions do not establish clinical pharmacokinetics or therapeutic safety and must not guide medical decisions.'
        '</div>'
    )
