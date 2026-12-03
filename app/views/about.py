"""
about.py
--------
About Project, Methodology, Scientific References, and Disclaimer page for OralAbsPredict.
"""

import textwrap
import streamlit as st


def render_about_page():
    st.markdown("## About OralAbsPredict")
    st.markdown(
        "**OralAbsPredict** is a data-driven AI cheminformatics framework designed to predict "
        "**Human Intestinal Absorption (HIA)** and **Human Oral Bioavailability (HOB)** directly from "
        "molecular SMILES strings for early-stage *in silico* screening. Poor oral absorption is one of the "
        "primary reasons for drug candidate attrition during preclinical drug discovery. By combining RDKit 2D "
        "physicochemical descriptors, Mordred topological indices, and Morgan circular fingerprints with CatBoost "
        "classification models and SHAP explainable AI, OralAbsPredict provides rapid ADME classification alongside transparent feature attribution across its four interactive Streamlit pages."
    )

    st.markdown("""
### System Architecture & Pipeline
```
Chemical Structure (SMILES)
           │
           ▼
Molecular Validation & Sanitization (RDKit)
           │
           ▼
Feature Engineering (706 Dimensions)
┌──────────────────────────────────────────────┐
│ • 18 RDKit Physicochemical Descriptors       │
│ • 176 Mordred 2D Graph/Topological Indices   │
│ • 512-bit Morgan Circular Fingerprints (ECFP4)│
└──────────────────────┬───────────────────────┘
                       │
                       ▼
      Stratified Train / Val / Test Split
                       │
┌──────────────────────┴───────────────────────┐
▼                                              ▼
HIA Classification Pipeline                   HOB Classification Pipeline
(Hou et al. Benchmark, N=578)                 (Ma et al. Benchmark, N=640)
• CatBoost (Selected Winner)                  • CatBoost (Selected Winner)
• Test Acc: 93.97%, Bal Acc: 91.25%           • Test Acc: 74.22%, Bal Acc: 57.72%
└──────────────────────┬───────────────────────┘
                       │
                       ▼
Dual HIA & HOB Prediction
                       │
┌──────────────────────┴───────────────────────┐
▼                                              ▼
SHAP Explainability Engine             2D Molecular Visualization
• TreeExplainer SHAP Attribution       • RDKit 2D SVG Depiction
• RDKit Substructure Highlighting      • Lipinski & Veber Drug-Likeness Rules
└──────────────────────┬───────────────────────┘
                       │
                       ▼
  4-Page Streamlit App (app/views/)
  • prediction.py · performance.py
  • explainability.py · about.py
```
    """)

    st.markdown("---")

    # Methodology Section
    st.markdown("""
### Methodology Overview
1. **Data Curation & Quality Control**:
   - Benchmark datasets from Therapeutics Data Commons (TDC) — **Hou et al.** (`HIA_Hou`, N=578) and **Ma et al.** (`Bioavailability_Ma`, N=640) — were processed using RDKit for SMILES sanitization, stereochemical standardization, and deduplication with conflicting target resolution.
   - An auxiliary Caco-2 permeability dataset (`data/raw/caco2_wang.csv`) is stored in the repository for reference only and is **not** used by the HIA or HOB models.
2. **High-Dimensional Feature Engineering**:
   - Combines classical physicochemical parameters (Lipinski descriptors, Veber parameters) with 2D graph indices (Mordred) and Morgan circular fingerprints (radius=2, 512 bits) to capture both global solubility/permeability properties and local functional groups.
3. **Imbalance-Aware Model Benchmarking**:
   - Evaluated six diverse algorithms: **Logistic Regression**, **Random Forest**, **Balanced Random Forest**, **Support Vector Machine**, **LightGBM**, and **CatBoost**.
   - Selected final **CatBoost** models for both HIA and HOB based on **Balanced Accuracy**, **F1-Score**, and **ROC-AUC** to prevent majority-class bias.
4. **Explainability & Substructure Attribution**:
   - Implemented SHAP (`TreeExplainer` for both the HIA and HOB CatBoost models) for local compound attribution and precomputed full-dataset global importance as **mean `|SHAP|`** (`n=578` HIA, `n=640` HOB).
   - Mapped SHAP-ranked active Morgan circular fingerprint bits via RDKit to exact atoms, bonds, fragment SMILES, and color-coded 2D substructure highlights directly on the input molecule. Because 512-bit Morgan fingerprints are folded (modulo 512), a single bit can map to more than one fragment occurrence.
5. **Streamlined Four-Page Interface (`app/views/`)**:
   - Active views are `prediction.py` (default landing page), `performance.py`, `explainability.py`, and `about.py`, with 2D RDKit rendering and four oral drug-likeness cards (no separate Home page, no 3D conformer viewer, and no heuristic prediction-card confidence percentage line).
    """)

    st.markdown("---")

    # Scientific References
    st.markdown("""
### Key Scientific Literature References
1. **Hou, T. J., Wang, J. M., Shen, J. Y., Zhang, W., & Xu, X. J. (2007)**. *ADME evaluation in drug discovery. 4. Prediction of oral absorption in humans based on molecular properties*. Journal of Chemical Information and Modeling, 47(2), 460-463.
2. **Ma, C. Y., et al. (2008 / 2020)**. *Evaluation of machine learning methods for predicting human oral bioavailability*. Journal of Chemical Information and Modeling.
3. **Lipinski, C. A., Lombardo, F., Dominy, B. W., & Feeney, P. J. (2001)**. *Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings*. Advanced Drug Delivery Reviews, 46(1-3), 3-26.
4. **Veber, D. F., et al. (2002)**. *Molecular properties that influence the oral bioavailability of drug candidates*. Journal of Medicinal Chemistry, 45(12), 2615-2623.
5. **Lundberg, S. M., & Lee, S. I. (2017)**. *A unified approach to interpreting model predictions*. Advances in Neural Information Processing Systems (NeurIPS), 30.
6. **Prokhorenkova, L., et al. (2018)**. *CatBoost: unbiased boosting with categorical features*. Advances in Neural Information Processing Systems (NeurIPS), 31.
    """)

    st.markdown("---")

    # Limitations & Future Scope
    col_lim, col_scope = st.columns(2)

    with col_lim:
        st.markdown("""
#### Limitations
- **HOB Generalization & Majority-Class Baseline**: On the untouched HOB test set (`N=128`), CatBoost achieves **57.72% Balanced Accuracy** (`ROC-AUC: 0.7425`), and its raw accuracy (**74.22%**) sits below the test majority-class baseline (**76.56%**, 98/128 High; ~76.9% across all 640 compounds), reflecting limited minority-class discrimination (`8/30` Low-class compounds correctly identified).
- **Folded Fingerprint Bit Collisions**: 512-bit Morgan circular fingerprints hash and fold substructures modulo 512, so a single active bit can occasionally correspond to multiple chemical fragments in the same molecule.
- **Dataset Size**: Public clinical oral bioavailability datasets are constrained to hundreds of molecules due to the cost of human pharmacokinetic trials.
- **Metabolic Complexity**: First-pass hepatic extraction involves complex polymorphic CYP450 enzyme kinetics and biliary excretion that purely 2D structural models cannot fully capture.
- **Carrier-Mediated Transport**: Active uptake transporters (PEPT1, OATP) and efflux pumps (P-gp, BCRP) can cause deviations from passive diffusion predictions.
        """)

    with col_scope:
        st.markdown("""
#### Future Scope
- **Graph Neural Networks (GNNs)**: Integrating directed message passing neural networks (D-MPNN / Chemprop) for end-to-end representation learning.
- **Conformal Prediction**: Implementing valid confidence intervals to guarantee calibration at fixed significance levels.
- **Multi-task ADMET Learning**: Co-training HIA, HOB, plasma protein binding, and clearance simultaneously to leverage shared ADME representations.
        """)

    st.markdown("---")

    # Non-Clinical Disclaimer
    disclaimer_html = (
        '<div style="background: rgba(234, 179, 8, 0.08); border: 1px solid rgba(234, 179, 8, 0.3); '
        'border-left: 4px solid #eab308; border-radius: 12px; padding: 16px 20px;">'
        '<strong style="color: #fde047;">Non-Clinical Research Disclaimer:</strong><br>'
        'OralAbsPredict is developed exclusively for computational screening, cheminformatics education, and academic research. '
        'Predictions generated by this tool do not guarantee pharmacokinetic behavior in vivo and must never be utilized as clinical or prescribing advice.'
        '</div>'
    )
    if hasattr(st, "html"):
        st.html(disclaimer_html)
    else:
        st.markdown(disclaimer_html, unsafe_allow_html=True)
