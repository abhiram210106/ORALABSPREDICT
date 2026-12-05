# OralAbsPredict

> **OralAbsPredict: A Data-Driven Framework to Predict Human Intestinal Absorption (HIA) and Human Oral Bioavailability (HOB) from Chemical Structures**

[![Python 3.12+](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.44+-red.svg)](https://streamlit.io/)
[![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-orange.svg)](https://www.rdkit.org/)
[![CatBoost](https://img.shields.io/badge/Model-CatBoost-yellow.svg)](https://catboost.ai/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-purple.svg)](https://github.com/slundberg/shap)
[![Tests Passing](https://img.shields.io/badge/Tests-34%20Passed-brightgreen.svg)](tests/)

---

## 1. Overview

**OralAbsPredict** is an end-to-end machine learning and explainable AI framework for oral drug absorption prediction. Given a SMILES string, OralAbsPredict computes 706 molecular descriptors (RDKit 2D physicochemical properties, Mordred graph-theoretical indices, and 512-bit Morgan circular fingerprints), predicts **Human Intestinal Absorption (HIA)** and **Human Oral Bioavailability (HOB)** using **CatBoost** classifiers (displaying High/Low class probabilities and decision threshold), explains predictions using SHAP (`TreeExplainer`), and maps SHAP-ranked active Morgan fingerprint bits to exact chemical substructures highlighted directly on the 2D molecule across its five Streamlit pages (`Overview`, `Predict`, `Model Performance`, `Explainable AI (SHAP)`, and `About & Methodology`).

---

## 2. Problem Statement

> *"Poor oral absorption is one of the primary reasons for drug failure during the early stages of drug discovery, leading to increased development time and cost. Experimental evaluation of Human Intestinal Absorption (HIA) and Human Oral Bioavailability (HOB) is expensive, time-consuming, and resource-intensive. Existing computational methods often suffer from limited datasets, class imbalance, and poor interpretability. This project aims to develop an AI-driven framework that predicts HIA and HOB directly from molecular structures represented as SMILES strings. The system employs machine learning and molecular descriptors to accurately classify orally active compounds before synthesis. It also provides feature interpretation using explainable AI techniques and identifies important molecular substructures responsible for oral absorption. This approach enables rapid screening of drug candidates, reducing experimental costs and accelerating drug discovery."*

---

## 3. Objectives

1. **Chemical Structure Parsing & Validation**: Validate, sanitize, and canonicalize SMILES strings via RDKit with automated salt removal and structure checking.
2. **Comprehensive Molecular Feature Extraction**: Deterministically compute 706 molecular features per compound, encompassing Lipinski's Rule of 5 parameters, Veber bioavailability criteria, 2D Mordred graph invariants, and 512-bit Morgan circular fingerprints (ECFP4).
3. **Imbalance-Aware Model Benchmarking**: Systematically benchmark six candidate algorithms (Logistic Regression, Random Forest, Balanced Random Forest, Support Vector Machine, LightGBM, and CatBoost) under stratified splits, ranking models strictly by **Balanced Accuracy**, **F1-Score**, and **ROC-AUC** rather than biased raw accuracy.
4. **Transparent Explainable AI (SHAP) & Substructure Identification**: Compute local and full-dataset global mean `|SHAP|` attribution via cooperative game theory, and map SHAP-ranked active Morgan fingerprint bits via RDKit to exact atoms, bonds, fragment SMILES, and highlighted 2D substructures on the input molecule (accounting for 512-bit hash folding where a bit can map to more than one fragment).
5. **Interactive Scientific Visualization**: Generate crisp 2D SVG molecular diagrams alongside key oral drug-likeness indicators (Lipinski Rule of 5, Veber Rule, TPSA, and Wildman-Crippen LogP).
6. **Full Reproducibility & Deployment Readiness**: Provide a modular, production-ready codebase, complete test suite, automated CLI launcher, and an intuitive Streamlit dashboard.

---

## 4. System Architecture

```
SMILES Input
      ↓
Molecular Validation (RDKit)
      ↓
RDKit Molecular Processing
      ↓
Descriptors + Fingerprints (706 Features)
      ↓
Feature Preprocessing & Scaling
      ↓
ML Models
      ↓
 ┌───────────────────────────────┬───────────────────────────────┐
 ↓                               ↓
HIA Model                       HOB Model
(Hou et al., CatBoost)          (Ma et al., CatBoost)
 ↓                               ↓
HIA Prediction: High / Low      HOB Prediction: High / Low
 └───────────────────────────────┴───────────────────────────────┘
                                 ↓
                        SHAP Explainability
             (Local, Global & Substructure Mapping)
                                 ↓
                      2D Molecular Visualization
               (RDKit SVG + Highlighted Fragments)
                                 ↓
                        Streamlit Dashboard
```

---

## 5. Methodology

1. **Data Ingestion & Hygiene**:
   - Clean SMILES strings using `Chem.MolFromSmiles`, convert to canonical isomeric SMILES, drop invalid syntax.
   - Detect and resolve identical molecules with conflicting experimental bioactivity labels.
2. **Feature Extraction Pipeline**:
   - **RDKit 2D Physicochemical Descriptors (18)**: Molecular Weight (MW), Wildman-Crippen LogP, Topological Polar Surface Area (TPSA), H-Bond Donors (HBD), H-Bond Acceptors (HBA), Rotatable Bonds, Total Rings, Aromatic Rings, Aliphatic Rings, Fraction Csp3, Heavy Atom Count, Heteroatoms, Formal Charge, Molar Refractivity (MolMR), Labute ASA, Bertz Complexity, Lipinski Rule of 5 Violations, Veber Rule Compliance.
   - **Mordred 2D Graph Indices (176)**: Topological index, atom count, ring count, carbon types, hydrogen bonding, polarizability, aromaticity.
   - **Morgan Circular Fingerprints (512)**: Radius 2 (ECFP4 equivalent) circular bit vectors capturing atomic microenvironments.
3. **Data Splitting & Cross-Validation**:
   - Stratified Train (65%), Validation (15%), and Test (20%) partitioning maintaining minority class ratios.
4. **Algorithmic Benchmarking**:
   - Evaluated 6 diverse model architectures with class balancing (`class_weight='balanced'`, `BalancedRandomForestClassifier`, and `auto_class_weights='Balanced'`).
5. **Serialization & Inference**:
   - Serialized winning models, scalers, exact feature orderings, and comprehensive JSON metadata for zero-drift inference.

---

## 6. Datasets

| Dataset | Primary Source | Samples | Target Class 0 (Low) | Target Class 1 (High) | Imbalance Ratio | Endpoint |
|---|---|---|---|---|---|---|
| **HIA** | Hou et al. (TDC `HIA_Hou`) | 578 | 78 (13.5%) | 500 (86.5%) | ~1 : 6.4 | Human Intestinal Absorption ($\ge 30\%$ absorption = 1) |
| **HOB** | Ma et al. (TDC `Bioavailability_Ma`) | 640 | 148 (23.1%) | 492 (76.9%) | ~1 : 3.3 | Human Oral Bioavailability ($F \ge 30\% = 1$) |

> *Note*: An auxiliary permeability dataset (`data/raw/caco2_wang.csv`) is present in the repository for reference only and is **not** used in training or evaluating the HIA or HOB models.

---

## 7. Machine Learning Models & Evaluation

The six algorithms specified in the project requirements (Logistic Regression, Random Forest, Balanced Random Forest, Support Vector Machine, LightGBM, and CatBoost) were evaluated on the validation set:

### HIA Validation Benchmark Comparison (N=87)
| Architecture | Balanced Accuracy | F1-Score | ROC-AUC | PR-AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|---|
| **CatBoost (Selected)** | **0.8967** | **0.9664** | **0.9656** | **0.9946** | 0.9600 | 0.9730 | 0.9425 |
| Random Forest | 0.8550 | 0.9600 | 0.9600 | 0.9936 | 0.9600 | 0.9600 | 0.9310 |
| Balanced Random Forest | 0.8417 | 0.9459 | 0.9422 | 0.9904 | 0.9333 | 0.9589 | 0.9080 |
| Logistic Regression (StandardScaler) | 0.7783 | 0.9542 | 0.9511 | 0.9919 | 0.9733 | 0.9359 | 0.9195 |
| LightGBM | 0.7650 | 0.9404 | 0.9411 | 0.9907 | 0.9467 | 0.9342 | 0.8966 |
| Support Vector Machine (RBF) | 0.7017 | 0.9487 | 0.9389 | 0.9895 | 0.9867 | 0.9136 | 0.9080 |

### HOB Validation Benchmark Comparison (N=96)
| Architecture | Balanced Accuracy | F1-Score | ROC-AUC | PR-AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|---|---|---|
| **CatBoost (Selected)** | **0.6665** | **0.8609** | 0.6892 | 0.8753 | 0.8784 | 0.8442 | 0.7813 |
| Logistic Regression (StandardScaler) | 0.6579 | 0.8085 | 0.7285 | 0.9029 | 0.7703 | 0.8507 | 0.7188 |
| Random Forest | 0.6302 | 0.8400 | 0.7039 | 0.8738 | 0.8514 | 0.8289 | 0.7500 |
| LightGBM | 0.6210 | 0.8497 | 0.6695 | 0.8582 | 0.8784 | 0.8228 | 0.7604 |
| Balanced Random Forest | 0.6192 | 0.8056 | 0.6517 | 0.8539 | 0.7838 | 0.8286 | 0.7083 |
| Support Vector Machine (RBF) | 0.5663 | 0.8481 | 0.6732 | 0.8606 | 0.9054 | 0.7976 | 0.7500 |

---

## 8. Final Test Set Results

The selected models (**CatBoost** for both HIA and HOB) were trained on combined training and validation sets and evaluated once on the untouched test sets:

| Evaluation Metric | HIA Model (Test Set, N=116) | HOB Model (Test Set, N=128) |
|---|---|---|
| **Accuracy** | **93.97%** | **74.22%** |
| **Balanced Accuracy** | **91.25%** | **57.72%** |
| **Precision** | **97.94%** | **79.82%** |
| **Recall (Sensitivity)** | **95.00%** | **88.78%** |
| **F1-Score** | **0.9645** | **0.8406** |
| **ROC-AUC** | **0.9844** | **0.7425** |
| **PR-AUC** | **0.9976** | **0.9052** |
| **Confusion Matrix** | `[[14, 2], [5, 95]]` | `[[8, 22], [11, 87]]` |

*Note on Biological Context & HOB Limitation: Intestinal Absorption (HIA) primarily reflects passive and carrier-mediated epithelial permeation, yielding strong test Balanced Accuracy (91.25%) and ROC-AUC (0.9844). Oral Bioavailability (HOB) is substantially harder because it combines gut absorption with first-pass hepatic extraction, CYP3A4 metabolism, and biliary clearance: on the untouched HOB test set (`N=128`), CatBoost reaches only **57.72% Balanced Accuracy** (`0.7425` ROC-AUC, correctly predicting `8/30` Low compounds vs `87/98` High compounds), and its raw accuracy (**74.22%**) falls below the majority-class baseline (**76.56%** on the test split, `98/128` High; **76.88%** across the full 640-compound dataset).*

---

## 9. Explainable AI (SHAP) & Molecular Substructure Identification

OralAbsPredict uses `shap.TreeExplainer` (for both HIA and HOB CatBoost models) coupled with RDKit circular atom-environment mapping to provide:
1. **Local Explanations & Substructure Identification**:
   - For every query compound, SHAP computes positive features (pushing toward High absorption/bioavailability) and negative features (pushing toward Low).
   - Active **Morgan fingerprint bits** (`Morgan_Bit_*`) among the SHAP-ranked contributors are mapped via RDKit (`rdFingerprintGenerator.GetMorganGenerator` bit info, `Chem.FindAtomEnvironmentOfRadiusN`, `Chem.MolFragmentToSmiles`, and `Draw.DrawMorganBit`) to exact atoms, bonds, canonical fragment SMILES, and motif labels—rather than showing opaque bit IDs alone. Because 512-bit Morgan fingerprints are folded (modulo 512), a single bit can map to more than one fragment occurrence on a molecule.
   - Identified fragments are highlighted directly on the 2D input molecule (green for positive SHAP contributors, red/rose for negative contributors) alongside isolated fragment diagrams and explanations. Absent motifs (`bit value = 0`) and invalid SMILES are handled gracefully without crashing.
2. **Global SHAP Feature Importances (Full-Dataset Mean `|SHAP|`)**:
   Computed across the full datasets by [`src/compute_global_shap.py`](src/compute_global_shap.py) and cached in `models/metadata/`:
   - **HIA (`n=578`, CatBoost)**:
     - **Topological Polar Surface Area (`TPSA`)**: mean `|SHAP|` = `1.3290` (`17.84%`)
     - **Formal Charge (`FormalCharge`)**: mean `|SHAP|` = `1.2537` (`16.83%`)
     - **H-Bond Donors (`NumHDonors`)**: mean `|SHAP|` = `0.4072` (`5.47%`)
     - **Mordred `nO` (Oxygen Count)**: mean `|SHAP|` = `0.3070` (`4.12%`)
     - **Mordred `bpol` (Bond Polarizability)**: mean `|SHAP|` = `0.2597` (`3.49%`)
     - **Wildman-Crippen LogP (`LogP`)**: mean `|SHAP|` = `0.2452` (`3.29%`)
   - **HOB (`n=640`, CatBoost)**:
     - **Morgan Circular Substructure (`Bit 28`)**: mean `|SHAP|` = `0.1059` (`2.30%`)
     - **Mordred `C1SP3`**: mean `|SHAP|` = `0.1054` (`2.29%`)
     - **Mordred `nO` (Oxygen Count)**: mean `|SHAP|` = `0.1019` (`2.21%`)
     - **Molecular Weight (`MolWt`)**: mean `|SHAP|` = `0.0985` (`2.14%`)
     - **Morgan Circular Substructure (`Bit 275`)**: mean `|SHAP|` = `0.0900` (`1.96%`)
     - **Mordred `nAtom`**: mean `|SHAP|` = `0.0803` (`1.75%`)

---

## 10. Molecular Visualization & Dashboard Screenshots

The Streamlit dashboard (`app/app.py`) uses a light paper theme ([`.streamlit/config.toml`](.streamlit/config.toml) + [`app/components/theme.py`](app/components/theme.py)) with top navigation (`st.navigation(..., position="top")`) across five pages under `app/views/` (`overview.py`, `prediction.py`, `performance.py`, `explainability.py`, `about.py`):
- **Interactive 3D Preview**: ETKDG + MMFF conformer generation rendered via 3Dmol.js on the Overview page with automatic 2D RDKit SVG fallback.
- **2D Depiction**: Crisp RDKit SVG depiction on transparent paper ground without background box framing.
- **SHAP Substructure Highlighting**: Color-coded 2D atom/bond highlights for the top 3 active Morgan fingerprint fragments overlaid on the input molecule, alongside isolated RDKit fragment diagrams and an aligned attribution table.

### Overview & 3D Conformer Preview
![Overview Page](docs/screenshots/00_overview_page.png)

### Molecular Prediction & Results
![Molecular Prediction Page](docs/screenshots/01_prediction_page.png)

### RDKit + SHAP Molecular Substructure Attribution
![Molecular Substructure Attribution](docs/screenshots/01b_substructure_attribution.png)

### Model Performance Benchmarking
![Model Performance Page](docs/screenshots/02_performance_page.png)

### Global Explainable AI (SHAP)
![Explainable AI Page](docs/screenshots/03_explainability_page.png)

### About & Methodology
![About & Methodology Page](docs/screenshots/04_about_page.png)

---

## 11. Installation & Setup

### Prerequisites
- Python 3.12 or 3.13 (64-bit)
- Windows, macOS, or Linux

### Step 1: Clone or Open Workspace
```bash
git clone https://github.com/abhiram210106/ORALABSPREDICT.git
cd ORALABSPREDICT
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 12. Running the Application

### Option A: Via Unified Launcher
```bash
python run.py app
```

### Option B: Direct Streamlit Execution
```bash
streamlit run app/app.py
```
Open your browser at `http://localhost:8501`.

---

## 13. Training the Models

To retrain the models from scratch or train on updated datasets:
```bash
# Option A: Train both models via CLI launcher
python run.py train

# Option B: Run individual training pipelines
python -m src.train_hia --data data/raw/hia_hou.csv --seed 42
python -m src.train_hob --data data/raw/bioavailability_ma.csv --seed 42

# Option C: Recompute cached global SHAP rankings
python -m src.compute_global_shap
```

---

## 14. Running the Test Suite

Execute the 34-test unit and integration test suite:
```bash
# Option A: Via CLI launcher
python run.py test

# Option B: Via pytest directly
pytest tests/ -v
```

---

## 15. Project Directory Structure

```
ORALABSPREDICT/
│
├── .streamlit/
│   └── config.toml                      # Light paper theme & minimal toolbar config
│
├── app/                                 # Streamlit Web Application
│   ├── app.py                           # Main top-navigation entrypoint (5 pages)
│   ├── components/                      # Reusable UI components
│   │   ├── __init__.py
│   │   ├── descriptor_table.py          # Drug-likeness definition list & SMILES
│   │   ├── metric_cards.py              # Paper-styled HIA/HOB prediction cards
│   │   ├── molecular_viewer.py          # 3Dmol.js conformer + transparent 2D SVG viewer
│   │   ├── shap_plots.py                # Local SHAP charts & RDKit substructure attribution
│   │   └── theme.py                     # Centralized paper CSS, Plotly & table helpers
│   └── views/                           # Application views
│       ├── __init__.py
│       ├── about.py                     # Methodology, datasets & limitations document
│       ├── explainability.py            # Global SHAP feature analysis
│       ├── overview.py                  # Landing overview with interactive 3D viewer
│       ├── performance.py               # 6-Model benchmarking & confusion matrices
│       └── prediction.py                # Dual HIA/HOB inference dashboard
│
├── data/                                # Datasets
│   ├── raw/                             # Benchmark CSVs & templates
│   │   ├── bioavailability_ma.csv       # HOB dataset (Ma et al.)
│   │   ├── hia_hou.csv                  # HIA dataset (Hou et al.)
│   │   ├── hia_template.csv             # Template for custom HIA data
│   │   └── hob_template.csv             # Template for custom HOB data
│   ├── processed/                       # Cached feature arrays (.npz)
│   └── README.md                        # Dataset documentation & provenance
│
├── models/                              # Serialized Model Artifacts
│   ├── hia_feature_names.pkl            # 706 feature names in exact order
│   ├── hia_model.pkl                    # Trained HIA CatBoost model
│   ├── hob_feature_names.pkl            # 706 feature names in exact order
│   ├── hob_model.pkl                    # Trained HOB CatBoost model
│   └── metadata/                        # JSON metadata records
│       ├── hia_global_shap.json         # Cached full-dataset global SHAP (HIA)
│       ├── hia_metadata.json            # Metrics, class breakdown, validation table
│       ├── hob_global_shap.json         # Cached full-dataset global SHAP (HOB)
│       └── hob_metadata.json            # Metrics, class breakdown, validation table
│
├── docs/                                # Project documentation & UI screenshots
│   └── screenshots/                     # Real screenshots of all 5 Streamlit pages
│
├── notebooks/                           # Research Jupyter Notebooks
│   ├── 01_data_exploration.ipynb        # Exploratory Data Analysis (EDA)
│   ├── 02_feature_engineering.ipynb     # Descriptors & Morgan fingerprints
│   ├── 03_model_training.ipynb          # Stratified training pipeline
│   ├── 04_model_comparison.ipynb        # Multi-algorithm benchmark comparison
│   └── 05_shap_analysis.ipynb           # Local & Global SHAP analysis
│
├── src/                                 # Core Python Modules
│   ├── __init__.py
│   ├── compute_global_shap.py           # Precompute full-dataset global SHAP JSONs
│   ├── data_loader.py                   # Automatic column detection & splitting
│   ├── descriptors.py                   # RDKit & Mordred descriptor calculations
│   ├── explainability.py                # SHAP explainers & substructure attribution
│   ├── fingerprints.py                  # Morgan bit mapping & MACCS fingerprints
│   ├── model_comparison.py              # 6-Algorithm comparison & metrics
│   ├── predictor.py                     # Unified inference engine
│   ├── preprocessing.py                 # SMILES sanitization & deduplication
│   ├── train_hia.py                     # End-to-end HIA training script
│   ├── train_hob.py                     # End-to-end HOB training script
│   └── visualization.py                 # RDKit 2D SVG & substructure highlighting
│
├── tests/                               # Comprehensive Test Suite (34 Tests)
│   ├── __init__.py
│   ├── test_data.py                     # SMILES validation & data cleaning tests
│   ├── test_descriptors.py              # Descriptors, fingerprints, shape tests
│   ├── test_models.py                   # Model loading & metric evaluation tests
│   ├── test_pipeline.py                 # Benchmarking, training & global SHAP tests
│   ├── test_prediction.py               # Inference, SHAP, and error handling tests
│   └── test_substructure.py             # RDKit substructure mapping & UI tests
│
├── .gitignore                           # Git ignore rules
├── LICENSE                              # MIT License
├── README.md                            # Comprehensive project documentation
├── requirements.txt                     # Project dependencies
└── run.py                               # CLI launcher (app, train, test)
```

---

## 16. Limitations & Future Scope

### Current Limitations
1. **HOB Generalization & Majority-Class Baseline**: On the untouched HOB test split (`N=128`), CatBoost attains **57.72% Balanced Accuracy** (`ROC-AUC: 0.7425`), and its raw accuracy (**74.22%**) sits below the test majority-class baseline (**76.56%**), reflecting modest specificity (`8/30`) for Low-bioavailability compounds.
2. **Folded Fingerprint Bit Collisions**: 512-bit Morgan fingerprints hash and fold substructures modulo 512, so a single bit index can occasionally match more than one chemical fragment.
3. **Dataset Size**: Benchmark clinical oral bioavailability data is constrained to hundreds of molecules due to the cost and complexity of human clinical trials.
4. **First-Pass Hepatic Dynamics**: Purely 2D/topological representations cannot fully simulate individual patient liver CYP3A4 enzyme polymorphism or biliary excretion rates.
5. **Active Transporter Kinetics**: Non-passive influx/efflux (e.g., P-glycoprotein, OATP, PEPT1) may introduce variance for non-small-molecule compounds.

### Future Scope
1. **Geometric Deep Learning**: Incorporating Directed Message Passing Neural Networks (D-MPNN / Chemprop) for end-to-end molecular representation learning.
2. **Conformal Prediction**: Generating rigorously calibrated prediction intervals at guaranteed statistical significance levels.
3. **Multi-Task Transfer Learning**: Co-training across HIA, HOB, plasma protein binding, and renal clearance.

---

## 17. Scientific Disclaimer

> **IMPORTANT NOTICE**: OralAbsPredict is an artificial intelligence research prototype developed strictly for computational screening, cheminformatics exploration, and educational evaluation. It is **NOT** a clinical diagnostic tool, prescribing system, or medical device. Predictions generated by this framework do not guarantee pharmacodynamic efficacy or pharmacokinetic safety in vivo. In vitro permeability assays and in vivo human clinical trials remain mandatory prior to synthesizing or administering any chemical compound.

---

## 18. Authors & Acknowledgments

- **Project**: OralAbsPredict — College Project School Specification
- **Frameworks Used**: RDKit, Scikit-learn, Balanced Random Forest (`imbalanced-learn`), LightGBM, CatBoost, Mordred Community, SHAP, Streamlit, Plotly.
- **Datasets**: Therapeutics Data Commons (TDC) benchmarks by Hou et al. (2007) and Ma et al. (2008).



- **Live Application Link**: https://oralabspredict-crq44pa2vrfxhdz6xkhptf.streamlit.app/
