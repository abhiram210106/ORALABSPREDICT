"""
explainability.py
-----------------
Explainable AI (XAI) using SHAP (SHapley Additive exPlanations) for OralAbsPredict.
Provides local prediction explanations (top positive/negative features),
global feature importance rankings, and interactive visualization charts.
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import shap
import plotly.graph_objects as go
from src.descriptors import CORE_DESCRIPTORS_META
from src.preprocessing import validate_smiles
from src.fingerprints import get_morgan_bit_info, map_morgan_bit_to_substructure
from src.visualization import draw_morgan_bit_svg, highlight_substructures_svg


def clean_feature_name(name: str) -> str:
    """
    Translates raw feature column names to clear, scientific descriptions.
    """
    if name in CORE_DESCRIPTORS_META:
        return f"{CORE_DESCRIPTORS_META[name]['name']} ({name})"
    if name.startswith("Mordred_"):
        raw = name.replace("Mordred_", "")
        # Clean module class names
        if "(" in raw:
            raw = raw.split("(")[0].replace("mordred.", "")
        return f"Mordred: {raw}"
    if name.startswith("Morgan_Bit_"):
        bit_num = name.replace("Morgan_Bit_", "")
        return f"Morgan Circular Substructure (Bit {bit_num})"
    return name


def explain_morgan_substructures(
    smiles: Optional[str],
    feature_names: List[str],
    feature_vector: np.ndarray,
    shap_values: np.ndarray,
    top_n: int = 8,
    radius: int = 2,
    n_bits: int = 512,
) -> Dict[str, Any]:
    """
    Connects local SHAP values for Morgan fingerprint bits to actual RDKit
    chemical substructures on the input molecule, generating highlighted SVGs
    and human-readable fragment explanations.

    Gracefully handles invalid SMILES and unmapped/absent fingerprint bits.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return {
            "valid": False,
            "error": "No valid SMILES provided for substructure mapping.",
            "mapped_substructures": [],
            "unmapped_bits": [],
            "highlighted_svg": None,
            "bit_labels": {},
            "bit_contexts": {},
        }

    is_valid, canonical_smiles, mol = validate_smiles(smiles)
    if not is_valid or mol is None:
        return {
            "valid": False,
            "error": f"Invalid or unparseable SMILES string: '{smiles}'.",
            "mapped_substructures": [],
            "unmapped_bits": [],
            "highlighted_svg": None,
            "bit_labels": {},
            "bit_contexts": {},
        }

    _, bit_info = get_morgan_bit_info(mol, radius=radius, n_bits=n_bits)

    morgan_rows = []
    for raw_name, feat_val, s_val in zip(feature_names, feature_vector, shap_values):
        if not str(raw_name).startswith("Morgan_Bit_"):
            continue
        morgan_rows.append((str(raw_name), float(feat_val), float(s_val), abs(float(s_val))))

    morgan_rows.sort(key=lambda item: item[3], reverse=True)

    mapped_substructures: List[Dict[str, Any]] = []
    unmapped_bits: List[Dict[str, Any]] = []
    bit_labels: Dict[str, str] = {}
    bit_contexts: Dict[str, str] = {}

    for raw_name, feat_val, s_val, abs_s in morgan_rows:
        bit_str = raw_name.replace("Morgan_Bit_", "")
        try:
            bit_id = int(bit_str)
        except ValueError:
            if len(unmapped_bits) < top_n and abs_s > 0:
                unmapped_bits.append({
                    "raw_name": raw_name,
                    "bit_id": bit_str,
                    "feature_value": feat_val,
                    "shap_value": s_val,
                    "reason": "Unrecognized Morgan bit name format.",
                })
            bit_contexts[raw_name] = "Unrecognized Morgan bit identifier"
            continue

        direction = "Positive (+High)" if s_val >= 0 else "Negative (-Low)"
        impact_phrase = "favors High absorption/bioavailability" if s_val >= 0 else "favors Low / poor absorption/bioavailability"

        if feat_val == 0.0:
            reason = "Substructure absent in this molecule (bit value = 0); SHAP reflects the effect of lacking this motif."
            bit_labels[raw_name] = f"Absent Motif (Bit {bit_id} = 0)"
            bit_contexts[raw_name] = reason
            if len(unmapped_bits) < 5 and abs_s > 0:
                unmapped_bits.append({
                    "raw_name": raw_name,
                    "bit_id": bit_id,
                    "feature_value": feat_val,
                    "shap_value": s_val,
                    "direction": direction,
                    "reason": reason,
                })
            continue

        mapping = map_morgan_bit_to_substructure(
            mol,
            bit_id=bit_id,
            radius=radius,
            n_bits=n_bits,
            bit_info=bit_info,
        )

        if not mapping.get("mapped"):
            reason = mapping.get("reason") or "Fingerprint bit could not be mapped to molecule atoms."
            bit_labels[raw_name] = f"Unmapped Fragment (Bit {bit_id})"
            bit_contexts[raw_name] = reason
            if len(unmapped_bits) < 5 and abs_s > 0:
                unmapped_bits.append({
                    "raw_name": raw_name,
                    "bit_id": bit_id,
                    "feature_value": feat_val,
                    "shap_value": s_val,
                    "direction": direction,
                    "reason": reason,
                })
            continue

        frag_smiles = mapping["fragment_smiles"]
        desc = mapping["description"]
        if " [" in desc:
            motif_only = desc.split(" [")[0]
        elif " (" in desc:
            motif_only = desc.split(" (")[0]
        else:
            motif_only = desc
        short_frag = frag_smiles if len(frag_smiles) <= 18 else frag_smiles[:15] + "..."
        bit_labels[raw_name] = f"{motif_only} [{short_frag}] (Bit {bit_id})"
        bit_contexts[raw_name] = f"Mapped substructure: {desc}"

        if len(mapped_substructures) < top_n:
            n_sites = len(mapping["occurrences"])
            site_word = "site" if n_sites == 1 else "sites"
            n_atoms = len(mapping["atoms"])
            frag_entry: Dict[str, Any] = {
                "mapped": True,
                "raw_name": raw_name,
                "bit_id": bit_id,
                "bit_label": bit_labels[raw_name],
                "fragment_smiles": frag_smiles,
                "fragment_variants": mapping.get("fragment_variants", [frag_smiles]),
                "collision": bool(mapping.get("collision", False)),
                "motif_name": motif_only,
                "description": desc,
                "atoms": mapping["atoms"],
                "bonds": mapping["bonds"],
                "center_atoms": mapping["center_atoms"],
                "occurrences": mapping["occurrences"],
                "shap_value": s_val,
                "abs_shap": abs_s,
                "direction": direction,
                "explanation": (
                    f"Fragment `{frag_smiles}` ({motif_only}, present at {n_sites} {site_word}, "
                    f"{n_atoms} atom{'s' if n_atoms != 1 else ''}) {impact_phrase} (SHAP = {s_val:+.4f})."
                ),
                "fragment_svg": draw_morgan_bit_svg(mol, bit_id, bit_info),
            }
            frag_entry["highlighted_molecule_svg"] = highlight_substructures_svg(
                mol, [frag_entry], width=380, height=270
            )
            mapped_substructures.append(frag_entry)

    highlighted_svg = highlight_substructures_svg(
        mol, mapped_substructures, width=420, height=320
    )

    return {
        "valid": True,
        "canonical_smiles": canonical_smiles,
        "error": None,
        "mapped_substructures": mapped_substructures,
        "unmapped_bits": unmapped_bits,
        "highlighted_svg": highlighted_svg,
        "bit_labels": bit_labels,
        "bit_contexts": bit_contexts,
    }


def create_shap_explainer(
    model: Any,
    background_X: Optional[np.ndarray] = None,
) -> Tuple[Any, Optional[Any]]:
    """
    Creates an appropriate SHAP explainer for tree models, linear models, or
    scikit-learn Pipelines (returning `(explainer, preprocessor_or_none)`).
    """
    if hasattr(model, "named_steps"):
        steps = list(model.named_steps.values())
        estimator = steps[-1]
        preprocessor = model[:-1] if len(steps) > 1 else None
        if hasattr(estimator, "coef_"):
            if background_X is not None and len(background_X) > 0:
                bg = preprocessor.transform(background_X) if preprocessor is not None else background_X
            else:
                bg = np.zeros((1, estimator.coef_.shape[1]), dtype=float)
            masker = shap.maskers.Independent(bg, max_samples=max(1, len(bg)))
            return shap.LinearExplainer(estimator, masker), preprocessor
        return shap.TreeExplainer(estimator), preprocessor

    if hasattr(model, "coef_"):
        bg = background_X if (background_X is not None and len(background_X) > 0) else np.zeros((1, model.coef_.shape[1]), dtype=float)
        masker = shap.maskers.Independent(bg, max_samples=max(1, len(bg)))
        return shap.LinearExplainer(model, masker), None

    return shap.TreeExplainer(model), None


def compute_shap_values(
    model: Any,
    X: np.ndarray,
    explainer: Optional[Any] = None,
    background_X: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Computes positive-class SHAP values of shape (n_samples, n_features) and
    scalar expected value for both tree models and scikit-learn Pipelines.
    """
    if explainer is None:
        exp_obj, preprocessor = create_shap_explainer(model, background_X=background_X)
    elif isinstance(explainer, tuple) and len(explainer) == 2:
        exp_obj, preprocessor = explainer
    else:
        exp_obj = explainer
        preprocessor = model[:-1] if hasattr(model, "named_steps") and len(model.named_steps) > 1 else None

    X_input = preprocessor.transform(X) if preprocessor is not None else X
    raw_shap = exp_obj.shap_values(X_input)

    if isinstance(raw_shap, list):
        shap_matrix = np.asarray(raw_shap[1], dtype=float)
        exp_val = getattr(exp_obj, "expected_value", 0.0)
        expected_value = float(exp_val[1]) if isinstance(exp_val, (list, np.ndarray)) else float(exp_val)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            shap_matrix = arr[:, :, 1]
            exp_val = getattr(exp_obj, "expected_value", 0.0)
            expected_value = float(exp_val[1]) if isinstance(exp_val, (list, np.ndarray)) else float(exp_val)
        elif arr.ndim == 2:
            shap_matrix = arr
            exp_val = getattr(exp_obj, "expected_value", 0.0)
            expected_value = float(exp_val[0]) if isinstance(exp_val, (list, np.ndarray)) else float(exp_val)
        else:
            shap_matrix = arr.reshape(1, -1)
            expected_value = float(getattr(exp_obj, "expected_value", 0.0))

    return shap_matrix, expected_value


def explain_prediction(
    model: Any,
    feature_names: List[str],
    feature_vector: np.ndarray,
    top_n: int = 10,
    explainer: Optional[Any] = None,
    smiles: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Computes local SHAP values for a single molecule, identifying top positive
    and negative contributors to the predicted absorption/bioavailability property.
    When `smiles` is provided, maps Morgan fingerprint bits to RDKit substructures
    and generates highlighted molecular SVGs.

    Parameters
    ----------
    model : Any
        Trained model (CatBoost, Random Forest, etc.).
    feature_names : List[str]
        Ordered list of feature names.
    feature_vector : np.ndarray
        1D feature vector for target compound.
    top_n : int, default 10
        Number of top positive and negative features to return.
    explainer : Optional[Any]
        Pre-cached SHAP explainer.
    smiles : Optional[str]
        SMILES string for RDKit substructure mapping and highlighting.

    Returns
    -------
    Dict[str, Any]
        Dictionary with SHAP values, top positive features, top negative features,
        summary table, Plotly figure, and optional substructure explanations.
    """
    X = feature_vector.reshape(1, -1)

    # 1. Compute SHAP values
    shap_vals = None
    expected_value = 0.0

    try:
        shap_matrix, expected_value = compute_shap_values(
            model=model,
            X=X,
            explainer=explainer,
        )
        shap_vals = shap_matrix[0]
    except Exception:
        # Fallback to model feature importances or coefficients scaled by deviation
        estimator = list(model.named_steps.values())[-1] if hasattr(model, "named_steps") else model
        if hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
            shap_vals = (feature_vector - np.mean(feature_vector)) * importances / (np.sum(importances) + 1e-6)
            expected_value = 0.5
        elif hasattr(estimator, "coef_"):
            coefs = np.asarray(estimator.coef_[0], dtype=float)
            shap_vals = feature_vector * coefs
            expected_value = 0.5
        else:
            shap_vals = np.zeros(len(feature_names))
            expected_value = 0.5

    # 2. Substructure mapping (when SMILES is supplied)
    substructure_info: Optional[Dict[str, Any]] = None
    bit_labels: Dict[str, str] = {}
    bit_contexts: Dict[str, str] = {}
    if smiles is not None:
        substructure_info = explain_morgan_substructures(
            smiles=smiles,
            feature_names=feature_names,
            feature_vector=feature_vector,
            shap_values=shap_vals,
            top_n=min(top_n, 8),
        )
        bit_labels = substructure_info.get("bit_labels", {})
        bit_contexts = substructure_info.get("bit_contexts", {})

    # 3. Rank features by SHAP value
    df_features = pd.DataFrame({
        "raw_name": feature_names,
        "clean_name": [bit_labels.get(n, clean_feature_name(n)) for n in feature_names],
        "feature_value": feature_vector,
        "shap_value": shap_vals,
        "abs_shap": np.abs(shap_vals)
    })

    # Positive contributors: push prediction towards High (class 1)
    df_positive = df_features[df_features["shap_value"] > 0].sort_values(
        by="shap_value", ascending=False
    ).head(top_n)

    # Negative contributors: push prediction towards Low (class 0)
    df_negative = df_features[df_features["shap_value"] < 0].sort_values(
        by="shap_value", ascending=True
    ).head(top_n)

    # Combined top features by absolute magnitude
    df_top = df_features.sort_values(by="abs_shap", ascending=False).head(top_n * 2)

    # 3. Create presentation table
    table_rows = []
    for _, row in df_top.head(top_n * 2).iterrows():
        val = row["feature_value"]
        formatted_val = f"{val:.2f}" if isinstance(val, float) else str(val)
        direction = "Positive (+High)" if row["shap_value"] > 0 else "Negative (-Low)"

        # Generate scientific context
        context = ""
        rname = row["raw_name"]
        if rname in CORE_DESCRIPTORS_META:
            context = CORE_DESCRIPTORS_META[rname]["description"]
        elif rname in bit_contexts:
            context = bit_contexts[rname]
        elif "Morgan" in rname:
            context = "Circular topological fragment / functional group"
        elif "Mordred" in rname:
            context = "2D graph-theoretical / topological index"

        table_rows.append({
            "Feature": row["clean_name"],
            "Observed Value": formatted_val,
            "Contribution": direction,
            "SHAP Value": f"{row['shap_value']:+.4f}",
            "Scientific Context": context
        })

    explanation_table = pd.DataFrame(table_rows)

    # 4. Generate Plotly horizontal bar chart
    plot_df = df_top.head(12).sort_values(by="shap_value", ascending=True)
    colors = ["#10b981" if v > 0 else "#ef4444" for v in plot_df["shap_value"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=plot_df["shap_value"],
        y=plot_df["clean_name"],
        orientation="h",
        marker=dict(color=colors, line=dict(width=1, color="#334155")),
        text=[f"{v:+.3f}" for v in plot_df["shap_value"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:.4f}<extra></extra>"
    ))

    fig.update_layout(
        title=dict(
            text="Local Feature Contributions (SHAP Values)",
            font=dict(size=16, color="#f8fafc")
        ),
        xaxis=dict(
            title="SHAP Value (Impact on Model Output)",
            gridcolor="#1e293b",
            zerolinecolor="#94a3b8",
            zerolinewidth=2,
            tickfont=dict(color="#94a3b8")
        ),
        yaxis=dict(
            autorange="reversed",
            automargin=True,
            tickfont=dict(size=11, color="#e2e8f0")
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        margin=dict(l=240, r=60, t=50, b=50),
        height=420
    )

    return {
        "shap_values": shap_vals,
        "expected_value": expected_value,
        "positive_features": df_positive,
        "negative_features": df_negative,
        "explanation_table": explanation_table,
        "plotly_figure": fig,
        "substructures": substructure_info,
        "highlighted_svg": substructure_info.get("highlighted_svg") if substructure_info else None,
    }


def get_global_feature_importance(
    model: Any,
    feature_names: List[str],
    top_n: int = 15
) -> Tuple[pd.DataFrame, go.Figure]:
    """
    Extracts global model feature importance rankings and generates a clean visualization.
    """
    if hasattr(model, "feature_importances_"):
        raw_importances = model.feature_importances_
    else:
        raw_importances = np.ones(len(feature_names))

    df_imp = pd.DataFrame({
        "raw_name": feature_names,
        "clean_name": [clean_feature_name(n) for n in feature_names],
        "importance": raw_importances
    }).sort_values(by="importance", ascending=False).head(top_n)

    # Normalize to 0-100%
    total = df_imp["importance"].sum()
    if total > 0:
        df_imp["relative_pct"] = (df_imp["importance"] / total) * 100
    else:
        df_imp["relative_pct"] = 100.0 / top_n

    # Plotly figure
    plot_df = df_imp.sort_values(by="importance", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=plot_df["importance"],
        y=plot_df["clean_name"],
        orientation="h",
        marker=dict(
            color=plot_df["importance"],
            colorscale="Viridis",
            line=dict(width=1, color="#334155")
        ),
        text=[f"{v:.2f}" for v in plot_df["importance"]],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}<extra></extra>"
    ))

    fig.update_layout(
        title=dict(
            text=f"Global Feature Importance (Top {top_n})",
            font=dict(size=16, color="#f8fafc")
        ),
        xaxis=dict(
            title="Importance Score",
            gridcolor="#1e293b",
            tickfont=dict(color="#94a3b8")
        ),
        yaxis=dict(
            tickfont=dict(size=11, color="#e2e8f0")
        ),
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0b1120",
        margin=dict(l=220, r=40, t=50, b=50),
        height=450
    )

    return df_imp, fig
