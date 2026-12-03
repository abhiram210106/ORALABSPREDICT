"""
compute_global_shap.py
----------------------
Computes global mean |SHAP| feature importance across the full HIA and HOB datasets
using the saved trained models and caches the results to models/metadata/*.json
so the Streamlit dashboard can render global SHAP charts without runtime overhead.
"""

from typing import Dict, Any, List
import os
import sys
import json
from pathlib import Path

import numpy as np
import joblib
import shap

# Ensure project root is importable when invoked as a script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data_loader import load_dataset
from src.descriptors import generate_features
from src.explainability import clean_feature_name


ENDPOINTS: Dict[str, Dict[str, str]] = {
    "hia": {
        "endpoint": "Human Intestinal Absorption (HIA)",
        "model_path": "models/hia_model.pkl",
        "feature_names_path": "models/hia_feature_names.pkl",
        "cache_path": "data/processed/hia_features.npz",
        "raw_data_path": "data/raw/hia_hou.csv",
        "output_path": "models/metadata/hia_global_shap.json",
    },
    "hob": {
        "endpoint": "Human Oral Bioavailability (HOB)",
        "model_path": "models/hob_model.pkl",
        "feature_names_path": "models/hob_feature_names.pkl",
        "cache_path": "data/processed/hob_features.npz",
        "raw_data_path": "data/raw/bioavailability_ma.csv",
        "output_path": "models/metadata/hob_global_shap.json",
    },
}


def load_or_build_feature_matrix(
    cache_path: str,
    raw_data_path: str,
    feature_names: List[str],
    n_bits: int = 512,
) -> np.ndarray:
    """
    Loads the cached full-dataset feature matrix from data/processed/ if present,
    or rebuilds it from raw CSV data using existing src preprocessing/descriptor functions.
    """
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        if "X" in cached:
            return np.asarray(cached["X"], dtype=np.float32)

    df, smiles_col, _, _ = load_dataset(raw_data_path, clean=True)
    feature_rows: List[np.ndarray] = []
    for smi in df[smiles_col]:
        try:
            vec = generate_features(str(smi), feature_names=feature_names, n_bits=n_bits)
            feature_rows.append(vec)
        except Exception:
            continue

    return np.array(feature_rows, dtype=np.float32)


def _extract_positive_class_shap(raw_shap: Any) -> np.ndarray:
    """Normalizes TreeExplainer output to a 2D (n_samples, n_features) float array."""
    if isinstance(raw_shap, list):
        return np.asarray(raw_shap[1], dtype=float)
    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def compute_endpoint_global_shap(config: Dict[str, str]) -> Dict[str, Any]:
    """
    Computes mean |SHAP| values for one endpoint and saves them to JSON.
    """
    model = joblib.load(config["model_path"])
    feature_names: List[str] = joblib.load(config["feature_names_path"])

    X = load_or_build_feature_matrix(
        cache_path=config["cache_path"],
        raw_data_path=config["raw_data_path"],
        feature_names=feature_names,
    )

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X)
    shap_values = _extract_positive_class_shap(raw_shap)

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    total_mean_abs = float(np.sum(mean_abs_shap))

    records = []
    for raw_name, score in zip(feature_names, mean_abs_shap):
        val = float(score)
        rel_pct = (val / total_mean_abs * 100.0) if total_mean_abs > 0 else 0.0
        records.append({
            "raw_name": raw_name,
            "clean_name": clean_feature_name(raw_name),
            "mean_abs_shap": val,
            "relative_pct": rel_pct,
        })

    records.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    payload: Dict[str, Any] = {
        "endpoint": config["endpoint"],
        "model_file": os.path.basename(config["model_path"]),
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "features": records,
    }

    os.makedirs(os.path.dirname(config["output_path"]), exist_ok=True)
    with open(config["output_path"], "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4)

    return payload


def main() -> None:
    """Computes and saves global SHAP JSON files for both HIA and HOB."""
    for key, config in ENDPOINTS.items():
        result = compute_endpoint_global_shap(config)
        print(
            f"\n=== {result['endpoint']} ({key.upper()}) | "
            f"n={result['n_samples']}, features={result['n_features']} ==="
        )
        for rank, feat in enumerate(result["features"][:10], start=1):
            print(
                f"{rank:2d}. {feat['clean_name']} [{feat['raw_name']}]: "
                f"mean|SHAP|={feat['mean_abs_shap']:.6f} ({feat['relative_pct']:.2f}%)"
            )


if __name__ == "__main__":
    main()
