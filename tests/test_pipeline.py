"""
test_pipeline.py
----------------
Unit and integration tests for model benchmarking (6 required algorithms),
end-to-end training pipeline execution on synthetic data, and global SHAP
computation / caching.
"""

import json
import numpy as np
import pandas as pd
import joblib

from src.model_comparison import compare_models
from src.compute_global_shap import (
    compute_endpoint_global_shap,
    load_or_build_feature_matrix,
)
from src.train_hia import train_hia_pipeline


def test_compare_models_ranks_all_six_algorithms():
    """Verify compare_models trains and ranks all 6 required algorithms including Balanced Random Forest."""
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(60, 12)).astype(np.float32)
    y_train = np.array([0] * 15 + [1] * 45)
    X_val = rng.normal(size=(24, 12)).astype(np.float32)
    y_val = np.array([0] * 6 + [1] * 18)

    comp_df, evals, best_name = compare_models(
        X_train, y_train, X_val, y_val, random_state=42
    )

    expected_models = {
        "Logistic Regression",
        "Random Forest",
        "Balanced Random Forest",
        "Support Vector Machine",
        "LightGBM",
        "CatBoost",
    }
    assert set(comp_df["Model"]) == expected_models
    assert best_name in expected_models
    assert set(evals.keys()) == expected_models
    assert comp_df["Balanced Accuracy"].is_monotonic_decreasing


def test_load_or_build_feature_matrix_from_cache_and_fallback(tmp_path):
    """Verify cached .npz loading and raw CSV fallback feature matrix building."""
    cache_file = tmp_path / "cached.npz"
    X_expected = np.ones((4, 3), dtype=np.float32)
    np.savez_compressed(cache_file, X=X_expected)

    X_loaded = load_or_build_feature_matrix(
        cache_path=str(cache_file),
        raw_data_path="nonexistent.csv",
        feature_names=["MolWt", "LogP", "TPSA"],
    )
    assert X_loaded.shape == (4, 3)
    assert np.allclose(X_loaded, X_expected)

    raw_csv = tmp_path / "mini.csv"
    pd.DataFrame({
        "SMILES": ["CCO", "CC(=O)O", "c1ccccc1"],
        "Y": [1, 0, 1],
    }).to_csv(raw_csv, index=False)

    feature_names = joblib.load("models/hia_feature_names.pkl")
    X_built = load_or_build_feature_matrix(
        cache_path=str(tmp_path / "missing.npz"),
        raw_data_path=str(raw_csv),
        feature_names=feature_names,
    )
    assert X_built.shape == (3, 706)
    assert np.all(np.isfinite(X_built))


def test_compute_endpoint_global_shap_for_saved_models(tmp_path):
    """Verify global SHAP JSON generation works for both HIA and HOB CatBoost models."""
    for tag, endpoint, model_file, feat_file, cache_file, raw_file in [
        (
            "hia",
            "Human Intestinal Absorption (HIA)",
            "models/hia_model.pkl",
            "models/hia_feature_names.pkl",
            "data/processed/hia_features.npz",
            "data/raw/hia_hou.csv",
        ),
        (
            "hob",
            "Human Oral Bioavailability (HOB)",
            "models/hob_model.pkl",
            "models/hob_feature_names.pkl",
            "data/processed/hob_features.npz",
            "data/raw/bioavailability_ma.csv",
        ),
    ]:
        out_json = tmp_path / f"{tag}_global_shap.json"
        payload = compute_endpoint_global_shap({
            "endpoint": endpoint,
            "model_path": model_file,
            "feature_names_path": feat_file,
            "cache_path": cache_file,
            "raw_data_path": raw_file,
            "output_path": str(out_json),
        })

        assert out_json.exists()
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert loaded["n_features"] == 706
        assert loaded["n_samples"] == (578 if tag == "hia" else 640)
        assert len(loaded["features"]) == 706
        assert abs(sum(f["relative_pct"] for f in loaded["features"]) - 100.0) < 1e-4
        assert payload["features"][0]["mean_abs_shap"] >= payload["features"][1]["mean_abs_shap"]


def test_train_pipeline_end_to_end_synthetic(tmp_path, monkeypatch):
    """Verify train_hia_pipeline runs end-to-end into temporary output without modifying repo models."""
    smiles_pool = [
        ("CCO", 1), ("CC(=O)O", 0), ("c1ccccc1", 1), ("CC(=O)Nc1ccc(O)cc1", 1),
        ("CN(C)C(=N)NC(=N)N", 0), ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", 1),
        ("O=C(O)c1ccccc1O", 1), ("C[N+](C)(C)CCO", 0), ("CC(=O)Oc1ccccc1C(=O)O", 1),
        ("CCCC(=O)O", 0), ("c1ccc(O)cc1", 1), ("CC(=O)NCC(=O)O", 0),
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", 1), ("Nc1ccc(S(=O)(=O)N)cc1", 0),
        ("CC(C)NCC(O)COc1cccc2ccccc12", 1), ("O=C(O)CC(O)(CC(=O)O)C(=O)O", 0),
        ("COc1ccc(CCN)cc1", 1), ("NC(Cc1ccccc1)C(=O)O", 0),
        ("Cc1ccc(C(=O)O)cc1", 1), ("O=C([O-])C(=O)[O-].[Na+].[Na+]", 0),
    ]
    csv_path = tmp_path / "synthetic_hia.csv"
    pd.DataFrame(smiles_pool, columns=["SMILES", "Y"]).to_csv(csv_path, index=False)

    monkeypatch.chdir(tmp_path)
    out_dir = tmp_path / "models"
    metadata = train_hia_pipeline(
        data_path=str(csv_path),
        output_dir=str(out_dir),
        random_state=42,
        test_size=0.25,
        val_size=0.25,
    )

    assert (out_dir / "hia_model.pkl").exists()
    assert (out_dir / "hia_feature_names.pkl").exists()
    assert (out_dir / "metadata" / "hia_metadata.json").exists()
    assert metadata["feature_count"] == 706
    assert len(metadata["validation_comparison"]) == 6
