"""
app.py
------
Main Streamlit entrypoint for OralAbsPredict with clean top navigation across
five scientific views: Overview, Predict, Model Performance, Explainable AI (SHAP),
and About & Methodology.
"""

from pathlib import Path
import sys

project_root = Path(__file__).resolve().parent.parent
app_dir = Path(__file__).resolve().parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
if str(app_dir) not in sys.path:
    sys.path.insert(0, str(app_dir))

if "app" in sys.modules and not hasattr(sys.modules["app"], "__path__"):
    sys.modules["app"].__path__ = [str(app_dir)]

import numpy as np
import streamlit as st

from src.explainability import create_shap_explainer
from src.predictor import OralAbsPredictor

try:
    from app.components.theme import inject_theme, render_footer
    from app.views.overview import render_overview_page
    from app.views.prediction import render_prediction_page
    from app.views.performance import render_performance_page
    from app.views.explainability import render_explainability_page
    from app.views.about import render_about_page
except (ModuleNotFoundError, ImportError):
    from components.theme import inject_theme, render_footer
    from views.overview import render_overview_page
    from views.prediction import render_prediction_page
    from views.performance import render_performance_page
    from views.explainability import render_explainability_page
    from views.about import render_about_page


st.set_page_config(
    page_title="OralAbsPredict | HIA & HOB Prediction",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def load_predictor_cached() -> OralAbsPredictor:
    """Cached predictor instance to avoid deserializing model weights repeatedly."""
    return OralAbsPredictor(models_dir=str(project_root / "models"))


@st.cache_resource(show_spinner=False)
def load_explainers_cached(_predictor: OralAbsPredictor):
    """Cached SHAP explainers (TreeExplainer) for HIA and HOB inference."""
    hia_exp = None
    hob_exp = None

    def _load_bg(cache_rel_path: str):
        path = project_root / cache_rel_path
        if path.exists():
            try:
                data = np.load(path)
                if "X" in data:
                    return data["X"]
            except Exception:
                return None
        return None

    if _predictor.is_loaded:
        try:
            if _predictor.hia_model is not None:
                hia_exp = create_shap_explainer(
                    _predictor.hia_model,
                    background_X=_load_bg("data/processed/hia_features.npz"),
                )
            if _predictor.hob_model is not None:
                hob_exp = create_shap_explainer(
                    _predictor.hob_model,
                    background_X=_load_bg("data/processed/hob_features.npz"),
                )
        except Exception:
            pass
    return hia_exp, hob_exp


def _page_overview() -> None:
    render_overview_page()


def _page_predict() -> None:
    predictor = load_predictor_cached()
    hia_exp, hob_exp = load_explainers_cached(predictor)
    render_prediction_page(predictor, hia_explainer=hia_exp, hob_explainer=hob_exp)


def _page_performance() -> None:
    render_performance_page()


def _page_explainability() -> None:
    render_explainability_page()


def _page_about() -> None:
    render_about_page()


def main() -> None:
    inject_theme()

    # Warm cached predictor and explainers cleanly
    predictor = load_predictor_cached()
    load_explainers_cached(predictor)

    pages = {
        "overview": st.Page(
            _page_overview,
            title="Overview",
            icon=":material/home:",
            url_path="overview",
            default=True,
        ),
        "predict": st.Page(
            _page_predict,
            title="Predict",
            icon=":material/biotech:",
            url_path="predict",
        ),
        "performance": st.Page(
            _page_performance,
            title="Model Performance",
            icon=":material/analytics:",
            url_path="performance",
        ),
        "explainability": st.Page(
            _page_explainability,
            title="Explainable AI (SHAP)",
            icon=":material/insights:",
            url_path="explainability",
        ),
        "about": st.Page(
            _page_about,
            title="About & Methodology",
            icon=":material/description:",
            url_path="about",
        ),
    }

    if hasattr(st, "session_state"):
        st.session_state["_oap_pages"] = pages

    page_list = list(pages.values())
    try:
        current_page = st.navigation(page_list, position="top")
    except TypeError:
        current_page = st.navigation(page_list)

    current_page.run()
    render_footer()


if __name__ == "__main__":
    main()
