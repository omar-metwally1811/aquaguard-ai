"""
Shared Streamlit helpers: styling, cached loaders and small UI components.

Caching:
    @st.cache_resource -> objects loaded ONCE per server (model, explainer)
    @st.cache_data     -> data/tables loaded once and reused (metrics, dataset)
The model is never retrained by the app - it is loaded from models/.
"""
import json

import joblib
import pandas as pd
import streamlit as st

from src.config import MODELS_DIR, REPORTS_DIR

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
h1, h2, h3 {color: #0e3d7e; letter-spacing: -0.01em;}
.hero {
    background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 55%, #338ced 100%);
    color: white; padding: 2rem 2.2rem; border-radius: 16px; margin-bottom: 1.4rem;
}
.hero h1 {color: white; margin: 0 0 .3rem 0; font-size: 2.3rem;}
.hero p {color: #e6f0fc; margin: 0; font-size: 1.05rem; line-height: 1.5;}
.card {
    background: #ffffff; border: 1px solid #dbe7f7; border-radius: 14px;
    padding: 1.1rem 1.2rem; height: 100%;
    box-shadow: 0 1px 3px rgba(14, 61, 126, .06);
}
.card h4 {margin: 0 0 .4rem 0; color: #0e3d7e; font-size: 1.02rem;}
.card p {margin: 0; color: #444; font-size: .92rem; line-height: 1.45;}
.step {font-size: .78rem; font-weight: 700; color: #257de0; text-transform: uppercase;
       letter-spacing: .06em; margin-bottom: .3rem;}
.result {border-radius: 14px; padding: 1.3rem 1.4rem; color: white;}
.result.potable {background: linear-gradient(120deg, #1757ac, #338ced);}
.result.nonpotable {background: linear-gradient(120deg, #c2551f, #f47230);}
.result .big {font-size: 1.9rem; font-weight: 800; margin: .2rem 0;}
.result .small {font-size: .95rem; opacity: .95;}
div[data-testid="stMetric"] {
    background: #f2f7fd; border: 1px solid #dbe7f7; border-radius: 12px;
    padding: .8rem 1rem;
}
div[data-testid="stMetricLabel"] p {color: #1757ac; font-weight: 600;}
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
        gap: .75rem; margin: .3rem 0 .9rem 0;}
.kpi {background: #f2f7fd; border: 1px solid #dbe7f7; border-radius: 12px;
      padding: .8rem 1rem;}
.kpi .l {color: #1757ac; font-weight: 600; font-size: .85rem;}
.kpi .v {font-size: 1.6rem; font-weight: 700; color: #191919; line-height: 1.25;
         margin-top: .15rem; overflow-wrap: anywhere;}
.kpi .s {font-size: .8rem; color: #4d4d4d; margin-top: .2rem;}
.kpi .s.good {color: #0b7a24;} .kpi .s.bad {color: #c0392b;}
.disclaimer {font-size: .82rem; color: #666; border-top: 1px solid #e6e6e6;
             margin-top: 2.5rem; padding-top: .8rem;}
</style>
"""

DISCLAIMER = ("AquaGuard AI is an educational machine-learning project. Predictions come "
              "from a model trained on a public (largely synthetic) dataset and are **not** "
              "a certified water-safety assessment. Always rely on accredited laboratory testing.")


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def card(title: str, body: str, step: str | None = None):
    step_html = f'<div class="step">{step}</div>' if step else ""
    st.markdown(f'<div class="card">{step_html}<h4>{title}</h4><p>{body}</p></div>',
                unsafe_allow_html=True)


def kpi_row(items):
    """
    Responsive KPI cards (wrap onto the next line on narrow screens, never truncate).
    items: list of dicts {label, value, sub (optional), tone ('good'/'bad', optional), help}
    """
    from html import escape
    cards = []
    for it in items:
        sub = (f'<div class="s {it.get("tone", "")}">{escape(str(it["sub"]))}</div>'
               if it.get("sub") else "")
        cards.append(f'<div class="kpi" title="{escape(it.get("help", ""))}">'
                     f'<div class="l">{escape(str(it["label"]))}</div>'
                     f'<div class="v">{escape(str(it["value"]))}</div>{sub}</div>')
    st.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)


def footer():
    st.markdown(f'<div class="disclaimer">⚠️ {DISCLAIMER.replace("**", "")}</div>',
                unsafe_allow_html=True)


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


# ------------------------------------------------------------------ cached loaders
def _missing(what: str, command: str):
    st.error(f"**{what} not found.** Run this from the project folder, then reload the page:\n\n"
             f"```\n{command}\n```")
    st.stop()


@st.cache_resource(show_spinner="Loading trained model...")
def load_artifact():
    path = MODELS_DIR / "best_model.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def get_artifact():
    art = load_artifact()
    if art is None:
        _missing("Trained model", ".venv/bin/python run_pipeline.py")
    import sklearn
    if art.get("sklearn_version") not in (None, sklearn.__version__):
        st.warning(f"The model was trained with scikit-learn {art['sklearn_version']} but "
                   f"{sklearn.__version__} is installed. Install the versions in requirements.txt "
                   "or retrain with `python run_pipeline.py`.", icon="⚠️")
    return art


@st.cache_data(show_spinner=False)
def _load_metrics(mtime: float):
    with open(MODELS_DIR / "metrics.json") as f:
        return json.load(f)


def get_metrics():
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        _missing("Model metrics", ".venv/bin/python run_pipeline.py")
    return _load_metrics(path.stat().st_mtime)


@st.cache_data(show_spinner="Loading dataset...")
def get_raw_data() -> pd.DataFrame:
    from src.data_loader import load_raw_data
    try:
        return load_raw_data()
    except Exception as e:  # network error on first download, corrupt file, ...
        st.error(f"Could not load the dataset: {e}")
        st.stop()


@st.cache_data(show_spinner=False)
def get_split():
    from src.data_preprocessing import get_train_test_data
    return get_train_test_data()


@st.cache_resource(show_spinner="Preparing SHAP explainer...")
def _explainer(trained_at: str):
    from src.explainability import ModelExplainer
    X_train, _, _, _ = get_split()
    return ModelExplainer(get_artifact()["pipeline"], background=X_train)


def get_explainer():
    return _explainer(get_artifact()["trained_at"])


@st.cache_resource(show_spinner="Computing SHAP values for the test set (first run only)...")
def _shap_cache(trained_at: str):
    from src.explainability import load_global_cache
    return load_global_cache(get_artifact())


def get_shap_cache():
    return _shap_cache(get_artifact()["trained_at"])


def get_eda_summary():
    path = REPORTS_DIR / "eda_summary.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def get_improvement_experiments():
    """Results of src/experiments.py, or None if it has not been run yet."""
    path = REPORTS_DIR / "improvement_experiments.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None
