"""
Stage 4 tests - SHAP explanations must match the actual trained model.
    .venv/bin/python tests/test_explainability.py
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import FEATURES
from src.data_preprocessing import build_preprocessor, get_train_test_data
from src.explainability import (ModelExplainer, describe_global, describe_single,
                                explain_single, global_importance, load_artifact,
                                load_global_cache)

artifact = load_artifact()
X_train, X_test, y_train, y_test = get_train_test_data()
explainer = ModelExplainer(artifact["pipeline"], background=X_train)


def test_additivity_saved_model():
    """base value + sum(SHAP) must equal the model's own output for every sample."""
    err = explainer.check_additivity(X_test.iloc[:200])
    assert err < 1e-6, err


def test_additivity_other_model_types():
    """If retraining selects a different algorithm, SHAP must still be exact."""
    for model, scale in [(GradientBoostingClassifier(n_estimators=30, random_state=0), False),
                         (LogisticRegression(max_iter=1000), True)]:
        pipe = Pipeline([("preprocessor", build_preprocessor(scale=scale)), ("model", model)])
        pipe.fit(X_train, y_train)
        ex = ModelExplainer(pipe, background=X_train)
        err = ex.check_additivity(X_test.iloc[:100])
        assert err < 1e-4, (type(model).__name__, err)
        assert ex.output_units == "log-odds"


def test_cache_matches_current_model():
    cache = load_global_cache(artifact)
    assert cache["trained_at"] == artifact["trained_at"]
    assert cache["shap_values"].shape == (len(X_test), len(FEATURES))
    assert np.allclose(cache["shap_values"][:20], explainer.shap_values(X_test.iloc[:20]))


def test_single_explanation_with_missing_input():
    sample = X_test.iloc[[3]].copy()
    sample["Sulfate"] = np.nan
    table = explain_single(explainer, sample)
    assert len(table) == 9 and set(table["feature"]) == set(FEATURES)
    assert table.loc[table["feature"] == "Sulfate", "was_missing"].item()
    # sorted by absolute impact
    assert (np.diff(table["shap"].abs().values) <= 1e-12).all()
    pred = float(explainer.model_output(sample)[0])
    assert abs(explainer.base_value + table["shap"].sum() - pred) < 1e-6
    text = describe_single(table, explainer.base_value, pred, explainer.output_units)
    assert table.iloc[0]["label"] in text and "filled" in text


def test_global_importance_and_text():
    cache = load_global_cache(artifact)
    imp = global_importance(cache["shap_values"])
    assert abs(imp["share_pct"].sum() - 100) < 1e-6
    lines = describe_global(cache["shap_values"], cache["X_display"], cache["missing_mask"])
    assert len(lines) == 3 and imp.iloc[0]["label"] in lines[0]


def test_extreme_inputs_still_explained():
    """Values far outside the training range must not crash the explainer."""
    sample = X_test.iloc[[0]].copy()
    sample["Solids"] = 1_000_000
    sample["ph"] = 0.0
    table = explain_single(explainer, sample)
    assert np.isfinite(table["shap"]).all()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tests passed")
