"""
Stage 3 tests - run after `python -m src.train`:
    .venv/bin/python tests/test_model.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np

from src.config import FEATURES
from src.data_preprocessing import get_train_test_data
from src.evaluation import evaluate_model, load_metrics
from src.train import BEST_MODEL_PATH

artifact = joblib.load(BEST_MODEL_PATH)
metrics = load_metrics()
X_train, X_test, y_train, y_test = get_train_test_data()


def test_artifact_contents():
    for key in ("pipeline", "model_name", "features", "threshold", "feature_ranges"):
        assert key in artifact, key
    assert artifact["features"] == FEATURES
    assert artifact["model_name"] == metrics["best_model"]


def test_saved_model_reproduces_reported_metrics():
    """Metrics in metrics.json must come from THIS saved model (nothing hardcoded)."""
    m = evaluate_model(artifact["pipeline"], X_test, y_test)
    saved = metrics["models"][artifact["model_name"]]["test"]
    for k in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert abs(m[k] - saved[k]) < 1e-9, (k, m[k], saved[k])
    assert m["confusion_matrix"] == saved["confusion_matrix"]


def test_best_model_was_selected_by_cv_not_test():
    cv = {n: r["cv"]["roc_auc"]["mean"] for n, r in metrics["models"].items()}
    assert metrics["best_model"] == max(cv, key=cv.get)


def test_best_model_beats_baselines():
    best = metrics["models"][metrics["best_model"]]["test"]
    assert best["roc_auc"] > 0.5
    assert best["accuracy"] > metrics["baselines"]["Always non-potable"]["accuracy"]


def test_single_prediction_including_missing_value():
    pipe = artifact["pipeline"]
    row = X_test.iloc[[0]].copy()
    row["ph"] = np.nan
    proba = pipe.predict_proba(row)
    assert proba.shape == (1, 2) and np.isclose(proba.sum(), 1.0)
    assert 0.0 <= proba[0, 1] <= 1.0


def test_pipeline_contains_preprocessing():
    """The saved file must include the imputer, so raw user input can be passed in."""
    assert "preprocessor" in artifact["pipeline"].named_steps
    assert "imputer" in artifact["pipeline"].named_steps["preprocessor"].named_steps


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tests passed")
