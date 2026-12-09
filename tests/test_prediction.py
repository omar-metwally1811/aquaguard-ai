"""
Stage 5 tests - input validation and prediction logic.
    .venv/bin/python tests/test_prediction.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np

from src.config import FEATURES
from src.data_preprocessing import get_train_test_data
from src.prediction import predict, validate_input

artifact = joblib.load("models/best_model.joblib")
ranges = artifact["feature_ranges"]
X_train, X_test, y_train, y_test = get_train_test_data()
GOOD = {"ph": 7.0, "Hardness": 200, "Solids": 20000, "Chloramines": 7, "Sulfate": 330,
        "Conductivity": 420, "Organic_carbon": 14, "Trihalomethanes": 66, "Turbidity": 4}


def test_valid_input():
    r = validate_input(GOOD, ranges)
    assert r.ok and not r.warnings and r.data.shape == (1, 9)


def test_string_numbers_accepted_and_garbage_rejected():
    r = validate_input({**GOOD, "ph": " 7.5 "}, ranges)
    assert r.ok and r.data["ph"].item() == 7.5
    r = validate_input({**GOOD, "ph": "abc"}, ranges)
    assert not r.ok and "pH" in r.errors[0]
    r = validate_input({**GOOD, "Hardness": float("inf")}, ranges)
    assert not r.ok


def test_negative_and_impossible_ph_rejected():
    assert not validate_input({**GOOD, "Turbidity": -1}, ranges).ok
    assert not validate_input({**GOOD, "ph": 14.5}, ranges).ok


def test_out_of_range_warns_but_allows():
    r = validate_input({**GOOD, "Solids": 500000}, ranges)
    assert r.ok and any("outside the training" in w for w in r.warnings)


def test_missing_values():
    r = validate_input({**GOOD, "Sulfate": None, "ph": ""}, ranges)
    assert r.ok and set(r.missing) == {"Sulfate", "ph"} and r.data["Sulfate"].isna().all()
    assert not validate_input({f: None for f in FEATURES}, ranges).ok
    five_missing = {**GOOD, **{f: None for f in FEATURES[:5]}}
    assert not validate_input(five_missing, ranges).ok


def test_many_out_of_range_gives_strong_warning():
    r = validate_input({f: 0 for f in FEATURES}, ranges)
    assert r.ok and "should NOT be trusted" in r.warnings[0]
    r = validate_input({**GOOD, "Solids": 500000}, ranges)       # only one unusual value
    assert not any("should NOT be trusted" in w for w in r.warnings)


def test_unknown_field_rejected():
    assert not validate_input({**GOOD, "Lead": 3}, ranges).ok


def test_predict_matches_pipeline_on_test_rows():
    for i in range(20):
        row = X_test.iloc[i]
        r = validate_input(row.to_dict(), ranges)
        assert r.ok, r.errors
        out = predict(artifact, r.data)
        expected = artifact["pipeline"].predict_proba(X_test.iloc[[i]])[0, 1]
        assert np.isclose(out["p_potable"], expected)
        assert np.isclose(out["p_potable"] + out["p_non_potable"], 1.0)
        assert out["label"] == int(expected >= 0.5)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tests passed")
