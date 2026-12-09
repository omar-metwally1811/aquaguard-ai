"""
Stage 2 tests - run from the project root:
    .venv/bin/python tests/test_preprocessing.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import FEATURES, TARGET
from src.data_loader import load_raw_data
from src.data_preprocessing import build_preprocessor, clean_data, get_train_test_data, split_data


def test_clean_data_handles_bad_values():
    bad = pd.DataFrame([
        {**{f: 1.0 for f in FEATURES}, "ph": 15.0, TARGET: 1},     # impossible pH
        {**{f: 1.0 for f in FEATURES}, "Hardness": -5, TARGET: 0},  # negative
        {**{f: 1.0 for f in FEATURES}, TARGET: 0},
        {**{f: 1.0 for f in FEATURES}, TARGET: 0},                  # duplicate of previous
        {**{f: 2.0 for f in FEATURES}, TARGET: np.nan},             # missing label
    ])
    out = clean_data(bad)
    assert len(out) == 3, len(out)
    assert np.isnan(out.loc[0, "ph"])
    assert np.isnan(out.loc[1, "Hardness"])


def test_split_is_stratified_and_disjoint():
    df = clean_data(load_raw_data())
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_train) + len(X_test) == len(df)
    assert set(X_train.index).isdisjoint(X_test.index), "train/test overlap!"
    assert abs(y_train.mean() - y_test.mean()) < 0.01, "class ratio differs"
    assert list(X_train.columns) == FEATURES


def test_no_leakage_imputer_uses_train_only():
    X_train, X_test, _, _ = get_train_test_data()
    pre = build_preprocessor(scale=True).fit(X_train)
    learned = pre.named_steps["imputer"].statistics_
    assert np.allclose(learned, X_train.median().values), "imputer not fitted on train"
    full_median = pd.concat([X_train, X_test]).median().values
    assert not np.allclose(learned, full_median), "medians equal full-data medians?"
    # Scaler: training data should become mean 0 / std 1
    Xt = pre.transform(X_train)
    assert np.allclose(Xt.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(Xt.std(axis=0), 1, atol=1e-6)


def test_transform_has_no_missing_values():
    X_train, X_test, _, _ = get_train_test_data()
    for scale in (True, False):
        pre = build_preprocessor(scale=scale).fit(X_train)
        Xt = pre.transform(X_test)
        assert Xt.shape == (len(X_test), len(FEATURES))
        assert not np.isnan(Xt).any()


def test_single_sample_with_missing_value():
    """The app will send one row at a time, possibly with a blank field."""
    X_train, _, _, _ = get_train_test_data()
    pre = build_preprocessor().fit(X_train)
    row = X_train.iloc[[0]].copy()
    row["Sulfate"] = np.nan
    out = pre.transform(row)
    assert out.shape == (1, 9) and not np.isnan(out).any()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tests passed")
