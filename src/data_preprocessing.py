"""
Data preprocessing for AquaGuard AI.

KEY IDEA - avoiding data leakage:
    We split into train/test FIRST. The imputer (which fills missing values
    with the median) and the scaler (which standardises features) are put
    inside a scikit-learn Pipeline, so they learn their medians / means /
    standard deviations from the TRAINING data only. The test set is treated
    like brand-new data the model has never seen.
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES, RANDOM_STATE, TARGET, TEST_SIZE


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning that is safe to do BEFORE the split (it uses no statistics
    from other rows, so it cannot leak information):
      - drop exact duplicate rows
      - drop rows whose target label is missing
      - replace physically impossible values with NaN so the imputer handles them
    Missing feature values are NOT filled here - that happens in the pipeline.
    """
    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)

    # pH must be within 0-14; no measurement here can be negative.
    df.loc[(df["ph"] < 0) | (df["ph"] > 14), "ph"] = float("nan")
    for col in FEATURES:
        df.loc[df[col] < 0, col] = float("nan")

    return df.reset_index(drop=True)


def split_data(df: pd.DataFrame):
    """
    Stratified 80/20 split.
    'stratify' keeps the same potable/non-potable ratio in train and test,
    which matters because the classes are imbalanced (~61% / 39%).
    """
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )


def build_preprocessor(scale: bool = True) -> Pipeline:
    """
    Preprocessing steps applied to every model:
      1. SimpleImputer(median) - fill missing pH / Sulfate / Trihalomethanes.
         Median is used instead of mean because it is not pulled by outliers.
      2. StandardScaler (optional) - rescale each feature to mean 0, std 1.
         Needed for Logistic Regression (Solids ~ 20,000 vs Turbidity ~ 4
         would otherwise dominate). Tree models don't need it.
    """
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def get_train_test_data():
    """Convenience: load -> clean -> split. Used by training and evaluation."""
    from src.data_loader import load_raw_data
    df = clean_data(load_raw_data())
    return split_data(df)
