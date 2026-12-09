"""
Loading and validating the raw Water Potability dataset.
"""
import pandas as pd

from src.config import DATASET_URL, FEATURES, RAW_DATA_PATH, TARGET


def download_dataset(force: bool = False) -> None:
    """Download the CSV from Hugging Face if it is not already on disk."""
    if RAW_DATA_PATH.exists() and not force:
        return
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATASET_URL)
    df.to_csv(RAW_DATA_PATH, index=False)


def load_raw_data() -> pd.DataFrame:
    """Read the raw CSV and check that it has the columns we expect."""
    if not RAW_DATA_PATH.exists():
        download_dataset()

    df = pd.read_csv(RAW_DATA_PATH)

    expected = FEATURES + [TARGET]
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    return df[expected]
