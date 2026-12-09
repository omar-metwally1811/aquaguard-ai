"""
Stage 1 - first look at the raw dataset.

Run from the project root:
    .venv/bin/python notebooks/01_inspect_dataset.py

Everything printed here is computed from the real CSV; nothing is hardcoded.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import FEATURES, TARGET
from src.data_loader import load_raw_data

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

df = load_raw_data()

print("=" * 70, "\nSHAPE")
print(f"rows = {df.shape[0]}, columns = {df.shape[1]}")

print("=" * 70, "\nDATA TYPES")
print(df.dtypes)

print("=" * 70, "\nMISSING VALUES")
missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_pct": (df.isna().mean() * 100).round(2),
})
print(missing)
print(f"rows with at least one missing value: {df.isna().any(axis=1).sum()}"
      f" ({df.isna().any(axis=1).mean() * 100:.2f}%)")
print(f"complete rows: {df.dropna().shape[0]}")

print("=" * 70, "\nDUPLICATES")
print(f"fully duplicated rows: {df.duplicated().sum()}")
print(f"duplicated feature rows (ignoring target): {df[FEATURES].duplicated().sum()}")

print("=" * 70, "\nTARGET DISTRIBUTION")
counts = df[TARGET].value_counts().sort_index()
for cls, n in counts.items():
    print(f"  class {cls}: {n} ({n / len(df) * 100:.2f}%)")
print(f"imbalance ratio (majority/minority): {counts.max() / counts.min():.2f}")

print("=" * 70, "\nDESCRIPTIVE STATISTICS")
print(df[FEATURES].describe().T.round(3))

print("=" * 70, "\nOUTLIERS (IQR rule: < Q1-1.5*IQR or > Q3+1.5*IQR)")
for col in FEATURES:
    s = df[col].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
    print(f"  {col:<16} {n_out:>4} outliers ({n_out / len(s) * 100:.2f}%)")

print("=" * 70, "\nIMPOSSIBLE VALUES CHECK")
print(f"  pH outside [0, 14]: {((df['ph'] < 0) | (df['ph'] > 14)).sum()}")
print(f"  negative values in any feature: {(df[FEATURES] < 0).sum().sum()}")

print("=" * 70, "\nMISSINGNESS vs TARGET (does missing data depend on the class?)")
for col in ["ph", "Sulfate", "Trihalomethanes"]:
    rate = df.groupby(TARGET)[col].apply(lambda s: s.isna().mean() * 100).round(2)
    print(f"  {col:<16} missing% by class -> {rate.to_dict()}")

print("=" * 70, "\nCORRELATION WITH TARGET (Pearson)")
print(df.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(4))

print("=" * 70, "\nSTRONGEST FEATURE-FEATURE CORRELATIONS")
corr = df[FEATURES].corr().abs()
pairs = (corr.where(~pd.DataFrame(
            [[i >= j for j in range(len(FEATURES))] for i in range(len(FEATURES))],
            index=FEATURES, columns=FEATURES))
         .stack().sort_values(ascending=False))
print(pairs.head(5).round(4))

print("=" * 70, "\nFEATURE MEANS BY CLASS")
print(df.groupby(TARGET)[FEATURES].mean().T.round(3))
