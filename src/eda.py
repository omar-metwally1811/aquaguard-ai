"""
Exploratory Data Analysis (EDA).

Every function returns a matplotlib Figure (or a DataFrame), so the SAME code
is used to save report images AND to show charts in the Streamlit app.

Run directly to regenerate all EDA figures into reports/figures/:
    .venv/bin/python -m src.eda
"""
import json

import matplotlib
matplotlib.use("Agg")  # draw without a screen (needed for scripts/servers)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (CLASS_NAMES, FEATURE_INFO, FEATURES, FIGURES_DIR, REPORTS_DIR,
                        TARGET, label_with_unit)
from src.plot_style import (BLUE, CLASS_COLORS, DIVERGING_CMAP, TEXT, TEXT_MUTED,
                            apply_style)

apply_style()


def label(col: str) -> str:
    return FEATURE_INFO[col]["label"]


# ------------------------------------------------------------------ tables
def missing_value_table(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "missing_count": df[FEATURES].isna().sum(),
        "missing_pct": (df[FEATURES].isna().mean() * 100).round(2),
    }).sort_values("missing_pct", ascending=False)


def outlier_table(df: pd.DataFrame) -> pd.DataFrame:
    """IQR rule: a value is an outlier if < Q1 - 1.5*IQR or > Q3 + 1.5*IQR."""
    rows = []
    for col in FEATURES:
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((s < low) | (s > high)).sum())
        rows.append({"feature": col, "lower_bound": round(low, 3),
                     "upper_bound": round(high, 3), "outliers": n,
                     "outlier_pct": round(n / len(s) * 100, 2)})
    return pd.DataFrame(rows).set_index("feature")


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES].describe().T.round(3)


def target_correlations(df: pd.DataFrame) -> pd.Series:
    return (df[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET)
            .sort_values(key=abs, ascending=False))


# ------------------------------------------------------------------ figures
def plot_target_distribution(df: pd.DataFrame):
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([CLASS_NAMES[c] for c in counts.index], counts.values,
                  color=[CLASS_COLORS[c] for c in counts.index], width=0.55)
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, n, f"{n}  ({n / len(df):.1%})",
                ha="center", va="bottom", color=TEXT, fontsize=10)
    ax.set_title("Class distribution (Potability)")
    ax.set_ylabel("Number of samples")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, counts.max() * 1.15)
    return fig


def plot_missing_values(df: pd.DataFrame):
    table = missing_value_table(df).sort_values("missing_pct")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = [BLUE if v > 0 else "#d9d9d9" for v in table["missing_pct"]]
    ax.barh([label(c) for c in table.index], table["missing_pct"], color=colors, height=0.6)
    for i, (pct, n) in enumerate(zip(table["missing_pct"], table["missing_count"])):
        if n > 0:
            ax.text(pct + 0.4, i, f"{pct:.1f}%  ({n})", va="center", color=TEXT, fontsize=9)
    ax.set_title("Missing values per feature")
    ax.set_xlabel("% of rows missing")
    ax.set_xlim(0, max(table["missing_pct"].max() * 1.3, 1))
    ax.grid(axis="y", visible=False)
    return fig


def plot_missing_matrix(df: pd.DataFrame, n_rows: int = 400):
    """Shows WHERE values are missing: each row = sample, dark cell = missing."""
    sample = df[FEATURES].head(n_rows).isna().astype(int).values
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(sample.T, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#eef4fc", BLUE]),
              interpolation="nearest")
    ax.set_yticks(range(len(FEATURES)))
    ax.set_yticklabels([label(c) for c in FEATURES])
    ax.set_xlabel(f"Sample index (first {n_rows} rows)")
    ax.set_title("Missing-value pattern (blue = missing)")
    ax.grid(False)
    return fig


def plot_feature_distributions(df: pd.DataFrame):
    """Histogram of each feature per class, drawn as outlines so both stay readable."""
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, col in zip(axes.ravel(), FEATURES):
        bins = np.histogram_bin_edges(df[col].dropna(), bins=30)
        for cls in (0, 1):
            values = df.loc[df[TARGET] == cls, col].dropna()
            ax.hist(values, bins=bins, density=True, histtype="stepfilled",
                    color=CLASS_COLORS[cls], alpha=0.12)
            ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2,
                    color=CLASS_COLORS[cls], label=CLASS_NAMES[cls])
        ax.set_title(label_with_unit(col), fontsize=11)
        ax.set_yticks([])
    handles, labels_ = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Feature distributions by class (normalised density)",
                 fontsize=14, fontweight="bold")
    fig.legend(handles, labels_, loc="upper center", ncol=2, fontsize=11,
               bbox_to_anchor=(0.5, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_boxplots(df: pd.DataFrame):
    """Boxplots per class - shows spread, medians and outliers."""
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, col in zip(axes.ravel(), FEATURES):
        groups = [df.loc[df[TARGET] == c, col].dropna() for c in (0, 1)]
        bp = ax.boxplot(groups, tick_labels=[CLASS_NAMES[0], CLASS_NAMES[1]],
                        patch_artist=True, widths=0.5,
                        flierprops=dict(marker="o", markersize=3, alpha=0.4,
                                        markeredgecolor=TEXT_MUTED))
        for patch, c in zip(bp["boxes"], (0, 1)):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.7)
        for med in bp["medians"]:
            med.set_color(TEXT)
        ax.set_title(label(col), fontsize=11)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Boxplots by class (dots = IQR outliers)", fontsize=14,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame):
    cols = FEATURES + [TARGET]
    corr = df[cols].corr()
    names = [label(c) for c in FEATURES] + ["Potability"]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr.values, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color=TEXT)
    ax.grid(False)
    ax.set_title("Pearson correlation matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ run all
def run_eda(df: pd.DataFrame) -> dict:
    """Save every figure + a JSON summary. Returns the summary dict."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "target_distribution": plot_target_distribution,
        "missing_values": plot_missing_values,
        "missing_matrix": plot_missing_matrix,
        "feature_distributions": plot_feature_distributions,
        "boxplots": plot_boxplots,
        "correlation_heatmap": plot_correlation_heatmap,
    }
    for name, fn in figures.items():
        fig = fn(df)
        fig.savefig(FIGURES_DIR / f"eda_{name}.png")
        plt.close(fig)

    counts = df[TARGET].value_counts().sort_index()
    summary = {
        "n_samples": int(len(df)),
        "n_features": len(FEATURES),
        "class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in counts.items()},
        "rows_with_missing": int(df[FEATURES].isna().any(axis=1).sum()),
        "duplicates": int(df.duplicated().sum()),
        "missing_pct": missing_value_table(df)["missing_pct"].to_dict(),
        "outliers": outlier_table(df)["outliers"].to_dict(),
        "target_correlation": target_correlations(df).round(4).to_dict(),
    }
    with open(REPORTS_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    from src.data_loader import load_raw_data
    raw = load_raw_data()
    summary = run_eda(raw)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved figures to {FIGURES_DIR}")
