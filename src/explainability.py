"""
Explainable AI with SHAP (SHapley Additive exPlanations).

THE IDEA IN ONE SENTENCE
    For one prediction, SHAP splits "how far this prediction is from the
    average prediction" into one contribution per feature, so that

        base value + sum(SHAP values of all 9 features) = model's P(potable)

    A positive SHAP value pushes the sample towards POTABLE,
    a negative one pushes it towards NON-POTABLE.

HOW WE USE IT
    - TreeExplainer computes EXACT SHAP values for tree models (Random Forest,
      Gradient Boosting) quickly, using the actual trees inside the saved model.
    - The explainer receives the data AFTER the pipeline's preprocessing
      (missing values filled), i.e. exactly what the model sees.
    - Global explanations (whole test set) are computed once and cached in
      models/shap_global.joblib; single predictions are explained live.

Run to (re)compute the global SHAP cache and save the SHAP figures:
    .venv/bin/python -m src.explainability
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import (CLASS_NAMES, FEATURE_INFO, FEATURES, FIGURES_DIR, MODELS_DIR,
                        label_with_unit)
from src.plot_style import BLUE, ORANGE, TEXT, TEXT_MUTED, apply_style

apply_style()

SHAP_CACHE_PATH = MODELS_DIR / "shap_global.joblib"
# Feature value low -> high, one hue (light -> dark blue) for the beeswarm plot.
VALUE_CMAP = LinearSegmentedColormap.from_list("shap_value", ["#b6d5f8", "#2370cd", "#0e3d7e"])


def nice(col: str) -> str:
    return FEATURE_INFO[col]["label"]


# ------------------------------------------------------------------ explainer
class ModelExplainer:
    """
    Wraps a saved pipeline (preprocessor + model) and returns SHAP values for
    the POTABLE class (class 1), in the same units the model outputs.
    """

    def __init__(self, pipeline, background: pd.DataFrame | None = None):
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.model = pipeline.named_steps["model"]

        if isinstance(self.model, RandomForestClassifier):
            # RF averages tree probabilities -> SHAP values are in probability units.
            self.explainer = shap.TreeExplainer(self.model)
            self.output_units = "probability"
        elif isinstance(self.model, GradientBoostingClassifier):
            # GB adds up tree scores in log-odds space -> SHAP values are log-odds.
            self.explainer = shap.TreeExplainer(self.model)
            self.output_units = "log-odds"
        elif isinstance(self.model, LogisticRegression):
            if background is None:
                raise ValueError("LogisticRegression needs background data for SHAP.")
            self.explainer = shap.LinearExplainer(
                self.model, self.preprocessor.transform(background[FEATURES]))
            self.output_units = "log-odds"
        else:
            raise TypeError(f"Unsupported model type: {type(self.model).__name__}")

        ev = np.atleast_1d(self.explainer.expected_value)
        self.base_value = float(ev[1] if len(ev) == 2 else ev[0])

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Exactly the preprocessing the model sees (impute [+ scale])."""
        return self.preprocessor.transform(X[FEATURES])

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values for class 1 (Potable), shape (n_samples, 9)."""
        sv = self.explainer.shap_values(self.transform(X))
        if isinstance(sv, list):        # older SHAP: list [class0, class1]
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                # newer SHAP: (n, features, classes)
            sv = sv[:, :, 1]
        return sv

    def model_output(self, X: pd.DataFrame) -> np.ndarray:
        """The model's output in the same units as the SHAP values."""
        proba = self.pipeline.predict_proba(X[FEATURES])[:, 1]
        if self.output_units == "probability":
            return proba
        proba = np.clip(proba, 1e-12, 1 - 1e-12)
        return np.log(proba / (1 - proba))

    def check_additivity(self, X: pd.DataFrame) -> float:
        """Max |base + sum(SHAP) - model output|. ~0 proves SHAP matches the model."""
        recon = self.base_value + self.shap_values(X).sum(axis=1)
        return float(np.abs(recon - self.model_output(X)).max())


def displayed_values(explainer: ModelExplainer, X: pd.DataFrame) -> pd.DataFrame:
    """
    Feature values to SHOW next to SHAP values: the original units, with missing
    entries replaced by the median the imputer used (what the model actually saw).
    """
    imputer = explainer.preprocessor.named_steps["imputer"]
    filled = pd.DataFrame(imputer.transform(X[FEATURES]), columns=FEATURES, index=X.index)
    return filled


# ------------------------------------------------------------------ single prediction
def explain_single(explainer: ModelExplainer, sample: pd.DataFrame) -> pd.DataFrame:
    """
    Explanation table for ONE sample, sorted by impact:
        feature | label | value | was_missing | shap | direction
    """
    if len(sample) != 1:
        raise ValueError("explain_single expects exactly one row.")
    sv = explainer.shap_values(sample)[0]
    shown = displayed_values(explainer, sample).iloc[0]
    table = pd.DataFrame({
        "feature": FEATURES,
        "label": [nice(f) for f in FEATURES],
        "unit": [FEATURE_INFO[f]["unit"] for f in FEATURES],
        "value": shown.values,
        "was_missing": sample[FEATURES].iloc[0].isna().values,
        "shap": sv,
    })
    table["direction"] = np.where(table["shap"] >= 0, "towards Potable", "towards Non-potable")
    return table.reindex(table["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def describe_single(table: pd.DataFrame, base_value: float, prediction: float,
                    units: str = "probability", top_n: int = 3) -> str:
    """Plain-English explanation of one prediction (Markdown)."""
    def amount(v):
        return f"{abs(v) * 100:.1f} percentage points" if units == "probability" else f"{abs(v):.3f} log-odds"

    label = CLASS_NAMES[int(prediction >= 0.5)] if units == "probability" else None
    lines = []
    if units == "probability":
        lines.append(f"The model starts from an average score of **{base_value:.1%}** "
                     f"and ends at **{prediction:.1%}** probability of being potable "
                     f"(classified as **{label}**).")
    # ignore contributions too small to matter (< 0.1 percentage point / 0.005 log-odds)
    tiny = 0.001 if units == "probability" else 0.005
    pos = table[table["shap"] > tiny].head(top_n)
    neg = table[table["shap"] < -tiny].head(top_n)

    def fmt(r):
        note = " *(missing - filled with training median)*" if r.was_missing else ""
        return f"**{r.label}** = {r.value:,.2f}{(' ' + r.unit) if r.unit else ''}{note} ({'+' if r.shap > 0 else '-'}{amount(r.shap)})"

    if len(pos):
        lines.append("**Pushed towards POTABLE:** " + "; ".join(fmt(r) for r in pos.itertuples()) + ".")
    if len(neg):
        lines.append("**Pushed towards NON-POTABLE:** " + "; ".join(fmt(r) for r in neg.itertuples()) + ".")
    top = table.iloc[0]
    lines.append(f"The single most influential measurement was **{top.label}**, "
                 f"which moved the result {top.direction.lower()}.")
    return "\n\n".join(lines)


def plot_single_contributions(table: pd.DataFrame, base_value: float, prediction: float,
                              units: str = "probability"):
    """Horizontal bar chart: blue bars -> potable, orange bars -> non-potable."""
    t = table.iloc[::-1]  # biggest at the top
    fig, ax = plt.subplots(figsize=(8, 4.8))
    colors = [BLUE if v >= 0 else ORANGE for v in t["shap"]]
    ax.barh(range(len(t)), t["shap"], color=colors, height=0.6)
    labels = [f"{r.label} = {r.value:,.2f}" + (" (filled)" if r.was_missing else "")
              for r in t.itertuples()]
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(labels)
    span = t["shap"].abs().max() or 1
    for i, v in enumerate(t["shap"]):
        ax.text(v + (span * 0.02 if v >= 0 else -span * 0.02), i, f"{v:+.3f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=9, color=TEXT)
    ax.axvline(0, color=TEXT_MUTED, lw=1)
    ax.set_xlim(-span * 1.35, span * 1.35)
    ax.set_xlabel(f"SHAP value ({units}) - left: Non-potable, right: Potable")
    out = f"{prediction:.1%}" if units == "probability" else f"{prediction:.3f}"
    base = f"{base_value:.1%}" if units == "probability" else f"{base_value:.3f}"
    ax.set_title(f"Why this prediction? (base {base} -> P(potable) {out})")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_waterfall(table: pd.DataFrame, base_value: float, prediction: float,
                   units: str = "probability"):
    """
    Waterfall: start at the base value (average model output), then add each
    feature's SHAP value one by one; the last bar ends exactly at the prediction.
    Blue steps move towards Potable, orange steps towards Non-potable.
    """
    t = table  # already sorted by |SHAP|, biggest first
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    running = base_value
    for i, r in enumerate(t.itertuples()):
        color = BLUE if r.shap >= 0 else ORANGE
        ax.barh(i, r.shap, left=running, color=color, height=0.6)
        # value printed in a fixed column right of the plot -> never overlaps bars/lines
        ax.text(1.02, i, f"{r.shap:+.3f}", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=9, color=color, fontweight="bold")
        if i < len(t) - 1:
            ax.plot([running + r.shap] * 2, [i + 0.3, i + 0.7], color=TEXT_MUTED, lw=0.8)
        running += r.shap
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{r.label} = {r.value:,.2f}" + (" (filled)" if r.was_missing else "")
                        for r in t.itertuples()])
    ax.invert_yaxis()
    fmt = (lambda v: f"{v:.1%}") if units == "probability" else (lambda v: f"{v:.3f}")
    ax.axvline(base_value, color=TEXT_MUTED, ls="--", lw=1)
    ax.axvline(prediction, color=TEXT, lw=1.2)
    ax.text(base_value, -0.9, f"base {fmt(base_value)}", ha="center", fontsize=9, color=TEXT_MUTED)
    ax.text(prediction, len(t) - 0.1, f"prediction {fmt(prediction)}", ha="center", va="top",
            fontsize=9, color=TEXT, fontweight="bold")
    if units == "probability":
        ax.axvline(0.5, color=TEXT_MUTED, lw=0.8, ls=":")
    lo = min(base_value, prediction, *(base_value + t["shap"].cumsum()))
    hi = max(base_value, prediction, *(base_value + t["shap"].cumsum()))
    pad = (hi - lo) * 0.25 + 0.01
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(len(t) + 0.2, -1.4)
    ax.set_xlabel(f"Model output ({'P(potable)' if units == 'probability' else units})")
    ax.set_title("Step-by-step: from the average prediction to this sample")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ global
def compute_global(explainer: ModelExplainer, X: pd.DataFrame) -> dict:
    return {
        "shap_values": explainer.shap_values(X),
        "X_display": displayed_values(explainer, X),
        "missing_mask": X[FEATURES].isna().reset_index(drop=True),
        "base_value": explainer.base_value,
        "output_units": explainer.output_units,
    }


def global_importance(shap_values: np.ndarray) -> pd.DataFrame:
    """Mean |SHAP| per feature = average size of its effect on predictions."""
    imp = pd.DataFrame({
        "feature": FEATURES,
        "label": [nice(f) for f in FEATURES],
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp["share_pct"] = imp["mean_abs_shap"] / imp["mean_abs_shap"].sum() * 100
    return imp


def plot_global_bar(shap_values: np.ndarray, units: str = "probability"):
    imp = global_importance(shap_values).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(imp["label"], imp["mean_abs_shap"], color=BLUE, height=0.6)
    for i, (v, s) in enumerate(zip(imp["mean_abs_shap"], imp["share_pct"])):
        ax.text(v, i, f"  {v:.4f}  ({s:.1f}%)", va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, imp["mean_abs_shap"].max() * 1.3)
    ax.set_xlabel(f"Mean |SHAP value| ({units}) - average impact on the prediction")
    ax.set_title("Global feature importance (SHAP)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_summary_beeswarm(shap_values: np.ndarray, X_display: pd.DataFrame):
    """SHAP summary (beeswarm): one dot per sample per feature."""
    plt.figure()
    shap.summary_plot(shap_values, X_display.rename(columns=nice).values,
                      feature_names=[nice(f) for f in FEATURES],
                      cmap=VALUE_CMAP, show=False, plot_size=(9, 5.5))
    fig = plt.gcf()
    fig.axes[0].set_title("SHAP summary plot (right = towards Potable)", fontweight="bold")
    fig.axes[0].set_xlabel("SHAP value (impact on P(potable))")
    fig.tight_layout()
    return fig


def plot_shap_bar(shap_values: np.ndarray, X_display: pd.DataFrame):
    """SHAP library's own bar plot (same numbers as plot_global_bar)."""
    exp = shap.Explanation(values=shap_values, data=X_display.values,
                           feature_names=[nice(f) for f in FEATURES])
    plt.figure(figsize=(8, 5))
    shap.plots.bar(exp, max_display=10, show=False)
    fig = plt.gcf()
    fig.tight_layout()
    return fig


def plot_dependence(feature: str, shap_values: np.ndarray, X_display: pd.DataFrame,
                    missing_mask: pd.DataFrame | None = None):
    """How the SHAP value of one feature changes with its measured value."""
    j = FEATURES.index(feature)
    x, y = X_display[feature].values, shap_values[:, j]
    filled = (missing_mask[feature].values if missing_mask is not None
              else np.zeros(len(x), dtype=bool))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(x[~filled], y[~filled], s=12, alpha=0.6, color=BLUE, edgecolors="none",
               label="Measured value")
    if filled.any():
        ax.scatter(x[filled], y[filled], s=12, alpha=0.5, color=TEXT_MUTED, edgecolors="none",
                   label=f"Missing -> filled with median ({filled.sum()})")
        ax.legend(loc="best")
    ax.axhline(0, color=TEXT_MUTED, lw=1)
    ax.set_xlabel(label_with_unit(feature))
    ax.set_ylabel("SHAP value (+ = towards Potable)")
    ax.set_title(f"SHAP dependence: {nice(feature)}")
    fig.tight_layout()
    return fig


def describe_global(shap_values: np.ndarray, X_display: pd.DataFrame,
                    missing_mask: pd.DataFrame | None = None, top_n: int = 3) -> list[str]:
    """
    Plain-English sentences about the top features.

    How: take the real (not filled-in) values of a feature, cut them into five
    equal-sized groups, and look at the average SHAP value of each group.
    Neighbouring groups with the same sign are merged into one value range.
    This describes non-linear shapes correctly (e.g. 'middle pH is best').
    """
    imp = global_importance(shap_values)
    out = []
    for r in imp.head(top_n).itertuples():
        j = FEATURES.index(r.feature)
        x, s = X_display[r.feature].values, shap_values[:, j]
        if missing_mask is not None:
            keep = ~missing_mask[r.feature].values
            x, s = x[keep], s[keep]
        edges = np.quantile(x, np.linspace(0, 1, 6))
        bins = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 4)
        signs = [np.sign(s[bins == b].mean()) if (bins == b).any() else 0 for b in range(5)]

        # merge neighbouring bins that push the same way
        ranges, start_b = [], 0
        for b in range(1, 6):
            if b == 5 or signs[b] != signs[start_b]:
                ranges.append((edges[start_b], edges[b], signs[start_b]))
                start_b = b

        unit = FEATURE_INFO[r.feature]["unit"]
        u = f" {unit}" if unit else ""
        def fmt(lo, hi):
            return f"{lo:,.1f}-{hi:,.1f}{u}"
        pos = [fmt(lo, hi) for lo, hi, sg in ranges if sg > 0]
        neg = [fmt(lo, hi) for lo, hi, sg in ranges if sg <= 0]
        text = f"**{r.label}** ({r.share_pct:.1f}% of total impact): "
        parts = []
        if pos:
            parts.append("values of " + " or ".join(pos) + " push towards **Potable**")
        if neg:
            parts.append("values of " + " or ".join(neg) + " push towards **Non-potable**")
        out.append(text + "; ".join(parts) + ".")
    return out


# ------------------------------------------------------------------ cache / IO
def load_artifact():
    path = MODELS_DIR / "best_model.joblib"
    if not path.exists():
        raise FileNotFoundError("best_model.joblib not found - run `python -m src.train` first.")
    return joblib.load(path)


def build_global_cache():
    from src.data_preprocessing import get_train_test_data
    artifact = load_artifact()
    X_train, X_test, _, _ = get_train_test_data()
    explainer = ModelExplainer(artifact["pipeline"], background=X_train)
    cache = compute_global(explainer, X_test)
    cache["model_name"] = artifact["model_name"]
    cache["trained_at"] = artifact["trained_at"]
    cache["additivity_error"] = explainer.check_additivity(X_test)
    joblib.dump(cache, SHAP_CACHE_PATH)
    return explainer, cache


def load_global_cache(artifact=None) -> dict:
    """Load cached global SHAP values; rebuild if missing or from an older model."""
    if SHAP_CACHE_PATH.exists():
        cache = joblib.load(SHAP_CACHE_PATH)
        if artifact is None or cache.get("trained_at") == artifact["trained_at"]:
            return cache
    return build_global_cache()[1]


def save_figures(explainer: ModelExplainer, cache: dict, X_test: pd.DataFrame):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sv, Xd, units = cache["shap_values"], cache["X_display"], cache["output_units"]
    figs = {
        "shap_global_bar": plot_global_bar(sv, units),
        "shap_summary_beeswarm": plot_summary_beeswarm(sv, Xd),
        "shap_bar_library": plot_shap_bar(sv, Xd),
    }
    for f in global_importance(sv)["feature"].head(3):
        figs[f"shap_dependence_{f}"] = plot_dependence(f, sv, Xd, cache["missing_mask"])
    sample = X_test.iloc[[0]]
    table = explain_single(explainer, sample)
    pred = float(explainer.model_output(sample)[0])
    figs["shap_single_example"] = plot_single_contributions(table, explainer.base_value, pred, units)
    figs["shap_waterfall_example"] = plot_waterfall(table, explainer.base_value, pred, units)
    for name, fig in figs.items():
        fig.savefig(FIGURES_DIR / f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    import time
    from src.data_preprocessing import get_train_test_data

    t = time.time()
    explainer, cache = build_global_cache()
    print(f"Model: {cache['model_name']} | SHAP units: {cache['output_units']} | "
          f"base value: {cache['base_value']:.4f}")
    print(f"Computed SHAP for {len(cache['shap_values'])} test samples in {time.time() - t:.1f}s")
    print(f"Additivity check (max |base + sum SHAP - prediction|): {cache['additivity_error']:.2e}")
    print("\nGlobal importance:")
    print(global_importance(cache["shap_values"]).round(4).to_string(index=False))
    print()
    for line in describe_global(cache["shap_values"], cache["X_display"], cache["missing_mask"]):
        print(" -", line)

    _, X_test, _, _ = get_train_test_data()
    save_figures(explainer, cache, X_test)
    print(f"\nSaved SHAP figures to {FIGURES_DIR}")
