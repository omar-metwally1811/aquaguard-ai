"""
Model evaluation: metrics + charts.

evaluate_model() computes every metric the project requires on held-out data.
The plot_* functions read the saved metrics dict, so the Streamlit app can
draw them without retraining anything.

Regenerate the figures from saved metrics:
    .venv/bin/python -m src.evaluation
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)

from src.config import CLASS_NAMES, FIGURES_DIR, MODELS_DIR
from src.plot_style import BLUE, ORANGE, SEQUENTIAL_CMAP, TEXT, TEXT_MUTED, apply_style

apply_style()

# Fixed color per model (color follows the entity, never its rank).
MODEL_COLORS = {"Logistic Regression": "#00b894",   # aqua
                "Random Forest": ORANGE,
                "Gradient Boosting": BLUE}


def evaluate_model(model, X_test, y_test, threshold: float = 0.5) -> dict:
    """All required metrics on the test set. 'Positive' class = 1 = Potable."""
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    # Keep ~100 ROC points so the JSON stays small.
    idx = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 100)).astype(int))
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, labels=[0, 1], target_names=[CLASS_NAMES[0], CLASS_NAMES[1]],
            output_dict=True, zero_division=0),
        "roc_curve": {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()},
    }


def load_metrics() -> dict:
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        raise FileNotFoundError("metrics.json not found - run `python -m src.train` first.")
    with open(path) as f:
        return json.load(f)


def comparison_table(metrics: dict):
    import pandas as pd
    rows = []
    for name, r in metrics["models"].items():
        rows.append({"Model": name,
                     "CV ROC-AUC": r["cv"]["roc_auc"]["mean"],
                     "Test Accuracy": r["test"]["accuracy"],
                     "Test Precision": r["test"]["precision"],
                     "Test Recall": r["test"]["recall"],
                     "Test F1": r["test"]["f1"],
                     "Test ROC-AUC": r["test"]["roc_auc"]})
    return pd.DataFrame(rows).set_index("Model").round(4)


# ------------------------------------------------------------------ figures
def plot_metric_comparison(metrics: dict):
    names = list(metrics["models"])
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    x = np.arange(len(keys))
    width = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, name in enumerate(names):
        vals = [metrics["models"][name]["test"][k] for k in keys]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width * 0.92,
                      color=MODEL_COLORS.get(name, TEXT_MUTED), label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                    ha="center", fontsize=8, color=TEXT)
    # Accuracy baseline: drawn only across the Accuracy group, where it applies.
    base = metrics["baselines"]["Always non-potable"]["accuracy"]
    ax.hlines(base, -0.45, 0.45, colors=TEXT, linestyles="--", lw=1.2,
              label=f"Always 'non-potable' accuracy ({base:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05)
    ax.set_title("Test-set performance by model")
    ax.legend(loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)
    return fig


def plot_confusion_matrices(metrics: dict):
    names = list(metrics["models"])
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.2))
    for ax, name in zip(np.atleast_1d(axes), names):
        cm = np.array(metrics["models"][name]["test"]["confusion_matrix"])
        ax.imshow(cm, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=cm.sum())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.0%} of row)",
                        ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > cm.sum() * 0.35 else TEXT)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
        ax.set_yticklabels([CLASS_NAMES[0], CLASS_NAMES[1]])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(name)
        ax.grid(False)
    fig.suptitle("Confusion matrices (test set)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_roc_curves(metrics: dict):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, r in metrics["models"].items():
        roc = r["test"]["roc_curve"]
        ax.plot(roc["fpr"], roc["tpr"], lw=2, color=MODEL_COLORS.get(name, TEXT_MUTED),
                label=f"{name} (AUC = {r['test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=TEXT_MUTED, lw=1, label="Random guess (AUC = 0.5)")
    ax.set_xlabel("False positive rate (non-potable called potable)")
    ax.set_ylabel("True positive rate (potable correctly found)")
    ax.set_title("ROC curves (test set)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right")
    return fig


def save_figures(metrics: dict):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in [("model_comparison", plot_metric_comparison),
                     ("confusion_matrices", plot_confusion_matrices),
                     ("roc_curves", plot_roc_curves)]:
        fig = fn(metrics)
        fig.savefig(FIGURES_DIR / f"{name}.png")
        plt.close(fig)


if __name__ == "__main__":
    m = load_metrics()
    save_figures(m)
    print(comparison_table(m).to_string())
