"""
Model training and selection for AquaGuard AI.

What happens here:
  1. Load -> clean -> stratified 80/20 split (test set is locked away).
  2. For each of 3 algorithms, build Pipeline(preprocessing + model) and tune
     hyperparameters with 5-fold stratified cross-validation on the TRAIN set.
  3. Pick the algorithm with the best mean cross-validated ROC-AUC.
  4. Evaluate every tuned model ONCE on the test set (for the comparison page).
  5. Save the best pipeline + all metrics.

Run from the project root:
    .venv/bin/python -m src.train
"""
import json
import time
from datetime import datetime

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from src.config import FEATURES, MODELS_DIR, RANDOM_STATE
from src.data_preprocessing import build_preprocessor, get_train_test_data
from src.evaluation import evaluate_model

BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Metric used to choose hyperparameters AND the final model.
# ROC-AUC is threshold-independent and cannot be inflated by predicting a single
# class (predicting "potable" for everything already gives F1 ~ 0.56 here).
SELECTION_METRIC = "roc_auc"
CV_SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def get_model_configs():
    """
    Each entry: the pipeline + the hyperparameter grid to search.
    Class imbalance (61% / 39%) is handled by class weighting:
      - LR and RF: class_weight="balanced"
      - GB has no class_weight option, so we pass balanced sample weights.
    """
    return {
        "Logistic Regression": {
            "pipeline": Pipeline([
                ("preprocessor", build_preprocessor(scale=True)),
                ("model", LogisticRegression(class_weight="balanced", max_iter=2000,
                                             random_state=RANDOM_STATE)),
            ]),
            "param_grid": {"model__C": [0.01, 0.1, 1.0, 10.0]},
            "use_sample_weight": False,
        },
        "Random Forest": {
            "pipeline": Pipeline([
                ("preprocessor", build_preprocessor(scale=False)),
                ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                 random_state=RANDOM_STATE, n_jobs=-1)),
            ]),
            "param_grid": {
                "model__max_depth": [None, 10, 20],
                "model__min_samples_leaf": [1, 2, 5],
                "model__max_features": ["sqrt", 0.5],
            },
            "use_sample_weight": False,
        },
        "Gradient Boosting": {
            "pipeline": Pipeline([
                ("preprocessor", build_preprocessor(scale=False)),
                ("model", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]),
            "param_grid": {
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [3, 5],
                "model__subsample": [0.8, 1.0],
            },
            "use_sample_weight": True,
        },
    }


def tune_model(name, config, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        config["pipeline"], config["param_grid"],
        scoring=CV_SCORING, refit=SELECTION_METRIC,
        cv=cv, n_jobs=-1, return_train_score=True,
    )
    fit_params = {}
    if config["use_sample_weight"]:
        fit_params["model__sample_weight"] = compute_sample_weight("balanced", y_train)

    start = time.time()
    search.fit(X_train, y_train, **fit_params)
    elapsed = time.time() - start

    i = search.best_index_
    res = search.cv_results_
    cv_summary = {m: {"mean": float(res[f"mean_test_{m}"][i]),
                      "std": float(res[f"std_test_{m}"][i])} for m in CV_SCORING}
    cv_summary["train_roc_auc"] = float(res["mean_train_roc_auc"][i])

    print(f"  {name:<20} best CV ROC-AUC = {search.best_score_:.4f} "
          f"(+/- {cv_summary['roc_auc']['std']:.4f})  "
          f"CV F1 = {cv_summary['f1']['mean']:.4f}  [{elapsed:.1f}s, "
          f"{len(res['params'])} combos x 5 folds]")
    print(f"  {'':<20} best params: {search.best_params_}")
    return search.best_estimator_, search.best_params_, cv_summary


def baseline_metrics(X_train, y_train, X_test, y_test):
    """Reference points that any useful model must beat."""
    out = {}
    for label, strategy in [("Always non-potable", "most_frequent"),
                            ("Random guess (class ratio)", "stratified")]:
        dummy = DummyClassifier(strategy=strategy, random_state=RANDOM_STATE).fit(X_train, y_train)
        m = evaluate_model(dummy, X_test, y_test)
        out[label] = {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}
    always_pos = (y_test == 1).astype(int)
    p = always_pos.mean()
    out["Always potable"] = {"accuracy": float(p), "precision": float(p), "recall": 1.0,
                             "f1": float(2 * p / (1 + p)), "roc_auc": 0.5}
    return out


def main():
    X_train, X_test, y_train, y_test = get_train_test_data()
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows\n")
    print("Tuning models with 5-fold stratified cross-validation (train set only)...")

    results, fitted = {}, {}
    for name, config in get_model_configs().items():
        model, params, cv_summary = tune_model(name, config, X_train, y_train)
        fitted[name] = model
        test_metrics = evaluate_model(model, X_test, y_test)
        results[name] = {
            "best_params": {k.replace("model__", ""): v for k, v in params.items()},
            "cv": cv_summary,
            "test": test_metrics,
        }

    best_name = max(results, key=lambda n: results[n]["cv"][SELECTION_METRIC]["mean"])
    best_model = fitted[best_name]
    print(f"\nSelected model: {best_name} (highest mean CV {SELECTION_METRIC})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": best_model,
        "model_name": best_name,
        "features": FEATURES,
        "threshold": 0.5,
        # min/max seen in training -> used by the app to warn about unusual inputs
        "feature_ranges": {c: [float(X_train[c].min()), float(X_train[c].max())] for c in FEATURES},
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(artifact, BEST_MODEL_PATH)

    metrics = {
        "best_model": best_name,
        "selection_metric": SELECTION_METRIC,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_positive_rate": float(y_test.mean()),
        "models": results,
        "baselines": baseline_metrics(X_train, y_train, X_test, y_test),
        "trained_at": artifact["trained_at"],
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    print(f"Saved best pipeline -> {BEST_MODEL_PATH}")
    print(f"Saved metrics       -> {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    main()
