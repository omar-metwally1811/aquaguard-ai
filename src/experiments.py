"""
Improvement experiments for AquaGuard AI: "could a different approach do better?"

We compare the selected model against common ideas for improving it, using the
SAME train/test split and the SAME rules as training:
  - every idea is scored with 5-fold stratified cross-validation on the TRAIN set
  - every idea is then evaluated once on the test set, for reference only
  - the decision threshold is tuned on out-of-fold TRAIN predictions, never on the test set

The results are saved to reports/improvement_experiments.json and shown on the
"Model Performance" page. Nothing here changes the saved model.

Run from the project root (about 1-2 minutes):
    .venv/bin/python -m src.experiments
"""
import json
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              StackingClassifier)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (enables IterativeImputer)
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from src.data_preprocessing import get_train_test_data

EXPERIMENTS_PATH = REPORTS_DIR / "improvement_experiments.json"


class DomainFeatures(BaseEstimator, TransformerMixin):
    """Extra features inspired by the SHAP plots: distance of pH from neutral
    water, a WHO pH-range flag (6.5-8.5) and distance of Sulfate from its median."""

    def fit(self, X, y=None):
        self.sulfate_median_ = float(np.median(X["Sulfate"]))
        return self

    def transform(self, X):
        X = X.copy()
        X["ph_distance_from_7_5"] = (X["ph"] - 7.5).abs()
        X["ph_in_who_range"] = X["ph"].between(6.5, 8.5).astype(float)
        X["sulfate_distance_from_median"] = (X["Sulfate"] - self.sulfate_median_).abs()
        return X


def get_experiments(selected_pipeline):
    """Each idea is a full pipeline, so preprocessing is re-fitted inside every CV fold."""
    rf = clone(selected_pipeline.named_steps["model"])  # same Random Forest settings as the saved model

    def with_imputer(imputer, *extra):
        return Pipeline([("imputer", imputer), *extra, ("model", clone(rf))])

    svm = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                    ("model", SVC(kernel="rbf", class_weight="balanced", probability=True,
                                  random_state=RANDOM_STATE))])
    hgb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                         l2_regularization=1.0, class_weight="balanced",
                                         random_state=RANDOM_STATE)
    return {
        "Selected model (Random Forest)": (
            "The saved model, for reference.", clone(selected_pipeline)),
        "Random Forest + missing-value flags": (
            "Adds a yes/no column per feature saying whether the value was missing.",
            with_imputer(SimpleImputer(strategy="median", add_indicator=True))),
        "Random Forest + iterative imputation": (
            "Fills missing values by predicting them from the other features instead of using the median.",
            with_imputer(IterativeImputer(random_state=RANDOM_STATE))),
        "Random Forest + engineered features": (
            "Adds pH distance from 7.5, a WHO pH-range flag and Sulfate distance from its median.",
            with_imputer(SimpleImputer(strategy="median").set_output(transform="pandas"),
                         ("features", DomainFeatures()))),
        "Extra Trees": (
            "Like Random Forest but with random split points: more randomness, less variance.",
            Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("model", ExtraTreesClassifier(n_estimators=300, class_weight="balanced",
                                                     random_state=RANDOM_STATE, n_jobs=-1))])),
        "HistGradientBoosting": (
            "Fast modern gradient boosting that handles missing values natively.", hgb),
        "SVM (RBF kernel)": (
            "Support Vector Machine with a curved (RBF) decision boundary on scaled features.", svm),
        "Stacking (RF + SVM + HistGB)": (
            "A logistic regression combines the probabilities of three different models.",
            StackingClassifier([("rf", clone(selected_pipeline)), ("svm", clone(svm)), ("hgb", clone(hgb))],
                               final_estimator=LogisticRegression(), cv=5, n_jobs=-1)),
    }


def threshold_study(pipeline, X_train, y_train, X_test, y_test, cv):
    """Pick thresholds on out-of-fold TRAIN predictions, then report them on the test set."""
    oof = cross_val_predict(clone(pipeline), X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    grid = np.round(np.arange(0.30, 0.701, 0.01), 2)
    t_f1 = float(grid[np.argmax([f1_score(y_train, oof >= t) for t in grid])])
    p_test = clone(pipeline).fit(X_train, y_train).predict_proba(X_test)[:, 1]
    rows = []
    for name, t in [("Default (current app)", 0.5), ("Maximise F1 (chosen on train CV)", t_f1)]:
        y_hat = (p_test >= t).astype(int)
        rows.append({"rule": name, "threshold": t,
                     "accuracy": accuracy_score(y_test, y_hat),
                     "precision": precision_score(y_test, y_hat, zero_division=0),
                     "recall": recall_score(y_test, y_hat),
                     "f1": f1_score(y_test, y_hat)})
    return rows


def main():
    warnings.filterwarnings("ignore")
    X_train, X_test, y_train, y_test = get_train_test_data()
    selected = joblib.load(MODELS_DIR / "best_model.joblib")["pipeline"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    results = []
    for name, (description, est) in get_experiments(selected).items():
        start = time.time()
        scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        p = est.fit(X_train, y_train).predict_proba(X_test)[:, 1]
        y_hat = (p >= 0.5).astype(int)
        results.append({"name": name, "description": description,
                        "cv_roc_auc_mean": float(scores.mean()), "cv_roc_auc_std": float(scores.std()),
                        "test_roc_auc": roc_auc_score(y_test, p),
                        "test_accuracy": accuracy_score(y_test, y_hat),
                        "test_f1": f1_score(y_test, y_hat)})
        r = results[-1]
        print(f"  {name:<38} CV ROC-AUC {r['cv_roc_auc_mean']:.3f} ± {r['cv_roc_auc_std']:.3f} | "
              f"test ROC-AUC {r['test_roc_auc']:.3f}, accuracy {r['test_accuracy']:.3f} "
              f"[{time.time() - start:.0f}s]")

    thresholds = threshold_study(selected, X_train, y_train, X_test, y_test, cv)
    for t in thresholds:
        print(f"  threshold {t['threshold']:.2f} ({t['rule']}): accuracy {t['accuracy']:.3f}, "
              f"precision {t['precision']:.3f}, recall {t['recall']:.3f}, F1 {t['f1']:.3f}")

    out = {"experiments": results, "thresholds": thresholds,
           "created_at": datetime.now().isoformat(timespec="seconds")}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(EXPERIMENTS_PATH, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"Saved -> {EXPERIMENTS_PATH}")
    return out


if __name__ == "__main__":
    main()
