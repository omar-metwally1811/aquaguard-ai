"""
Prediction logic used by the Streamlit app (kept separate from the UI so it
can be tested without a browser).

    validate_input()  -> checks the user's 9 measurements
    predict()         -> runs the saved pipeline and returns class + probabilities
"""
import math
from dataclasses import dataclass, field

import pandas as pd

from src.config import CLASS_NAMES, FEATURE_INFO, FEATURES

# Hard physical limits: values outside these are rejected, not just warned about.
HARD_LIMITS = {"ph": (0.0, 14.0)}
MAX_MISSING_ALLOWED = 4   # more than this -> too much guessing by the imputer
MANY_OUT_OF_RANGE = 3     # this many unusual values -> one prominent overall warning


@dataclass
class ValidationResult:
    data: pd.DataFrame | None                       # 1-row DataFrame ready for the model
    errors: list[str] = field(default_factory=list)  # block the prediction
    warnings: list[str] = field(default_factory=list)  # prediction allowed, but flagged
    missing: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _to_float(value):
    """Convert user input to float; None / '' / NaN mean 'missing'."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ValueError
    if math.isnan(f):
        return None
    if math.isinf(f):
        raise ValueError
    return f


def validate_input(values: dict, feature_ranges: dict | None = None) -> ValidationResult:
    """
    values: {feature_name: number or None}. None = measurement not available.
    feature_ranges: {feature: [min, max]} seen during training (for warnings).
    """
    errors, warnings_, missing, clean = [], [], [], {}

    unknown = set(values) - set(FEATURES)
    if unknown:
        errors.append(f"Unknown fields: {sorted(unknown)}")

    for f in FEATURES:
        label = FEATURE_INFO[f]["label"]
        try:
            v = _to_float(values.get(f))
        except ValueError:
            errors.append(f"{label}: '{values.get(f)}' is not a valid number.")
            continue
        if v is None:
            missing.append(f)
            clean[f] = float("nan")
            continue
        if v < 0:
            errors.append(f"{label} cannot be negative (got {v}).")
            continue
        if f in HARD_LIMITS:
            lo, hi = HARD_LIMITS[f]
            if not lo <= v <= hi:
                errors.append(f"{label} must be between {lo} and {hi} (got {v}).")
                continue
        if feature_ranges and f in feature_ranges:
            lo, hi = feature_ranges[f]
            if v < lo or v > hi:
                warnings_.append(
                    f"{label} = {v:,.2f} is outside the training data range "
                    f"({lo:,.2f} - {hi:,.2f}); the prediction is less reliable.")
        clean[f] = v

    if len(missing) == len(FEATURES):
        errors.append("All measurements are missing - please enter at least some values.")
    elif len(missing) > MAX_MISSING_ALLOWED:
        errors.append(f"{len(missing)} measurements are missing; at most "
                      f"{MAX_MISSING_ALLOWED} can be left empty.")
    elif missing:
        names = ", ".join(FEATURE_INFO[m]["label"] for m in missing)
        warnings_.append(f"Missing: {names}. These will be filled with the training "
                         "median, exactly like missing values during training.")

    n_out = sum("outside the training data range" in w for w in warnings_)
    if n_out >= MANY_OUT_OF_RANGE:
        warnings_.insert(0, f"{n_out} of 9 values are outside the range seen during training. "
                            "This sample is unlike anything the model learned from, so the "
                            "prediction below should NOT be trusted.")

    data = pd.DataFrame([clean], columns=FEATURES) if not errors else None
    return ValidationResult(data=data, errors=errors, warnings=warnings_, missing=missing)


def predict(artifact: dict, data: pd.DataFrame) -> dict:
    """Run the saved pipeline (imputer + model) on validated data."""
    if data is None or len(data) != 1:
        raise ValueError("predict() expects exactly one validated row.")
    pipeline = artifact["pipeline"]
    threshold = artifact.get("threshold", 0.5)
    proba = pipeline.predict_proba(data[FEATURES])[0]
    p_potable = float(proba[1])
    label = int(p_potable >= threshold)
    return {
        "label": label,
        "class_name": CLASS_NAMES[label],
        "p_potable": p_potable,
        "p_non_potable": float(proba[0]),
        "confidence": max(p_potable, 1 - p_potable),
        "threshold": threshold,
    }
