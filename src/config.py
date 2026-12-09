"""
Central configuration for AquaGuard AI.

Every other module imports paths and constants from here, so if you move a
folder or rename a column you only change it in ONE place.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
# PROJECT_ROOT = the AquaGuard_AI folder (this file lives in AquaGuard_AI/src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "water_potability.csv"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_URL = (
    "https://huggingface.co/datasets/revis77/water_potability/"
    "resolve/main/water_potability.csv"
)

# ---------------------------------------------------------------- columns
# The nine input measurements, in the exact order used everywhere
# (training, prediction form, SHAP plots).
FEATURES = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]
TARGET = "Potability"
CLASS_NAMES = {0: "Non-potable", 1: "Potable"}

# Human-friendly names + units for the UI and plots.
FEATURE_INFO = {
    "ph":              {"label": "pH",               "unit": ""},   # pH has no unit (scale 0-14)
    "Hardness":        {"label": "Hardness",         "unit": "mg/L"},
    "Solids":          {"label": "Total Dissolved Solids", "unit": "ppm"},
    "Chloramines":     {"label": "Chloramines",      "unit": "ppm"},
    "Sulfate":         {"label": "Sulfate",          "unit": "mg/L"},
    "Conductivity":    {"label": "Conductivity",     "unit": "uS/cm"},
    "Organic_carbon":  {"label": "Organic Carbon",   "unit": "ppm"},
    "Trihalomethanes": {"label": "Trihalomethanes",  "unit": "ug/L"},
    "Turbidity":       {"label": "Turbidity",        "unit": "NTU"},
}

# ---------------------------------------------------------------- ML settings
RANDOM_STATE = 42   # fixed seed -> results are reproducible
TEST_SIZE = 0.20    # 80% train / 20% test


def label_with_unit(col: str) -> str:
    """'Hardness (mg/L)', or just 'pH' for features without a unit."""
    info = FEATURE_INFO[col]
    return f"{info['label']} ({info['unit']})" if info["unit"] else info["label"]
