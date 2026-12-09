"""
AquaGuard AI - rebuild EVERYTHING from scratch, in the correct order.

    .venv/bin/python run_pipeline.py            # full rebuild
    .venv/bin/python run_pipeline.py --test     # full rebuild + run all tests

Steps:
  1. Download the dataset (if missing)           -> data/raw/water_potability.csv
  2. Exploratory data analysis                   -> reports/figures/eda_*.png, reports/eda_summary.json
  3. Train + tune + compare 3 models             -> models/best_model.joblib, models/metrics.json
  4. Evaluation figures                          -> reports/figures/{model_comparison,confusion_matrices,roc_curves}.png
  5. SHAP explanations                           -> models/shap_global.joblib, reports/figures/shap_*.png
  6. Improvement experiments (alternatives)      -> reports/improvement_experiments.json
After this, start the app with:  .venv/bin/streamlit run app.py
"""
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(line_buffering=True)  # print in order even when output is piped


def step(n, title):
    print(f"\n{'=' * 70}\nSTEP {n}/6  {title}\n{'=' * 70}")
    return time.time()


def main(run_tests: bool):
    total = time.time()

    t = step(1, "Dataset")
    from src.config import RAW_DATA_PATH
    from src.data_loader import download_dataset, load_raw_data
    download_dataset()
    df = load_raw_data()
    print(f"{RAW_DATA_PATH.relative_to(ROOT)}: {df.shape[0]} rows x {df.shape[1]} columns "
          f"({time.time() - t:.1f}s)")

    t = step(2, "Exploratory data analysis")
    from src.eda import run_eda
    summary = run_eda(df)
    print(f"{summary['n_samples']} samples, {summary['rows_with_missing']} rows with missing "
          f"values, {summary['duplicates']} duplicates ({time.time() - t:.1f}s)")

    t = step(3, "Train and compare models (5-fold CV grid search)")
    from src import train
    metrics = train.main()
    print(f"({time.time() - t:.1f}s)")

    t = step(4, "Evaluation figures")
    from src.evaluation import comparison_table, save_figures
    save_figures(metrics)
    print(comparison_table(metrics).to_string())
    print(f"({time.time() - t:.1f}s)")

    t = step(5, "SHAP explanations")
    from src.data_preprocessing import get_train_test_data
    from src.explainability import build_global_cache, global_importance
    from src.explainability import save_figures as save_shap_figures
    explainer, cache = build_global_cache()
    _, X_test, _, _ = get_train_test_data()
    save_shap_figures(explainer, cache, X_test)
    imp = global_importance(cache["shap_values"]).head(3)
    print("Top features: " + ", ".join(f"{r.label} ({r.share_pct:.1f}%)" for r in imp.itertuples()))
    print(f"Additivity check: {cache['additivity_error']:.1e} ({time.time() - t:.1f}s)")

    t = step(6, "Improvement experiments (could another approach do better?)")
    from src import experiments
    experiments.main()
    print(f"({time.time() - t:.1f}s)")

    print(f"\nPipeline finished in {time.time() - total:.0f}s.")
    if run_tests:
        print("\nRunning tests...")
        code = subprocess.call([sys.executable, str(ROOT / "run_tests.py")], cwd=ROOT)
        if code:
            sys.exit(code)
    print("Start the app with:  .venv/bin/streamlit run app.py")


if __name__ == "__main__":
    main(run_tests="--test" in sys.argv)
