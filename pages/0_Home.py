"""Page: Home dashboard - project overview with live numbers from saved results."""
import streamlit as st

from src.config import FEATURES, TARGET
from src.explainability import global_importance
from src.ui import card, footer, get_metrics, get_raw_data, get_shap_cache, hero, kpi_row, pct

hero("💧 AquaGuard AI",
     "Explainable water-quality prediction. Enter nine water measurements, get a "
     "potability prediction from a trained machine-learning model, and see <b>why</b> "
     "the model decided that, using SHAP explanations.")

df = get_raw_data()
metrics = get_metrics()
best_name = metrics["best_model"]
best = metrics["models"][best_name]["test"]
counts = df[TARGET].value_counts()

# ------------------------------------------------------------------ KPIs
base_acc = metrics["baselines"]["Always non-potable"]["accuracy"]
kpi_row([
    {"label": "Dataset samples", "value": f"{len(df):,}",
     "sub": f"{counts.get(1, 0):,} potable · {counts.get(0, 0):,} non-potable"},
    {"label": "Best model", "value": best_name,
     "sub": f"chosen by cross-validated {metrics['selection_metric'].replace('_', '-').upper()}"},
    {"label": "Test accuracy", "value": pct(best["accuracy"]),
     "sub": f"{(best['accuracy'] - base_acc) * 100:+.1f} pp vs. always 'non-potable'",
     "tone": "good" if best["accuracy"] > base_acc else "bad"},
    {"label": "Test F1-score", "value": f"{best['f1']:.3f}", "sub": "Potable class"},
    {"label": "Test ROC-AUC", "value": f"{best['roc_auc']:.3f}", "sub": "0.5 = random · 1.0 = perfect"},
])

st.caption(f"All numbers are computed from the saved model and the held-out test set "
           f"({metrics['n_test']} samples never seen during training). Model trained "
           f"{metrics['trained_at'].replace('T', ' ')}.")

# ------------------------------------------------------------------ how it works
st.subheader("How the system works")
cols = st.columns(4)
steps = [
    ("1 · Data", "Real-world dataset",
     f"{len(df):,} water samples, {len(FEATURES)} measurements each (pH, hardness, solids, "
     "chloramines, sulfate, conductivity, organic carbon, trihalomethanes, turbidity)."),
    ("2 · Preprocessing", "Clean & prepare",
     "Stratified 80/20 split, then missing values filled with the training median inside a "
     "scikit-learn pipeline, so no information leaks from the test set."),
    ("3 · Machine learning", "Train & compare",
     f"Logistic Regression, Random Forest and Gradient Boosting tuned with 5-fold "
     f"cross-validation. Best: <b>{best_name}</b>."),
    ("4 · Explainable AI", "Explain with SHAP",
     "SHAP splits every prediction into per-feature contributions, showing which "
     "measurements pushed the result towards potable or non-potable."),
]
for col, (step, title, body) in zip(cols, steps):
    with col:
        card(title, body, step)

# ------------------------------------------------------------------ key insights
st.subheader("Key findings")
left, right = st.columns([1.1, 1])
with left:
    try:
        cache = get_shap_cache()
        imp = global_importance(cache["shap_values"]).head(3)
        st.markdown("**Most influential measurements (global SHAP importance):**")
        for i, r in enumerate(imp.itertuples(), 1):
            st.markdown(f"{i}. **{r.label}** - {r.share_pct:.1f}% of the model's total impact")
    except Exception as e:  # explanations are optional for the home page
        st.warning(f"SHAP summary unavailable: {e}")
    lr = metrics["models"].get("Logistic Regression")
    if lr:
        st.markdown(
            f"**Non-linear patterns matter:** a linear model (Logistic Regression) reaches only "
            f"ROC-AUC {lr['test']['roc_auc']:.3f}, while tree models find patterns such as "
            f"*'pH in the neutral range is linked to potable water'*.")
with right:
    st.markdown("**Explore the app**")
    st.page_link("pages/1_Prediction.py", label="Predict a water sample", icon=":material/water_drop:")
    st.page_link("pages/2_Explainable_AI.py", label="See how the model thinks (SHAP)", icon=":material/psychology:")
    st.page_link("pages/3_Model_Performance.py", label="Compare the three models", icon=":material/monitoring:")
    st.page_link("pages/4_Dataset_Exploration.py", label="Explore the dataset", icon=":material/table_chart:")

footer()
