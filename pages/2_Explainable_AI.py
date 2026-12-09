"""Page: Explainable AI - global and individual SHAP explanations."""
import matplotlib.pyplot as plt
import streamlit as st

from src.charts import contributions_bar, dependence_scatter, global_importance_bar
from src.config import CLASS_NAMES, FEATURE_INFO, FEATURES
from src.explainability import (describe_global, describe_single, explain_single,
                                global_importance, plot_shap_bar, plot_summary_beeswarm,
                                plot_waterfall)
from src.ui import footer, get_artifact, get_explainer, get_shap_cache, get_split, kpi_row, pct

st.title("🧠 Explainable AI (SHAP)")

artifact = get_artifact()
explainer = get_explainer()
cache = get_shap_cache()
X_train, X_test, y_train, y_test = get_split()
sv, Xd, mask = cache["shap_values"], cache["X_display"], cache["missing_mask"]
units = cache["output_units"]

with st.expander("📘 What is SHAP? (simple explanation)", expanded=True):
    st.markdown(f"""
Imagine the nine measurements are **players in a team**, and the team's "score" is the model's
predicted probability that the water is potable. **SHAP** (SHapley Additive exPlanations) uses an
idea from game theory, *Shapley values*, to fairly share that score between the players.

* The model's **average prediction** over the data is the **base value**: **{pct(cache['base_value'])}**.
* For one sample, every measurement gets a **SHAP value**: how much it moved the prediction
  **up (towards Potable)** or **down (towards Non-potable)** from that base value.
* The SHAP values always add up exactly: **base value + sum of SHAP values = the model's prediction.**

We use SHAP's **TreeExplainer**, which reads the actual trees inside our trained
**{artifact['model_name']}**, so these explanations describe *this exact model*, not an approximation.
""")
    st.success(f"Verified: over all {len(sv)} test samples, |base + sum(SHAP) − model output| "
               f"is at most **{cache['additivity_error']:.1e}** (rounding error only).", icon="✅")

tab_global, tab_summary, tab_effects, tab_single = st.tabs(
    ["Global importance", "Summary plot", "Feature effects", "Individual prediction"])

# ------------------------------------------------------------------ global
with tab_global:
    imp = global_importance(sv)
    st.markdown("**Which measurements matter most overall?** The bar length is the average "
                "absolute SHAP value over all test samples, i.e. how much a feature typically "
                "moves the prediction (in either direction).")
    st.plotly_chart(global_importance_bar(imp), theme=None)
    st.markdown("**What the top features do (in plain language):**")
    for line in describe_global(sv, Xd, mask, top_n=3):
        st.markdown(f"- {line}")
    st.caption("Ranges come from splitting the real (not filled-in) test values into five "
               "equal-sized groups and checking the average SHAP value of each group.")
    with st.expander("SHAP library bar plot (same numbers, SHAP's own style)"):
        fig = plot_shap_bar(sv, Xd)
        st.pyplot(fig)
        plt.close(fig)
    with st.expander("Importance table"):
        st.dataframe(imp.rename(columns={"label": "Measurement", "mean_abs_shap": "Mean |SHAP|",
                                         "share_pct": "Share of impact (%)"})
                     [["Measurement", "Mean |SHAP|", "Share of impact (%)"]].round(4),
                     hide_index=True)

# ------------------------------------------------------------------ beeswarm
with tab_summary:
    st.markdown("""
**How to read the SHAP summary plot:**
* Each **row** is a measurement, sorted by importance. Each **dot** is one test sample.
* **Horizontal position** = SHAP value: right of 0 pushes towards **Potable**, left towards **Non-potable**.
* **Colour** = the measured value: light blue = low, dark blue = high.
* If light and dark dots appear on **both** sides, the effect is **non-linear**: e.g. for pH,
  both very low and very high values push towards non-potable.
""")

    @st.cache_resource(show_spinner="Drawing summary plot...")
    def beeswarm(trained_at):
        return plot_summary_beeswarm(sv, Xd)

    st.pyplot(beeswarm(artifact["trained_at"]))

# ------------------------------------------------------------------ dependence
with tab_effects:
    st.markdown("**How does the model react to one measurement?** Each dot is a test sample: "
                "x = its measured value, y = that measurement's SHAP value.")
    order = list(global_importance(sv)["feature"])
    feat = st.selectbox("Measurement", order, format_func=lambda f: FEATURE_INFO[f]["label"])
    st.plotly_chart(dependence_scatter(feat, sv, Xd, mask), theme=None)
    st.caption("Grey dots were missing in the data and filled with the training median, so they "
               "all sit at one x-value. Their SHAP values show the effect of a missing measurement.")

# ------------------------------------------------------------------ single
with tab_single:
    options = ["A sample from the test set"]
    if "last_prediction" in st.session_state:
        options.insert(0, "My last prediction (from the Prediction page)")
    choice = st.radio("What do you want to explain?", options, horizontal=True)

    actual = None
    if choice.startswith("My last"):
        sample = st.session_state["last_prediction"]["data"]
    else:
        i = st.slider("Test sample number", 0, len(X_test) - 1, 0)
        sample = X_test.iloc[[i]]
        actual = CLASS_NAMES[int(y_test.iloc[i])]

    table = explain_single(explainer, sample)
    p = float(artifact["pipeline"].predict_proba(sample[FEATURES])[0, 1])
    out = float(explainer.model_output(sample)[0])
    pred_label = CLASS_NAMES[int(p >= artifact.get("threshold", 0.5))]

    items = [{"label": "Prediction", "value": pred_label}, {"label": "P(potable)", "value": pct(p)}]
    if actual is not None:
        ok = actual == pred_label
        items.append({"label": "Actual label", "value": actual,
                      "sub": "✓ model was correct" if ok else "✗ model was wrong",
                      "tone": "good" if ok else "bad"})
    kpi_row(items)

    st.markdown(describe_single(table, explainer.base_value, out, units))
    left, right = st.columns(2)
    with left:
        st.plotly_chart(contributions_bar(table, units), theme=None)
    with right:
        fig = plot_waterfall(table, explainer.base_value, out, units)
        st.pyplot(fig)
        plt.close(fig)

footer()
