"""Page: Water Quality Prediction - input form, prediction, live SHAP explanation."""
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from src.charts import contributions_bar, probability_gauge
from src.config import CLASS_NAMES, FEATURE_INFO, FEATURES
from src.explainability import describe_single, explain_single, plot_waterfall
from src.prediction import MAX_MISSING_ALLOWED, predict, validate_input
from src.ui import footer, get_artifact, get_explainer, get_metrics, get_split, pct

st.title("💧 Water Quality Prediction")
st.write("Enter the nine measurements of a water sample. The trained model predicts whether "
         "it is **potable** and SHAP explains which measurements drove that decision.")

artifact = get_artifact()
explainer = get_explainer()
X_train, X_test, y_train, y_test = get_split()
medians = X_train.median()
p5, p95 = X_train.quantile(0.05), X_train.quantile(0.95)


# ------------------------------------------------------------------ presets
def load_values(values: dict, missing: list, source: str, actual=None):
    for f in FEATURES:
        v = values.get(f)
        st.session_state[f"in_{f}"] = float(medians[f] if v is None or np.isnan(v) else v)
    st.session_state["in_missing"] = [FEATURE_INFO[m]["label"] for m in missing]
    st.session_state["source"] = source
    st.session_state["actual"] = actual


if "in_ph" not in st.session_state:
    load_values(medians.to_dict(), [], "Training-set medians")


@st.cache_data(show_spinner=False)
def example_rows(trained_at: str):
    """Real test-set samples the model is most confident about (computed, not hardcoded)."""
    proba = artifact["pipeline"].predict_proba(X_test)[:, 1]
    complete = X_test.notna().all(axis=1).values
    idx = np.arange(len(X_test))
    pot = idx[complete & (y_test.values == 1)]
    non = idx[complete & (y_test.values == 0)]
    return int(pot[np.argmax(proba[pot])]), int(non[np.argmin(proba[non])])


best_pot, best_non = example_rows(artifact["trained_at"])


def use_test_row(i: int, source: str):
    row = X_test.iloc[i]
    load_values(row.to_dict(), [f for f in FEATURES if np.isnan(row[f])],
                f"{source} (test sample #{X_test.index[i]})", CLASS_NAMES[int(y_test.iloc[i])])


st.markdown("**Quick fill:**")
b1, b2, b3, b4 = st.columns(4)
if b1.button("Typical values (medians)", width="stretch"):
    load_values(medians.to_dict(), [], "Training-set medians")
if b2.button("🎲 Random test sample", width="stretch"):
    use_test_row(int(np.random.default_rng().integers(len(X_test))), "Random")
if b3.button("Example: likely potable", width="stretch"):
    use_test_row(best_pot, "Most confident potable example")
if b4.button("Example: likely non-potable", width="stretch"):
    use_test_row(best_non, "Most confident non-potable example")
st.caption(f"Current values: {st.session_state['source']}"
           + (f" · actual label in dataset: **{st.session_state['actual']}**"
              if st.session_state.get("actual") else ""))

# ------------------------------------------------------------------ form
with st.form("prediction_form"):
    cols = st.columns(3)
    for i, f in enumerate(FEATURES):
        info = FEATURE_INFO[f]
        unit = f" ({info['unit']})" if info["unit"] else ""
        with cols[i % 3]:
            st.number_input(
                f"{info['label']}{unit}", key=f"in_{f}", min_value=0.0,
                max_value=14.0 if f == "ph" else None,
                step=0.1 if f in ("ph", "Turbidity", "Chloramines") else 1.0, format="%.3f",
                help=f"Typical range in the data (5th-95th percentile): "
                     f"{p5[f]:,.2f} - {p95[f]:,.2f}{unit}")
    st.multiselect(
        "Measurements not available (optional)",
        [FEATURE_INFO[f]["label"] for f in FEATURES], key="in_missing",
        help=f"Selected measurements are treated as missing and filled with the training median "
             f"(max {MAX_MISSING_ALLOWED}).")
    submitted = st.form_submit_button("🔍 Predict potability", type="primary", width="stretch")

if submitted:
    missing_labels = set(st.session_state["in_missing"])
    values = {f: (None if FEATURE_INFO[f]["label"] in missing_labels else st.session_state[f"in_{f}"])
              for f in FEATURES}
    st.session_state["last_values"] = values

values = st.session_state.get("last_values")
if values is None:
    st.info("Fill in the measurements (or use a quick-fill button) and press **Predict potability**.")
    footer()
    st.stop()

# ------------------------------------------------------------------ validate + predict
check = validate_input(values, artifact["feature_ranges"])
for e in check.errors:
    st.error(e)
if not check.ok:
    footer()
    st.stop()
for w in check.warnings:
    st.warning(w)

try:
    result = predict(artifact, check.data)
    table = explain_single(explainer, check.data)
except Exception as e:
    st.error(f"Prediction failed: {e}")
    st.stop()

st.session_state["last_prediction"] = {"data": check.data, "result": result}

st.divider()
st.subheader("Result")
left, right = st.columns([1, 1.2])
with left:
    css = "potable" if result["label"] == 1 else "nonpotable"
    icon = "✅" if result["label"] == 1 else "⚠️"
    st.markdown(
        f'<div class="result {css}"><div class="small">The model classifies this sample as</div>'
        f'<div class="big">{icon} {result["class_name"]}</div>'
        f'<div class="small">P(potable) = {pct(result["p_potable"])} · '
        f'P(non-potable) = {pct(result["p_non_potable"])}</div></div>',
        unsafe_allow_html=True)
    st.write("")
    conf = result["confidence"]
    level = "low" if conf < 0.6 else "moderate" if conf < 0.75 else "high"
    st.markdown(f"**Model confidence:** {pct(conf)} ({level}).")
    st.caption(f"Decision rule: Potable if P(potable) ≥ {result['threshold']:.0%}. "
               f"The model ({artifact['model_name']}) reaches a test ROC-AUC of "
               f"{get_metrics()['models'][artifact['model_name']]['test']['roc_auc']:.3f}, "
               f"so treat predictions near 50% as uncertain.")
with right:
    st.plotly_chart(probability_gauge(result["p_potable"], result["threshold"]), theme=None)

# ------------------------------------------------------------------ explanation
st.subheader("Why did the model decide this?")
st.markdown(describe_single(table, explainer.base_value,
                            float(explainer.model_output(check.data)[0]), explainer.output_units))

tab1, tab2, tab3 = st.tabs(["Feature contributions", "Step-by-step (waterfall)", "Table"])
with tab1:
    st.plotly_chart(contributions_bar(table, explainer.output_units), theme=None)
    st.caption("Blue bars push the prediction towards **Potable**, orange bars towards "
               "**Non-potable**. Longer bar = bigger influence. Hover for exact values.")
with tab2:
    fig = plot_waterfall(table, explainer.base_value,
                         float(explainer.model_output(check.data)[0]), explainer.output_units)
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Start at the average prediction (dashed line); each measurement moves it left "
               "or right; the final position is this sample's prediction.")
with tab3:
    show = table.assign(
        **{"Value": table["value"].round(3),
           "SHAP": table["shap"].round(4),
           "Filled?": np.where(table["was_missing"], "yes", "")})
    st.dataframe(show[["label", "Value", "unit", "Filled?", "SHAP", "direction"]]
                 .rename(columns={"label": "Measurement", "unit": "Unit", "direction": "Effect"}),
                 hide_index=True)
    st.caption(f"Check: base value {explainer.base_value:.4f} + sum of SHAP values "
               f"{table['shap'].sum():+.4f} = {explainer.base_value + table['shap'].sum():.4f} "
               f"= model's P(potable) {result['p_potable']:.4f}")

st.page_link("pages/2_Explainable_AI.py", label="See how the model behaves on all test samples →",
             icon=":material/psychology:")
footer()
