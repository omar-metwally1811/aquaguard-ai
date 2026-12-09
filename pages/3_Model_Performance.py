"""Page: Model Performance - comparison of all trained models (from saved metrics)."""
import pandas as pd
import streamlit as st

from src.charts import confusion_heatmap, metric_comparison, roc_curves
from src.ui import footer, get_improvement_experiments, get_metrics, kpi_row, pct

st.title("📊 Model Performance")
metrics = get_metrics()
models = metrics["models"]
best_name = metrics["best_model"]
best = models[best_name]["test"]

st.write(f"Three algorithms were tuned with **5-fold stratified cross-validation** on the "
         f"training set ({metrics['n_train']:,} samples) and evaluated once on the held-out "
         f"test set ({metrics['n_test']:,} samples). The best model, **{best_name}**, was chosen by "
         f"the highest mean cross-validated **ROC-AUC**, so the test set played no part in the choice.")

kpi_row([{"label": "Accuracy", "value": pct(best["accuracy"])},
         {"label": "Precision", "value": f"{best['precision']:.3f}"},
         {"label": "Recall", "value": f"{best['recall']:.3f}"},
         {"label": "F1-score", "value": f"{best['f1']:.3f}"},
         {"label": "ROC-AUC", "value": f"{best['roc_auc']:.3f}"}])
st.caption(f"Best model ({best_name}) on the test set. Precision, recall and F1 refer to "
           f"the **Potable** class.")

tab_cmp, tab_cm, tab_roc, tab_improve, tab_detail = st.tabs(
    ["Comparison", "Confusion matrices", "ROC curves", "Improvement attempts", "Details & baselines"])

# ------------------------------------------------------------------ comparison
with tab_cmp:
    st.plotly_chart(metric_comparison(metrics), theme=None)
    rows = []
    for name, r in models.items():
        rows.append({"Model": ("⭐ " if name == best_name else "") + name,
                     "CV ROC-AUC (mean ± std)": f"{r['cv']['roc_auc']['mean']:.3f} ± {r['cv']['roc_auc']['std']:.3f}",
                     "Accuracy": r["test"]["accuracy"], "Precision": r["test"]["precision"],
                     "Recall": r["test"]["recall"], "F1": r["test"]["f1"],
                     "ROC-AUC": r["test"]["roc_auc"]})
    st.dataframe(pd.DataFrame(rows).round(4), hide_index=True)
    st.markdown("""
**Why ROC-AUC to choose the model?** ROC-AUC measures how well a model *ranks* potable samples above
non-potable ones, independent of the 50% decision threshold. F1 alone can be misleading here:
a useless model that answers "potable" for every sample already gets a high F1 (see *Details & baselines*).
""")

# ------------------------------------------------------------------ confusion matrices
with tab_cm:
    st.markdown("Rows = the actual class, columns = what the model predicted. The diagonal "
                "(top-left, bottom-right) are correct predictions.")
    cols = st.columns(len(models))
    for col, (name, r) in zip(cols, models.items()):
        with col:
            st.plotly_chart(confusion_heatmap(r["test"]["confusion_matrix"], name), theme=None)
    cm = models[best_name]["test"]["confusion_matrix"]
    st.info(f"**Reading the best model:** of {cm[0][0] + cm[0][1]} truly non-potable samples, "
            f"{cm[0][1]} were wrongly called potable (the dangerous error). Of "
            f"{cm[1][0] + cm[1][1]} truly potable samples, {cm[1][1]} were found.", icon="💡")

# ------------------------------------------------------------------ ROC
with tab_roc:
    st.plotly_chart(roc_curves(metrics), theme=None)
    st.markdown("The ROC curve shows the trade-off between finding potable samples (y-axis) and "
                "wrongly calling non-potable samples potable (x-axis) as the threshold changes. "
                "The dashed diagonal is random guessing (AUC 0.5); a perfect model would hug the "
                "top-left corner (AUC 1.0).")

# ------------------------------------------------------------------ improvement attempts
with tab_improve:
    exp = get_improvement_experiments()
    if exp is None:
        st.info("No improvement experiments yet. Run this from the project folder, then reload:\n\n"
                "```\n.venv/bin/python -m src.experiments\n```", icon="ℹ️")
    else:
        st.markdown("Could a different approach beat the selected model? Each idea below was scored "
                    "with the **same 5-fold cross-validation on the training set**, then checked "
                    "once on the test set. The saved model was **not** changed.")
        ex = pd.DataFrame(exp["experiments"])
        ref = ex.iloc[0]
        ex["Change vs selected (CV)"] = ex["cv_roc_auc_mean"] - ref["cv_roc_auc_mean"]
        st.dataframe(pd.DataFrame({
            "Idea": ex["name"], "What it does": ex["description"],
            "CV ROC-AUC (mean ± std)": [f"{m:.3f} ± {s:.3f}" for m, s in
                                        zip(ex["cv_roc_auc_mean"], ex["cv_roc_auc_std"])],
            "Change vs selected (CV)": ex["Change vs selected (CV)"].map("{:+.3f}".format),
            "Test ROC-AUC": ex["test_roc_auc"].round(3),
            "Test accuracy": ex["test_accuracy"].round(3)}), hide_index=True)
        gains = ex["Change vs selected (CV)"].iloc[1:]
        best_alt = ex.iloc[1:].loc[gains.idxmax()]
        st.info(f"**Conclusion:** the best alternative ({best_alt['name']}) gains only "
                f"{gains.max():+.3f} CV ROC-AUC, no bigger than the normal variation between folds "
                f"(± {ref['cv_roc_auc_std']:.3f} for the selected model), and that gain does not "
                f"carry over to the test set ({best_alt['test_roc_auc']:.3f} vs "
                f"{ref['test_roc_auc']:.3f}). We kept the simpler, easier-to-explain Random Forest. "
                f"The limit is the data: no feature is strongly related to potability.", icon="💡")

        st.markdown("#### Changing the decision threshold")
        st.markdown("The model says *potable* when P(potable) ≥ threshold. A lower threshold finds "
                    "more potable samples (higher recall) but also calls more unsafe water potable "
                    "(lower precision). The alternative threshold was chosen on training data only.")
        th = pd.DataFrame(exp["thresholds"]).rename(columns={
            "rule": "Rule", "threshold": "Threshold", "accuracy": "Accuracy",
            "precision": "Precision", "recall": "Recall", "f1": "F1"})
        st.dataframe(th.round(3), hide_index=True)
        st.caption("We keep 0.5: calling unsafe water *potable* is the more dangerous mistake, so "
                   "we do not trade precision for recall. Precision/recall/F1 refer to the Potable class.")

# ------------------------------------------------------------------ details
with tab_detail:
    st.markdown("#### Overfitting check")
    st.dataframe(pd.DataFrame([{
        "Model": n, "Train ROC-AUC": r["cv"]["train_roc_auc"],
        "CV ROC-AUC": r["cv"]["roc_auc"]["mean"], "Test ROC-AUC": r["test"]["roc_auc"]}
        for n, r in models.items()]).round(4), hide_index=True)
    st.caption("Tree ensembles fit their training data almost perfectly; what matters is that the "
               "cross-validation and test scores agree, which shows the result generalises.")

    st.markdown("#### Baselines (what a model must beat)")
    st.dataframe(pd.DataFrame(metrics["baselines"]).T.round(4).rename_axis("Strategy"))

    st.markdown("#### Best hyperparameters (from grid search)")
    for name, r in models.items():
        st.markdown(f"**{name}:** " + ", ".join(f"`{k}={v}`" for k, v in r["best_params"].items()))

    st.markdown("#### Classification report")
    sel = st.selectbox("Model", list(models), index=list(models).index(best_name))
    rep = pd.DataFrame(models[sel]["test"]["classification_report"]).T
    st.dataframe(rep.round(3))

footer()
