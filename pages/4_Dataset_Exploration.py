"""Page: Dataset Exploration - interactive EDA on the raw dataset."""
import streamlit as st

from src.charts import (class_distribution, correlation_heatmap, feature_box, feature_histogram,
                        missing_bar, missing_matrix, target_correlation_bar)
from src.config import CLASS_NAMES, FEATURE_INFO, FEATURES, TARGET
from src.eda import outlier_table, summary_statistics
from src.ui import footer, get_raw_data, kpi_row

st.title("🔎 Dataset Exploration")
df = get_raw_data()
st.write("Water Potability dataset ([Hugging Face](https://huggingface.co/datasets/revis77/water_potability)): "
         "each row is one water sample with nine measurements and a label "
         "(1 = potable, 0 = non-potable). Everything below is computed live from the data.")

kpi_row([{"label": "Samples", "value": f"{len(df):,}"},
         {"label": "Features", "value": len(FEATURES)},
         {"label": "Rows with missing values", "value": f"{df[FEATURES].isna().any(axis=1).sum():,}",
          "sub": f"{df[FEATURES].isna().any(axis=1).mean():.1%} of all rows"},
         {"label": "Duplicate rows", "value": f"{df.duplicated().sum():,}"}])

tabs = st.tabs(["Preview", "Statistics", "Missing values", "Distributions", "Correlations", "Outliers"])

with tabs[0]:
    left, right = st.columns([2, 1])
    with left:
        which = st.radio("Show", ["All", "Potable only", "Non-potable only"], horizontal=True)
    with right:
        n = st.slider("Rows", 5, 100, 15)
    view = df if which == "All" else df[df[TARGET] == (1 if which == "Potable only" else 0)]
    st.dataframe(view.head(n).rename(columns={f: FEATURE_INFO[f]["label"] for f in FEATURES}))
    st.plotly_chart(class_distribution(df), theme=None)
    share = df[TARGET].value_counts(normalize=True)
    st.caption(f"The classes are imbalanced ({share.get(0, 0):.0%} non-potable / "
               f"{share.get(1, 0):.0%} potable), so models were trained with class "
               "weights and judged on more than accuracy.")

with tabs[1]:
    st.markdown("**Descriptive statistics** (missing values ignored)")
    st.dataframe(summary_statistics(df).rename(index=lambda f: FEATURE_INFO[f]["label"]))
    st.markdown("**Average value by class**")
    by_class = df.groupby(TARGET)[FEATURES].agg(["mean", "std"]).T.round(3)
    by_class.columns = [CLASS_NAMES[c] for c in by_class.columns]
    st.dataframe(by_class)
    st.caption("The class averages are almost identical, so a single threshold on one feature "
               "cannot separate potable from non-potable water. The differences are in the "
               "*spread* (e.g. pH std), which tree models can use.")

with tabs[2]:
    left, right = st.columns(2)
    with left:
        st.markdown("**Missing values per feature**")
        st.plotly_chart(missing_bar(df), theme=None)
    with right:
        st.markdown("**Where values are missing**")
        st.plotly_chart(missing_matrix(df), theme=None)
    rate = df.groupby(TARGET)[["ph", "Sulfate", "Trihalomethanes"]].apply(lambda g: g.isna().mean() * 100)
    rate.index = [CLASS_NAMES[i] for i in rate.index]
    st.markdown("**Missing % by class** - similar rates mean missingness does not leak the label:")
    st.dataframe(rate.round(2).rename(columns=lambda f: FEATURE_INFO[f]["label"]))
    st.caption("Treatment: missing values are filled with the **training-set median** inside the "
               "model pipeline (after the train/test split) to avoid data leakage.")

with tabs[3]:
    feat = st.selectbox("Feature", FEATURES, format_func=lambda f: FEATURE_INFO[f]["label"])
    left, right = st.columns([1.6, 1])
    with left:
        st.plotly_chart(feature_histogram(df, feat), theme=None)
    with right:
        st.plotly_chart(feature_box(df, feat), theme=None)

with tabs[4]:
    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("**Correlation matrix (Pearson)**")
        st.plotly_chart(correlation_heatmap(df), theme=None)
    with right:
        st.markdown("**Correlation with Potability**")
        st.plotly_chart(target_correlation_bar(df), theme=None)
        max_r = df[FEATURES].corrwith(df[TARGET]).abs().max()
        st.caption(f"All correlations are very weak (largest |r| = {max_r:.3f}). Correlation only measures "
                   "straight-line relationships; the SHAP page shows the model found curved "
                   "patterns instead (e.g. neutral pH → potable).")

with tabs[5]:
    st.markdown("**Outliers by the IQR rule** (below Q1 − 1.5·IQR or above Q3 + 1.5·IQR)")
    out = outlier_table(df).rename(index=lambda f: FEATURE_INFO[f]["label"])
    st.dataframe(out)
    st.caption("Outliers were **kept**: they are physically possible readings (no negative values, "
               "pH within 0-14), tree models are robust to them, and the median imputer is not "
               "affected by them.")

footer()
