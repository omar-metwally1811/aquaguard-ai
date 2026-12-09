"""
Interactive Plotly charts for the Streamlit app (hover for exact values).
All charts are built from real data / saved results passed in as arguments.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import CLASS_NAMES, FEATURE_INFO, FEATURES, TARGET, label_with_unit
from src.plot_style import BLUE, BLUE_RAMP, NEUTRAL, ORANGE, RED, TEXT, TEXT_MUTED

MODEL_COLORS = {"Logistic Regression": "#00b894", "Random Forest": ORANGE,
                "Gradient Boosting": BLUE}
CLASS_COLORS = {0: ORANGE, 1: BLUE}
FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color=TEXT, size=13)


def style(fig: go.Figure, height: int = 400, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white", font=FONT, height=height,
        title=dict(text=title, font=dict(size=16, color="#0e3d7e")) if title else None,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(gridcolor="#eeeeee", zerolinecolor="#cccccc")
    fig.update_yaxes(gridcolor="#eeeeee", zerolinecolor="#cccccc")
    return fig


def label(f):
    return FEATURE_INFO[f]["label"]


# ------------------------------------------------------------------ prediction
def probability_gauge(p_potable: float, threshold: float = 0.5) -> go.Figure:
    color = BLUE if p_potable >= threshold else ORANGE
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=p_potable * 100,
        number=dict(suffix="%", font=dict(size=40, color=color)),
        title=dict(text="Probability of being potable", font=dict(size=14, color=TEXT_MUTED)),
        gauge=dict(
            axis=dict(range=[0, 100], ticksuffix="%", tickcolor=TEXT_MUTED),
            bar=dict(color=color, thickness=0.3),
            steps=[dict(range=[0, threshold * 100], color="#fde6da"),
                   dict(range=[threshold * 100, 100], color="#dbeafc")],
            threshold=dict(line=dict(color=TEXT, width=3), thickness=0.8,
                           value=threshold * 100),
        ),
    ))
    fig = style(fig, height=290)
    fig.update_layout(margin=dict(l=40, r=50, t=40, b=10))
    return fig


def contributions_bar(table: pd.DataFrame, units: str = "probability") -> go.Figure:
    t = table.iloc[::-1]
    scale = 100 if units == "probability" else 1
    suffix = " pp" if units == "probability" else ""
    ylabels = [f"{r.label} = {r.value:,.2f}" + (" (filled)" if r.was_missing else "")
               for r in t.itertuples()]
    fig = go.Figure(go.Bar(
        x=t["shap"] * scale, y=ylabels, orientation="h",
        marker_color=[BLUE if v >= 0 else ORANGE for v in t["shap"]],
        text=[f"{v * scale:+.1f}{suffix}" if units == "probability" else f"{v:+.3f}"
              for v in t["shap"]],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>SHAP: %{x:+.2f}" + suffix + "<extra></extra>",
    ))
    m = float(np.abs(t["shap"]).max() * scale) or 1
    fig.update_xaxes(range=[-m * 1.4, m * 1.4],
                     title="← towards Non-potable   |   towards Potable →"
                     + (" (percentage points)" if units == "probability" else f" ({units})"))
    fig.add_vline(x=0, line_color=TEXT_MUTED, line_width=1)
    return style(fig, height=380)


# ------------------------------------------------------------------ SHAP global
def global_importance_bar(imp: pd.DataFrame) -> go.Figure:
    t = imp.iloc[::-1]
    fig = go.Figure(go.Bar(
        x=t["mean_abs_shap"], y=t["label"], orientation="h", marker_color=BLUE,
        text=[f"{s:.1f}%" for s in t["share_pct"]], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>mean |SHAP| = %{x:.4f}<extra></extra>",
    ))
    fig.update_xaxes(title="Mean |SHAP value| = average impact on P(potable)",
                     range=[0, t["mean_abs_shap"].max() * 1.2])
    return style(fig, height=380)


def dependence_scatter(feature: str, shap_values, X_display, missing_mask) -> go.Figure:
    j = FEATURES.index(feature)
    x, y = X_display[feature].values, shap_values[:, j]
    filled = missing_mask[feature].values
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=x[~filled], y=y[~filled], mode="markers", name="Measured value",
        marker=dict(color=BLUE, size=6, opacity=0.6),
        hovertemplate=f"{label(feature)} = %{{x:,.2f}}<br>SHAP = %{{y:+.3f}}<extra></extra>"))
    if filled.any():
        fig.add_trace(go.Scattergl(
            x=x[filled], y=y[filled], mode="markers",
            name=f"Missing → filled with median ({filled.sum()})",
            marker=dict(color=TEXT_MUTED, size=6, opacity=0.5),
            hovertemplate="filled value<br>SHAP = %{y:+.3f}<extra></extra>"))
    fig.add_hline(y=0, line_color=TEXT_MUTED, line_width=1)
    fig.update_xaxes(title=label_with_unit(feature))
    fig.update_yaxes(title="SHAP value (+ = towards Potable)")
    return style(fig, height=400)


# ------------------------------------------------------------------ model performance
def metric_comparison(metrics: dict) -> go.Figure:
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    names = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    fig = go.Figure()
    for model, r in metrics["models"].items():
        vals = [r["test"][k] for k in keys]
        fig.add_trace(go.Bar(name=model, x=names, y=vals, marker_color=MODEL_COLORS.get(model),
                             text=[f"{v:.2f}" for v in vals], textposition="outside",
                             hovertemplate=model + "<br>%{x}: %{y:.4f}<extra></extra>"))
    base = metrics["baselines"]["Always non-potable"]["accuracy"]
    fig.add_shape(type="line", x0=-0.45, x1=0.45, y0=base, y1=base, xref="x", yref="y",
                  line=dict(color=TEXT, dash="dash", width=1.5))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"Always 'non-potable' accuracy ({base:.2f})",
                             line=dict(color=TEXT, dash="dash")))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    fig.update_yaxes(range=[0, 1.08], title="Score (test set)")
    return style(fig, height=430)


def confusion_heatmap(cm, title: str) -> go.Figure:
    cm = np.array(cm)
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    names = [CLASS_NAMES[0], CLASS_NAMES[1]]
    text = [[f"<b>{cm[i, j]}</b><br>{row_pct[i, j]:.0%} of actual" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=cm, x=names, y=names, text=text, texttemplate="%{text}",
        colorscale=[[0, BLUE_RAMP[0]], [1, BLUE_RAMP[5]]], showscale=False,
        hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count %{z}<extra></extra>"))
    fig.update_xaxes(title="Predicted", side="bottom")
    fig.update_yaxes(title="Actual", autorange="reversed")
    fig.update_traces(textfont=dict(size=13))
    # white text on dark cells
    fig = style(fig, height=330, title=title)
    return fig


def roc_curves(metrics: dict) -> go.Figure:
    fig = go.Figure()
    for model, r in metrics["models"].items():
        roc = r["test"]["roc_curve"]
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines",
                                 name=f"{model} (AUC {r['test']['roc_auc']:.3f})",
                                 line=dict(color=MODEL_COLORS.get(model), width=2.5),
                                 hovertemplate="FPR %{x:.2f}<br>TPR %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess (AUC 0.5)",
                             line=dict(color=TEXT_MUTED, dash="dash", width=1)))
    fig.update_xaxes(title="False positive rate (non-potable called potable)", range=[0, 1])
    fig.update_yaxes(title="True positive rate (potable found)", range=[0, 1.02])
    return style(fig, height=470)


# ------------------------------------------------------------------ dataset
def class_distribution(df: pd.DataFrame) -> go.Figure:
    counts = df[TARGET].value_counts().sort_index()
    fig = go.Figure(go.Bar(
        x=[CLASS_NAMES[c] for c in counts.index], y=counts.values,
        marker_color=[CLASS_COLORS[c] for c in counts.index],
        text=[f"{n:,} ({n / len(df):.1%})" for n in counts.values], textposition="outside",
        hovertemplate="%{x}: %{y:,} samples<extra></extra>", width=0.5))
    fig.update_yaxes(title="Samples", range=[0, counts.max() * 1.18])
    return style(fig, height=340)


def missing_bar(df: pd.DataFrame) -> go.Figure:
    miss = (df[FEATURES].isna().mean() * 100).sort_values()
    counts = df[FEATURES].isna().sum()[miss.index]
    fig = go.Figure(go.Bar(
        x=miss.values, y=[label(f) for f in miss.index], orientation="h",
        marker_color=[BLUE if v > 0 else "#d9d9d9" for v in miss.values],
        text=[f"{v:.1f}% ({c})" if c else "0" for v, c in zip(miss.values, counts)],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f}% missing<extra></extra>"))
    fig.update_xaxes(title="% of rows missing", range=[0, max(miss.max() * 1.3, 1)])
    return style(fig, height=360)


def missing_matrix(df: pd.DataFrame, n_rows: int = 300) -> go.Figure:
    m = df[FEATURES].head(n_rows).isna().astype(int).T
    fig = go.Figure(go.Heatmap(
        z=m.values, y=[label(f) for f in FEATURES], x=list(range(len(m.columns))),
        colorscale=[[0, "#eef4fc"], [1, BLUE]], showscale=False,
        hovertemplate="Row %{x}<br>%{y}: %{z}<extra>1 = missing</extra>"))
    fig.update_xaxes(title=f"Row index (first {n_rows} rows) - blue = missing", showgrid=False)
    fig.update_yaxes(showgrid=False)
    return style(fig, height=340)


def feature_histogram(df: pd.DataFrame, feature: str, bins: int = 40) -> go.Figure:
    fig = go.Figure()
    for cls in (0, 1):
        fig.add_trace(go.Histogram(
            x=df.loc[df[TARGET] == cls, feature], name=CLASS_NAMES[cls], nbinsx=bins,
            histnorm="probability density", marker_color=CLASS_COLORS[cls], opacity=0.55))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title=label_with_unit(feature))
    fig.update_yaxes(title="Density")
    return style(fig, height=380)


def feature_box(df: pd.DataFrame, feature: str) -> go.Figure:
    fig = go.Figure()
    for cls in (0, 1):
        fig.add_trace(go.Box(y=df.loc[df[TARGET] == cls, feature], name=CLASS_NAMES[cls],
                             marker_color=CLASS_COLORS[cls], boxmean=True))
    fig.update_yaxes(title=label_with_unit(feature))
    fig.update_layout(showlegend=False)
    return style(fig, height=380)


def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    cols = FEATURES + [TARGET]
    corr = df[cols].corr()
    names = [label(f) for f in FEATURES] + ["Potability"]
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=names, y=names, zmin=-1, zmax=1,
        colorscale=[[0, RED], [0.5, NEUTRAL], [1, BLUE]],
        text=np.round(corr.values, 2), texttemplate="%{text:.2f}",
        hovertemplate="%{y} vs %{x}<br>r = %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return style(fig, height=560)


def target_correlation_bar(df: pd.DataFrame) -> go.Figure:
    c = df[FEATURES + [TARGET]].corr()[TARGET].drop(TARGET).sort_values()
    fig = go.Figure(go.Bar(
        x=c.values, y=[label(f) for f in c.index], orientation="h",
        marker_color=[BLUE if v >= 0 else RED for v in c.values],
        text=[f"{v:+.3f}" for v in c.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: r = %{x:+.4f}<extra></extra>"))
    m = float(np.abs(c).max())
    fig.update_xaxes(title="Pearson correlation with Potability", range=[-m * 1.6, m * 1.6])
    return style(fig, height=360)
