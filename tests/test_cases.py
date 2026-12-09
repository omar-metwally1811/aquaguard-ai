"""
Stage 7 - documented test cases + behaviour checks. Writes reports/test_report.md.

    .venv/bin/python tests/test_cases.py

Sections
  A. Input validation cases        (what the app accepts / warns about / rejects)
  B. Prediction scenarios          (realistic, boundary and missing-value samples)
  C. Behaviour checks              (does the model behave the way SHAP says it does?)
  D. Robustness                    (is "Random Forest is best" stable across data splits?)
  E. Speed                         (is the app responsive?)
"""
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from src.config import FEATURE_INFO, FEATURES, FIGURES_DIR, REPORTS_DIR, TARGET
from src.data_loader import load_raw_data
from src.data_preprocessing import clean_data, get_train_test_data
from src.explainability import ModelExplainer, explain_single
from src.plot_style import BLUE, ORANGE, TEXT, TEXT_MUTED, apply_style
from src.prediction import predict, validate_input

apply_style()
artifact = joblib.load(ROOT / "models/best_model.joblib")
pipe, ranges = artifact["pipeline"], artifact["feature_ranges"]
X_train, X_test, y_train, y_test = get_train_test_data()
explainer = ModelExplainer(pipe, background=X_train)
MED = X_train.median().to_dict()

report, failures = [], []


def section(title):
    report.append(f"\n## {title}\n")
    print(f"\n=== {title}")


def record(ok: bool, name: str):
    if not ok:
        failures.append(name)
    return "PASS" if ok else "**FAIL**"


def md_table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    report.append("\n".join(lines) + "\n")


# =================================================================== A
section("A. Input validation")
cases = [
    ("A1", "All nine values typical (training medians)", MED, "accept"),
    ("A2", "Numbers typed as text with spaces", {**MED, "ph": " 7.2 "}, "accept"),
    ("A3", "pH = 0: physically valid, but below training min (0.23)", {**MED, "ph": 0}, "warn"),
    ("A4", "pH = 14: physically valid, but above training max (13.54)", {**MED, "ph": 14}, "warn"),
    ("A5", "pH = 14.01", {**MED, "ph": 14.01}, "reject"),
    ("A6", "Negative turbidity", {**MED, "Turbidity": -0.5}, "reject"),
    ("A7", "Text instead of a number", {**MED, "Hardness": "high"}, "reject"),
    ("A8", "Infinity", {**MED, "Solids": float("inf")}, "reject"),
    ("A9", "Solids = 150,000 ppm (above training max)", {**MED, "Solids": 150000}, "warn"),
    ("A10", "All values = 0 (unrealistic sample)", {f: 0 for f in FEATURES}, "warn"),
    ("A11", "1 value missing (Sulfate)", {**MED, "Sulfate": None}, "warn"),
    ("A12", "4 values missing (maximum allowed)", {**MED, **{f: None for f in FEATURES[:4]}}, "warn"),
    ("A13", "5 values missing", {**MED, **{f: None for f in FEATURES[:5]}}, "reject"),
    ("A14", "All values missing", {f: None for f in FEATURES}, "reject"),
    ("A15", "Unknown extra field ('Lead')", {**MED, "Lead": 0.01}, "reject"),
]
rows = []
for cid, desc, values, expected in cases:
    r = validate_input(values, ranges)
    actual = "reject" if not r.ok else ("warn" if r.warnings else "accept")
    msg = (r.errors or r.warnings or ["-"])[0]
    rows.append({"ID": cid, "Case": desc, "Expected": expected, "Actual": actual,
                 "Message shown": msg.replace("|", "/")[:90], "Result": record(actual == expected, cid)})
    print(f"  {cid:<4} {actual:<7} {'ok' if actual == expected else 'FAIL'}  {desc}")
md_table(rows, ["ID", "Case", "Expected", "Actual", "Message shown", "Result"])

# =================================================================== B
section("B. Prediction scenarios")
proba_test = pipe.predict_proba(X_test)[:, 1]
complete = X_test.notna().all(axis=1).values
idx = np.arange(len(X_test))
pot = idx[complete & (y_test.values == 1)]
non = idx[complete & (y_test.values == 0)]
i_pot, i_non = pot[np.argmax(proba_test[pot])], non[np.argmin(proba_test[non])]

scenarios = [
    ("B1", "Training medians (an 'average' sample)", MED, None),
    ("B2", "Real test sample the model is most sure is potable", X_test.iloc[i_pot].to_dict(), "Potable"),
    ("B3", "Real test sample the model is most sure is non-potable", X_test.iloc[i_non].to_dict(), "Non-potable"),
    ("B4", "Neutral pH 7.2, low sulfate 260 (favourable per SHAP)", {**MED, "ph": 7.2, "Sulfate": 260}, None),
    ("B5", "Acidic water: pH 3.5", {**MED, "ph": 3.5}, None),
    ("B6", "Alkaline water: pH 11", {**MED, "ph": 11}, None),
    ("B7", "pH = 0 (boundary)", {**MED, "ph": 0}, None),
    ("B8", "pH = 14 (boundary)", {**MED, "ph": 14}, None),
    ("B9", "Extreme solids 150,000 ppm (outside training range)", {**MED, "Solids": 150000}, None),
    ("B10", "All measurements = 0", {f: 0 for f in FEATURES}, None),
    ("B11", "Medians with Sulfate missing", {**MED, "Sulfate": None}, None),
    ("B12", "Medians with pH, Sulfate, THM, Turbidity missing", {**MED, "ph": None, "Sulfate": None,
                                                              "Trihalomethanes": None, "Turbidity": None}, None),
]
rows = []
for cid, desc, values, expected in scenarios:
    v = validate_input(values, ranges)
    if not v.ok:
        rows.append({"ID": cid, "Scenario": desc, "Prediction": "rejected", "P(potable)": "-",
                     "Top SHAP feature": "-", "SHAP adds up": "-", "Result": record(False, cid)})
        continue
    out = predict(artifact, v.data)
    table = explain_single(explainer, v.data)
    add_err = abs(explainer.base_value + table["shap"].sum() - out["p_potable"])
    top = table.iloc[0]
    ok = add_err < 1e-6 and 0 <= out["p_potable"] <= 1 and (expected is None or out["class_name"] == expected)
    if any("should NOT be trusted" in w for w in v.warnings):
        desc += " - app shows 'should NOT be trusted' warning"
    rows.append({"ID": cid, "Scenario": desc, "Prediction": out["class_name"],
                 "P(potable)": f"{out['p_potable']:.1%}",
                 "Top SHAP feature": f"{top.label} ({top.shap * 100:+.1f} pp)",
                 "SHAP adds up": f"{add_err:.0e}", "Result": record(ok, cid)})
    print(f"  {cid:<4} {out['class_name']:<12} {out['p_potable']:6.1%}  top={top.label:<24} {desc}")
md_table(rows, ["ID", "Scenario", "Prediction", "P(potable)", "Top SHAP feature", "SHAP adds up", "Result"])
report.append("*pp = percentage points. 'SHAP adds up' = |base value + sum of SHAP values − P(potable)|.*\n")
report.append("*B11/B12 give exactly the same result as B1 by design: a missing value is filled with the "
              "training median, so 'missing' and 'typed the median' look identical to the model.*\n")

# =================================================================== C
section("C. Behaviour checks (does the model do what SHAP says?)")
rows = []

# C1 determinism
v = validate_input(MED, ranges).data
p = [predict(artifact, v)["p_potable"] for _ in range(5)]
rows.append({"ID": "C1", "Check": "Same input 5 times gives the same output",
             "Evidence": f"{len(set(p))} distinct value(s)", "Result": record(len(set(p)) == 1, "C1")})

# C2 input order irrelevant
rev = {f: MED[f] for f in reversed(FEATURES)}
same = np.isclose(predict(artifact, validate_input(rev, ranges).data)["p_potable"], p[0])
rows.append({"ID": "C2", "Check": "Field order of the input does not matter",
             "Evidence": "identical probability" if same else "different", "Result": record(same, "C2")})

# C3 single vs batch
single = np.array([pipe.predict_proba(X_test.iloc[[i]])[0, 1] for i in range(50)])
batch = pipe.predict_proba(X_test.iloc[:50])[:, 1]
ok = np.allclose(single, batch)
rows.append({"ID": "C3", "Check": "Predicting one-by-one equals predicting in a batch",
             "Evidence": f"max diff {np.abs(single - batch).max():.1e}", "Result": record(ok, "C3")})


def sweep(feature, grid, n=300, n_shap=25):
    """Average P(potable) when `feature` is set to each grid value for n real test samples
    (a partial-dependence curve) + the average SHAP value of that feature on the first
    n_shap of them (SHAP is ~30 ms/sample for 300 deep trees, so it uses fewer)."""
    base = X_test.iloc[:n].copy()
    probs, shaps = [], []
    for g in grid:
        X = base.copy()
        X[feature] = g
        probs.append(pipe.predict_proba(X)[:, 1].mean())
        shaps.append(explainer.shap_values(X.iloc[:n_shap])[:, FEATURES.index(feature)].mean())
    return np.array(probs), np.array(shaps)


ph_grid = np.linspace(0, 14, 29)
ph_p, ph_s = sweep("ph", ph_grid)
mid = (ph_grid >= 6.5) & (ph_grid <= 8.5)
ext = (ph_grid < 5) | (ph_grid > 10)
ok = ph_p[mid].mean() > ph_p[ext].mean()
rows.append({"ID": "C4", "Check": "Neutral pH (6.5-8.5) gives higher P(potable) than pH < 5 or > 10",
             "Evidence": f"{ph_p[mid].mean():.1%} vs {ph_p[ext].mean():.1%}", "Result": record(ok, "C4")})

su_grid = np.linspace(200, 460, 27)
su_p, su_s = sweep("Sulfate", su_grid)
mid = (su_grid >= 310) & (su_grid <= 350)
ext = (su_grid < 280) | (su_grid > 390)
ok = su_p[ext].mean() > su_p[mid].mean()
rows.append({"ID": "C5", "Check": "Sulfate U-shape: extremes give higher P(potable) than 310-350 mg/L",
             "Evidence": f"{su_p[ext].mean():.1%} vs {su_p[mid].mean():.1%}", "Result": record(ok, "C5")})

r_ph = np.corrcoef(ph_p, ph_s)[0, 1]
r_su = np.corrcoef(su_p, su_s)[0, 1]
ok = r_ph > 0.9 and r_su > 0.9
rows.append({"ID": "C6", "Check": "When a feature changes, its SHAP value moves together with the prediction",
             "Evidence": f"correlation pH {r_ph:.3f}, Sulfate {r_su:.3f}", "Result": record(ok, "C6")})

# C7 permuting the top SHAP feature hurts more than permuting the least important one
from src.explainability import load_global_cache, global_importance
imp = global_importance(load_global_cache(artifact)["shap_values"])
rng = np.random.default_rng(0)
base_auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
drops = {}
for f in (imp.iloc[0]["feature"], imp.iloc[-1]["feature"]):
    aucs = []
    for _ in range(10):
        Xp = X_test.copy()
        Xp[f] = rng.permutation(Xp[f].values)
        aucs.append(roc_auc_score(y_test, pipe.predict_proba(Xp)[:, 1]))
    drops[f] = base_auc - np.mean(aucs)
top_f, low_f = imp.iloc[0]["feature"], imp.iloc[-1]["feature"]
ok = drops[top_f] > drops[low_f]
rows.append({"ID": "C7", "Check": "Shuffling the most SHAP-important feature hurts accuracy more than the least important",
             "Evidence": f"AUC drop: {FEATURE_INFO[top_f]['label']} {drops[top_f]:.3f} vs "
                         f"{FEATURE_INFO[low_f]['label']} {drops[low_f]:.3f}", "Result": record(ok, "C7")})

for r in rows:
    print(f"  {r['ID']:<4} {r['Result']:<8} {r['Check']}  [{r['Evidence']}]")
md_table(rows, ["ID", "Check", "Evidence", "Result"])

# sweep figure
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, grid, probs, name, band in [(axes[0], ph_grid, ph_p, "pH", (6.5, 8.5)),
                                    (axes[1], su_grid, su_p, "Sulfate (mg/L)", None)]:
    ax.plot(grid, probs, color=BLUE, lw=2.2)
    ax.axhline(0.5, color=TEXT_MUTED, ls=":", lw=1)
    if band:
        ax.axvspan(*band, color=BLUE, alpha=0.08, label="WHO guideline 6.5-8.5")
        ax.legend(loc="upper left")
    ax.set_xlabel(name)
    ax.set_ylabel("Average P(potable)")
    ax.set_title(f"Model response to {name.split(' ')[0]}")
fig.suptitle("Partial dependence: average prediction as one measurement is varied "
             "(300 real test samples)", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(FIGURES_DIR / "behaviour_sweeps.png")
plt.close(fig)
report.append("![Model response to pH and Sulfate](figures/behaviour_sweeps.png)\n")

# =================================================================== D
section("D. Robustness: is the model choice stable across different data splits?")
df = clean_data(load_raw_data())
X_all, y_all = df[FEATURES], df[TARGET]
from src.train import get_model_configs
configs = get_model_configs()
metrics = __import__("json").load(open(ROOT / "models/metrics.json"))
results = {n: [] for n in configs}
seeds = [1, 7, 21, 99, 123]
t0 = time.time()
for seed in seeds:
    Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=seed)
    for name, cfg in configs.items():
        model = clone(cfg["pipeline"])
        params = {f"model__{k}": v for k, v in metrics["models"][name]["best_params"].items()}
        model.set_params(**params)
        fit_kw = ({"model__sample_weight": compute_sample_weight("balanced", ytr)}
                  if cfg["use_sample_weight"] else {})
        model.fit(Xtr, ytr, **fit_kw)
        results[name].append(roc_auc_score(yte, model.predict_proba(Xte)[:, 1]))
rows = []
for name, aucs in results.items():
    rows.append({"Model": name, **{f"seed {s}": f"{a:.3f}" for s, a in zip(seeds, aucs)},
                 "Mean ± std": f"{np.mean(aucs):.3f} ± {np.std(aucs):.3f}"})
md_table(rows, ["Model"] + [f"seed {s}" for s in seeds] + ["Mean ± std"])
best_counts = pd.Series([max(results, key=lambda n: results[n][i]) for i in range(len(seeds))]).value_counts()
winner = best_counts.idxmax()
ok = winner == artifact["model_name"]
txt = (f"Test ROC-AUC on 5 different random 80/20 splits (same tuned hyperparameters). "
       f"Best per split: {', '.join(f'{k} {v}x' for k, v in best_counts.items())}. "
       f"Selected model ({artifact['model_name']}) most often best: {record(ok, 'D1')}")
report.append(txt + "\n")
print("  " + txt.replace("**", "") + f"  [{time.time() - t0:.0f}s]")
for r in rows:
    print(f"  {r['Model']:<20} {r['Mean ± std']}")

# =================================================================== E
section("E. Speed")
v = validate_input(MED, ranges).data
t = time.perf_counter()
for _ in range(20):
    predict(artifact, v)
t_pred = (time.perf_counter() - t) / 20 * 1000
t = time.perf_counter()
for _ in range(20):
    explain_single(explainer, v)
t_shap = (time.perf_counter() - t) / 20 * 1000
t = time.perf_counter()
joblib.load(ROOT / "models/best_model.joblib")
t_load = (time.perf_counter() - t) * 1000
rows = [{"Operation": "Load saved model from disk (once per server start)", "Time": f"{t_load:.0f} ms",
         "Result": record(t_load < 5000, "E1")},
        {"Operation": "One prediction", "Time": f"{t_pred:.1f} ms", "Result": record(t_pred < 500, "E2")},
        {"Operation": "One SHAP explanation", "Time": f"{t_shap:.1f} ms", "Result": record(t_shap < 1000, "E3")}]
for r in rows:
    print(f"  {r['Operation']:<52} {r['Time']}")
md_table(rows, ["Operation", "Time", "Result"])

# =================================================================== write report
n_checks = sum(line.count("PASS") + line.count("**FAIL**") for line in report)
header = [f"# AquaGuard AI - Test Report\n",
          f"Model under test: **{artifact['model_name']}** (trained {artifact['trained_at']}). "
          f"Generated by `tests/test_cases.py`; every number below is computed when the script runs.\n",
          f"**Result: {n_checks - len(failures)}/{n_checks} checks passed.**"
          + (f" Failed: {', '.join(failures)}" if failures else "") + "\n"]
(REPORTS_DIR / "test_report.md").write_text("\n".join(header + report))
print(f"\n{n_checks - len(failures)}/{n_checks} checks passed -> reports/test_report.md")
sys.exit(1 if failures else 0)
