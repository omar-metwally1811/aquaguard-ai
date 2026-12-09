# 💧 AquaGuard AI
### Explainable Water Quality Prediction and Contamination Risk Analysis

AquaGuard AI predicts whether a water sample is **potable** (safe to drink) from nine
water-quality measurements, and **explains every prediction** with SHAP (Explainable AI).
It includes a full machine-learning pipeline (EDA → preprocessing → model comparison →
evaluation → explanations) and a five-page Streamlit dashboard.

> ⚠️ **Educational project.** Predictions come from a model trained on a public, largely
> synthetic dataset. This is **not** a certified water-safety assessment.

---

## Contents
1. [Results at a glance](#1-results-at-a-glance)
2. [Installation](#2-installation)
3. [How to run](#3-how-to-run)
4. [Project structure](#4-project-structure)
5. [Architecture](#5-architecture)
6. [What each Python file does](#6-what-each-python-file-does)
7. [The dataset and preprocessing](#7-the-dataset-and-preprocessing)
8. [The machine-learning algorithms](#8-the-machine-learning-algorithms)
9. [Explainable AI: SHAP](#9-explainable-ai-shap)
10. [Testing](#10-testing)
11. [Limitations](#11-limitations)
12. [Future improvements](#12-future-improvements)

The presentation preparation (likely professor questions, a demo script and a plain-language code
walkthrough) is in **[docs/DISCUSSION_GUIDE.md](docs/DISCUSSION_GUIDE.md)**.

---

## 1. Results at a glance
All numbers are computed by the code (see `models/metrics.json` and `reports/test_report.md`).

| Model | CV ROC-AUC (train, 5-fold) | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.477 ± 0.018 | 0.524 | 0.415 | 0.531 | 0.466 | 0.547 |
| **Random Forest (selected)** | **0.696 ± 0.012** | **0.649** | **0.566** | 0.434 | 0.491 | **0.660** |
| Gradient Boosting | 0.669 ± 0.008 | 0.620 | 0.515 | 0.469 | 0.491 | 0.648 |
| *Baseline: always "non-potable"* | – | 0.610 | 0 | 0 | 0 | 0.5 |

Precision / recall / F1 refer to the **Potable** class. Test set = 656 samples never used in training.

**Most influential measurements (SHAP):** Sulfate (22.5%), pH (18.6%), Hardness (13.7%).
The model learned that **pH between about 6.6 and 8.3 pushes towards potable**, close to the
WHO guideline of 6.5–8.5, even though pH's linear correlation with the label is only −0.004.

**Honest summary:** the features carry only weak signal (every |correlation| with the target is
< 0.034), so the best achievable performance is modest (ROC-AUC ≈ 0.66–0.70). Random Forest
beats Logistic Regression clearly because the useful patterns are non-linear.

---

## 2. Installation
Requirements: **Python 3.13** (tested on macOS; any OS with Python 3.13 should work) and an
internet connection for the first run (dataset download).

```bash
git clone https://github.com/omar-metwally1811/aquaguard-ai.git
cd aquaguard-ai
python3 -m venv .venv                       # create an isolated environment
.venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip install -r requirements.txt
```

`requirements.txt` pins the exact versions the project was tested with. scikit-learn is pinned
exactly because a saved model (`.joblib`) must be loaded with the version that created it.

## 3. How to run

**Step 1: build everything** (download data → EDA → train → evaluate → SHAP → improvement experiments, about 100 s):
```bash
.venv/bin/python run_pipeline.py          # add --test to also run all tests
```

**Step 2: start the web app:**
```bash
.venv/bin/streamlit run app.py
```
Then open the address shown (normally http://localhost:8501).

The repository already contains the trained model, so Step 1 is only needed to rebuild from
scratch. The pipeline uses a fixed random seed: re-running it reproduces **exactly** the same
metrics, predictions and SHAP values (verified in a clean copy of the project).

Other useful commands:
```bash
.venv/bin/python run_tests.py                     # run all 6 test suites (~3 min)
.venv/bin/python notebooks/01_inspect_dataset.py  # print the raw dataset inspection
.venv/bin/python -m src.train                     # retrain only
.venv/bin/python -m src.explainability            # recompute SHAP only
```

---

## 4. Project structure
```
aquaguard-ai/
├── app.py                     Streamlit entry point (theme, navigation, sidebar)
├── run_pipeline.py            Rebuilds everything in order
├── run_tests.py               Runs all test suites
├── requirements.txt           Exact library versions
├── .streamlit/config.toml     Blue/white theme
├── data/raw/                  water_potability.csv (downloaded from Hugging Face)
├── models/
│   ├── best_model.joblib      Saved pipeline: imputer + Random Forest (+ metadata)
│   ├── metrics.json           All CV + test metrics, confusion matrices, ROC points
│   └── shap_global.joblib     SHAP values for the whole test set (cache)
├── reports/
│   ├── figures/               All charts (EDA, models, SHAP, behaviour)
│   ├── eda_summary.json
│   ├── improvement_experiments.json  Alternative models / threshold results
│   └── test_report.md         38 documented test cases
├── notebooks/01_inspect_dataset.py
├── src/                       All logic (no UI code except ui.py / charts.py)
│   ├── config.py              Paths, feature names, units, random seed
│   ├── data_loader.py         Download + load + validate columns
│   ├── data_preprocessing.py  Cleaning, stratified split, preprocessing pipeline
│   ├── eda.py                 EDA tables and charts
│   ├── train.py               Model tuning, selection, saving
│   ├── evaluation.py          Metrics and evaluation charts
│   ├── experiments.py         Tries alternative models / preprocessing / thresholds
│   ├── explainability.py      SHAP explainer, explanations, plain-English text
│   ├── prediction.py          Input validation + prediction
│   ├── plot_style.py          Colours and chart style
│   ├── charts.py              Interactive Plotly charts for the app
│   └── ui.py                  Shared Streamlit helpers and cached loaders
├── pages/                     The five app pages
│   ├── 0_Home.py  1_Prediction.py  2_Explainable_AI.py
│   └── 3_Model_Performance.py  4_Dataset_Exploration.py
├── tests/                     Automated tests (6 suites)
└── docs/DISCUSSION_GUIDE.md   Presentation preparation
```

## 5. Architecture
The project is split into an **offline training pipeline** and an **online application**.
They only communicate through saved files, so the app never retrains anything.

```
 OFFLINE (run_pipeline.py)                                  ONLINE (streamlit run app.py)
 ─────────────────────────                                  ─────────────────────────────
 Hugging Face CSV                                           User enters 9 measurements
      │  data_loader.py                                          │  prediction.validate_input()
      ▼                                                          ▼
 clean + stratified 80/20 split  ── data_preprocessing.py   saved pipeline ── predict()
      │                                                          │  (imputer → Random Forest)
      ├─► EDA charts ── eda.py                                   ▼
      ▼                                                     P(potable), class
 3 pipelines × 5-fold grid search ── train.py                    │
      │  choose best by CV ROC-AUC                               ▼
      ▼                                                     SHAP TreeExplainer ── explainability.py
 evaluate on test set ── evaluation.py                           │
      │                                                          ▼
      ▼                                                     charts + plain-English explanation
 models/best_model.joblib ─────────────────────────────────► (loaded once, cached)
 models/metrics.json      ─────────────────────────────────► Model Performance page
 models/shap_global.joblib ────────────────────────────────► Explainable AI page
```

Design principles:
- **One pipeline object** (`imputer → model`) is trained, saved and used for prediction, so the
  app preprocesses user input exactly like the training data.
- **Logic in `src/`, display in `pages/`.** Everything important can be tested without a browser.
- **Nothing is hardcoded.** Every number in the app is read from saved results or computed from
  the data.
- **Caching.** The model, explainer and SHAP values are loaded once per server (`st.cache_resource`).

## 6. What each Python file does

| File | In simple words |
|---|---|
| `src/config.py` | The "settings" file: where files live, the nine feature names in a fixed order, their display names and units, and the random seed (42) that makes results reproducible. |
| `src/data_loader.py` | Downloads the CSV if it's not on disk, reads it, and stops with a clear error if expected columns are missing. |
| `src/data_preprocessing.py` | `clean_data()` removes duplicates and turns impossible values (pH outside 0–14, negatives) into "missing". `split_data()` makes a stratified 80/20 split. `build_preprocessor()` creates the pipeline that fills missing values with the **training** median (and scales features for Logistic Regression). |
| `src/eda.py` | Computes the EDA tables (missing values, outliers, statistics, correlations) and draws the EDA charts. The same functions are reused by the app. |
| `src/train.py` | For each algorithm: puts preprocessing and model in one Pipeline, tries a grid of settings with 5-fold cross-validation **on the training set only**, picks the best algorithm by mean CV ROC-AUC, evaluates on the test set, and saves the best pipeline + metrics. |
| `src/evaluation.py` | `evaluate_model()` computes accuracy, precision, recall, F1, ROC-AUC, confusion matrix, classification report and ROC curve. Also draws the comparison charts. |
| `src/experiments.py` | Answers "could something else do better?": scores 7 alternative ideas (other imputation, extra features, Extra Trees, HistGradientBoosting, SVM, stacking) and a tuned threshold with the same cross-validation as training, and saves the results for the Model Performance page. It never changes the saved model. |
| `src/explainability.py` | Wraps the model in a SHAP explainer, computes SHAP values, checks they add up to the prediction, builds global importance, writes plain-English explanations, and draws SHAP charts. |
| `src/prediction.py` | Checks the user's input (numbers only, no negatives, pH 0–14, at most 4 missing, warns about unusual values) and runs the saved model. |
| `src/plot_style.py` | Colour palette (colour-blind safe: blue = potable, orange = non-potable) and the chart style. |
| `src/charts.py` | Interactive Plotly versions of the charts for the app (hover to see exact values). |
| `src/ui.py` | Shared app pieces: CSS styling, cards, the disclaimer, and cached loaders that show a helpful error if the model has not been built yet. |
| `app.py` | Starts the app: page settings, styling, sidebar and navigation between the five pages. |
| `pages/0_Home.py` | Dashboard: dataset size, best model, accuracy, F1, ROC-AUC, how the system works, key findings. |
| `pages/1_Prediction.py` | Input form (with quick-fill examples), prediction card, probability gauge and live SHAP explanation. |
| `pages/2_Explainable_AI.py` | What SHAP is, global importance, summary plot, feature effect plots, explanation of single samples. |
| `pages/3_Model_Performance.py` | Comparison of the three models, confusion matrices, ROC curves, improvement attempts, overfitting check, baselines, hyperparameters. |
| `pages/4_Dataset_Exploration.py` | Data preview, statistics, missing values, distributions, correlations, outliers. |
| `run_pipeline.py` / `run_tests.py` | One command to rebuild everything / to run every test. |

## 7. The dataset and preprocessing
**Source:** [revis77/water_potability](https://huggingface.co/datasets/revis77/water_potability):
3,276 samples, 9 numeric features, binary label `Potability`.

| Fact (computed) | Value |
|---|---|
| Class balance | 1,998 non-potable (61.0%) / 1,278 potable (39.0%) |
| Missing values | Sulfate 781 (23.8%), pH 491 (15.0%), Trihalomethanes 162 (4.9%) |
| Rows with any missing value | 1,265 (38.6%) |
| Duplicates | 0 |
| IQR outliers per feature | 0.3% – 2.5% |
| Strongest correlation with label | Solids, r = +0.034 |

**Decisions and why:**
1. **Split first (stratified 80/20 → 2,620 train / 656 test).** Stratification keeps the 61/39
   ratio in both sets.
2. **Missing values → median of the training set, inside the pipeline.** Dropping incomplete
   rows would lose 38.6% of the data. The missing rate is similar in both classes, so
   missingness does not reveal the label. The median is not pulled by outliers. Because the
   imputer is fitted only on training data, no test information leaks into training (verified
   by a test).
3. **Outliers kept.** They are physically possible values, tree models are robust to them,
   and removing them would discard real variation.
4. **Scaling only for Logistic Regression.** Trees split on thresholds and don't need scaling.
5. **Class imbalance → class weights** (`class_weight="balanced"`, or balanced sample weights
   for Gradient Boosting) so the minority class (potable) is not ignored.

## 8. The machine-learning algorithms
**Logistic Regression.** Computes a weighted sum of the (scaled) features and converts it to a
probability with the sigmoid function. It can only draw a straight boundary ("more pH = more
potable"). Here it scored CV ROC-AUC 0.477, no better than guessing, because the patterns in
this data are curved (e.g. *middle* pH values are best). It is the interpretable baseline.

**Random Forest (selected).** Builds 300 decision trees. Each tree is trained on a random
bootstrap sample of the rows and considers a random subset of features at each split
(`max_features="sqrt"`). Each tree asks yes/no questions such as "is pH < 6.6?". The forest
averages the trees' votes. Averaging many different trees reduces overfitting and lets the
model learn non-linear rules and interactions. Best settings: fully grown trees
(`max_depth=None`, `min_samples_leaf=1`).

**Gradient Boosting.** Also uses trees, but builds them **one after another**: each new small
tree (depth 5) corrects the errors of the trees before it, with a learning rate (0.1) that
controls how big each correction is. It is often the strongest method on tables of numbers;
here it came second (CV ROC-AUC 0.669 vs 0.696).

**How the best model was chosen.** By the highest mean **cross-validated ROC-AUC** on the
training set, so the test set never influenced the choice. ROC-AUC measures how well the
model ranks potable samples above non-potable ones, at every threshold. F1 alone was not used
because a useless model that says "potable" for everything already reaches F1 = 0.561 here.
On 5 other random splits, Random Forest was best 4 times (mean ROC-AUC 0.692 ± 0.027).

### Improvement attempts: could another approach do better?
`src/experiments.py` tests common ways to improve the model, with the **same split and the same
5-fold cross-validation on the training set** (results in `reports/improvement_experiments.json`,
shown on the *Model Performance → Improvement attempts* tab). The saved model is not changed.

| Idea | CV ROC-AUC (train) | Test ROC-AUC | Test accuracy |
|---|---|---|---|
| **Selected model (Random Forest)** | **0.696 ± 0.012** | **0.660** | 0.649 |
| Random Forest + missing-value flags | 0.685 ± 0.015 | 0.657 | 0.639 |
| Random Forest + iterative imputation | 0.693 ± 0.014 | 0.660 | 0.657 |
| Random Forest + engineered features (pH distance from 7.5, WHO pH flag, Sulfate distance) | 0.672 ± 0.011 | 0.644 | 0.645 |
| Extra Trees | 0.698 ± 0.018 | 0.648 | 0.671 |
| HistGradientBoosting | 0.663 ± 0.017 | 0.660 | 0.645 |
| SVM (RBF kernel) | 0.704 ± 0.022 | 0.644 | 0.645 |
| Stacking (RF + SVM + HistGB) | 0.709 ± 0.017 | 0.660 | 0.663 |

**Conclusion:** only three ideas score higher in cross-validation, by at most +0.013 (stacking),
which is no bigger than the normal fold-to-fold variation (± 0.012–0.022). That gain does not carry over
to the test set (0.660, same as the Random Forest), and stacking would make SHAP explanations
much harder. We therefore kept the simpler
Random Forest. The bottleneck is the **data** (weak signal), not the algorithm.

**Decision threshold.** Choosing the threshold that maximises F1 on out-of-fold training
predictions gives **0.43**: on the test set recall rises from 0.434 to 0.590, but precision
falls from 0.566 to 0.473 and accuracy from 0.649 to 0.584. Because calling unsafe water
"potable" is the more dangerous error, the app keeps **0.5**.

> Many online notebooks report 80–90% accuracy on this dataset. This usually comes from data
> leakage, e.g. imputing or oversampling (SMOTE) **before** the train/test split. Our pipeline
> fits all preprocessing inside each training fold, so our numbers are honest.

## 9. Explainable AI: SHAP
**The idea.** SHAP (SHapley Additive exPlanations) comes from game theory. Think of the nine
measurements as players in a team and the prediction as the team's score. Shapley values share
the score fairly: each player's value is its **average extra contribution** over all possible
orders in which players could join the team.

For one sample:

```
base value (average prediction = 49.9%) + SHAP(pH) + SHAP(Sulfate) + ... + SHAP(Turbidity) = P(potable)
```

- A **positive** SHAP value pushes the sample towards **Potable**, negative towards **Non-potable**.
- The values **always add up exactly** to the prediction. We check this: the largest error over all
  656 test samples is 4.3 × 10⁻¹⁵ (rounding error).
- We use **TreeExplainer**, which computes exact SHAP values from the actual trees of the saved
  Random Forest, so the explanations describe the real model, not an approximation of it.
- The base value is ~50% (not 39%) because class weighting makes the forest treat both classes
  as equally likely.

**What the app shows:**
- **Global importance** (bar plot): average |SHAP| per feature: Sulfate 22.5%, pH 18.6%,
  Hardness 13.7%, Chloramines 10.6%, Solids 10.0%, Conductivity 8.1%, Trihalomethanes 5.7%,
  Turbidity 5.4%, Organic Carbon 5.4%.
- **Summary (beeswarm) plot:** one dot per sample per feature, coloured by the measured value.
- **Dependence plots:** how one feature's SHAP value changes with its value. pH shows an
  **inverted U** (6.6–8.3 → potable). Sulfate and Hardness show a **U shape** (unusual values →
  potable), which is a pattern of this synthetic dataset, not real chemistry.
- **Individual explanations:** bar chart and step-by-step waterfall for any prediction, plus a
  plain-English summary.

**Independent checks that SHAP is right** (`reports/test_report.md`): shuffling Sulfate (top
SHAP feature) lowers ROC-AUC by 0.112, while shuffling Organic Carbon (lowest) changes it by
−0.003. Varying pH while keeping everything else fixed reproduces the inverted-U shape SHAP shows.

## 10. Testing
`run_tests.py` runs 6 suites (33 unit tests + 38 documented checks):

| Suite | Checks |
|---|---|
| `test_preprocessing.py` | cleaning, stratified split, **no data leakage**, missing values handled |
| `test_model.py` | saved model reproduces `metrics.json` exactly; selection used CV, not the test set; beats baselines |
| `test_explainability.py` | SHAP values add up for all three model types; cache matches the model; extreme inputs |
| `test_prediction.py` | input validation (text, negatives, pH limits, missing values, unusual values) |
| `test_app.py` | every page renders; full prediction flow; presets; error messages; page interactions |
| `test_cases.py` | 38 scenarios → `reports/test_report.md` (validation, predictions, behaviour, robustness, speed) |

## 11. Limitations
1. **Weak signal.** All feature–label correlations are below 0.034 and the best test ROC-AUC is
   0.660. About 1 in 3 predictions is wrong (test accuracy 64.9%, only 4.0 percentage points above
   always answering "non-potable").
2. **Synthetic-looking data that doesn't match real standards.** 99.9% of samples, including
   "potable" ones, have dissolved solids above 1,000 ppm, and 47% of potable samples with a known
   pH fall outside the WHO 6.5–8.5 range. The labels do not follow real safety rules, so the
   model learns this dataset, not chemistry (e.g. the Sulfate U-shape).
3. **Misses many potable samples.** Recall for the potable class is 0.434. We kept the 0.5
   threshold because calling unsafe water "potable" is the more dangerous mistake.
4. **No knowledge outside the training range.** A sample with every value = 0 is predicted
   "Potable 50.7%". The app shows a strong warning when 3+ values are outside the training range,
   but the model itself cannot recognise unusual inputs.
5. **Missing values = median.** A missing measurement is treated exactly like the median value,
   which affects the prediction (e.g. median Sulfate 333 sits in the non-potable zone).
6. **Only nine measurements.** Real potability depends on microbes, heavy metals (lead, arsenic),
   nitrates, etc., which are not in the data.
7. **Probabilities are not calibrated.** Class weighting shifts the average prediction to ~50%,
   so "70%" should be read as a ranking score, not a true frequency.

## 12. Future improvements
- Use a **real, labelled dataset** (e.g. lab results with WHO-based labels, microbial and metal tests).
- Already tried (see [Improvement attempts](#improvement-attempts-could-another-approach-do-better)):
  threshold tuning, iterative imputation, missing-value flags, engineered features, Extra Trees,
  HistGradientBoosting, SVM and stacking. None clearly beat the Random Forest on this data.
- **Probability calibration** (Platt scaling / isotonic regression) so probabilities mean real frequencies.
- **Out-of-distribution detection** (e.g. Isolation Forest) to refuse predictions on unusual samples.
- Add **SHAP interaction values** to show how pairs of features work together.
- Deploy online (Streamlit Community Cloud) and add batch prediction from a CSV upload.
