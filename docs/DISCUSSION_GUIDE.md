# AquaGuard AI: Project Discussion Guide

How to present, demo and defend the project. Every number here comes from the project's own
outputs (`models/metrics.json`, `reports/test_report.md`). If you retrain, re-check them.

1. [The 60-second pitch](#1-the-60-second-pitch)
2. [Cheat sheet: the numbers to remember](#2-cheat-sheet-the-numbers-to-remember)
3. [Live demo script (5 minutes)](#3-live-demo-script-5-minutes)
4. [Code walkthrough in plain language](#4-code-walkthrough-in-plain-language)
5. [Likely professor questions and answers](#5-likely-professor-questions-and-answers)
6. [If something goes wrong during the demo](#6-if-something-goes-wrong-during-the-demo)

---

## 1. The 60-second pitch
> "AquaGuard AI predicts whether water is potable from nine measurements such as pH, sulfate
> and hardness, and it **explains each prediction**. We used a real public dataset of 3,276 samples.
> We handled 38.6% of rows having missing values by filling them with the training median inside
> a scikit-learn pipeline, so there is no data leakage. We compared Logistic Regression, Random
> Forest and Gradient Boosting with 5-fold cross-validation and selected **Random Forest** by
> ROC-AUC. It reaches a test ROC-AUC of 0.660 and accuracy of 64.9%. That's modest, because
> the features are only weakly related to the label. Logistic Regression was no better than
> guessing, which told us the patterns are non-linear. With **SHAP** we found what the forest
> learned: for example, pH between about 6.6 and 8.3 pushes towards potable, close to the WHO
> guideline, even though pH's correlation with the label is almost zero. We verified the
> explanations: SHAP values add up exactly to every prediction, and shuffling the feature SHAP
> ranks most important hurts the model the most. Everything is in a five-page Streamlit app."

## 2. Cheat sheet: the numbers to remember
| Topic | Number |
|---|---|
| Dataset | 3,276 samples, 9 features; 61.0% non-potable / 39.0% potable |
| Missing | Sulfate 23.8%, pH 15.0%, Trihalomethanes 4.9%; 38.6% of rows affected |
| Split | 2,620 train / 656 test (stratified, seed 42) |
| Strongest correlation with label | 0.034 (Solids). pH: −0.004 |
| Selected model | Random Forest, 300 trees, class_weight="balanced" |
| CV ROC-AUC | RF 0.696 · GB 0.669 · LR 0.477 |
| Test (RF) | Accuracy 64.9% · Precision 0.566 · Recall 0.434 · F1 0.491 · ROC-AUC 0.660 |
| Baseline | Always "non-potable" = 61.0% accuracy; always "potable" = F1 0.561 |
| Confusion matrix (RF) | 315 ✓ non-potable, 85 non-potable called potable, 145 potable missed, 111 ✓ potable |
| SHAP top 3 | Sulfate 22.5%, pH 18.6%, Hardness 13.7% |
| SHAP base value | 49.9% |
| SHAP additivity error | 4.3 × 10⁻¹⁵ |
| Robustness (5 other splits) | RF 0.692 ± 0.027, best on 4/5 splits |
| Speed | prediction ≈ 28 ms, SHAP explanation ≈ 41 ms |
| Tests | 33 unit tests + 38 documented checks, all passing |

## 3. Live demo script (5 minutes)
Start the app beforehand (`.venv/bin/streamlit run app.py`) so the model is already loaded.

1. **Home (30 s).** "These cards are read from saved results, nothing is typed in by hand. Best
   model Random Forest, test ROC-AUC 0.660. Here are the four steps of the system."
2. **Prediction (90 s).**
   - Click **"Example: likely potable"**. "This is a real test sample, labelled potable."
     Press **Predict**: *Potable, 95.3%*.
   - Open **Feature contributions**: "Blue bars push towards potable. Sulfate = 244.8 adds
     30 percentage points, which is the biggest reason."
   - Open **Step-by-step**: "We start at the average, 49.9%, and each measurement moves the
     prediction until we reach 95.3%. The numbers add up exactly."
   - Change **pH to 3.5** and predict again: P(potable) drops from 95.3% to 61.7%, and pH becomes
     the biggest bar, in orange (−18.7 percentage points). "Same water, only acidic: the model
     reacts exactly where chemistry says it should."
3. **Explainable AI (90 s).**
   - **Global importance:** "Sulfate and pH matter most."
   - **Feature effects → pH:** "This is the inverted U: neutral pH pushes towards potable, acidic
     or alkaline away from it. A correlation coefficient of −0.004 could never show this."
   - Point at the green **Verified** box: the SHAP values add up to the predictions.
4. **Model Performance (60 s).** Comparison chart and the dashed baseline: "Random Forest beats
   'always non-potable'. Logistic Regression doesn't." Open the **Confusion matrices** tab and
   read the info box.
5. **Dataset Exploration (30 s).** The **Correlations** tab: "every correlation is tiny, which
   is why this is a hard problem and why the non-linear model wins."
6. **Close (10 s).** Point at the disclaimer: educational, not a certified assessment.

**Optional "limitation" demo:** set every value to 0 and predict. The app shows a red-flag
warning that the sample is unlike the training data. Explain *why* the model still outputs a
number (see Q31).

## 4. Code walkthrough in plain language
Follow one sample from raw data to an explained prediction.

**Step 1: settings (`src/config.py`).** One list fixes the order of the nine features
everywhere, so training, the form and the SHAP plots always agree:
```python
FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
RANDOM_STATE = 42   # fixed seed -> results are reproducible
```

**Step 2: cleaning and splitting (`src/data_preprocessing.py`).** Duplicates are dropped and
impossible values become missing. Then the data is split **before** any statistics are learned:
```python
train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
```
`stratify=y` keeps 39% potable in both parts.

**Step 3: the preprocessing pipeline.** Missing values are filled with the median, but the
median is learned inside the pipeline from the training rows only:
```python
steps = [("imputer", SimpleImputer(strategy="median"))]
if scale:
    steps.append(("scaler", StandardScaler()))   # only Logistic Regression needs this
```

**Step 4: training (`src/train.py`).** Each model is glued to the preprocessing so they're
trained together, and `GridSearchCV` tries every combination of settings with 5-fold CV
(simplified excerpt):
```python
Pipeline([("preprocessor", build_preprocessor(scale=False)),
          ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced"))])
GridSearchCV(pipeline, param_grid, scoring=[...], refit="roc_auc", cv=StratifiedKFold(5))
```
In each fold, the imputer is fitted on 4/5 of the training data and tested on the remaining 1/5.
This is why there is no leakage even *inside* cross-validation. The algorithm with the highest
mean CV ROC-AUC is saved with `joblib.dump()` together with its feature list, threshold and
training value ranges.

**Step 5: evaluation (`src/evaluation.py`).** The saved pipeline predicts probabilities for the
656 test rows; `P ≥ 0.5` → Potable. Then scikit-learn's `accuracy_score`, `precision_score`,
`recall_score`, `f1_score`, `roc_auc_score`, `confusion_matrix` and `classification_report` are
computed and stored in `metrics.json`.

**Step 6: explaining (`src/explainability.py`).** SHAP's TreeExplainer reads the trees inside
the forest. We give it the data *after* the imputer, exactly what the model sees, and take the
values for class 1 (Potable) (simplified excerpt):
```python
self.explainer = shap.TreeExplainer(self.model)
sv = self.explainer.shap_values(self.transform(X))   # shape: (samples, 9 features, 2 classes)
sv = sv[:, :, 1]                                     # contributions towards "Potable"
```
`check_additivity()` proves `base + sum(SHAP) == prediction`. `describe_single()` turns the
numbers into sentences. `describe_global()` splits each feature's real values into 5 groups to
describe which value ranges push towards potable.

**Step 7: the app (`pages/1_Prediction.py`, `src/prediction.py`).** The form collects nine
numbers. `validate_input()` rejects bad input (text, negatives, pH outside 0–14, more than 4
missing) and warns about values outside the training range. `predict()` calls the saved
pipeline. `explain_single()` produces the SHAP table that the charts and text are drawn from.
The model and explainer are loaded once with `@st.cache_resource`, so nothing is retrained.

## 5. Likely professor questions and answers

### Data and preprocessing
**Q1. Why this dataset?** It's a real public dataset with a clear binary target, nine
interpretable measurements, and realistic problems (missing values, imbalance) to handle. It
meets the "real-world dataset" requirement and is small enough to explain fully.

**Q2. How did you handle missing values, and why not just delete those rows?** Deleting would
remove 1,265 rows (38.6%). We fill each missing value with the training-set median. The median
is robust to outliers. We checked that missingness is similar for both classes (e.g. pH missing
15.7% vs 13.9%), so filling doesn't create a fake signal.

**Q3. What is data leakage and how did you avoid it?** Leakage is when information from the test
set influences training, giving over-optimistic scores. We split first, and the imputer and scaler
are inside the Pipeline, so they learn their statistics only from training data, and inside CV
only from the training folds. A unit test checks that the imputer's medians equal the training
medians, not the full-data medians.

**Q4. Why stratified splitting?** The classes are 61/39. Stratification keeps that ratio in train
and test (both 39.0% potable), so the test set is representative.

**Q5. Why did you keep the outliers?** They make up only 0.3–2.5% of each feature and none are
physically impossible (pH within 0–14, nothing negative). Tree models split on thresholds, so
extreme values don't distort them, and the median imputer is unaffected. Removing real
measurements would throw away information.

**Q6. Why scale features only for Logistic Regression?** LR multiplies each feature by a weight.
Without scaling, Solids (~20,000) would dominate Turbidity (~4) and regularisation would treat
them unfairly. Trees only ask "is the value above a threshold?", so scaling changes nothing for them.

**Q7. What did the EDA tell you?** The class averages are almost identical and every correlation
with the label is below 0.034, so no single feature or straight line separates the classes. But
the *spread* differs (potable pH std 1.45 vs 1.68), which hinted at non-linear patterns that trees
can find.

### Models and evaluation
**Q8. Why these three algorithms?** They show a progression: a simple linear baseline (LR), a
bagging ensemble (RF) and a boosting ensemble (GB). Comparing them tests whether the problem is
linear. It isn't: LR's CV ROC-AUC was 0.477.

**Q9. Explain Random Forest simply.** It builds 300 decision trees. Each tree sees a random
sample of rows and, at each split, a random subset of features, so the trees differ. Each tree
votes and the forest averages the votes. Many diverse trees together make fewer mistakes than one
tree and overfit less.

**Q10. Random Forest vs Gradient Boosting?** RF builds independent trees in parallel and
averages them (bagging). GB builds trees one after another, each fixing the previous trees' errors
(boosting). GB is often stronger, but here RF won (CV 0.696 vs 0.669), and RF won on 4 of 5
other random splits too.

**Q11. How did you choose hyperparameters?** Grid search with 5-fold stratified cross-validation
on the training set only. E.g. for RF we tried max_depth {None, 10, 20}, min_samples_leaf {1, 2, 5}
and max_features {sqrt, 0.5}: 18 combinations × 5 folds.

**Q12. Why choose the model by ROC-AUC and not accuracy or F1?** Accuracy is misleading with
imbalance: always saying "non-potable" already gets 61.0%. F1 is misleading too: always saying
"potable" gets F1 = 0.561, higher than our real models. ROC-AUC measures how well the model ranks
potable above non-potable at every threshold, and a constant prediction can't game it.

**Q13. Isn't 64.9% accuracy bad?** It's modest, and we say so. The baseline is 61.0% and the
features barely relate to the label (max correlation 0.034). The meaningful comparison is ROC-AUC
0.660 vs 0.5 for guessing, and RF vs LR (0.547). Our results were consistent across CV, the test
set and 5 extra splits, so they are real rather than lucky.

**Q14. How did you handle class imbalance?** `class_weight="balanced"` for LR and RF and balanced
sample weights for GB. Errors on the minority class (potable) count more during training, so the
model doesn't simply ignore it. We also judged the models by ROC-AUC rather than accuracy.

**Q15. Read the confusion matrix.** Out of 400 truly non-potable test samples, 315 were correct
and 85 were wrongly called potable. Out of 256 truly potable samples, 111 were found and 145
missed. Precision 0.566 means that when the model says "potable", it's right 57% of the time.
Recall 0.434 means it finds 43% of the potable samples.

**Q16. Random Forest has training ROC-AUC 1.000. Isn't that overfitting?** Fully grown trees
memorise the training data, so training scores are always near perfect for RF. What matters is
generalisation: CV (0.696) and test (0.660) agree, and the grid search *chose* deep trees over
shallower ones because they cross-validated better.

**Q17. Why keep the 0.5 threshold when recall is only 0.434?** In water safety, calling unsafe
water "potable" (a false positive) is the dangerous error. Lowering the threshold would find more
potable samples but also pass more unsafe ones. Choosing a threshold should use cross-validation
and domain input, never the test set. This is listed as future work.

### SHAP and explainability
**Q18. What is SHAP, in one minute?** It's based on Shapley values from game theory. The features
are players and the prediction is the payout. Each feature's SHAP value is its average marginal
contribution over all orders in which features could be added. For any sample, base value + sum of
SHAP values = prediction. Positive values push towards potable, negative towards non-potable.

**Q19. How do you know the explanations match your model?** (1) TreeExplainer computes exact
values from the trained trees. (2) We check additivity on all 656 test samples: max error
4.3 × 10⁻¹⁵. (3) As an independent check, shuffling Sulfate (top SHAP feature) drops ROC-AUC by
0.112, while shuffling Organic Carbon (lowest) changes it by −0.003. (4) Varying pH while keeping
everything else fixed reproduces the inverted U that SHAP shows.

**Q20. What is the base value and why is it 49.9% and not 39%?** It's the model's average
prediction. Because of class weighting, the forest treats both classes as equally common, so its
average output is about 50%.

**Q21. pH has a correlation of −0.004 but is the second most important feature. How?**
Correlation only measures straight-line relationships. pH has a curved effect: neutral (6.6–8.3)
pushes towards potable, while both acidic and alkaline push away. These cancel out in a correlation
coefficient, but trees and SHAP capture them. This is the main reason Random Forest beats Logistic
Regression.

**Q22. Global vs local explanations?** Local = one prediction (bar chart and waterfall on the
Prediction page). Global = the whole model: mean |SHAP| importance, the summary beeswarm plot and
dependence plots, computed over all 656 test samples.

**Q23. How do you read the summary (beeswarm) plot?** Each row is a feature, each dot a sample.
Horizontal position = SHAP value (right = towards potable). Colour = measured value (light = low,
dark = high). Light and dark dots on both sides indicate a non-linear effect.

**Q24. The Sulfate U-shape. Is that real chemistry?** No. Unusually low *or* high sulfate pushing
towards potable is a pattern in this (largely synthetic) dataset, not a scientific fact. SHAP shows
what the model learned from the data, and that's exactly how we found this quirk. It's a
strength of explainability: it exposes questionable patterns.

**Q25. How does a missing value show up in SHAP?** It is filled with the training median before
the model sees it, so it gets the SHAP value of the median. The app labels such values "(filled)",
and the dependence plots draw them in grey. E.g. a missing Sulfate becomes 333 mg/L, which sits in
the non-potable zone, so leaving Sulfate blank lowers P(potable) slightly.

**Q26. Why TreeExplainer and not KernelExplainer?** TreeExplainer is exact and fast for tree
models (about 40 ms per sample). KernelExplainer is model-agnostic but approximate and far slower.
Our code also supports LinearExplainer if Logistic Regression were ever selected.

### Engineering and the app
**Q27. Does the app retrain the model?** No. The pipeline is trained offline (`run_pipeline.py`)
and saved with joblib. The app loads it once per server with `st.cache_resource`. SHAP values for
the test set are cached too, and rebuilt automatically only if the model file changes.

**Q28. How do you handle invalid input?** `validate_input()` rejects text, infinity, negative
values, pH outside 0–14, unknown fields and more than 4 missing values. It warns about values
outside the training range, and shows a strong warning when 3 or more are unusual. 15 validation
cases are documented in the test report.

**Q29. How do you know the project works?** 33 automated unit tests (including a test that the
saved model reproduces `metrics.json` exactly and a test that every app page renders) plus 38
documented scenario checks. We also rebuilt the project in an empty folder from
`requirements.txt`: every metric, prediction and SHAP value was identical.

**Q30. Why Pipeline and joblib?** A Pipeline keeps preprocessing and model together, so the
same steps run in training, cross-validation and the app, which prevents mistakes and leakage.
joblib efficiently saves scikit-learn objects containing large NumPy arrays (like 300 trees).

### Limitations and ethics
**Q31. Why does an all-zero sample get "Potable 50.7%"?** A Random Forest can't recognise that an
input is unlike its training data; each tree simply follows its rules to a leaf. The app detects
that 9 of 9 values are outside the training range and shows a strong "should NOT be trusted"
warning. A real system would add out-of-distribution detection.

**Q32. Could this be used to decide if real water is safe?** No. The dataset doesn't follow real
standards (99.9% of samples, even "potable" ones, exceed 1,000 ppm dissolved solids), key
contaminants like bacteria and lead aren't measured, and accuracy is 64.9%. The app shows a
disclaimer on every page.

**Q33. What would you improve with more time?** We already tried the usual ideas
(`src/experiments.py`, *Model Performance → Improvement attempts*): iterative imputation,
missing-value flags, engineered pH/Sulfate features, Extra Trees, HistGradientBoosting, SVM,
stacking and a tuned threshold. All landed within the fold-to-fold noise of the Random Forest,
so the limit is the data, not the algorithm. Next steps: a real lab dataset (WHO-based labels,
bacteria, metals), probability calibration and out-of-distribution detection.

**Q33b. Your accuracy is 65%, but online notebooks get 80%+. Why?** Those usually leak test
information, e.g. filling missing values or using SMOTE before splitting. Our imputer is fitted
inside each training fold only (a test checks this), so our score is what you'd get on new water.

**Q34. What did you learn?** (1) A high accuracy number can hide a useless model, so always
compare against baselines. (2) Correlation can miss non-linear relationships. (3) Explainability
is a debugging tool, not just decoration: SHAP revealed both a sensible pattern (neutral pH) and
a dataset artefact (the Sulfate U-shape).

## 6. If something goes wrong during the demo
| Problem | Fix |
|---|---|
| "Trained model not found" | Run `.venv/bin/python run_pipeline.py`, then reload |
| Port already in use | `.venv/bin/streamlit run app.py --server.port 8502` |
| First page is slow | The first load reads the model and SHAP cache; later pages are instant |
| Version warning about scikit-learn | `.venv/bin/pip install -r requirements.txt` (or retrain) |
| No internet | Fine: the dataset is already in `data/raw/` |
