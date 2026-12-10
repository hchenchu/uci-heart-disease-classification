# SecondLook: Heart Disease Risk Review

A recall-first classification model and web app that flags patients who may have heart disease for further clinical review, built on the UCI Heart Disease data.

> **Status: pilot.** SecondLook is a decision-support prototype. It is not a medical device, has not been validated on current patients, and a clinician makes every final decision.

---

## 1. The business problem

Cardiovascular disease remains a leading cause of mortality, and clinicians lack reliable, data-driven tools to support early risk assessment. That gap carries a high clinical cost when a sick patient is missed.

Further work-up after a stress test (imaging, angiography, specialist review) is limited, so someone has to decide who is looked at first. Two mistakes are possible, and they are not equally costly:

| Mistake | Consequence |
|---|---|
| **Missed case**: a sick patient is cleared | Delayed treatment, often irreversible |
| **False alarm**: a healthy patient is flagged | An extra work-up, some anxiety, a used slot |

## 2. Our approach

We train classification models to predict the presence of heart disease from structured patient data, **prioritising recall** so that high-risk patients are flagged for further review rather than being incorrectly cleared.

- **Target:** heart disease present (`num > 0`) vs. absent (`num = 0`).
- **Inputs (10):** age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, ST depression.
- **Output:** a flag (for review / not flagged) and a model score, with the factors that drove the score.
- **Users and moment of use:** cardiologists, cardiology NPs/PAs and referring physicians reviewing patients **after an exercise stress test**, to decide who to prioritise for further work-up. Values are typed in from the chart, ECG and stress test reports, by the clinician or a delegate. A clinician decides what happens next.
- **Not for:** screening the general population, patients without a stress test, or direct use by patients. The data comes only from patients already referred for cardiac evaluation.

## 3. What it solves

| Need | What SecondLook does |
|---|---|
| Consistent review after the stress test | Same ten inputs, same rules, every patient |
| Don't clear a sick patient | Threshold set by cross-validation to reach about 90% recall |
| Stress test not done yet | The patient is listed as **awaiting stress test** and not scored. Stress test values are never estimated. |
| Cholesterol or fasting blood sugar not measured | Scored with a typical value filled in, and a "less certain" warning |
| Bad data entry | Impossible values (cholesterol 0, age 150) are rejected. Unusual ones trigger a warning. |
| Thin training data (women, under-40s) | Shows how many similar patients the model has seen and warns when it is few |
| Trust and explainability | Score, threshold and per-factor contributions are shown together |
| Misreading a negative result | "Not flagged" is worded as **not a clearance** |
| Misreading a positive result | A flag is worded as "look closer", with false alarms expected and a clinician as the next step |
| Who to look at first | A patient list, sorted by score, built one patient at a time or from a CSV, and downloadable |
| What a flag means at my clinic | A table shows how the share of false alarms changes with how common disease is |

## 4. Results

All figures use real patients only. The deployed model is **logistic regression** with a flag threshold of **0.31**.

**Headline: average over 100 random train/test splits**

Each split trains on a random 80% of the 851 patients, sets the threshold from that 80% alone (out-of-fold scores, 90% recall target), and scores the other 20%, which the model never saw. The range covers 9 in 10 splits.

| Model | ROC-AUC | Recall | Specificity | Precision | PR-AUC |
|---|---|---|---|---|---|
| **Logistic regression (deployed)** | **0.88** (0.84–0.92) | **0.90** (0.85–0.96) | **0.69** (0.62–0.76) | **0.78** (0.74–0.82) | **0.88** (0.83–0.93) |
| Random forest | 0.88 (0.84–0.91) | 0.90 (0.85–0.96) | 0.69 (0.60–0.76) | 0.78 (0.73–0.81) | 0.87 (0.82–0.92) |
| XGBoost | 0.87 (0.83–0.91) | 0.91 (0.84–0.96) | 0.66 (0.58–0.73) | 0.76 (0.72–0.80) | 0.87 (0.82–0.92) |

**How to read it**

- About **90 in 100** patients with disease are flagged. About **31 in 100** patients without disease are flagged too. That is the price of recall.
- **The models are indistinguishable.** Their ranges overlap almost completely. Logistic regression is used because it scored best in training-set cross-validation (PR-AUC 0.88) and its reasons are easy to show.
- **Why repeated splits.** With about 170 test patients, one split is noisy: ROC-AUC for the same method ranges from about 0.84 to 0.92 depending only on which patients land in the test set. The fixed split used for model selection (seed 42, 171 test patients) happened to fall low, at ROC-AUC 0.85 and recall 0.89.
- **Same as the earlier version.** The earlier app reported ROC-AUC 0.92 from one split of all 920 patients. Repeating that approach over 100 splits averages 0.88 as well, so 0.92 was a favourable split, not a better model. On the same complete-data patients the two approaches score the same (0.889 vs 0.888). The 69 excluded patients were harder to predict, not easier (ROC-AUC 0.77 for the earlier model).
- **Precision depends on how common disease is.** The modeled data is 54% disease. Where disease is rarer, a larger share of flags would be false alarms.

**Transfer to a new site (leave-one-cohort-out, logistic regression)**

Train on three cohorts, test on the fourth. The threshold is set on the training cohorts only.

| Held-out cohort | Patients | % disease | Recall | Specificity | ROC-AUC |
|---|---|---|---|---|---|
| Cleveland | 303 | 46 | 0.86 | 0.68 | 0.86 |
| Hungarian | 292 | 36 | 0.91 | 0.68 | 0.89 |
| Switzerland | 116 | 93 | 0.88 | 0.63* | 0.74 |
| VA | 140 | 79 | 0.98 | 0.17 | 0.73 |

\*Only 8 Switzerland patients are disease-free, so its specificity is very uncertain.

Recall holds up at every site. Discrimination drops at Switzerland and VA, and at VA the model flags almost everyone. A new clinic should expect a worse operating point than the pooled test set suggests until the model is checked on its own patients.

## 5. Data

Source: [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), using all four processed cohorts. 920 patients in total.

| Cohort | Patients | Mean age | % female | % with disease | % cholesterol missing or 0 |
|---|---|---|---|---|---|
| Cleveland | 303 | 54.4 | 32.0 | 45.9 | 0 |
| Hungarian | 294 | 47.8 | 27.6 | 36.1 | 7.8 |
| Switzerland | 123 | 55.3 | 8.1 | 93.5 | 100 |
| VA | 200 | 59.4 | 3.0 | 74.5 | 28 |

**Cleaning and design decisions**

- Cholesterol 0 and resting blood pressure 0 in the raw files are treated as **missing**, not as measurements.
- **Training matches use.** The app will not score a patient missing any required field, so those patients are excluded from training and testing rather than imputed. **851 of 920** patients are modeled (excluded: Hungarian 2, Switzerland 7, VA 60). Stress-test values are never imputed.
- **Only cholesterol and fasting blood sugar may be blank.** They are often unmeasured in practice. The pipeline imputes them (median and most frequent, fit on training data only), and the app warns that the score is less certain. All Switzerland cholesterol values are missing, so they are imputed. No missing-value indicator is used, because it would reveal the cohort.
- **Negative ST depression is allowed** (down to -3). 12 patients (11 Switzerland, 1 VA) have values down to -2.6, most likely ST elevation recorded as negative. The app accepts them with a confirmation warning.
- **`slope` was tested and left out.** On the same 606 patients it improved AUC by under 0.01. Requiring it would drop 245 patients, mostly disease-free Hungarian ones, and imputing it would leak the outcome, because in Hungarian a missing slope mostly means no disease.
- **No synthetic data.** An earlier smoothed-bootstrap augmentation (10,000 rows) made no difference to any metric and added made-up stress-test values, so it was removed.
- `ca`, `thal` and `slope` are **excluded**. They are missing for many patients. `slope` was tested and added almost nothing (see below); `ca` comes from angiography, part of the outcome work-up itself.
- The cohort (`source`) is kept for analysis but is **never a model input**.
- The Framingham dataset was considered and **not merged**. It predicts a different outcome (10-year CHD risk), so combining it with disease presence would mix two different questions.

## 6. Method

1. **Modeling set.** Patients with every required field (851 of 920). See *Cleaning and design decisions*.
2. **Split first.** 80/20 split of real records stratified by `num` (680 train / 171 test).
3. **Preprocessing inside the model pipeline.** Median imputation and scaling for numeric fields. Most-frequent imputation and one-hot encoding for categorical fields. Fit on training data only, and inside each cross-validation fold.
4. **Models compared.** Logistic regression, random forest, XGBoost.
5. **Threshold.** The highest threshold that still reaches 90% recall on out-of-fold training predictions. The test set is not used to choose it.
6. **Selection.** The deployed model is the one with the best cross-validated PR-AUC.
7. **Repeated splits.** 100 random 80/20 splits per model, each with its own preprocessing, threshold and fit on the training part only. Reported as mean and 5th–95th percentile (`python train.py --repeats 100`; takes a few minutes. The app's first-launch training skips this and keeps the saved results).
8. **Site transfer.** Leave-one-cohort-out evaluation for each model, saved in `artifacts/metrics.json`.
9. **Final model.** Refit on all 851 modeled records. Reported figures come from train-split models, never the final one.

## 7. The app

A warm, light theme (cream with a teal accent, rounded shapes) with the SecondLook mark, a magnifying glass over a heartbeat line. Navigation is at the top: **Assess**, **My list**, **About**.

| Page | Purpose |
|---|---|
| **Assess** (home) | Three short steps: **Patient** (reference, age, sex, chest pain) → **Tests** (resting measures, ECG and stress test report) → **Result**. The result shows one of four states (flagged for review, not flagged, awaiting stress test, needs correction), the score against the flag line, and any warnings. "Why this score?" and "Data check" open on request. Add the patient to the list, edit values, or start a new patient. "Try an example" loads sample cases. |
| **My list** | Everyone added or uploaded, flagged patients first by score. Filter by result, show entered values, download, open a patient to add stress test results later, or remove patients. Upload a CSV (template and demo list provided). |
| **About** | Three tabs: *In short* (how it works, who it is for and not for), *How well it works* (100-patient picture, what a flag means at different disease rates, results at a new hospital, model comparison), *Data and limits*. |

**Privacy.** The list lives only in the browser tab (Streamlit session state). Refreshing or closing the tab clears it, and nothing is saved on the server. Users download the list to keep it and should avoid full names.

**Re-uploading.** A CSV row whose `patient_id` is already in the list replaces it, so a clinic can upload the list again once stress test results are in.

## 8. Run it locally

You need [mamba](https://github.com/conda-forge/miniforge) (Miniforge) and Git.

**1. Get the code**
```bash
git clone https://github.com/preetham13181/uci-heart-disease-classification.git
cd uci-heart-disease-classification
```

**2. Create the environment**

Create `environment.local.yml` in the repo root (skip if it already exists):
```yaml
name: uci_heart_disease_env
channels:
  - conda-forge
dependencies:
  - python=3.11
  - pip
  - numpy>=1.24
  - pandas>=2.0
  - scikit-learn>=1.3
  - xgboost>=2.0
  - llvm-openmp
  - joblib>=1.3
  - pytest
  - streamlit>=1.35
```
Then:
```bash
mamba env create -f environment.local.yml
mamba activate uci_heart_disease_env
export PYTHONNOTUSERSITE=1
```

**3. Check you are using the right Python**
```bash
which python    # should end in .../envs/uci_heart_disease_env/bin/python
```
If it shows `/usr/local/bin/python`, call the environment's Python by its full path in every command below:
`~/miniforge3/envs/uci_heart_disease_env/bin/python`

**4. Get the data**

`train.py` uses `data/uci_heart_combined.csv` if it exists, and otherwise downloads the four UCI files. If your network blocks the download (an SSL certificate error), create the CSV from the files on another machine or in Colab, then place it at `data/uci_heart_combined.csv`. It should have 920 rows and 15 columns (the 14 UCI fields plus `source`):
```bash
python -c "import pandas as pd; d=pd.read_csv('data/uci_heart_combined.csv'); print(d.shape)"   # (920, 15)
```

**5. Train and save the model**
```bash
python train.py
```
This compares all models, prints the results table, and writes the saved model, statistics, test scores and a demo file to `artifacts/`. It takes a few minutes.

**6. Start the app**
```bash
python -m streamlit run app.py
```
Open http://localhost:8501. Stop it with Ctrl+C.

**7. (Optional) run the tests**
```bash
python -m pytest tests
```

**Troubleshooting**

| Symptom | Fix |
|---|---|
| XGBoost cannot load `libomp.dylib` (Mac) | Use the mamba environment (it includes `llvm-openmp`), or `brew install libomp` |
| `No module named 'numpy._core'` in the app | The app and `train.py` ran in different Python versions. Retrain and run both with the same environment's Python |
| SSL `CERTIFICATE_VERIFY_FAILED` while downloading | Use the committed CSV approach in step 4 |
| `No module named streamlit` | `mamba install -n uci_heart_disease_env -c conda-forge streamlit` |
| App says it is preparing the model | The saved model is missing, so it is training on first launch. Wait about a minute, or run `train.py` first |

## 9. Deploy (Streamlit Community Cloud)

1. Make sure `data/uci_heart_combined.csv` is committed. The saved model file is ignored and rebuilt on first launch, which avoids library version mismatches.
2. Push to GitHub.
3. At [share.streamlit.io](https://share.streamlit.io) choose **Create app**, select the repository and branch `main`, set the main file to `app.py`, and deploy.
4. The cloud uses `requirements.txt` (not `environment.local.yml`). The first visit takes a minute or two while the model trains.

## 10. Project structure

```
app.py               Streamlit app (pages, layout, charts)
heart_core.py        Data cleaning, modeling set, validation, scoring, explanations
train.py             Model comparison, threshold selection, saves artifacts/
requirements.txt     Packages for Streamlit Cloud
environment.local.yml      Packages for local development with mamba
tests/               Unit tests for cleaning, validation and scoring
data/                uci_heart_combined.csv (combined UCI cohorts)
artifacts/           Saved model, statistics, test scores, demo file (generated)
.streamlit/          App theme
```

## 11. Limitations

- **Small, old, multi-site data.** 920 patients from four hospitals, recorded decades ago. Not representative of current populations.
- **Women and under-40s are under-represented.** About 20% of patients are women and about 7% are under 40. Scores are less reliable there.
- **The cohorts differ a lot.** Switzerland and VA are mostly disease cases, and Switzerland has no cholesterol values. The model may partly learn which hospital a patient came from.
- **Scores are not probabilities.** They rank patients and are not calibrated.
- **No external or prospective validation.** Leave-one-cohort-out results show weaker discrimination at Switzerland and VA, and very low specificity at VA. No current patients have been tested.
- **Excluding incomplete patients shifts VA slightly.** VA patients missing stress-test data had less disease (62%) than those kept (79%).
- **Excluded features.** `ca`, `thal` and `slope` could add accuracy but need specialised tests.

## 12. Next steps

1. Calibrate the score into a true probability.
2. Check performance separately for women and younger patients.
3. Validate prospectively on current patients from the target site.
4. Decide the flag threshold with clinicians, using their own capacity and cost trade-offs.
5. Complete the regulatory review that decision-support software requires before any real use.

## Team

- Hemanth
- Jonhatan
- Preetham

## Data citation

Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, R. (1989). *Heart Disease*. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/45/heart+disease