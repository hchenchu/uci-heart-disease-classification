# SecondLook: Heart Disease Risk Review

A recall-first classification model and web app that flags patients who may have heart disease for further clinical review, built on the UCI Heart Disease data.

> **Status: pilot.** SecondLook is a decision-support prototype. It is not a medical device, has not been validated on current patients, and a clinician makes every final decision.

---

## 1. The business problem

Cardiovascular disease remains a leading cause of mortality, and clinicians lack reliable, data-driven tools to support early risk assessment. That gap carries a high clinical cost when a sick patient is missed.

Work-up capacity (stress tests, imaging, specialist review) is limited, so someone has to decide who is looked at first. Two mistakes are possible, and they are not equally costly:

| Mistake | Consequence |
|---|---|
| **Missed case**: a sick patient is cleared | Delayed treatment, often irreversible |
| **False alarm**: a healthy patient is flagged | An extra work-up, some anxiety, a used slot |

## 2. Our approach

We train classification models to predict the presence of heart disease from structured patient data, **prioritising recall** so that high-risk patients are flagged for further review rather than being incorrectly cleared.

- **Target:** heart disease present (`num > 0`) vs. absent (`num = 0`).
- **Inputs (10):** age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, maximum heart rate, exercise-induced angina, ST depression.
- **Output:** a flag (for review / not flagged) and a model score, with the factors that drove the score.
- **Users and moment of use:** triage nurses and referral coordinators at intake or pre-referral, to order the queue for further review. A clinician decides what happens next.

## 3. What it solves

| Need | What SecondLook does |
|---|---|
| Consistent first-pass triage | Same ten inputs, same rules, every patient |
| Don't clear a sick patient | Threshold set by cross-validation to reach about 90% recall |
| Incomplete records | Missing values are listed and the app refuses to score. It never fills gaps silently. |
| Bad data entry | Impossible values (cholesterol 0, age 150) are rejected. Unusual ones trigger a warning. |
| Thin training data (women, under-40s) | Shows how many similar patients the model has seen and warns when it is few |
| Trust and explainability | Score, threshold and per-factor contributions are shown together |
| Misreading a negative result | "Not flagged" is worded as **not a clearance** |
| Misreading a positive result | A flag is worded as "look closer", with false alarms expected and a clinician as the next step |
| Capacity planning | A threshold explorer shows flags, misses and false alarms per N patients at your own prevalence and cost assumptions |

## 4. Results

Held-out real test set: **184 patients**, never used for training or for choosing the threshold. The deployed model is **logistic regression trained on real data only**, with a flag threshold of **0.34**.

| Model | Training data | CV PR-AUC | Test recall | Test specificity | Test precision | Test ROC-AUC |
|---|---|---|---|---|---|---|
| **Logistic regression** | **real only (deployed)** | **0.862** | **0.941** | **0.659** | **0.774** | **0.923** |
| Logistic regression | real + synthetic | 0.861 | 0.941 | 0.659 | 0.774 | 0.923 |
| Random forest | real only | 0.848 | 0.941 | 0.671 | 0.780 | 0.914 |
| Random forest | real + synthetic | 0.846 | 0.941 | 0.707 | 0.800 | 0.904 |
| XGBoost | real only | 0.850 | 0.931 | 0.659 | 0.772 | 0.909 |
| XGBoost | real + synthetic | 0.845 | 0.931 | 0.634 | 0.760 | 0.912 |

**How to read it**

- About **94 in 100** patients with disease are flagged. About **34 in 100** patients without disease are flagged too. That is the price of recall.
- **Augmentation made no real difference.** Synthetic rows are resampled from real patients, so they add no new information. All metrics are reported on real patients only.
- **The model differences are within noise.** With 184 test patients, recall of 0.94 could plausibly be anywhere from about 0.88 to 0.97. We chose logistic regression because it scored best in cross-validation and is the easiest to explain.
- **Precision depends on how common disease is.** The training data is 55% disease. In a population where disease is rarer, a larger share of flags would be false alarms. The *Choose a threshold* page shows this.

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
- `ca`, `thal` and `slope` are **excluded**. They are missing for most patients and need specialised tests that an intake user rarely has.
- The cohort (`source`) is kept for analysis but is **never a model input**.
- The Framingham dataset was considered and **not merged**. It predicts a different outcome (10-year CHD risk), so combining it with disease presence would mix two different questions.

## 6. Method

1. **Split first.** 80/20 stratified split of real records (736 train / 184 test) before anything is generated.
2. **Preprocessing inside the model pipeline.** Median imputation and scaling for numeric fields. Most-frequent imputation and one-hot encoding for categorical fields. Fitted on training data only.
3. **Augmentation experiment.** Synthetic training rows come from a smoothed bootstrap of real training rows (same outcome class, small noise on continuous values). They are generated from the training portion only, and inside each cross-validation fold. Augmented training sets are 10,000 rows. The test set stays real.
4. **Models compared.** Logistic regression, random forest, XGBoost, each on real-only and augmented training.
5. **Threshold.** The highest threshold that still reaches 90% recall on out-of-fold training predictions. The test set is not used to choose it.
6. **Selection.** The deployed configuration is the one with the best cross-validated PR-AUC.
7. **Final model.** Refit on all 920 real records. Test figures above come from the train-split model.

## 7. The app

| Page | Purpose |
|---|---|
| **Overview** | Business problem, a 100-patient picture of catches and false alarms, who the model has seen, real-vs-augmented comparison, safeguards |
| **Assess a patient** | Live form with example cases, flag, score, coverage check and a "what drove this score" chart |
| **Score a file** | Upload a CSV (or load the demo file). Every row is scored or given a clear reason. Download results. |
| **Choose a threshold** | Sliders for threshold, prevalence and cost ratio. Shows flags, misses, false alarms and expected cost. |
| **Model details** | Model comparison, cohort tables, age/sex coverage, intended use and limits |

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
heart_core.py        Data cleaning, augmentation, validation, scoring, explanations
train.py             Model comparison, threshold selection, saves artifacts/
data_prep.py         Original data loading and augmentation notebook-style script
requirements.txt     Packages for Streamlit Cloud
environment.local.yml      Packages for local development with mamba
tests/               Unit tests for validation, scoring and augmentation
data/                uci_heart_combined.csv (combined UCI cohorts)
artifacts/           Saved model, statistics, test scores, demo file (generated)
.streamlit/          App theme
```

## 11. Limitations

- **Small, old, multi-site data.** 920 patients from four hospitals, recorded decades ago. Not representative of current populations.
- **Women and under-40s are under-represented.** About 20% of patients are women and about 7% are under 40. Scores are less reliable there.
- **The cohorts differ a lot.** Switzerland and VA are mostly disease cases, and Switzerland has no cholesterol values. The model may partly learn which hospital a patient came from.
- **Scores are not probabilities.** They rank patients and are not calibrated.
- **No external or prospective validation.** The test set is a random split of the same pooled data, so it does not show how the model would perform at a new hospital.
- **Excluded features.** `ca`, `thal` and `slope` could add accuracy but need specialised tests.

## 12. Next steps

1. Hold out a whole hospital cohort in turn (train on three, test on one) to estimate transfer to a new site.
2. Calibrate the score into a true probability.
3. Check performance separately for women and younger patients.
4. Validate prospectively on current patients from the target site.
5. Decide the flag threshold with clinicians, using their own capacity and cost trade-offs.
6. Complete the regulatory review that decision-support software requires before any real use.

## Team

- Hemanth
- Jonhatan
- Preetham

## Data citation

Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, R. (1989). *Heart Disease*. UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/45/heart+disease