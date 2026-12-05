#!/usr/bin/env bash
# Run from the ROOT of your cloned uci-heart-disease-classification repo.
# Writes the app files next to your existing data_prep.py (it does not touch data_prep.py or README.md).
set -e
mkdir -p tests data artifacts

cat > heart_core.py <<'HEARTEOF'
"""Shared logic: data loading, cleaning, augmentation, input validation, scoring."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_CACHE = ROOT / "data" / "uci_heart_combined.csv"
ARTIFACT_DIR = ROOT / "artifacts"

BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/"
URLS = {
    "cleveland": BASE + "processed.cleveland.data",
    "hungarian": BASE + "processed.hungarian.data",
    "switzerland": BASE + "processed.switzerland.data",
    "va": BASE + "processed.va.data",
}
ALL_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

# ca, thal and slope are dropped: they need specialised tests and are missing in
# roughly 66%, 53% and 34% of records, so a user could rarely supply them.
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs",
            "restecg", "thalach", "exang", "oldpeak"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang"]

LABELS = {
    "age": "Age (years)", "sex": "Sex", "cp": "Chest pain type",
    "trestbps": "Resting blood pressure (mm Hg)",
    "chol": "Serum cholesterol (mg/dL)", "fbs": "Fasting blood sugar > 120 mg/dL",
    "restecg": "Resting ECG result", "thalach": "Maximum heart rate achieved (bpm)",
    "exang": "Exercise-induced angina", "oldpeak": "ST depression during exercise",
}
CHOICES = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina",
           3: "Non-anginal pain", 4: "Asymptomatic"},
    "fbs": {0: "No", 1: "Yes"},
    "restecg": {0: "Normal", 1: "ST-T wave abnormality",
                2: "Left ventricular hypertrophy"},
    "exang": {0: "No", 1: "Yes"},
}
# Values outside these limits are rejected as implausible entries.
HARD_LIMITS = {
    "age": (18, 110), "trestbps": (60, 260), "chol": (80, 700),
    "thalach": (50, 230), "oldpeak": (-3.0, 8.0),
}
MIN_SIMILAR = 30  # fewer similar training patients than this -> warn


def load_uci(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load the four UCI cohorts (local CSV if present, otherwise download)."""
    path = Path(csv_path) if csv_path else DATA_CACHE
    if path.exists():
        return pd.read_csv(path)
    parts = []
    for source, url in URLS.items():
        part = pd.read_csv(url, header=None, names=ALL_COLUMNS,
                           na_values="?", skipinitialspace=True)
        part["source"] = source
        parts.append(part)
    data = pd.concat(parts, ignore_index=True)
    DATA_CACHE.parent.mkdir(exist_ok=True)
    data.to_csv(DATA_CACHE, index=False)
    return data


def clean(data: pd.DataFrame) -> pd.DataFrame:
    """Numeric coercion; impossible zeros are really missing values."""
    df = data.copy()
    for col in ALL_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["num"]).copy()
    df["num"] = df["num"].round().astype(int)
    # Cholesterol 0 / resting BP 0 appear in the raw files; they mean "not recorded".
    df.loc[df["chol"] <= 0, "chol"] = np.nan
    df.loc[df["trestbps"] <= 0, "trestbps"] = np.nan
    df["target"] = (df["num"] > 0).astype("int8")
    return df.reset_index(drop=True)


def augment(train_df: pd.DataFrame, n_total: int, seed: int = 42,
            noise_fraction: float = 0.02) -> pd.DataFrame:
    """Smoothed bootstrap built from training rows only (never from test rows)."""
    rng = np.random.default_rng(seed)
    n_new = max(0, n_total - len(train_df))
    if n_new == 0:
        return train_df.copy()
    probs = train_df["num"].value_counts(normalize=True).sort_index()
    raw = probs * n_new
    quotas = np.floor(raw).astype(int)
    for label in (raw - quotas).sort_values(ascending=False).index[: n_new - int(quotas.sum())]:
        quotas.loc[label] += 1
    parts = []
    for label, n_rows in quotas.items():
        pool = train_df[train_df["num"] == label]
        block = pool.iloc[rng.integers(0, len(pool), int(n_rows))].copy().reset_index(drop=True)
        for col in NUMERIC:
            sd = pool[col].std()
            ok = block[col].notna()
            if pd.notna(sd) and sd > 0 and ok.any():
                block.loc[ok, col] += rng.normal(0, noise_fraction * sd, int(ok.sum()))
                block[col] = block[col].clip(pool[col].min(), pool[col].max())
        for col in ["age", "trestbps", "chol", "thalach"]:
            block[col] = block[col].round()
        block["oldpeak"] = block["oldpeak"].round(1)
        parts.append(block)
    return pd.concat([train_df, *parts], ignore_index=True)


# ---------------------------------------------------------------- dataset stats
def build_stats(df: pd.DataFrame) -> dict:
    stats = {"n_total": int(len(df)), "cohorts": {}, "feature_range": {}, "ages_by_sex": {}}
    for source, g in df.groupby("source"):
        stats["cohorts"][source] = {
            "n": int(len(g)),
            "age_min": float(g["age"].min()), "age_mean": round(float(g["age"].mean()), 1),
            "age_max": float(g["age"].max()),
            "pct_female": round(float((g["sex"] == 0).mean() * 100), 1),
            "pct_disease": round(float(g["target"].mean() * 100), 1),
            "pct_chol_missing": round(float(g["chol"].isna().mean() * 100), 1),
        }
    for col in NUMERIC:
        stats["feature_range"][col] = [float(df[col].min()), float(df[col].max())]
    for sex in (0, 1):
        stats["ages_by_sex"][str(sex)] = df.loc[df["sex"] == sex, "age"].dropna().tolist()
    return stats


def similar_count(age: float, sex: int, stats: dict, window: int = 5) -> int:
    ages = np.array(stats["ages_by_sex"][str(int(sex))])
    return int((np.abs(ages - age) <= window).sum())


# ---------------------------------------------------------------- inputs
def assess(inputs: dict, artifacts: dict) -> dict:
    """Validate inputs and (only if complete and valid) score them.

    `inputs` maps each feature to a number, or None when the user has no value.
    """
    stats = artifacts["stats"]
    out = {"missing": [], "errors": [], "warnings": [], "scored": False}

    for f in FEATURES:
        if inputs.get(f) is None:
            out["missing"].append(f)

    for f, (lo, hi) in HARD_LIMITS.items():
        v = inputs.get(f)
        if v is None:
            continue
        if f == "chol" and v <= 0:
            out["errors"].append("Cholesterol of 0 is not a real measurement. "
                                 "Mark it as 'not available' instead.")
        elif not lo <= v <= hi:
            out["errors"].append(f"{LABELS[f]}: {v} is outside the plausible range {lo}-{hi}.")
    for f, options in CHOICES.items():
        v = inputs.get(f)
        if v is not None and int(v) not in options:
            out["errors"].append(f"{LABELS[f]}: unrecognised value {v}.")

    age, sex = inputs.get("age"), inputs.get("sex")
    if age is not None and not out["errors"]:
        lo, hi = stats["feature_range"]["age"]
        if age < lo or age > hi:
            out["warnings"].append(
                f"Age {age:g} is outside the ages in the training data ({lo:g}-{hi:g}). "
                "The model has not seen patients like this; treat any output as unreliable.")
        elif sex is not None:
            n = similar_count(age, sex, stats)
            if n < MIN_SIMILAR:
                out["warnings"].append(
                    f"Only {n} training patients are the same sex and within 5 years of this age. "
                    "The score is less reliable for under-represented groups.")
    if not out["errors"]:
        for f in ("trestbps", "chol", "thalach", "oldpeak"):
            v = inputs.get(f)
            if v is None:
                continue
            lo, hi = stats["feature_range"][f]
            if v < lo or v > hi:
                out["warnings"].append(
                    f"{LABELS[f]} = {v:g} is outside the range seen in training "
                    f"({lo:g}-{hi:g}); the model has little basis for this value.")
    if age is not None and inputs.get("thalach") is not None and not out["errors"]:
        if inputs["thalach"] > 1.15 * (220 - age):
            out["warnings"].append("Maximum heart rate is well above the age-predicted "
                                   "maximum (220 - age). Please re-check it.")

    if out["missing"] or out["errors"]:
        return out

    row = pd.DataFrame([{f: float(inputs[f]) for f in FEATURES}])
    score = float(artifacts["model"]["pipeline"].predict_proba(row)[0, 1])
    out.update(scored=True, score=score, threshold=artifacts["model"]["threshold"],
               flagged=score >= artifacts["model"]["threshold"])
    return out


def load_artifacts() -> dict:
    import joblib
    model = joblib.load(ARTIFACT_DIR / "model.joblib")
    stats = json.loads((ARTIFACT_DIR / "stats.json").read_text())
    metrics = json.loads((ARTIFACT_DIR / "metrics.json").read_text())
    return {"model": model, "stats": stats, "metrics": metrics}
HEARTEOF

cat > train.py <<'HEARTEOF'
"""Train, compare real-only vs augmented training, and save the app artifacts.

Usage:  python train.py [--csv path/to/combined.csv]
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import heart_core as hc

try:
    from xgboost import XGBClassifier
except ImportError:  # xgboost is optional locally
    XGBClassifier = None

SEED = 42
N_AUGMENTED = 10_000
TARGET_RECALL = 0.90


def make_pipeline(name: str) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), hc.NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), hc.CATEGORICAL),
    ])
    if name == "logistic_regression":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif name == "random_forest":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                     class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=SEED)
    elif name == "xgboost":
        clf = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8,
                            eval_metric="logloss", random_state=SEED)
    else:
        raise ValueError(name)
    return Pipeline([("pre", pre), ("clf", clf)])


def fit(name, train_df, augmented):
    data = hc.augment(train_df, N_AUGMENTED, SEED) if augmented else train_df
    pipe = make_pipeline(name)
    pipe.fit(data[hc.FEATURES], data["target"])
    return pipe


def oof_scores(name, train_df, augmented):
    """Out-of-fold scores on REAL training rows; augmentation happens inside each fold."""
    scores = np.zeros(len(train_df))
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for tr, va in skf.split(train_df, train_df["num"]):
        pipe = fit(name, train_df.iloc[tr].reset_index(drop=True), augmented)
        scores[va] = pipe.predict_proba(train_df.iloc[va][hc.FEATURES])[:, 1]
    return scores


def threshold_for_recall(y, scores, target=TARGET_RECALL):
    """Highest threshold that still reaches the target recall on out-of-fold scores."""
    for t in np.unique(np.round(scores, 4))[::-1]:
        if recall_score(y, scores >= t) >= target:
            return float(t)
    return 0.0


def metrics_at(y, scores, t):
    pred = scores >= t
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(t), 4),
        "recall": round(float(recall_score(y, pred)), 3),
        "specificity": round(float(tn / (tn + fp)), 3),
        "precision": round(float(precision_score(y, pred, zero_division=0)), 3),
        "f1": round(float(f1_score(y, pred)), 3),
        "roc_auc": round(float(roc_auc_score(y, scores)), 3),
        "pr_auc": round(float(average_precision_score(y, scores)), 3),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main(csv=None):
    df = hc.clean(hc.load_uci(csv))
    train, test = train_test_split(df, test_size=0.2, random_state=SEED,
                                   stratify=df["num"])
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)

    names = ["logistic_regression", "random_forest"]
    if XGBClassifier is not None:
        names.append("xgboost")

    results = {}
    for name in names:
        for augmented in (False, True):
            key = f"{name}|{'augmented' if augmented else 'real_only'}"
            oof = oof_scores(name, train, augmented)
            t = threshold_for_recall(train["target"], oof)
            pipe = fit(name, train, augmented)
            test_scores = pipe.predict_proba(test[hc.FEATURES])[:, 1]
            results[key] = {
                "model": name, "training": "augmented" if augmented else "real_only",
                "cv_pr_auc": round(float(average_precision_score(train["target"], oof)), 3),
                "threshold": t,
                "test": metrics_at(test["target"], test_scores, t),
            }
            print(key, results[key]["cv_pr_auc"], results[key]["test"]["recall"])

    # Deployed configuration is chosen with training-set CV only, never the test set.
    best = max(results, key=lambda k: results[k]["cv_pr_auc"])
    name, aug = results[best]["model"], results[best]["training"] == "augmented"

    # Final model: refit on ALL real records; the threshold comes from the CV step.
    full = df.reset_index(drop=True)
    final = fit(name, full, aug)
    hc.ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump({"pipeline": final, "threshold": results[best]["threshold"],
                 "name": name, "augmented": aug, "features": hc.FEATURES},
                hc.ARTIFACT_DIR / "model.joblib")
    (hc.ARTIFACT_DIR / "stats.json").write_text(json.dumps(hc.build_stats(df)))
    (hc.ARTIFACT_DIR / "metrics.json").write_text(json.dumps({
        "deployed": best, "target_recall": TARGET_RECALL,
        "n_train": len(train), "n_test": len(test),
        "note": "Test metrics come from models fit on the training split only; "
                "the deployed model is refit on all real records.",
        "results": results}, indent=2))
    print("deployed:", best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    main(ap.parse_args().csv)
HEARTEOF

cat > app.py <<'HEARTEOF'
import pandas as pd
import streamlit as st

import heart_core as hc

st.set_page_config(page_title="Heart Disease Screening Explorer", page_icon="🫀", layout="centered")


@st.cache_resource(show_spinner="Preparing model (first run only)...")
def get_artifacts():
    if not (hc.ARTIFACT_DIR / "model.joblib").exists():
        import train
        train.main()
    return hc.load_artifacts()


art = get_artifacts()
stats, metrics = art["stats"], art["metrics"]
deployed = metrics["results"][metrics["deployed"]]

st.title("Heart Disease Screening Explorer")
st.caption("Educational prototype trained on the 1980s-90s UCI Heart Disease cohorts "
           "(920 patients). **Not a medical device. Not for diagnosis or treatment decisions.**")

tab_check, tab_about = st.tabs(["Check a case", "About the model and data"])

with tab_check:
    st.markdown("Intended for **demonstration and education**: enter the values from a "
                "case (for example, a worked example) to see how the model responds. "
                "Every field is required; if a value is unavailable, tick *Not available* "
                "and the app will tell you what is missing instead of guessing.")

    with st.form("case"):
        inputs = {}
        for f in hc.NUMERIC:
            lo, hi = hc.HARD_LIMITS[f]
            c1, c2 = st.columns([3, 1])
            default = {"age": 55.0, "trestbps": 130.0, "chol": 240.0,
                       "thalach": 150.0, "oldpeak": 1.0}[f]
            value = c1.number_input(hc.LABELS[f], value=default,
                                    step=0.1 if f == "oldpeak" else 1.0, key=f)
            na = c2.checkbox("Not available", key=f"na_{f}")
            inputs[f] = None if na else value
        for f, options in hc.CHOICES.items():
            c1, c2 = st.columns([3, 1])
            keys = list(options)
            choice = c1.selectbox(hc.LABELS[f], keys, format_func=options.get, key=f)
            na = c2.checkbox("Not available", key=f"na_{f}")
            inputs[f] = None if na else choice
        submitted = st.form_submit_button("Assess")

    if submitted:
        res = hc.assess(inputs, art)

        if res["missing"]:
            st.error("No score produced. Missing: "
                     + ", ".join(hc.LABELS[m] for m in res["missing"]) + ". "
                     "The model was trained to expect all of these values, and filling gaps "
                     "silently could mislead you.")
        for msg in res["errors"]:
            st.error(msg)
        for msg in res["warnings"]:
            st.warning(msg)

        if res["scored"]:
            st.subheader("Result")
            if res["flagged"]:
                st.warning("**Flagged: pattern similar to patients who had heart disease.**  \n"
                           "This is a screening-style flag. The model is tuned to catch most "
                           "true cases, so **false alarms are expected**: a flag does not mean "
                           "the person has heart disease.")
                st.markdown("**What to do next:** discuss the flag and the underlying results "
                            "with a clinician, who can decide on confirmatory testing.")
            else:
                st.info("**Not flagged by the model.**  \n"
                        "This is **not** a clearance. The model misses some cases, it only "
                        "sees ten inputs, and it cannot account for symptoms or history.")
                st.markdown("**What to do next:** if there are symptoms or concerns, seek "
                            "medical advice regardless of this result.")
            c1, c2 = st.columns(2)
            c1.metric("Model score", f"{res['score']:.2f}")
            c2.metric("Flag threshold", f"{res['threshold']:.2f}")
            st.caption("The score is a relative ranking, **not** a calibrated probability of "
                       "disease. Scores at or above the threshold are flagged.")

with tab_about:
    st.subheader("What the model does")
    m = deployed["test"]
    st.markdown(
        f"- Model: **{art['model']['name'].replace('_', ' ')}**, trained on "
        f"{'real plus synthetic' if art['model']['augmented'] else 'real'} records.\n"
        f"- Target: heart disease present (`num > 0`) versus absent.\n"
        f"- Threshold set on cross-validation to reach about {int(metrics['target_recall']*100)}% "
        f"recall on training data.\n"
        f"- On the held-out real test set ({metrics['n_test']} patients) this configuration had "
        f"recall **{m['recall']}**, specificity **{m['specificity']}**, precision "
        f"**{m['precision']}**, ROC-AUC **{m['roc_auc']}**. With so few patients these "
        f"numbers are imprecise.")

    st.subheader("Real-only vs augmented training")
    rows = [{"Model": r["model"].replace("_", " "), "Training": r["training"].replace("_", " "),
             "CV PR-AUC": r["cv_pr_auc"], "Test recall": r["test"]["recall"],
             "Test specificity": r["test"]["specificity"],
             "Test precision": r["test"]["precision"], "Test ROC-AUC": r["test"]["roc_auc"]}
            for r in metrics["results"].values()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption(metrics["note"])

    st.subheader("Who is in the training data?")
    cohort = pd.DataFrame(stats["cohorts"]).T.rename(columns={
        "n": "Patients", "age_min": "Min age", "age_mean": "Mean age", "age_max": "Max age",
        "pct_female": "% female", "pct_disease": "% disease",
        "pct_chol_missing": "% cholesterol missing/0"})
    st.dataframe(cohort)
    ages = pd.concat([pd.Series(v, name="age").to_frame().assign(Sex=("Female" if k == "0" else "Male"))
                      for k, v in stats["ages_by_sex"].items()])
    ages["Age band"] = pd.cut(ages["age"], [0, 39, 49, 59, 69, 120],
                              labels=["<40", "40-49", "50-59", "60-69", "70+"])
    st.bar_chart(ages.groupby(["Age band", "Sex"], observed=False).size().unstack())
    st.markdown("Women and patients under 40 are under-represented, and the data come from "
                "four hospitals in the US, Hungary and Switzerland decades ago. The app "
                "warns when an entry falls in a thinly covered group.")

    st.subheader("Limitations")
    st.markdown(
        "- Trained on 920 records; not validated on any independent or current population.\n"
        "- Cholesterol 0 and blood pressure 0 in the raw files were treated as missing in training.\n"
        "- The three most test-dependent attributes (`ca`, `thal`, `slope`) are excluded, because "
        "they are missing for most patients.\n"
        "- Synthetic training rows are resampled from real ones; they add no new patients.\n"
        "- Not a diagnostic tool and not cleared by any regulator.")
HEARTEOF

cat > requirements.txt <<'HEARTEOF'
streamlit>=1.35
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
xgboost>=2.0
joblib>=1.3
HEARTEOF

cat > tests/test_core.py <<'HEARTEOF'
import heart_core as hc
import numpy as np
import pandas as pd

def fake_artifacts():
    class M:
        def predict_proba(self, X): return np.array([[0.2, 0.8]])
    ages = list(np.random.default_rng(0).integers(35, 75, 400))
    return {"model": {"pipeline": M(), "threshold": 0.5},
            "stats": {"feature_range": {"age": [28, 77], "trestbps": [80, 200],
                      "chol": [85, 603], "thalach": [60, 202], "oldpeak": [-2.6, 6.2]},
                      "ages_by_sex": {"0": ages[:50], "1": ages[50:]}}}

ok = dict(age=55, sex=1, cp=4, trestbps=130, chol=240, fbs=0, restecg=0,
          thalach=150, exang=0, oldpeak=1.0)

def test_valid_scores():
    r = hc.assess(ok, fake_artifacts()); assert r["scored"] and r["flagged"]

def test_missing_blocks():
    r = hc.assess({**ok, "chol": None}, fake_artifacts())
    assert not r["scored"] and r["missing"] == ["chol"]

def test_chol_zero_and_age_rejected():
    assert hc.assess({**ok, "chol": 0}, fake_artifacts())["errors"]
    assert hc.assess({**ok, "age": 5}, fake_artifacts())["errors"]
    assert hc.assess({**ok, "age": 200}, fake_artifacts())["errors"]

def test_young_and_sparse_warn():
    r = hc.assess({**ok, "age": 22}, fake_artifacts()); assert r["scored"] and r["warnings"]
    r = hc.assess({**ok, "sex": 0, "age": 70}, fake_artifacts()); assert r["warnings"]

def test_clean_and_augment():
    df = pd.DataFrame({c: [1.0, 2.0, 3.0, 4.0] for c in hc.ALL_COLUMNS})
    df["num"] = [0, 1, 0, 2]; df["chol"] = [0, 200, 210, 220]; df["trestbps"] = [120] * 4
    c = hc.clean(df); assert np.isnan(c.loc[0, "chol"])
    c["source"] = "x"; a = hc.augment(c, 100); assert len(a) == 100
HEARTEOF

touch data/.gitkeep artifacts/.gitkeep
printf 'artifacts/*.joblib\n__pycache__/\n.pytest_cache/\noutputs/\n' >> .gitignore
echo "Files written. Next: python train.py, then streamlit run app.py"
