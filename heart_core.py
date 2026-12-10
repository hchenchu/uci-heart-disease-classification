"""Shared logic: data loading, cleaning, input validation, scoring."""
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

# Fields that come from the stress test / ECG report. A patient without them is
# "awaiting stress test" and is never scored; stress values are never imputed.
STRESS = ["restecg", "thalach", "exang", "oldpeak"]
# Often unmeasured in practice; may be blank (imputed, with a warning).
OPTIONAL = ["chol", "fbs"]
REQUIRED = [f for f in FEATURES if f not in OPTIONAL]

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
# oldpeak may be negative: 12 training patients (11 Switzerland, 1 VA) have values
# down to -2.6, most likely ST elevation recorded as negative depression.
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


def modeling_set(df: pd.DataFrame) -> pd.DataFrame:
    """Rows the model may train and be tested on.

    Training must match use: the app refuses to score a patient with any REQUIRED
    field missing (stress-test fields included), so those rows are excluded here
    rather than imputed. Only OPTIONAL fields (cholesterol, fasting blood sugar)
    may be blank; the pipeline imputes them, as it will in the app.
    """
    return df.dropna(subset=REQUIRED).reset_index(drop=True)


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
    stats["ages_by_cohort"] = {
        source: {str(sex): g.loc[g["sex"] == sex, "age"].dropna().tolist() for sex in (0, 1)}
        for source, g in df.groupby("source")}
    return stats


def similar_count(age: float, sex: int, stats: dict, window: int = 5) -> int:
    ages = np.array(stats["ages_by_sex"][str(int(sex))])
    return int((np.abs(ages - age) <= window).sum())


# ---------------------------------------------------------------- inputs
def validate(inputs: dict, stats: dict) -> dict:
    """Check one record. Returns missing fields, blocking errors and soft warnings."""
    out = {"missing": [], "optional_missing": [], "awaiting_stress": False,
           "errors": [], "warnings": []}

    def blank(v):
        return v is None or (isinstance(v, float) and np.isnan(v))

    for f in FEATURES:
        if blank(inputs.get(f)):
            (out["optional_missing"] if f in OPTIONAL else out["missing"]).append(f)
    # Missing only stress-test fields: the patient is waiting for the test, not mis-entered.
    out["awaiting_stress"] = bool(out["missing"]) and set(out["missing"]) <= set(STRESS)
    if out["optional_missing"]:
        out["warnings"].append(
            "Not available: " + ", ".join(LABELS[f] for f in out["optional_missing"])
            + ". The model fills these with a typical value, so the score is less certain.")

    def val(f):
        v = inputs.get(f)
        return None if blank(v) else v

    for f, (lo, hi) in HARD_LIMITS.items():
        v = val(f)
        if v is None:
            continue
        if f == "chol" and v <= 0:
            out["errors"].append("Cholesterol of 0 is not a real measurement. "
                                 "Mark it as 'not available' instead.")
        elif not lo <= v <= hi:
            out["errors"].append(f"{LABELS[f]}: {v:g} is outside the plausible range {lo}-{hi}.")
    for f, options in CHOICES.items():
        v = val(f)
        if v is not None and int(v) not in options:
            out["errors"].append(f"{LABELS[f]}: unrecognised value {v}.")

    age, sex = val("age"), val("sex")
    if not out["errors"]:
        if age is not None:
            lo, hi = stats["feature_range"]["age"]
            if age < lo or age > hi:
                out["warnings"].append(
                    f"Age {age:g} is outside the ages in the training data ({lo:g}-{hi:g}). "
                    "The model has not seen patients like this; treat any output as unreliable.")
            elif sex is not None:
                n = similar_count(age, sex, stats)
                if n < MIN_SIMILAR:
                    out["warnings"].append(
                        f"Only {n} patients like this ({'women' if int(sex) == 0 else 'men'} within 5 years "
                        f"of age {age:g}) were in the training data, so treat the score with extra caution.")
        for f in ("trestbps", "chol", "thalach", "oldpeak"):
            v = val(f)
            if v is None:
                continue
            lo, hi = stats["feature_range"][f]
            if v < lo or v > hi:
                out["warnings"].append(
                    f"{LABELS[f]} = {v:g} is outside the range seen in training "
                    f"({lo:g}-{hi:g}); the model has little basis for this value.")
        if val("oldpeak") is not None and inputs["oldpeak"] < 0:
            out["warnings"].append("ST depression is negative. Confirm this is ST elevation "
                                   "recorded as a negative value, not an entry error.")
        if age is not None and val("thalach") is not None and inputs["thalach"] > 1.15 * (220 - age):
            out["warnings"].append("Maximum heart rate is well above the age-predicted "
                                   "maximum (220 - age). Please re-check it.")
    return out


def _num(v):
    return np.nan if v is None else float(v)


def assess(inputs: dict, artifacts: dict) -> dict:
    """Validate one record and score it only if it is complete and valid."""
    out = validate(inputs, artifacts["stats"])
    out["scored"] = False
    if out["missing"] or out["errors"]:
        return out
    row = pd.DataFrame([{f: _num(inputs.get(f)) for f in FEATURES}])
    score = float(artifacts["model"]["pipeline"].predict_proba(row)[0, 1])
    out.update(scored=True, score=score, threshold=artifacts["model"]["threshold"],
               flagged=score >= artifacts["model"]["threshold"])
    return out


SEX_WORDS = {"m": 1, "male": 1, "f": 0, "female": 0}


def batch_assess(df: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """Score a table of patients; every row gets a status and an explanation."""
    stats, thr = artifacts["stats"], artifacts["model"]["threshold"]
    work = df.copy()
    work.columns = [str(c).strip().lower() for c in work.columns]
    if "sex" in work.columns and work["sex"].dtype == object:
        work["sex"] = work["sex"].astype(str).str.strip().str.lower().map(SEX_WORDS)
    for f in FEATURES:
        work[f] = pd.to_numeric(work[f], errors="coerce")

    ids = work["patient_id"] if "patient_id" in work.columns else pd.Series(range(1, len(work) + 1))
    rows, valid_idx = [], []
    for i, rec in enumerate(work[FEATURES].to_dict("records")):
        res = validate({k: (None if pd.isna(v) else v) for k, v in rec.items()}, stats)
        if res["awaiting_stress"]:
            status, issues = "Awaiting stress test", "Missing: " + ", ".join(LABELS[m] for m in res["missing"])
        elif res["missing"]:
            status, issues = "Incomplete", "Missing: " + ", ".join(LABELS[m] for m in res["missing"])
        elif res["errors"]:
            status, issues = "Invalid entry", " | ".join(res["errors"])
        else:
            status, issues = "Scored", ""
            valid_idx.append(i)
        rows.append({"patient_id": ids.iloc[i], "status": status, "decision": "-", "score": np.nan,
                     "issues": issues, "caution": " | ".join(res["warnings"])})
    res_df = pd.DataFrame(rows)
    if valid_idx:
        scores = artifacts["model"]["pipeline"].predict_proba(work.iloc[valid_idx][FEATURES])[:, 1]
        res_df.loc[valid_idx, "score"] = scores
        res_df.loc[valid_idx, "decision"] = np.where(scores >= thr, "Flag for work-up", "Not flagged")
    for opt in ("actual_disease",):
        if opt in work.columns:
            res_df[opt] = pd.to_numeric(work[opt], errors="coerce")
    return pd.concat([res_df, work[FEATURES].reset_index(drop=True)], axis=1)


def explain(inputs: dict, artifacts: dict):
    """Per-feature push on the score versus an average training patient (linear models only)."""
    m = artifacts["model"]
    clf = m["pipeline"].named_steps["clf"]
    bg = m.get("background")
    if bg is None or not hasattr(clf, "coef_"):
        return None
    pre = m["pipeline"].named_steps["pre"]
    X = pre.transform(pd.DataFrame([{f: _num(inputs.get(f)) for f in FEATURES}]))
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    contrib = clf.coef_[0] * (X[0] - np.asarray(bg))
    agg: dict = {}
    for name, c in zip(pre.get_feature_names_out(), contrib):
        base = name.split("__", 1)[1]
        feat = base if base in FEATURES else base.rsplit("_", 1)[0]
        agg[feat] = agg.get(feat, 0.0) + float(c)
    return agg


def threshold_curve(y, s, grid=None) -> pd.DataFrame:
    y, s = np.asarray(y), np.asarray(s)
    rows = []
    for t in (np.linspace(0.02, 0.98, 97) if grid is None else grid):
        pred = s >= t
        tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum()); tn = int((~pred & (y == 0)).sum())
        rows.append({"threshold": float(t), "recall": tp / max(tp + fn, 1),
                     "specificity": tn / max(tn + fp, 1)})
    return pd.DataFrame(rows)


def per_n(recall: float, spec: float, prevalence: float, n: int = 1000) -> dict:
    pos = n * prevalence
    neg = n - pos
    tp = recall * pos
    fp = (1 - spec) * neg
    flagged = tp + fp
    return {"tp": tp, "fn": pos - tp, "fp": fp, "tn": neg - fp, "flagged": flagged,
            "ppv": tp / flagged if flagged else float("nan")}


REQUIRED_ARTIFACTS = ["model.joblib", "stats.json", "metrics.json",
                      "test_scores.csv", "sample_patients.csv"]


def artifacts_ready() -> bool:
    if not all((ARTIFACT_DIR / f).exists() for f in REQUIRED_ARTIFACTS):
        return False
    import joblib
    stats = json.loads((ARTIFACT_DIR / "stats.json").read_text())
    return ("background" in joblib.load(ARTIFACT_DIR / "model.joblib")
            and "ages_by_cohort" in stats)


def load_artifacts() -> dict:
    import joblib
    return {
        "model": joblib.load(ARTIFACT_DIR / "model.joblib"),
        "stats": json.loads((ARTIFACT_DIR / "stats.json").read_text()),
        "metrics": json.loads((ARTIFACT_DIR / "metrics.json").read_text()),
        "test_scores": pd.read_csv(ARTIFACT_DIR / "test_scores.csv"),
        "sample": pd.read_csv(ARTIFACT_DIR / "sample_patients.csv"),
    }
