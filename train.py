"""Train and compare models on real patients only, and save the app artifacts.

No synthetic rows are generated. Patients missing any required field
(stress-test fields included) are excluded, matching what the app will score.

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


def fit(name, train_df):
    pipe = make_pipeline(name)
    pipe.fit(train_df[hc.FEATURES], train_df["target"])
    return pipe


def oof_scores(name, train_df):
    """Out-of-fold scores; imputation is fit inside each fold by the pipeline."""
    scores = np.zeros(len(train_df))
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for tr, va in skf.split(train_df, train_df["num"]):
        pipe = fit(name, train_df.iloc[tr].reset_index(drop=True))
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


def leave_one_cohort_out(name, df):
    """Train on three cohorts, test on the fourth: a proxy for a new clinic.

    The threshold is set on the training cohorts' out-of-fold scores, so the held-out
    cohort plays no part in choosing it. Recall and specificity are undefined when a
    cohort has only one outcome class, which is reported as None.
    """
    out = {}
    for cohort in sorted(df["source"].unique()):
        tr = df[df["source"] != cohort].reset_index(drop=True)
        te = df[df["source"] == cohort].reset_index(drop=True)
        t = threshold_for_recall(tr["target"], oof_scores(name, tr))
        s = fit(name, tr).predict_proba(te[hc.FEATURES])[:, 1]
        y = te["target"].to_numpy()
        pred = s >= t
        pos, neg = int(y.sum()), int((1 - y).sum())
        out[cohort] = {
            "n": len(te), "pct_disease": round(float(y.mean() * 100), 1), "threshold": round(t, 4),
            "recall": round(float((pred & (y == 1)).sum() / pos), 3) if pos else None,
            "specificity": round(float((~pred & (y == 0)).sum() / neg), 3) if neg else None,
            "roc_auc": round(float(roc_auc_score(y, s)), 3) if pos and neg else None,
        }
    return out


def data_summary(raw, modeled):
    rows = {}
    for cohort, g in raw.groupby("source"):
        kept = int((modeled["source"] == cohort).sum())
        rows[cohort] = {"n_raw": int(len(g)), "n_modeled": kept, "n_excluded": int(len(g)) - kept}
    return {"required": hc.REQUIRED, "optional_imputed": hc.OPTIONAL, "by_cohort": rows,
            "n_raw": int(len(raw)), "n_modeled": int(len(modeled))}


def make_sample(test: pd.DataFrame) -> pd.DataFrame:
    """Demo list: real held-out rows plus a few records that show each non-scored state."""
    keep = hc.FEATURES + ["target"]
    complete = test.dropna(subset=hc.FEATURES)
    parts = [complete.sample(min(36, len(complete)), random_state=SEED)[keep]]
    base = complete.iloc[0][keep].copy()
    edits = (
        {"chol": np.nan},                                  # optional field blank: scored, with warning
        {f: np.nan for f in hc.STRESS},                    # awaiting stress test: not scored
        {"chol": 0.0}, {"age": 22.0}, {"age": 150.0},      # entry problems
    )
    for change in edits:
        row = base.copy()
        row["target"] = np.nan
        for k, v in change.items():
            row[k] = v
        parts.append(row.to_frame().T)
    sample = pd.concat(parts, ignore_index=True).rename(columns={"target": "actual_disease"})
    sample.insert(0, "patient_id", [f"P{i:03d}" for i in range(1, len(sample) + 1)])
    return sample


def main(csv=None):
    raw = hc.clean(hc.load_uci(csv))
    df = hc.modeling_set(raw)
    summary = data_summary(raw, df)
    print(f"modeling set: {len(df)} of {len(raw)} patients (excluded: missing required fields)")
    train, test = train_test_split(df, test_size=0.2, random_state=SEED,
                                   stratify=df["num"])
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)

    names = ["logistic_regression", "random_forest"]
    if XGBClassifier is not None:
        names.append("xgboost")

    results, store = {}, {}
    for name in names:
        key = name
        oof = oof_scores(name, train)
        t = threshold_for_recall(train["target"], oof)
        pipe = fit(name, train)
        test_scores = pipe.predict_proba(test[hc.FEATURES])[:, 1]
        store[key] = test_scores
        results[key] = {
            "model": name, "training": "real",
            "cv_pr_auc": round(float(average_precision_score(train["target"], oof)), 3),
            "threshold": t,
            "test": metrics_at(test["target"], test_scores, t),
            "by_cohort": leave_one_cohort_out(name, df),
        }
        print(key, results[key]["cv_pr_auc"], results[key]["test"]["recall"])

    # Deployed configuration is chosen with training-set CV only, never the test set.
    best = max(results, key=lambda k: results[k]["cv_pr_auc"])
    name = results[best]["model"]

    # Final model: refit on ALL real records; the threshold comes from the CV step.
    full = df.reset_index(drop=True)
    final = fit(name, full)
    hc.ARTIFACT_DIR.mkdir(exist_ok=True)
    bg = final.named_steps["pre"].transform(full[hc.FEATURES])
    bg = np.asarray(bg.toarray() if hasattr(bg, "toarray") else bg).mean(axis=0)
    joblib.dump({"pipeline": final, "threshold": results[best]["threshold"],
                 "name": name, "augmented": False, "features": hc.FEATURES,
                 "background": bg.tolist()},
                hc.ARTIFACT_DIR / "model.joblib")
    # Scores from the train-split model on the real held-out test set (operating-point explorer).
    pd.DataFrame({"y": test["target"].to_numpy(), "score": store[best]}).to_csv(
        hc.ARTIFACT_DIR / "test_scores.csv", index=False)
    make_sample(test).to_csv(hc.ARTIFACT_DIR / "sample_patients.csv", index=False)
    (hc.ARTIFACT_DIR / "stats.json").write_text(json.dumps(hc.build_stats(df)))
    (hc.ARTIFACT_DIR / "metrics.json").write_text(json.dumps({
        "deployed": best, "target_recall": TARGET_RECALL,
        "n_train": len(train), "n_test": len(test), "data": summary,
        "note": "Test metrics come from models fit on the training split only; "
                "the deployed model is refit on all modeled records. by_cohort is "
                "leave-one-cohort-out (train on three cohorts, test on the fourth).",
        "results": results}, indent=2))
    print("deployed:", best)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    main(ap.parse_args().csv)
