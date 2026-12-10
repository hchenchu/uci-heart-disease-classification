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


def test_optional_blank_scores_with_warning():
    r = hc.assess({**ok, "chol": None, "fbs": None}, fake_artifacts())
    assert r["scored"] and r["optional_missing"] == ["chol", "fbs"] and r["warnings"]


def test_missing_stress_is_awaiting_and_not_scored():
    r = hc.assess({**ok, "thalach": None, "oldpeak": None}, fake_artifacts())
    assert not r["scored"] and r["awaiting_stress"]


def test_missing_required_non_stress_blocks():
    r = hc.assess({**ok, "trestbps": None}, fake_artifacts())
    assert not r["scored"] and not r["awaiting_stress"] and r["missing"] == ["trestbps"]


def test_negative_st_accepted_with_warning():
    r = hc.assess({**ok, "oldpeak": -1.0}, fake_artifacts())
    assert r["scored"] and any("negative" in w for w in r["warnings"])
    assert hc.assess({**ok, "oldpeak": -5.0}, fake_artifacts())["errors"]


def test_chol_zero_and_age_rejected():
    assert hc.assess({**ok, "chol": 0}, fake_artifacts())["errors"]
    assert hc.assess({**ok, "age": 5}, fake_artifacts())["errors"]
    assert hc.assess({**ok, "age": 200}, fake_artifacts())["errors"]


def test_young_and_sparse_warn():
    r = hc.assess({**ok, "age": 22}, fake_artifacts()); assert r["scored"] and r["warnings"]
    r = hc.assess({**ok, "sex": 0, "age": 70}, fake_artifacts()); assert r["warnings"]


def test_clean_and_modeling_set():
    df = pd.DataFrame({c: [1.0, 2.0, 3.0, 4.0] for c in hc.ALL_COLUMNS})
    df["num"] = [0, 1, 0, 2]; df["chol"] = [0, 200, 210, 220]; df["trestbps"] = [120] * 4
    df.loc[3, "thalach"] = np.nan
    c = hc.clean(df); assert np.isnan(c.loc[0, "chol"])
    m = hc.modeling_set(c)
    assert len(m) == 3                    # row missing a stress field is dropped
    assert m["chol"].isna().sum() == 1    # optional blank is kept for the pipeline to impute


def test_no_augmentation_left():
    assert not hasattr(hc, "augment")
