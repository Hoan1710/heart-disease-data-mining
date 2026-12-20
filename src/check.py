"""Independent arithmetic checks from saved aggregates. Never scores test rows."""

import itertools
import json
import sys
import numpy as np
import pandas as pd
from src.common import OUT, MODEL, FEATURES, ROOT, Y, digest, CONTRACT, bmi, locked, stamp
from src.data.prepare import create_label
from src.mining.rules import transactions, measure, GOAL


def check():
    for source in CONTRACT["sources"]:
        assert digest(ROOT / source["path"]) == source["sha256"]
    pairs = list(itertools.product(["Yes", "No", None], repeat=2))
    frame = pd.DataFrame(pairs, columns=["HadHeartAttack", "HadAngina"], dtype="string")
    assert create_label(frame).fillna(-1).tolist() == [1, 1, 1, 1, 0, -1, 1, -1, -1]
    try:
        create_label(frame.fillna("invalid"))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid label")
    ids = pd.read_csv(ROOT / "data/splits/split.csv")
    survey = pd.read_parquet(ROOT / "data/processed/survey.parquet", columns=["row_id", Y])
    assert ids.row_id.is_unique and set(ids.row_id) == set(survey.dropna().row_id)
    assert bmi(pd.DataFrame({"BMI": [18.5, 25, 30]})).tolist() == ["18.5-<25", "25-<30", "30+"]
    toy = pd.DataFrame(
        [
            dict(
                CONTRACT_SAMPLE,
                HadDiabetes="No, pre-diabetes or borderline diabetes",
                BMI=np.nan,
                heart_history=int(i < 2),
                PhysicalActivities="No" if i < 4 else "Yes",
            )
            for i in range(10)
        ]
    )
    x = transactions(toy)
    r = measure(x, ["PhysicalActivities=No"])
    assert not x.loc[9, GOAL] and not any(c.startswith("BMI=") for c in x)
    assert (r["support"], r["confidence"], r["lift"]) == (0.2, 0.5, 2.5)
    a = OUT / "analysis"
    g = pd.read_csv(a / "group_rates.csv")
    assert (g.groupby("variable").n.sum() == 308077).all()
    assert (g.groupby("variable").positive.sum() == 27826).all()
    s = pd.read_csv(a / "smoking.csv").query("sample=='available'")
    assert (
        s.n.sum() == 279045
        and abs(s.iloc[0].standardized - s.iloc[1].standardized - 0.02473324) < 1e-6
    )
    m = OUT / "mining"
    pd.testing.assert_frame_equal(pd.read_csv(m / "apriori.csv"), pd.read_csv(m / "fpgrowth.csv"))
    rules = pd.read_csv(m / "rules.csv")
    assert np.allclose(rules.n_AY / rules.n_A, rules.confidence)
    assert np.allclose(rules.n_AY / rules.N, rules.support)
    assert np.allclose(rules.confidence * rules.N / rules.n_Y, rules.lift)
    assert pd.read_csv(m / "clusters.csv").groupby("split").n.sum().to_dict() == {
        "train": 308077,
        "validation": 66017,
    }
    pipe, meta = locked()
    sample = pd.DataFrame(
        [
            CONTRACT_SAMPLE,
            dict(CONTRACT_SAMPLE, Sex="unseen"),
            dict(CONTRACT_SAMPLE, BMI=np.nan, Sex=np.nan),
        ]
    )
    p = pipe.predict_proba(sample[FEATURES])[:, 1]
    assert np.isfinite(p).all() and np.isclose(p[0], meta["score"])
    for ex in json.loads((OUT / "explain/examples.json").read_text("utf8")):
        assert (
            ex["model_hash"] == meta["hash"]
            and abs(ex["base"] + sum(ex["values"].values()) - ex["total"]) < 1e-5
        )
        assert np.isclose(pipe.predict_proba(pd.DataFrame([ex["features"]]))[0, 1], ex["score"])
    assert pd.read_csv(OUT / "explain/global.csv").shape[0] == 8
    val = pd.read_csv(a / "sensitivity_validation.csv").iloc[0]
    assert np.isclose(val.AP, meta["validation"]["AP"])
    assert abs(val.TP - meta["validation"]["TP"]) <= 1
    if "--preflight" in sys.argv:
        assert not (MODEL / "evaluation.json").exists()
        stamp(
            MODEL,
            "preflight",
            dict(validation=int(val.n)),
            model_hash=meta["hash"],
            threshold=meta["threshold"],
            actor="automated checks only",
            argument="--preflight",
            plan=meta["test_plan"],
        )
    print("Checks passed")


CONTRACT_SAMPLE = json.loads((ROOT / "configs/example_input.json").read_text("utf8"))
if __name__ == "__main__":
    check()
