"""One-time evaluation. Requires the frozen pipeline and preflight record."""

import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from src.common import MODEL, FEATURES, Y, load, locked, age3, stamp
from src.modeling.train import metrics


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--final", action="store_true", required=True)
    cli.parse_args()
    pipe, m = locked()
    check = json.loads((MODEL / "preflight.json").read_text("utf8"))
    if check["model_hash"] != m["hash"] or check["threshold"] != m["threshold"]:
        raise ValueError("Preflight mismatch")
    table = pd.read_csv(MODEL / "metrics.csv", float_precision="round_trip")
    if (MODEL / "evaluation.json").exists() or "test" in table.split.values:
        raise RuntimeError("Test already evaluated")
    d = load("test")
    score = pipe.predict_proba(d[FEATURES])[:, 1]
    t = m["threshold"]
    result = metrics(d[Y], score, t)
    assert result["TP"] + result["FN"] == 5962 and result["TN"] + result["FP"] == 60055
    assert np.isclose(result["precision"], result["TP"] / (result["TP"] + result["FP"]))
    assert np.isclose(result["recall"], result["TP"] / 5962)
    p, r, s = precision_recall_curve(d[Y], score, drop_intermediate=True)
    pd.DataFrame(dict(precision=p, recall=r, threshold=np.r_[s, np.nan])).to_csv(
        MODEL / "pr.csv", index=False
    )
    errors = []
    for var, groups in [("age", age3(d)), ("sex", d.Sex)]:
        for level in groups.fillna("Missing").unique():
            mask = groups.fillna("Missing").eq(level)
            errors.append(
                dict(
                    variable=var,
                    level=level,
                    split="test",
                    **metrics(d.loc[mask, Y], score[mask], t)
                )
            )
    pd.DataFrame(errors).to_csv(MODEL / "errors.csv", index=False)
    row = dict(model=m["model"], split="test", mode="locked", **result)
    pd.concat([table, pd.DataFrame([row])]).to_csv(MODEL / "metrics.csv", index=False)
    stamp(
        MODEL,
        "evaluation",
        dict(test=len(d)),
        model_hash=m["hash"],
        metrics=result,
        argument="--final",
    )
    print(result)


if __name__ == "__main__":
    main()
