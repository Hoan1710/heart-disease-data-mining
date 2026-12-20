"""Verify aggregate train outputs without accessing the held-out data."""

import numpy as np
import pandas as pd
from PIL import Image
from src.common import ROOT

BASE = ROOT / "outputs/analysis"


def read(name):
    df = pd.read_csv(BASE / (name + ".csv"))
    assert df.split.eq("train").all(), name
    return df


def main():
    screen = read("screen").set_index("variable")
    assert screen.index.is_unique and len(screen) == 38
    assert not {"HadHeartAttack", "HadAngina", "heart_history"} & set(screen.index)
    assert (screen.n + screen.missing == 308077).all()
    assert (screen.positive + screen.missing_positive == 27826).all()
    assert screen.q.between(0, 1).all()
    levels = read("levels")
    counts = levels.groupby("variable")[["n", "positive"]].sum()
    pd.testing.assert_frame_equal(counts, screen[["n", "positive"]].sort_index())
    for name in ["levels", "standardized", "burden_checks", "age_GeneralHealth"]:
        data = read(name)
        np.testing.assert_allclose(data.rate, data.positive / data.n)
    blocks = read("blocks")
    assert blocks.block.nunique() == 6
    for _, group in blocks.groupby("block"):
        assert sorted(group.fold) == ["1", "2", "3", "OOF"]
        assert group.loc[group.fold != "OOF", "n"].sum() == 308077
        assert group.loc[group.fold == "OOF", "n"].item() == 308077
        assert group.AP.between(0, 1).all()
    for name in (
        "all38 top10 agesex health teeth burden limits mind walking conditions "
        "bmi_diabetes blocks"
    ).split():
        with Image.open(BASE / (name + ".png")) as image:
            image.verify()
    print("Verified 38 variables, train counts, rates, six CV runs and 12 figures")


if __name__ == "__main__":
    main()
