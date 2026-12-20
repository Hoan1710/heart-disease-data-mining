"""Shared data contract and experiment provenance."""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MODEL = OUT / "modeling"
CONTRACT = json.loads((ROOT / "configs/data_contract.json").read_text("utf8"))
FEATURES = CONTRACT["features"]
NUM = ["BMI", "SleepHours"]
CAT = [x for x in FEATURES if x not in NUM]
Y = "heart_history"
AGES = CONTRACT["columns"]["AgeCategory"]["observed_categories"]
assert len(FEATURES) == 8 and not set(FEATURES).intersection(CONTRACT["excluded_from_features"])


def load(split, labels=True):
    ids = pd.read_csv(ROOT / "data/splits/split.csv")
    assert ids.row_id.is_unique
    idx = ids.loc[ids.split == split, "row_id"]
    cols = ["row_id"] + FEATURES + ([Y, "is_complete_case"] if labels else [])
    df = pd.read_parquet(ROOT / "data/processed/survey.parquet", columns=cols)
    df = df.set_index("row_id", verify_integrity=True).loc[idx].copy()
    df[CAT] = df[CAT].astype(object).replace({pd.NA: np.nan})
    df[NUM] = df[NUM].astype(float)
    if labels:
        df[Y] = df[Y].astype(int)
        assert (len(df), df[Y].sum()) == {
            "train": (308077, 27826),
            "validation": (66017, 5963),
            "test": (66017, 5962),
        }[split]
    return df


def age3(df):
    return pd.cut(
        (
            df.AgeCategory.map(AGES.index)
            if df.AgeCategory.notna().all()
            else df.AgeCategory.map(dict(zip(AGES, range(13))))
        ),
        [-1, 4, 8, 12],
        labels=["18-44", "45-64", "65+"],
    ).astype(object)


def bmi(df):
    return pd.cut(
        df.BMI,
        [0, 18.5, 25, 30, np.inf],
        right=False,
        labels=["<18.5", "18.5-<25", "25-<30", "30+"],
    ).astype(object)


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp(folder, name, sets, **info):
    def git(*args):
        p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
        return p.stdout.strip() if p.returncode == 0 else "unavailable"

    paths = [ROOT / "src/common.py", Path(sys.argv[0])]
    data = dict(
        command="python -m " + sys.modules["__main__"].__spec__.name,
        git=git("rev-parse", "HEAD"),
        dirty=bool(git("status", "--short")),
        code={p.name: digest(p) for p in paths},
        source=CONTRACT["sources"][0]["sha256"],
        seed=42,
        time=datetime.now(timezone.utc).isoformat(),
        sets=sets,
        python=platform.python_version(),
        versions={
            s: version(s)
            for s in "pandas numpy scipy statsmodels scikit-learn mlxtend shap streamlit joblib matplotlib pyarrow".split()
        },
        files=sorted(p.name for p in folder.iterdir() if not p.name.startswith(".")),
        **info
    )
    save_json(folder / (name + ".json"), data)
    return data


def locked():
    meta = json.loads((MODEL / "model_meta.json").read_text("utf8"))
    f = MODEL / "pipeline.joblib"
    if (
        meta["hash"] != digest(f)
        or meta["source"] != CONTRACT["sources"][0]["sha256"]
        or meta["features"] != FEATURES
    ):
        raise ValueError("Sai phiên bản pipeline hoặc dữ liệu")
    pipe = joblib.load(f)
    if (
        list(pipe.classes_) != [0, 1]
        or abs(pipe.predict_proba(pd.DataFrame([meta["example"]]))[0, 1] - meta["score"]) > 1e-8
    ):
        raise ValueError("Điểm kiểm tra không khớp")
    return pipe, meta
