"""Prepare survey records, reproducible splits and descriptive quality tables."""

import hashlib
import json
import platform
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
import sklearn
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]
SEED = 42
FEATURES = [
    "AgeCategory", "Sex", "BMI", "SmokerStatus", "PhysicalActivities",
    "SleepHours", "HadDiabetes", "AlcoholDrinkers",
]
NUMERIC = [
    "PhysicalHealthDays", "MentalHealthDays", "SleepHours",
    "HeightInMeters", "WeightInKilograms", "BMI",
]
COLUMNS = [
    "State", "Sex", "GeneralHealth", "PhysicalHealthDays", "MentalHealthDays",
    "LastCheckupTime", "PhysicalActivities", "SleepHours", "RemovedTeeth",
    "HadHeartAttack", "HadAngina", "HadStroke", "HadAsthma", "HadSkinCancer",
    "HadCOPD", "HadDepressiveDisorder", "HadKidneyDisease", "HadArthritis",
    "HadDiabetes", "DeafOrHardOfHearing", "BlindOrVisionDifficulty",
    "DifficultyConcentrating", "DifficultyWalking", "DifficultyDressingBathing",
    "DifficultyErrands", "SmokerStatus", "ECigaretteUsage", "ChestScan",
    "RaceEthnicityCategory", "AgeCategory", "HeightInMeters", "WeightInKilograms",
    "BMI", "AlcoholDrinkers", "HIVTesting", "FluVaxLast12", "PneumoVaxEver",
    "TetanusLast10Tdap", "HighRiskLastYear", "CovidPos",
]
EXCLUDED = [
    "HadHeartAttack", "HadAngina", "heart_history", "row_id",
    "is_complete_case", "split",
]


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_source(path):
    # Preserve literal strings such as "NA" for validation instead of silently
    # interpreting them as missing. Only empty CSV fields represent missing here.
    frame = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""])
    if frame.columns.tolist() != COLUMNS:
        raise ValueError(f"Unexpected columns or column order in {path.name}")
    for name in NUMERIC:
        frame[name] = pd.to_numeric(frame[name], errors="raise").astype("Float64")
    return frame


def create_label(frame):
    sources = frame[["HadHeartAttack", "HadAngina"]]
    for name in sources:
        invalid = sources[name].dropna().loc[~sources[name].dropna().isin(["Yes", "No"])]
        if not invalid.empty:
            raise ValueError(f"Unknown label values in {name}: {invalid.unique().tolist()}")
    label = pd.Series(pd.NA, index=frame.index, dtype="Int8", name="heart_history")
    label.loc[sources.eq("No").fillna(False).all(axis=1)] = 0
    label.loc[sources.eq("Yes").fillna(False).any(axis=1)] = 1
    return label


def create_splits(survey):
    labeled = survey.loc[survey.heart_history.notna(), ["row_id", "heart_history"]]
    train, held_out = train_test_split(
        labeled, test_size=0.30, stratify=labeled.heart_history, random_state=SEED,
    )
    validation, test = train_test_split(
        held_out, test_size=0.50, stratify=held_out.heart_history, random_state=SEED,
    )
    parts = []
    for name, frame in [("train", train), ("validation", validation), ("test", test)]:
        parts.append(frame[["row_id"]].assign(split=name))
    splits = pd.concat(parts).sort_values("row_id").reset_index(drop=True)
    if not splits.row_id.is_unique or set(splits.row_id) != set(labeled.row_id):
        raise ValueError("Split IDs must cover labeled records exactly once")
    return splits


def quality_tables(raw):
    rows = []
    category_rows = []
    for name in COLUMNS:
        values = raw[name]
        record = {
            "column": name, "dtype": str(values.dtype), "n_rows": len(raw),
            "n_missing": int(values.isna().sum()),
            "missing_rate": float(values.isna().mean()),
            "n_unique_nonmissing": int(values.nunique()),
        }
        if name in NUMERIC:
            present = values.dropna()
            q1, median, q3 = present.quantile([0.25, 0.5, 0.75])
            record.update(min=float(present.min()), q1=float(q1), median=float(median),
                          q3=float(q3), max=float(present.max()))
        else:
            for value, count in values.value_counts(dropna=False).items():
                category_rows.append({
                    "column": name, "value": None if pd.isna(value) else str(value),
                    "is_missing": bool(pd.isna(value)), "n": int(count),
                    "proportion": float(count / len(raw)),
                })
        rows.append(record)
    return pd.DataFrame(rows), pd.DataFrame(category_rows)


def numeric_checks(raw):
    checks = []
    limits = {
        "PhysicalHealthDays": (0, 30), "MentalHealthDays": (0, 30),
        "SleepHours": (1, 24), "HeightInMeters": (0, None),
        "WeightInKilograms": (0, None), "BMI": (0, None),
    }
    for name, (lower, upper) in limits.items():
        values = raw[name].dropna().astype(float)
        if upper is None:
            invalid = (values <= lower) | ~np.isfinite(values)
        else:
            invalid = ~values.between(lower, upper) | (values % 1 != 0)
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        checks.append({
            "column": name, "n_observed": len(values),
            "domain_rule": f"integer in [{lower}, {upper}]" if upper else "finite and > 0",
            "n_outside_domain": int(invalid.sum()),
            "iqr_lower": q1 - 1.5 * iqr, "iqr_upper": q3 + 1.5 * iqr,
            "n_outside_iqr": int((~values.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)).sum()),
            "action": "retain source values, review flags before modeling",
        })
    comparable = raw[["HeightInMeters", "WeightInKilograms", "BMI"]].dropna()
    valid = comparable.HeightInMeters.gt(0) & comparable.WeightInKilograms.gt(0)
    comparable = comparable.loc[valid]
    difference = (
        comparable.BMI - comparable.WeightInKilograms / comparable.HeightInMeters.pow(2)
    ).abs()
    bmi_check = {
        "n_compared": len(comparable), "median_absolute_difference": float(difference.median()),
        "max_absolute_difference": float(difference.max()),
        "n_absolute_difference_above_1": int(difference.gt(1).sum()),
        "note": "Rounded height and weight can differ from inputs used for the published BMI.",
    }
    return pd.DataFrame(checks), bmi_check


def complete_case_comparison(survey):
    rows = []
    for complete, group in survey.groupby("is_complete_case"):
        for name in ["heart_history", "AgeCategory", "Sex"]:
            for value, count in group[name].value_counts(dropna=False).items():
                rows.append({
                    "is_complete_case": bool(complete), "column": name,
                    "value": None if pd.isna(value) else str(value),
                    "is_missing": bool(pd.isna(value)), "n": int(count),
                    "denominator": len(group), "proportion": float(count / len(group)),
                    "population": "all source records",
                })
    return pd.DataFrame(rows)


def main():
    source_paths = [ROOT / "data/raw" / f"heart_2022_{suffix}.csv"
                    for suffix in ["with_nans", "no_nans"]]
    source_hashes = {p.name: sha256(p) for p in source_paths}
    raw, clean = [read_source(p) for p in source_paths]
    complete_mask = raw.notna().all(axis=1)
    pd.testing.assert_frame_equal(raw.loc[complete_mask].reset_index(drop=True), clean)
    print("Verified complete-case CSV against the source", flush=True)

    survey = raw.copy()
    survey.insert(0, "row_id", np.arange(1, len(raw) + 1, dtype=np.int64))
    survey["is_complete_case"] = complete_mask
    survey["heart_history"] = create_label(raw)
    splits = create_splits(survey)
    quality, categories = quality_tables(raw)
    numeric, bmi_check = numeric_checks(raw)
    repeated = raw.duplicated(keep=False)
    duplicate_excess = int(raw.duplicated().sum())
    split_summary = (
        splits.merge(survey[["row_id", "heart_history"]], on="row_id", validate="one_to_one")
        .groupby("split", sort=True).heart_history.agg(n="count", n_positive="sum")
        .reset_index()
    )
    split_summary["n_negative"] = split_summary.n - split_summary.n_positive
    split_summary["positive_rate"] = split_summary.n_positive / split_summary.n
    n_positive = int(survey.heart_history.eq(1).sum())
    n_negative = int(survey.heart_history.eq(0).sum())
    counts = {
        "n_raw": len(raw), "n_complete_case": int(complete_mask.sum()),
        "n_incomplete_case": int((~complete_mask).sum()),
        "n_positive": n_positive, "n_negative": n_negative,
        "n_unknown_label": int(survey.heart_history.isna().sum()),
        "n_labeled": n_positive + n_negative,
        "n_complete_case_positive": int(survey.loc[complete_mask, "heart_history"].eq(1).sum()),
        "n_duplicate_excess": duplicate_excess, "n_records_in_duplicate_groups": int(repeated.sum()),
        "n_distinct_duplicate_groups": int(raw.loc[repeated].drop_duplicates().shape[0]),
    }
    contract = {
        "schema_version": 1, "seed": SEED,
        "sources": [{"path": p.relative_to(ROOT).as_posix(), "sha256": source_hashes[p.name],
                     "size_bytes": p.stat().st_size} for p in source_paths],
        "counts": counts, "original_columns": COLUMNS, "numeric_columns": NUMERIC,
        "features": FEATURES, "excluded_from_features": EXCLUDED,
        "target": {"name": "heart_history", "positive_class": 1,
                   "positive_rule": "HadHeartAttack == Yes OR HadAngina == Yes",
                   "negative_rule": "HadHeartAttack == No AND HadAngina == No",
                   "otherwise": "missing"},
        "row_id": "1-based record position in with_nans source, bound to its SHA-256",
        "is_complete_case": "All original 40 fields present before any transformation",
        "split": {"ratios": {"train": 0.7, "validation": 0.15, "test": 0.15},
                  "method": "stratified 70/30, then stratified 50/50 of held-out records",
                  "stratify": "heart_history", "unknown_labels": "excluded from split.csv"},
        "columns": {
            name: {"dtype": str(raw[name].dtype), "missing_value": None,
                   "observed_categories": sorted(raw[name].dropna().unique().tolist())
                   if name not in NUMERIC else None}
            for name in COLUMNS
        },
        "schema_note": "Observed categories describe the source, not fitted preprocessing parameters.",
        "numeric_domain_checks": numeric[["column", "domain_rule"]].to_dict("records"),
        "bmi_consistency": bmi_check,
        "duplicate_policy": "Retain identical survey responses, no respondent identifier is available.",
        "preprocessing": "No imputation, scaling, resampling or outlier deletion at this stage.",
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "pyarrow": pyarrow.__version__},
    }
    sample = survey.loc[
        survey.row_id.isin(splits.loc[splits.split.eq("train"), "row_id"]), FEATURES
    ].dropna().iloc[0].to_dict()
    tables = {
        "data/processed/quality_summary.csv": quality,
        "data/processed/category_counts.csv": categories,
        "data/processed/numeric_checks.csv": numeric,
        "data/processed/complete_case_comparison.csv": complete_case_comparison(survey),
        "data/processed/sample_flow.csv": pd.DataFrame([
            {"stage": "all_source", "n": len(raw)},
            {"stage": "unknown_label_excluded_from_supervised_analysis", "n": counts["n_unknown_label"]},
            {"stage": "labeled", "n": counts["n_labeled"]},
            {"stage": "complete_case_subset_of_source", "n": counts["n_complete_case"]},
        ]),
        "data/processed/split_summary.csv": split_summary,
        "data/splits/split.csv": splits,
    }
    # Finish all preparation in a staging directory. Publish metadata last so a
    # failed preparation does not replace a previous successful data contract.
    with tempfile.TemporaryDirectory(prefix="heart-data-", dir=ROOT / "data") as tmp:
        staging = Path(tmp)
        survey.to_parquet(staging / "survey.parquet", index=False)
        restored = pd.read_parquet(staging / "survey.parquet")
        pd.testing.assert_frame_equal(survey, restored, check_dtype=False)
        staged_files = [(staging / "survey.parquet", ROOT / "data/processed/survey.parquet")]
        for index, (relative, frame) in enumerate(tables.items()):
            staged = staging / f"table_{index}.csv"
            frame.to_csv(staged, index=False)
            staged_files.append((staged, ROOT / relative))
        json_outputs = {
            "configs/example_input.json": sample,
            "configs/data_contract.json": contract,
        }
        for index, (relative, content) in enumerate(json_outputs.items()):
            staged = staging / f"metadata_{index}.json"
            staged.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                              encoding="utf-8")
            staged_files.append((staged, ROOT / relative))
        for staged, target in staged_files:
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(target)
    print(json.dumps(counts, indent=2), flush=True)
    print(split_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
