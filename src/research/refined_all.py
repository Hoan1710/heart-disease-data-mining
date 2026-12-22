"""Runner chính tích hợp 4 module tinh gọn (CRISP-DM, chỉ dùng train) vào src/research/.

Xuất 13 bảng CSV, 6 biểu đồ PNG, pipeline_manifest.json và run.json vào outputs/research/refined/.
Không đọc validation/test. Không ghi đè bất kỳ đầu ra cũ nào của các đợt 1.0–1.2.

Chạy từ thư mục gốc repo (Windows PowerShell):
    $env:PYTHONPATH="."; $env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
    .venv\\Scripts\\python.exe -m src.research.refined_all
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from src.common import CONTRACT, OUT, ROOT, digest, save_json
from src.research import refined_clusters, refined_eda, refined_eval, refined_rules

OUT_DIR = OUT / "research" / "refined"

EXPECTED_CSVS = [
    "bmi_stratified.csv",
    "bmi_who_4band_or.csv",
    "missing_median_audit.csv",
    "rules_c3_ch44.csv",
    "combos_b6_ch44.csv",
    "clustering_c6_comparison.csv",
    "clustering_ablation.csv",
    "clustering_posthoc_or.csv",
    "clustering_outlier_diagnostics.csv",
    "learning_curve_logistic.csv",
    "ros_leakage_logistic.csv",
    "subgroup_metrics_oof.csv",
    "subgroup_shap_and_young_fn.csv",
]

EXPECTED_PNGS = [
    "fig01_bmi_and_missing_audit.png",
    "fig02_rules_pareto_ch44.png",
    "fig03_clustering_profiles_and_or.png",
    "fig04_outlier_diagnostics.png",
    "fig05_learning_curve_and_ros.png",
    "fig06_subgroup_shap_young_fn.png",
]


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def _git(*args: str) -> str:
    p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else "unavailable"


def _write_run_json(total_sec: float) -> None:
    code_files = [
        ("common.py", ROOT / "src" / "common.py"),
        ("refined_all.py", ROOT / "src" / "research" / "refined_all.py"),
        ("refined_eda.py", ROOT / "src" / "research" / "refined_eda.py"),
        ("refined_rules.py", ROOT / "src" / "research" / "refined_rules.py"),
        ("refined_clusters.py", ROOT / "src" / "research" / "refined_clusters.py"),
        ("refined_eval.py", ROOT / "src" / "research" / "refined_eval.py"),
    ]
    data = {
        "command": "python -m src.research.refined_all",
        "git": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--short")),
        "code": {name: digest(path) for name, path in code_files},
        "source": CONTRACT["sources"][0]["sha256"],
        "seed": 42,
        "time": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": total_sec,
        "sets": {
            "train": 308077,
            "train_60k": 60000,
            "train_internal_check": 92424,
        },
        "python": platform.python_version(),
        "versions": {
            s: _pkg_version(s)
            for s in "pandas numpy scipy statsmodels scikit-learn mlxtend shap streamlit joblib matplotlib pyarrow reportlab pypdf pillow".split()
        },
        "files": sorted(p.name for p in OUT_DIR.iterdir() if not p.name.startswith(".")),
    }
    save_json(OUT_DIR / "run.json", data)


def main() -> None:
    t0 = perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    step_reports = []

    with threadpool_limits(limits=1):
        for name, mod in [
            ("refined_eda", refined_eda),
            ("refined_rules", refined_rules),
            ("refined_clusters", refined_clusters),
            ("refined_eval", refined_eval),
        ]:
            print(f"\n=== Running {name} ===", flush=True)
            step_reports.append(mod.run())

    missing_csv = [f for f in EXPECTED_CSVS if not (OUT_DIR / f).is_file()]
    missing_png = [f for f in EXPECTED_PNGS if not (OUT_DIR / f).is_file()]
    assert not missing_csv, f"Thiếu file CSV: {missing_csv}"
    assert not missing_png, f"Thiếu file PNG: {missing_png}"

    total_sec = round(perf_counter() - t0, 2)
    manifest = {
        "pipeline": "src.research.refined_all (CRISP-DM, train-only)",
        "total_elapsed_seconds": total_sec,
        "seeds": {"c6": [42, 21, 84], "c4": [21, 42, 84], "split_60k_and_cv": 42},
        "data_scope": "BRFSS 2022 train split only (308.077 rows, 27.826 positive = 9.03%). Test split untouched.",
        "notes": {
            "conviction_math_note": (
                "Khi cố định vế phải heart_history=1, Conviction = (1 - P(Y)) / (1 - conf) là hàm "
                "đồng biến hoàn toàn với Lift (Spearman rho = 1,0000), nên được lược bỏ khỏi các bảng xếp hạng chính."
            ),
            "div_sqrt2_correction_note": (
                "Ở C4, việc chia cột one-hot cho sqrt(2) làm tăng lệch tỷ trọng khối biến số từ 75,5% lên 86,0% nên không được sử dụng."
            ),
        },
        "steps": step_reports,
        "verified_csvs": EXPECTED_CSVS,
        "verified_pngs": EXPECTED_PNGS,
    }
    (OUT_DIR / "pipeline_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_run_json(total_sec)
    print(f"\n=== ALL DONE in {total_sec:.1f}s ({len(EXPECTED_CSVS)} CSVs, {len(EXPECTED_PNGS)} PNGs) ===", flush=True)


if __name__ == "__main__":
    main()
