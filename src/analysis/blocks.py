"""Post-hoc information-block experiment. No tuning, no validation or test access."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from src.common import FEATURES, Y, CAT, NUM, stamp
from src.analysis.discover import COMORB, FUNCTION, get_data, F
from src.modeling.train import pipeline
from src.figures import canvas, save, teal, blue


def main():
    data, _ = get_data()
    blocks = {
        "Tám biến gốc": [],
        "Mất răng": ["RemovedTeeth"],
        "Tự đánh giá sức khỏe": ["GeneralHealth"],
        "Hạn chế chức năng": FUNCTION,
        "Bảy bệnh khác": [k for k in COMORB if k not in FEATURES],
    }
    blocks["Cả bốn nhóm"] = sum(blocks.values(), [])
    extra = blocks["Cả bốn nhóm"]
    data = data[FEATURES + extra + [Y]].copy()
    data[CAT + extra] = data[CAT + extra].astype(object).replace({pd.NA: np.nan})
    data[NUM] = data[NUM].astype(float)
    rows = []
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(data, data[Y]))
    for name, cols in blocks.items():
        fields = FEATURES + cols
        assert len(fields) == len(set(fields)) and Y not in fields
        x = data[fields]
        pred = np.zeros(len(data))
        for fold, (tr, va) in enumerate(folds):
            estimator = pipeline("M2", C=1.0)
            # Use the very same categorical encoder, expanding only its input column list.
            enc = estimator[0].transformers[0][1]
            estimator[0].transformers[0] = ("cat", enc, CAT + cols)
            estimator.fit(x.iloc[tr], data[Y].iloc[tr])
            pred[va] = estimator.predict_proba(x.iloc[va])[:, 1]
            rows.append(
                dict(
                    block=name,
                    features=len(fields),
                    fold=fold + 1,
                    n=len(va),
                    AP=average_precision_score(data[Y].iloc[va], pred[va]),
                )
            )
        rows.append(
            dict(
                block=name,
                features=len(fields),
                fold="OOF",
                n=len(data),
                AP=average_precision_score(data[Y], pred),
            )
        )
        print(rows[-1])
    table = pd.DataFrame(rows)
    table["split"] = "train"
    table.to_csv(F / "blocks.csv", index=False)
    a = table[table.fold == "OOF"].sort_values("AP")
    fig, ax = canvas("Nhóm thông tin nào bổ sung nhiều cho tám biến ban đầu?")
    bars = ax.barh(a.block, a.AP, color=[blue if k == 8 else teal for k in a.features])
    ax.bar_label(bars, fmt="%.4f", padding=6)
    ax.set(xlim=(0, a.AP.max() + 0.06), xlabel="Average Precision ngoài fold")
    save(
        fig,
        F / "blocks.png",
        "Train · 308.077 dòng, ba fold giống nhau. Mỗi hàng thêm vào bộ gốc. Thử nghiệm khám phá.",
    )
    stamp(
        F,
        "blocks_run",
        dict(train=len(data)),
        blocks=blocks,
        design="Exploratory logistic C=1. Same stratified 3-fold. No test.",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
