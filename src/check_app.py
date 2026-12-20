"""Smoke tests for the local Streamlit pages, no test data access."""

import json
from unittest.mock import patch
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.common import ROOT, OUT, MODEL, locked


def clean(at):
    assert not at.exception and not at.error, (list(at.exception), list(at.error))


def main():
    at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=60).run()
    clean(at)
    assert len(at.selectbox[1].options) == 38
    for topic in at.selectbox[0].options:
        at.selectbox[0].select(topic).run()
        clean(at)
    at.selectbox[1].select("RemovedTeeth").run()
    clean(at)
    assert at.metric[4].value == "300,532"
    at.multiselect[0].set_value([]).run()
    assert any(x.value == "Không có quan sát" for x in at.info)
    at.sidebar.radio[0].set_value("Luật và hồ sơ").run()
    clean(at)
    assert "3,938" in at.metric[0].value and "875" in at.metric[4].value
    at.selectbox[1].select(2).run()
    clean(at)
    at.sidebar.radio[0].set_value("Minh họa mô hình").run()
    clean(at)
    at.button[0].click().run()
    clean(at)
    pipe, m = locked()
    assert at.metric[4].value == format(m["score"], ".6f")
    at.number_input[0].set_value(-1.0).run()
    assert len(at.metric) == 4
    at.button[0].click().run()
    assert at.error
    at.checkbox[0].uncheck().run()
    at.button[0].click().run()
    assert at.warning
    at.number_input[0].set_value(24.0).run()
    at.button[0].click().run()
    clean(at)
    assert len(at.metric) == 7
    with patch("src.common.digest", return_value="bad"):
        try:
            locked()
        except ValueError:
            pass
        else:
            raise AssertionError("Hash mismatch accepted")
    examples = json.loads((OUT / "explain/examples.json").read_text("utf8"))
    assert [int(e["score"] >= m["threshold"]) for e in examples] == [0, 1]
    from src.decision import classify

    assert classify(m["threshold"], m["threshold"]) == 1
    assert classify(np.nextafter(m["threshold"], 0), m["threshold"]) == 0
    row = pd.read_csv(MODEL / "metrics.csv").iloc[-1]
    assert row.split == "test" and row.TP + row.TN + row.FN + row.FP == 66017
    assert np.isclose(row.precision, row.TP / (row.TP + row.FP))
    at.sidebar.radio[0].set_value("Khám phá mở rộng").run()
    clean(at)
    assert len(at.selectbox[1].options) == 38
    for option in at.selectbox[0].options:
        at.selectbox[0].select(option).run()
        clean(at)
        if option == "Nhóm đáng chú ý":
            at.radio[0 if at.radio[0].label == "Số điều kiện" else 1].set_value(3).run()
            at.checkbox[0].check().run()
            clean(at)
            assert len(at.selectbox[1].options) == 17
    print("Streamlit checks passed")


if __name__ == "__main__":
    main()
