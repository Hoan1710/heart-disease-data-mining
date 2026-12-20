"""Run integrity checks on saved aggregates. Avoid using test labels."""

from itertools import combinations
import json
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import false_discovery_control
from src.common import OUT, ROOT, MODEL, digest, CONTRACT, stamp
from src.research.charts import read, R


def main():
    fields = set(CONTRACT["original_columns"]) - {"HadHeartAttack", "HadAngina"}
    assert len(fields) == 38
    assert (
        digest(MODEL / "pipeline.joblib")
        == "de8e54956d9365d0584badde8d8f478a06f7587cc1b38043d26e0ea38aff10ad"
    )
    for f in R.glob("*/run.json"):
        run = json.loads(f.read_text(encoding="utf8"))
        assert run["source"] == CONTRACT["sources"][0]["sha256"]
        for path, h in run["code"].items():
            assert h == digest(
                ROOT / "src" / ("" if path == "common.py" else "research") / path
            ), path
        assert not {"test", "validation"}.intersection(run["sets"])
    t = read("search/screen")
    for k, num in [(2, 703), (3, 8436)]:
        s = t[t["size"] == k]
        assert len(s) == num
        assert {frozenset(x.split("|")) for x in s.fields} == set(
            map(frozenset, combinations(fields, k))
        )
        valid = s[s.n > 0]
        assert valid.n.min() >= 800
        np.testing.assert_allclose(
            valid.rate - valid.parent_rate, valid.gain, atol=1e-12
        )
    a = read("search/missing")
    assert (
        set(a.variable) == fields
        and (a.missing + a.available == 308077).all()
        and (a.missing_pos + a.available_pos == 27826).all()
    )
    for name in [
        "search/missing",
        "search/redundancy",
        "search/check",
        "interactions/contrasts",
    ]:
        tab = read(name)
        np.testing.assert_allclose(tab.q, false_discovery_control(tab.p), atol=1e-14)
    c = read("search/check")
    assert len(c) == c.rule.nunique() == 40
    np.testing.assert_allclose(c.delta, c.positive / c.n - c.other_positive / c.other_n)
    b = read("interactions/contrasts")
    assert set(b.rule) == set(c.query("size==2").rule)
    np.testing.assert_allclose(
        b.interaction, b.rate_00 + b.rate_11 - b.rate_01 - b.rate_10, atol=1e-12
    )
    np.testing.assert_allclose(
        b.adj_q, false_discovery_control(b.adj_p.fillna(1)), atol=1e-14
    )
    for key, n, total, pos in [
        ("models", 60000, 23, 5419),
        ("scale", 308077, 5, 27826),
    ]:
        table = read(key + "/metrics")
        assert table.model.nunique() == total
        for _, m in table.groupby("model"):
            assert sorted(m.fold) == ["1", "2", "3", "OOF"]
            assert (
                m.n.sum() == 2 * n
                and m.positive.sum() == 2 * pos
                and m.query("fold=='OOF'").n.item() == n
            )
            assert m.AP.between(0, 1).all() and m.AUC.between(0, 1).all()
        for row in read(key + "/selected").fillna("").itertuples():
            names = row.variables.split("|") if row.variables else []
            assert len(names) == len(set(names))
            assert all(set(k.split("*")) <= fields for k in names)
            if row.model.startswith("E3"):
                assert set(names) == fields
    assert len(read("models/rfecv")) == 45
    assert set(read("models/importance").variable) == fields
    assert len(read("clusters/runs")) == 36
    assert read("clusters/profile").n.sum() == 4000
    files = list((R / "charts").glob("*.png"))
    assert fields <= {p.stem for p in files} and len(files) >= 45
    for f in files:
        with Image.open(f) as im:
            im.verify()
    stamp(
        R,
        "integrity",
        dict(train=308077),
        hashes={
            str(p.relative_to(ROOT).as_posix()): digest(p)
            for folder in [R, ROOT / "src/research"]
            for p in folder.rglob("*")
            if p.suffix in {".csv", ".png", ".py", ".json"}
            and p.name != "integrity.json"
        },
    )
    print(
        "PASS",
        len(files),
        "plots, 9139 combinations, 40 checks, 20 interactions, 28 OOF configurations, 36 cluster runs",
    )


if __name__ == "__main__":
    main()
