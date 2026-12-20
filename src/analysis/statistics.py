"""Train only. Binomial GLMs on grouped counts retain individual-level likelihood contrasts."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from src.common import OUT, FEATURES, Y, load, bmi, stamp

DIR = OUT / "analysis"
AGE = "AgeCategory"
SMOKE = "SmokerStatus"
ACTIVE = "PhysicalActivities"
BASE = [AGE, "Sex"]


def rates(d, cols):
    z = (
        d.groupby(cols, dropna=False, observed=True)[Y]
        .agg(n="size", positive="sum", rate="mean")
        .reset_index()
    )
    z["low"], z["high"] = proportion_confint(z.positive, z.n, method="wilson")
    return z.assign(split="train")


def fit(d, x, ref, controls, interaction=False):
    fields = [x] + controls
    cells = d.groupby(fields, observed=True)[Y].agg(["size", "sum"]).reset_index()
    design = pd.get_dummies(cells[x], dtype=float).drop(columns=ref)
    contrasts = list(design)
    for c in controls:
        block = pd.get_dummies(cells[c], prefix=c, drop_first=True, dtype=float)
        if interaction and c == AGE:
            design = design.join(block.mul(design["Yes"], axis=0).add_prefix("interaction_"))
        design = design.join(block)
    endog = np.c_[cells["sum"], cells["size"] - cells["sum"]]
    # Two Bernoulli outcomes per cell avoid a saturated grouped response in crude models.
    responses = np.tile([1.0, 0.0], len(cells))
    matrix = sm.add_constant(design).loc[design.index.repeat(2)].reset_index(drop=True)
    res = sm.GLM(responses, matrix, freq_weights=endog.ravel(), family=sm.families.Binomial()).fit()
    assert res.converged and np.isfinite(res.bse).all() and res.bse.max() < 10
    ci = np.exp(res.conf_int())
    rows = [
        dict(
            question=x,
            split="train",
            sample="available",
            method="+".join(controls) or "crude",
            contrast=c,
            reference=ref,
            n=len(d),
            positive=d[Y].sum(),
            estimate=np.exp(res.params[c]),
            unit="OR",
            ci_low=ci.loc[c, 0],
            ci_high=ci.loc[c, 1],
            p_raw=res.pvalues[c],
            min_cell=int(endog.min()),
        )
        for c in contrasts
    ]
    return res, rows


def smoking(d):
    full = d.dropna(subset=BASE + [SMOKE]).copy()
    full["group"] = full[SMOKE].mask(full[SMOKE].str.startswith("Current"), "Current")
    w = full.groupby(BASE).size() / len(full)
    assert np.isclose(w.sum(), 1)
    rows = []
    contrasts = []
    for name, g in [("available", full), ("complete", full[full.is_complete_case])]:
        cells = rates(g, BASE + ["group"])
        cells["weight"] = cells.set_index(BASE).index.map(w)
        cells.to_csv(DIR / f"strata_{name}.csv", index=False)
        p = cells.pivot(index=BASE, columns="group", values="rate").reindex(w.index)
        n = cells.pivot(index=BASE, columns="group", values="n").reindex(w.index)
        assert not p.isna().any().any()
        std = p.mul(w, axis=0).sum()
        var = (p * (1 - p) / n).mul(w * w, axis=0).sum()
        for level, sub in g.groupby("group"):
            rows.append(
                dict(
                    sample=name,
                    group=level,
                    n=len(sub),
                    positive=sub[Y].sum(),
                    rate=sub[Y].mean(),
                    standardized=std[level],
                    older=(sub[AGE].str[4:6].astype(int) >= 65).mean(),
                    female=(sub.Sex == "Female").mean(),
                    excluded=1 - len(sub) / full.group.eq(level).sum(),
                )
            )
        diff = std["Current"] - std["Former smoker"]
        half = 1.96 * np.sqrt(var["Current"] + var["Former smoker"])
        _, ors = fit(g, "group", "Former smoker", BASE)
        r = next(row for row in ors if row["contrast"] == "Current")
        contrasts.extend(
            [
                dict(r, sample=name),
                dict(
                    r,
                    sample=name,
                    estimate=diff,
                    unit="standardized difference",
                    ci_low=diff - half,
                    ci_high=diff + half,
                    p_raw=np.nan,
                ),
            ]
        )
    rates(full, [AGE, "group"]).to_csv(DIR / "age_three.csv", index=False)
    pd.DataFrame(rows).to_csv(DIR / "smoking.csv", index=False)
    pd.DataFrame(contrasts).to_csv(DIR / "sensitivity_train.csv", index=False)


def main():
    d = load("train")
    d["BMIgroup"] = bmi(d)
    d["Sleep"] = pd.cut(
        d.SleepHours, [0, 5, 6, 8, 9, 24], labels=["1-5", "6", "7-8", "9", "10-24"]
    ).astype(object)
    d["SleepAlt"] = pd.cut(d.SleepHours, [0, 6, 8, 24], labels=["1-6", "7-8", "9-24"]).astype(
        object
    )
    groups = []
    for c in FEATURES + ["BMIgroup", "Sleep", "SleepAlt"]:
        r = rates(d, [c]).rename(columns={c: "level"})
        assert r.n.sum() == len(d)
        groups.append(r.assign(variable=c, missing_n=d[c].isna().sum()))
    pd.concat(groups).to_csv(DIR / "group_rates.csv", index=False)
    rates(d.dropna(subset=[AGE, SMOKE]), [AGE, SMOKE]).to_csv(DIR / "age_smoking.csv", index=False)
    rates(
        d.dropna(subset=BASE + [SMOKE, "AlcoholDrinkers"]), BASE + [SMOKE, "AlcoholDrinkers"]
    ).to_csv(DIR / "alcohol.csv", index=False)
    d.groupby(Y)[["BMI", "SleepHours"]].describe().to_csv(DIR / "numeric.csv")
    tests = []
    for x in [SMOKE, ACTIVE]:
        t = pd.crosstab(d[x], d[Y])
        chi, p, df, expected = stats.chi2_contingency(t, correction=False)
        assert expected.min() >= 5
        n = t.values.sum()
        tests.append(
            dict(
                question=x,
                n=n,
                method="chi2",
                stat=chi,
                df=df,
                p_raw=p,
                min_expected=expected.min(),
                effect=(
                    np.sqrt(chi / n)
                    if x == SMOKE
                    else t.loc["Yes", 1] / t.loc["Yes"].sum() - t.loc["No", 1] / t.loc["No"].sum()
                ),
                unit="Cramer V" if x == SMOKE else "rate difference",
            )
        )
    a, b = [d.loc[d[Y] == y, "BMI"].dropna() for y in [1, 0]]
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic")
    tests.append(
        dict(
            question="BMI",
            n=len(a) + len(b),
            method="MWU",
            stat=u,
            p_raw=p,
            effect=2 * u / (len(a) * len(b)) - 1,
            unit="rank biserial",
        )
    )
    tests = pd.DataFrame(tests)
    tests["p_adj"] = stats.false_discovery_control(tests.p_raw)
    tests.assign(split="train").to_csv(DIR / "tests.csv", index=False)
    effects = []
    for x, ref in [
        (SMOKE, "Never smoked"),
        (ACTIVE, "No"),
        ("BMIgroup", "18.5-<25"),
        ("Sleep", "7-8"),
        ("SleepAlt", "7-8"),
        ("AlcoholDrinkers", "No"),
    ]:
        controls = BASE + ([SMOKE] if x == "AlcoholDrinkers" else [])
        sub = d.dropna(subset=controls + [x])
        for cov in [[], controls]:
            res, rows = fit(sub, x, ref, cov)
            effects.extend(rows)
        if x == ACTIVE:
            full, _ = fit(sub, x, ref, controls, True)
            lr = 2 * (full.llf - res.llf)
            effects.append(
                dict(
                    question="interaction",
                    method="LRT",
                    estimate=lr,
                    unit="chi2",
                    n=len(sub),
                    positive=sub[Y].sum(),
                    split="train",
                    sample="available",
                    p_raw=stats.chi2.sf(lr, full.df_model - res.df_model),
                )
            )
            r = rates(sub, [AGE, ACTIVE])
            pivot = r.pivot(index=AGE, columns=ACTIVE, values="rate")
            n = r.pivot(index=AGE, columns=ACTIVE, values="n")
            diff = pivot.Yes - pivot.No
            half = 1.96 * np.sqrt((pivot * (1 - pivot) / n).sum(axis=1))
            r.join(
                pd.DataFrame(dict(diff=diff, diff_low=diff - half, diff_high=diff + half)), on=AGE
            ).to_csv(DIR / "activity.csv", index=False)
    effects = pd.DataFrame(effects)
    effects["family"] = np.where(
        effects.question.isin([SMOKE, ACTIVE, "BMIgroup"]), "posthoc", "exploratory"
    )
    effects["p_adj"] = effects.groupby("family").p_raw.transform(
        lambda x: stats.false_discovery_control(x.values)
    )
    effects.to_csv(DIR / "effects.csv", index=False)
    smoking(d)
    stamp(
        DIR,
        "statistics_run",
        dict(train=len(d)),
        filters="per test available, same rows per pair of ORs, BH per family",
    )


if __name__ == "__main__":
    main()
