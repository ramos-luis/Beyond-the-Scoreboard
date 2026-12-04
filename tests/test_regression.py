"""Step 4 tests: the regression function gets known answers right, and the headline results hold."""

import numpy as np
import pandas as pd
import pytest

from src import regression


def simulated_panel(seed=0, schools=40, years=12, beta=0.5):
    """Fake data where we know the true answer: y = school effect + year effect + beta * x + noise.
    x is built to be correlated with the school effects, so a regression WITHOUT school effects is biased."""
    rng = np.random.default_rng(seed)
    rows = []
    school_fx = rng.normal(0, 2, schools)
    year_fx = rng.normal(0, 1, years)
    for i in range(schools):
        for t in range(years):
            x = school_fx[i] + 0.1 * t + rng.normal()
            y = school_fx[i] + year_fx[t] + beta * x + rng.normal(0, 0.5)
            rows.append({"school": f"s{i}", "fall": 2010 + t, "x": x, "y": y})
    return pd.DataFrame(rows)


def test_ols_fe_recovers_known_coefficient():
    d = simulated_panel()
    r = regression.ols_fe(d, "y", ["x"]).iloc[0]
    assert abs(r.coef - 0.5) < 0.05
    assert r.ci_low < 0.5 < r.ci_high
    assert r.n == 480 and r.schools == 40


def within_coefficient(d, y, x, iterations=500):
    """Second method (Frisch-Waugh-Lovell): remove school and year averages from y and x over and over
    until they stop changing, then run a one-variable regression on what is left."""
    a, b = d[y].to_numpy(float).copy(), d[x].to_numpy(float).copy()
    keys = [d["school"].to_numpy(), d["fall"].to_numpy()]
    for _ in range(iterations):
        for k in keys:
            a -= pd.Series(a).groupby(k).transform("mean").to_numpy()
            b -= pd.Series(b).groupby(k).transform("mean").to_numpy()
    return (a @ b) / (b @ b)


def test_ols_fe_matches_second_method_on_real_data(data):
    d = data["pa"].dropna(subset=["ln_apps", "ln_total_exp_t"])
    ours = regression.ols_fe(d, "ln_apps", ["ln_total_exp_t"]).iloc[0].coef
    assert ours == pytest.approx(within_coefficient(d, "ln_apps", "ln_total_exp_t"), abs=1e-6)


def test_percent_conversions():
    assert regression.pct_per_10pct(1.0) == pytest.approx(10.0)          # elasticity 1: 10% -> 10%
    assert regression.pct_per_10pct(0.0) == pytest.approx(0.0)
    assert regression.pct_from_dummy(np.log(1.05)) == pytest.approx(5.0)


def test_headline_results(data):
    """Pins the numbers on the slides, so a code change that moves them is caught."""
    reg = regression.run_all_models(data["pa"])

    def coef(model, term):
        return reg[(reg.model == model) & (reg.term == term)].iloc[0]

    a1 = coef("A1", "ln_total_exp_t")
    assert a1.n == 722 and a1.schools == 52
    assert regression.pct_per_10pct(a1.coef) == pytest.approx(1.85, abs=0.01)
    assert a1.p > 0.05                                                     # not significant
    assert regression.pct_per_10pct(coef("A3", "ln_total_exp_tp1").coef) == pytest.approx(2.19, abs=0.01)
    assert regression.pct_per_10pct(coef("A5", "ln_football_exp_t").coef) == pytest.approx(-0.24, abs=0.01)
    assert regression.pct_from_dummy(coef("F3", "fb_before").coef) == pytest.approx(1.6, abs=0.05)
    assert regression.pct_from_dummy(coef("F3", "bb_before").coef) == pytest.approx(1.2, abs=0.05)
