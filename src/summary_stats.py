"""
Step 3: descriptive statistics, trends, correlations and the cross-school (between-school) comparisons.

Everything here describes the data before any regression: how big the numbers are, how they moved
over time, and how they line up across schools.
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config


# ---------------------------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------------------------
def describe(values):
    """N, mean, median, standard deviation, min and max of one column (missing values dropped)."""
    v = pd.Series(values).dropna()
    return {"n": len(v), "mean": v.mean(), "median": v.median(), "sd": v.std(),
            "min": v.min(), "max": v.max()}


def variable_summary(panel):
    """Summary statistics for every variable used in the regressions (analysis sample).

    Dollar amounts are shown in $ millions so the table is readable; logs are what the models use.
    """
    rows = [
        ("Applications", panel["apps"], "count"),
        ("Admits", panel["admits"], "count"),
        ("First-year students enrolled", panel["enrolled"], "count"),
        ("Undergraduate enrollment", panel["undergrad"], "count"),
        ("Admit rate", panel["admit_rate"], "%"),
        ("Yield (enrolled / admitted)", panel["yield_rate"], "%"),
        ("Athletic budget while applying (FY T)", panel["total_exp_t"] / 1e6, "$M"),
        ("Football budget while applying (FY T)", panel["football_exp_t"] / 1e6, "$M"),
        ("Non-football budget while applying (FY T)", panel["nonfootball_exp_t"] / 1e6, "$M"),
        ("Big football season during the cycle (0/1)", panel["fb_during"], "share"),
        ("Big football season the season before (0/1)", panel["fb_before"], "share"),
        ("Final Four the spring before (0/1)", panel["bb_before"], "share"),
        ("Year-over-year application growth", (np.exp(panel["g_apps"]) - 1) * 100, "%"),
    ]
    out = []
    for name, values, unit in rows:
        out.append({"variable": name, "unit": unit, **describe(values)})
    return pd.DataFrame(out)


def start_vs_end(spend, adm_consistent):
    """First year vs last year for the headline measures (same 51 schools every year)."""
    rows = []
    for label, frame, col, scale in [
        ("Athletic spending ($M), FY2011", spend[spend.fy == 2011], "total_exp", 1e6),
        ("Athletic spending ($M), FY2025", spend[spend.fy == 2025], "total_exp", 1e6),
        ("Football spending ($M), FY2011", spend[spend.fy == 2011], "football_exp", 1e6),
        ("Football spending ($M), FY2025", spend[spend.fy == 2025], "football_exp", 1e6),
        ("Applications, fall 2011", adm_consistent[adm_consistent.fall == 2011], "apps", 1),
        ("Applications, fall 2024", adm_consistent[adm_consistent.fall == 2024], "apps", 1),
        ("Admit rate (%), fall 2011", adm_consistent[adm_consistent.fall == 2011], "admit_rate", 1),
        ("Admit rate (%), fall 2024", adm_consistent[adm_consistent.fall == 2024], "admit_rate", 1),
        ("Yield (%), fall 2011", adm_consistent[adm_consistent.fall == 2011], "yield_rate", 1),
        ("Yield (%), fall 2024", adm_consistent[adm_consistent.fall == 2024], "yield_rate", 1),
        ("First-year enrolled, fall 2011", adm_consistent[adm_consistent.fall == 2011], "enrolled", 1),
        ("First-year enrolled, fall 2024", adm_consistent[adm_consistent.fall == 2024], "enrolled", 1),
    ]:
        rows.append({"measure": label, **describe(frame[col] / scale),
                     "total": (frame[col] / scale).sum()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Trends over time
# ---------------------------------------------------------------------------------------------
def trends(spend_consistent, adm_consistent):
    """Year-by-year totals and medians, plus an index where the first year = 100."""
    sp = spend_consistent.groupby("fy").agg(
        total_spend=("total_exp", "sum"), median_spend=("total_exp", "median"),
        median_football=("football_exp", "median"), schools=("total_exp", "count")).reset_index()
    ap = adm_consistent.groupby("fall").agg(
        total_apps=("apps", "sum"), median_apps=("apps", "median"),
        total_enrolled=("enrolled", "sum"), median_admit_rate=("admit_rate", "median"),
        median_yield=("yield_rate", "median"), schools=("apps", "count")).reset_index()
    sp["spend_index"] = sp["total_spend"] / sp["total_spend"].iat[0] * 100
    ap["apps_index"] = ap["total_apps"] / ap["total_apps"].iat[0] * 100
    ap["enrolled_index"] = ap["total_enrolled"] / ap["total_enrolled"].iat[0] * 100
    return sp, ap


def school_growth(spend, adm_ok):
    """Each school's growth from its first three cycles (fall 2011-13) to its last three (2022-24).

    Three-year averages smooth out one-off jumps. Budgets are matched to the classes that saw them
    (fiscal year T for the fall T class).
    """
    apps = adm_ok.pivot_table(index="school", columns="fall", values="apps")
    enr = adm_ok.pivot_table(index="school", columns="fall", values="enrolled")
    tot = spend.pivot_table(index="school", columns="fy", values="total_exp")
    fb = spend.pivot_table(index="school", columns="fy", values="football_exp")
    early, late = [2011, 2012, 2013], [2022, 2023, 2024]
    g = pd.DataFrame({
        "apps_early": apps[early].mean(axis=1), "apps_late": apps[late].mean(axis=1),
        "enr_early": enr[early].mean(axis=1), "enr_late": enr[late].mean(axis=1),
        "spend_early": tot[early].mean(axis=1), "spend_late": tot[late].mean(axis=1),
        # FY2012 football spending is missing for 9 schools, so every school's early football
        # average uses FY2011 and FY2013 (same years for everyone)
        "fb_early": fb[[2011, 2013]].mean(axis=1), "fb_late": fb[late].mean(axis=1),
        "apps_2011": apps[2011], "apps_2024": apps[2024],
        "spend_2011": tot[2011], "spend_2025": tot[2025],
    }).dropna(subset=["apps_early", "apps_late"])
    for k in ["apps", "enr", "spend", "fb"]:
        g[f"dln_{k}"] = np.log(g[f"{k}_late"] / g[f"{k}_early"])
        g[f"{k}_growth_pct"] = (g[f"{k}_late"] / g[f"{k}_early"] - 1) * 100
    g["apps_multiple_11_24"] = g["apps_2024"] / g["apps_2011"]
    g["spend_multiple_11_25"] = g["spend_2025"] / g["spend_2011"]
    g = g.join(spend.groupby("school")[["short", "conference"]].first())
    return g.reset_index()


# ---------------------------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------------------------
CORR_VARS = {
    "ln_apps": "ln(applications)",
    "ln_total_exp_t": "ln(athletic budget)",
    "ln_football_exp_t": "ln(football budget)",
    "ln_nonfootball_exp_t": "ln(non-football budget)",
    "ln_undergrad": "ln(undergrad enrollment)",
    "fb_during": "Big football season",
    "bb_before": "Final Four before",
}


def correlation_matrix(panel, within=False):
    """Pearson correlations among the regression variables.

    within=False: raw correlations, which mostly compare big schools with small ones.
    within=True:  correlations after removing each school's average and each year's average
                  (the variation the fixed-effects regressions actually use).
    """
    d = panel[list(CORR_VARS)].dropna().astype(float)
    if within:
        keys = panel.loc[d.index, ["school", "fall"]]
        d = d - d.groupby(keys["school"]).transform("mean")
        d = d - d.groupby(keys["fall"]).transform("mean")
    return d.corr().rename(index=CORR_VARS, columns=CORR_VARS)


def simple_reg(x, y):
    """Straight-line regression of y on x, with the correlation."""
    res = stats.linregress(x, y)
    return {"slope": res.slope, "se": res.stderr, "p": res.pvalue, "r": res.rvalue, "n": len(x),
            "intercept": res.intercept}


def partial_corr(df, x, y, control):
    """Correlation of x and y after removing the straight-line effect of `control` from both."""
    rx = df[x] - np.polyval(np.polyfit(df[control], df[x], 1), df[control])
    ry = df[y] - np.polyval(np.polyfit(df[control], df[y], 1), df[control])
    return np.corrcoef(rx, ry)[0, 1]


def cross_section(pa):
    """Between schools, each year: do schools with bigger budgets get more applications?"""
    rows = []
    for fall in sorted(pa["fall"].unique()):
        c = pa[pa.fall == fall].dropna(subset=["ln_total_exp_t", "ln_apps", "ln_undergrad"])
        rows.append({"fall": fall, "schools": len(c),
                     "corr_budget_apps": np.corrcoef(c.ln_total_exp_t, c.ln_apps)[0, 1],
                     "corr_holding_enrollment": partial_corr(c, "ln_total_exp_t", "ln_apps", "ln_undergrad")})
    return pd.DataFrame(rows)


def long_difference(growth):
    """Across schools: did faster budget growth go with faster application (or enrollment) growth?"""
    g = growth[~growth.school.isin(config.REPORTING_BREAKS)].dropna(subset=["dln_spend", "dln_apps"])
    gf = g.dropna(subset=["dln_fb"])
    return pd.DataFrame([
        {"comparison": "application growth vs budget growth", **simple_reg(g.dln_spend, g.dln_apps)},
        {"comparison": "application growth vs football budget growth", **simple_reg(gf.dln_fb, gf.dln_apps)},
        {"comparison": "enrollment growth vs budget growth", **simple_reg(g.dln_spend, g.dln_enr)},
        {"comparison": "enrollment growth vs budget growth (% terms)", **simple_reg(g.spend_growth_pct, g.enr_growth_pct)},
        {"comparison": "application growth vs budget growth (% terms)",
         **simple_reg(g.spend_growth_pct, g.apps_growth_pct)},
    ])
