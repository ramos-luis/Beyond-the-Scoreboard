"""
Step 4: the regressions.

THE MODEL (plain English first)
  ln(Applications at school i in cycle t) = school effect_i + year effect_t + b x (variable of interest) + error

  - School effect: one dummy per school. Soaks up everything permanent about a school (size, location,
    academic reputation), so each school is compared only with itself.
  - Year effect: one dummy per fall cycle. Soaks up everything that hit all schools in the same year
    (the Common App, test-optional admissions in 2021, the COVID dip), so a school only counts as
    "up" if it rose more than everyone else that year.
  - b: what is left. With ln(budget) on the right, b is an elasticity: a 10% bigger budget goes with
    (1.1^b - 1) x 100 % more applications. With a 0/1 big-season flag, (e^b - 1) x 100 is the % difference.
  - Standard errors are clustered by school: a school's errors are allowed to be related across years,
    which makes the confidence ranges honest (wider) instead of pretending 722 independent observations.

We wrote the estimator with numpy (ols_fe) so the math is visible and nothing needs statsmodels.
tests/test_regression.py checks it against a known answer and a second method.
"""

import numpy as np
import pandas as pd
from scipy import stats


def ols_fe(data, y, xvars, fe=("school", "fall"), cluster="school", trends=False):
    """OLS with fixed-effect dummies and cluster-robust standard errors.

    Returns one row per variable in `xvars`: coefficient, SE, t, p-value, 95% CI, N, number of
    schools (clusters) and the within R-squared.
    """
    xvars = list(xvars)
    d = data.dropna(subset=[y] + xvars).copy()

    # Design matrix: constant + the variables we care about + fixed-effect dummies (one dropped each)
    parts = [pd.Series(1.0, index=d.index, name="const"), d[xvars].astype(float)]
    for f in fe:
        parts.append(pd.get_dummies(d[f], prefix=f, drop_first=True, dtype=float))
    if trends:  # optional: each school gets its own straight-line trend
        t = d["fall"] - d["fall"].min()
        school_trends = pd.get_dummies(d["school"], dtype=float).mul(t, axis=0)
        parts.append(school_trends.add_prefix("trend_").iloc[:, 1:])
    X = pd.concat(parts, axis=1)
    Xv, yv = X.to_numpy(), d[y].to_numpy(float)

    # Coefficients: b = (X'X)^-1 X'y
    xtx_inv = np.linalg.pinv(Xv.T @ Xv)
    beta = xtx_inv @ Xv.T @ yv
    resid = yv - Xv @ beta

    # Cluster-robust variance: (X'X)^-1 [sum over schools of X_g' e_g e_g' X_g] (X'X)^-1,
    # times the small-sample correction G/(G-1) x (N-1)/(N-K) used by Stata and statsmodels
    groups = d[cluster].to_numpy()
    clusters = np.unique(groups)
    meat = np.zeros((Xv.shape[1], Xv.shape[1]))
    for g in clusters:
        score = Xv[groups == g].T @ resid[groups == g]
        meat += np.outer(score, score)
    n, k, G = Xv.shape[0], np.linalg.matrix_rank(Xv), len(clusters)
    V = (G / (G - 1)) * ((n - 1) / (n - k)) * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(V))

    # Within R-squared: share of the variation left after the fixed effects that our variables explain
    fe_only = X.drop(columns=xvars).to_numpy()
    y_within = yv - fe_only @ (np.linalg.pinv(fe_only.T @ fe_only) @ fe_only.T @ yv)
    r2_within = 1 - (resid @ resid) / (y_within @ y_within)

    t_crit = stats.t.ppf(0.975, G - 1)     # inference with G-1 degrees of freedom (few clusters)
    rows = []
    for i, name in enumerate(X.columns):
        if name in xvars:
            t_stat = beta[i] / se[i]
            rows.append({"term": name, "coef": beta[i], "se": se[i], "t": t_stat,
                         "p": 2 * stats.t.sf(abs(t_stat), G - 1),
                         "ci_low": beta[i] - t_crit * se[i], "ci_high": beta[i] + t_crit * se[i],
                         "n": n, "schools": G, "r2_within": r2_within})
    return pd.DataFrame(rows)


def pct_per_10pct(b):
    """Elasticity -> % change in applications for a 10% bigger budget."""
    return (1.1 ** np.asarray(b, float) - 1) * 100


def pct_from_dummy(b):
    """Coefficient on a 0/1 variable (log outcome) -> % difference."""
    return (np.exp(np.asarray(b, float)) - 1) * 100


# ---------------------------------------------------------------------------------------------
# Every model in the project, in one place
# ---------------------------------------------------------------------------------------------
FB_TERMS = ["fb_after", "fb_during", "fb_before", "fb_before2"]
BB_TERMS = ["bb_after", "bb_during", "bb_before", "bb_before2"]
CATEGORY_TERMS = ["coaches_comp", "football_coach_sal", "facilities", "scholarships", "staff_comp",
                  "recruiting", "game_travel"]


def run_all_models(pa):
    """Run every regression on the analysis sample `pa` and stack the results in one table."""
    results = []

    def add(model_id, description, frame):
        frame = frame.copy()
        frame.insert(0, "description", description)
        frame.insert(0, "model", model_id)
        results.append(frame)

    no_covid = pa[~pa["fall"].isin([2021, 2022])]
    big_jump = pa["g_apps"].abs() > np.log(1.45)

    # A. Does the athletic budget line up with applications? (and the timing/placebo test)
    add("A1", "Budget the year students applied (FY T)", ols_fe(pa, "ln_apps", ["ln_total_exp_t"]))
    add("A2", "Budget the year before (FY T-1)", ols_fe(pa, "ln_apps", ["ln_total_exp_tm1"]))
    add("A3", "Budget the year after they enrolled (FY T+1, placebo)", ols_fe(pa, "ln_apps", ["ln_total_exp_tp1"]))
    add("A4", "All three budgets together",
        ols_fe(pa, "ln_apps", ["ln_total_exp_tm1", "ln_total_exp_t", "ln_total_exp_tp1"]))
    add("A5", "Football vs non-football budget (FY T)",
        ols_fe(pa, "ln_apps", ["ln_football_exp_t", "ln_nonfootball_exp_t"]))
    add("A6", "Budget (FY T) + school-specific trends", ols_fe(pa, "ln_apps", ["ln_total_exp_t"], trends=True))
    add("A7", "Budget (FY T), without fall 2021-22 (COVID)", ols_fe(no_covid, "ln_apps", ["ln_total_exp_t"]))

    # C. Which kind of spending? Each category on its own, budget the year students applied (FY T, same as A1)
    for cat in CATEGORY_TERMS:
        add(f"C-{cat}", f"Spending category: {cat} (FY T)", ols_fe(pa, "ln_apps", [f"ln_{cat}_t"]))
    add("C-all", "All categories together (FY T)",
        ols_fe(pa, "ln_apps", [f"ln_{c}_t" for c in CATEGORY_TERMS if c != "football_coach_sal"]))

    # O. Other admissions outcomes vs the budget
    for outcome in ["ln_enrolled", "admit_rate", "yield_rate"]:
        add(f"O-budget-{outcome}", f"{outcome} ~ budget (FY T)", ols_fe(pa, outcome, ["ln_total_exp_t"]))

    # F. The Flutie channel: big seasons -> applications
    add("F1", "Football big seasons", ols_fe(pa, "ln_apps", FB_TERMS))
    add("F2", "Final Fours", ols_fe(pa, "ln_apps", BB_TERMS))
    add("F3", "Football + Final Fours", ols_fe(pa, "ln_apps", FB_TERMS + BB_TERMS))
    add("F4", "F3 + budget (FY T)", ols_fe(pa, "ln_apps", FB_TERMS + BB_TERMS + ["ln_total_exp_t"]))
    add("F5", "F3 + school-specific trends", ols_fe(pa, "ln_apps", FB_TERMS + BB_TERMS, trends=True))
    add("F6", "F3 without fall 2021-22 (COVID)", ols_fe(no_covid, "ln_apps", FB_TERMS + BB_TERMS))
    add("F7", "F3 without one-year jumps over 45%", ols_fe(pa[~big_jump], "ln_apps", FB_TERMS + BB_TERMS))
    add("F8", "F3 + extra term for national champions",
        ols_fe(pa, "ln_apps", FB_TERMS + ["fb_champ_during", "fb_champ_before"] + BB_TERMS))
    for outcome in ["ln_enrolled", "admit_rate", "yield_rate", "ln_admits"]:
        add(f"O-big-{outcome}", f"{outcome} ~ big seasons", ols_fe(pa, outcome, FB_TERMS + BB_TERMS))

    reg = pd.concat(results, ignore_index=True)
    is_budget = reg["term"].str.startswith("ln_")
    reg["pct_per_10pct_budget"] = np.where(is_budget, pct_per_10pct(reg["coef"]), np.nan)
    reg["pct_ci_low"] = np.where(is_budget, pct_per_10pct(reg["ci_low"]), pct_from_dummy(reg["ci_low"]))
    reg["pct_ci_high"] = np.where(is_budget, pct_per_10pct(reg["ci_high"]), pct_from_dummy(reg["ci_high"]))
    reg["pct_if_big_season"] = np.where(reg["term"].str.startswith(("fb_", "bb_")), pct_from_dummy(reg["coef"]), np.nan)
    # Percent conversions only make sense when the outcome is in logs
    level_outcome = reg["model"].str.contains("admit_rate|yield_rate")
    reg.loc[level_outcome, ["pct_per_10pct_budget", "pct_ci_low", "pct_ci_high", "pct_if_big_season"]] = np.nan
    return reg


# ---------------------------------------------------------------------------------------------
# Formatted regression tables (coefficient with standard error underneath, like a journal table)
# ---------------------------------------------------------------------------------------------
TERM_LABELS = {
    "ln_total_exp_tm1": "ln(budget), year before (FY T-1)",
    "ln_total_exp_t": "ln(budget), year students applied (FY T)",
    "ln_total_exp_tp1": "ln(budget), year after they enrolled (FY T+1)",
    "ln_football_exp_t": "ln(football budget), FY T",
    "ln_nonfootball_exp_t": "ln(non-football budget), FY T",
    "fb_after": "Big football season after class enrolled (placebo)",
    "fb_during": "Big football season while applying",
    "fb_before": "Big football season the year before",
    "fb_before2": "Big football season two years before",
    "bb_after": "Final Four a year after (placebo)",
    "bb_during": "Final Four same spring",
    "bb_before": "Final Four the spring before applying",
    "bb_before2": "Final Four two springs before",
}


def stars(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def regression_table(reg, model_ids):
    """Side-by-side table: one column per model, coefficient (standard error) per row."""
    sub = reg[reg["model"].isin(model_ids)]
    terms = [t for t in TERM_LABELS if t in set(sub["term"])]
    table = {}
    for m in model_ids:
        r = sub[sub["model"] == m].set_index("term")
        col = []
        for t in terms:
            if t in r.index:
                col += [f"{r.at[t, 'coef']:.3f}{stars(r.at[t, 'p'])}", f"({r.at[t, 'se']:.3f})"]
            else:
                col += ["", ""]
        first = r.iloc[0]
        col += ["Yes", "Yes", "Yes" if m in ("A6", "F5") else "No",
                f"{int(first['n'])}", f"{int(first['schools'])}", f"{first['r2_within']:.3f}"]
        table[m] = col
    index = []
    for t in terms:
        index += [TERM_LABELS[t], ""]
    index += ["School fixed effects", "Year fixed effects", "School-specific trends",
              "Observations (school-cycles)", "Schools (clusters)", "Within R-squared"]
    return pd.DataFrame(table, index=index)


def to_markdown(table, title, note):
    """Write a table as GitHub markdown (no extra packages needed)."""
    lines = [f"### {title}", "", "| | " + " | ".join(table.columns) + " |",
             "|---|" + "---:|" * len(table.columns)]
    for label, row in table.iterrows():
        lines.append(f"| {label} | " + " | ".join(row.astype(str)) + " |")
    lines += ["", note, ""]
    return "\n".join(lines)
