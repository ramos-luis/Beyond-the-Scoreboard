"""
Step 5: the Flutie channel, school by school.

  1. Does money buy big seasons?  Rank every school's football budget each year and see where the
     big seasons came from.
  2. Do big seasons bring applications?  An event study, the same idea as abnormal returns in finance:
     a school's application growth minus the average growth of all OTHER schools that cycle.
     Positive = the school beat the field that year.
  3. What does drive the biggest jumps in applications?
"""

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def football_budget_ranks(spend):
    """Rank of each school's football budget among all schools in each fiscal year (1 = biggest)."""
    r = spend.dropna(subset=["football_exp"]).copy()
    r["fb_rank"] = r.groupby("fy")["football_exp"].rank(ascending=False, method="min")
    r["n_ranked"] = r.groupby("fy")["football_exp"].transform("count")
    r["fb_quartile"] = pd.qcut(r["fb_rank"] / r["n_ranked"], 4, labels=[1, 2, 3, 4])   # 1 = top 25%
    return r


def spend_vs_success(spend, events):
    """Where did big football seasons come from?

    A season played in fall s falls in fiscal year s+1 (July s to June s+1), so we rank the budget of
    FY s+1. Uses the 2010-2023 seasons, the ones with budget data on both sides.
    """
    ranks = football_budget_ranks(spend)
    fb = events[(events["sport"] == "football") & events["season"].between(2010, 2023)].copy()
    fb["fy"] = fb["season"] + 1
    fb = fb.merge(ranks[["school", "fy", "football_exp", "fb_rank", "n_ranked", "fb_quartile"]],
                  on=["school", "fy"], how="left")

    # Chance of a big season for every school-season, by football-budget quartile
    all_seasons = ranks[ranks["fy"].between(2011, 2024)].copy()
    all_seasons["season"] = all_seasons["fy"] - 1
    big = set(zip(fb["school"], fb["season"]))
    all_seasons["big"] = [(s, y) in big for s, y in zip(all_seasons["school"], all_seasons["season"])]
    by_quartile = (all_seasons.groupby("fb_quartile", observed=True)
                   .agg(school_seasons=("big", "size"), big_seasons=("big", "sum")).reset_index())
    by_quartile["chance_pct"] = by_quartile["big_seasons"] / by_quartile["school_seasons"] * 100
    return fb, by_quartile


def abnormal_growth(panel):
    """Each school's year-over-year application growth minus the average of all other schools that
    cycle (leave-one-out), in percentage points."""
    p = panel[~panel["break_flag"]].copy()
    year = p.groupby("fall")["g_apps"].agg(["sum", "count"])
    p = p.join(year, on="fall")
    p["abn"] = (p["g_apps"] - (p["sum"] - p["g_apps"]) / (p["count"] - 1)) * 100
    return p.set_index(["school", "fall"])["abn"]


def event_table(panel, events):
    """Abnormal application growth around every big season.

    'First cycle' = the first admissions cycle whose applicants could have seen the season:
      football season in fall s   -> students applying that fall enter in fall s+1
      Final Four in spring s      -> students applying the next fall enter in fall s+1
    k = -1 is the cycle before (cannot be caused by the season), k = 0 the first cycle, k = +1 the next.
    """
    abn = abnormal_growth(panel)
    rows = []
    for e in events.itertuples():
        first = e.season + 1
        if not 2012 <= first <= 2024:
            continue
        row = {"sport": e.sport, "season": e.season, "school": e.school, "result": e.result,
               "first_cycle": first}
        for k in (-1, 0, 1):
            row[f"abn_k{k}"] = abn.get((e.school, first + k), np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["short"] = out["school"].map(config.SHORT_NAMES)
    return out


def event_summary(events_abn):
    """Average abnormal growth by window, how often schools beat the field, and a t-test vs zero."""
    labels = {"abn_k-1": "cycle before (placebo)", "abn_k0": "first cycle that saw it",
              "abn_k1": "cycle after that"}
    rows = []
    for sport in ["football", "basketball"]:
        a = events_abn[events_abn["sport"] == sport]
        for col, label in labels.items():
            v = a[col].dropna()
            rows.append({"sport": sport, "window": label, "events": len(v),
                         "mean_pts": v.mean(), "median_pts": v.median(),
                         "beat_peers": int((v > 0).sum()), "trailed_peers": int((v < 0).sum()),
                         "p_value": stats.ttest_1samp(v, 0).pvalue})
    return pd.DataFrame(rows)


def biggest_jumps(panel, n=12):
    """The largest one-year jumps in applications, and whether a big season came right before."""
    q = panel[~panel["break_flag"]].dropna(subset=["g_apps"]).copy()
    q["jump_pct"] = (np.exp(q["g_apps"]) - 1) * 100
    q["all_school_avg_pct"] = (np.exp(q.groupby("fall")["g_apps"].transform("mean")) - 1) * 100
    q["big_season_just_before"] = q[["fb_during", "fb_before", "bb_before"]].sum(axis=1) > 0
    cols = ["short", "fall", "apps", "jump_pct", "all_school_avg_pct", "big_season_just_before"]
    return q.sort_values("jump_pct", ascending=False).head(n)[cols].reset_index(drop=True)
