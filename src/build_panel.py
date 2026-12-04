"""
Step 2: build the analysis dataset, one row per school per admissions cycle (fall entering class).

THE TIMING RULE (the most important design choice in the project)
  Students entering in fall T apply from about September of T-1 to January of T. So for the class of fall T:
    - budget "_t"   = fiscal year T (July T-1 to June T): the money being spent while they applied
    - budget "_tm1" = fiscal year T-1: the year before they applied
    - budget "_tp1" = fiscal year T+1: spent AFTER the class enrolled. It cannot cause their applications,
                      so it works as a placebo (a fake cause that should show no effect).
  The raw file pairs fall T-1 admissions with fiscal year T spending ("same academic year"), which puts
  spending AFTER those students applied. This module re-pairs each class with what it could have seen.

BIG SEASONS (from data/big_seasons.csv)
  Football: played in the BCS title game (2008-2013 seasons) or reached the CFP semifinals (2014-2024).
  Men's basketball: reached the Final Four.
  For the class of fall T:
    fb_after   = big football season in fall T (after the class enrolled: placebo)
    fb_during  = big season in fall T-1 (played while the class was applying)
    fb_before  = big season in fall T-2 (the full season before they applied)
    fb_before2 = big season in fall T-3
    bb_after   = Final Four in spring T+1 (placebo)
    bb_during  = Final Four in spring T (most applications were already filed)
    bb_before  = Final Four in spring T-1 (the spring before they applied)
    bb_before2 = Final Four in spring T-2
"""

import numpy as np
import pandas as pd

from src import config

BUDGET_COLS = ["total_exp", "football_exp", "nonfootball_exp", "coaches_comp", "facilities", "scholarships",
               "staff_comp", "recruiting", "game_travel", "football_coach_sal"]


def load_big_seasons(path=config.BIG_SEASONS):
    events = pd.read_csv(path)
    events["short"] = events["school"].map(config.SHORT_NAMES)
    return events


def _flag(panel, event_set, offset):
    """1 if (school, fall + offset) is in the set of big seasons, else 0."""
    return np.array([(s, f + offset) in event_set for s, f in zip(panel["school"], panel["fall"])], float)


def build_panel(spend, adm, events):
    panel = adm.copy()
    budget = spend.set_index(["school", "fy"])

    # Attach the budgets around each admissions cycle (see the timing rule above)
    for col in BUDGET_COLS:
        for suffix, offset in (("_tm1", -1), ("_t", 0), ("_tp1", 1)):
            keys = list(zip(panel["school"], panel["fall"] + offset))
            values = budget[col].reindex(keys).to_numpy()
            panel[col + suffix] = values
            # Logs turn "a 10% bigger budget" into a fixed step, which is how budgets grow
            with np.errstate(divide="ignore", invalid="ignore"):
                panel["ln_" + col + suffix] = np.where(values > 0, np.log(values), np.nan)

    for col in ["apps", "admits", "enrolled", "undergrad"]:
        panel["ln_" + col] = np.log(panel[col])

    football = events[events["sport"] == "football"]
    basketball = events[events["sport"] == "basketball"]
    fb_big = set(zip(football["school"], football["season"]))
    fb_champ = set(zip(football.loc[football["result"] == "champion", "school"],
                       football.loc[football["result"] == "champion", "season"]))
    bb_ff = set(zip(basketball["school"], basketball["season"]))

    panel["fb_after"] = _flag(panel, fb_big, 0)
    panel["fb_during"] = _flag(panel, fb_big, -1)
    panel["fb_before"] = _flag(panel, fb_big, -2)
    panel["fb_before2"] = _flag(panel, fb_big, -3)
    panel["fb_champ_during"] = _flag(panel, fb_champ, -1)
    panel["fb_champ_before"] = _flag(panel, fb_champ, -2)
    panel["bb_after"] = _flag(panel, bb_ff, +1)
    panel["bb_during"] = _flag(panel, bb_ff, 0)
    panel["bb_before"] = _flag(panel, bb_ff, -1)
    panel["bb_before2"] = _flag(panel, bb_ff, -2)

    # Year-over-year application growth (log points), only between back-to-back cycles
    panel = panel.sort_values(["school", "fall"]).reset_index(drop=True)
    panel["g_apps"] = panel.groupby("school")["ln_apps"].diff()
    panel.loc[panel.groupby("school")["fall"].diff() != 1, "g_apps"] = np.nan
    return panel


def analysis_sample(panel):
    """Rows used in the admissions analysis: everything except IPEDS reporting-break years."""
    return panel[~panel["break_flag"]].copy()
