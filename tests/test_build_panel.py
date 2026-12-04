"""Step 2 tests: each admissions cycle gets the right budget and the right big seasons."""

import numpy as np

from tests.conftest import cell


def test_budget_timing_matches_raw_file(data):
    """Fall T class gets fiscal year T as '_t', FY T-1 as '_tm1' and FY T+1 as '_tp1'."""
    spend, panel = data["spend"], data["panel"]
    bama = spend[spend["short"] == "Alabama"].set_index("fy")["total_exp"]
    assert cell(panel, "Alabama", 2011, "total_exp_t") == bama.loc[2011] == 105_068_152
    assert cell(panel, "Alabama", 2015, "total_exp_tm1") == bama.loc[2014]
    assert cell(panel, "Alabama", 2015, "total_exp_tp1") == bama.loc[2016]
    assert np.isclose(cell(panel, "Alabama", 2015, "ln_total_exp_t"), np.log(bama.loc[2015]))


def test_football_flags_alabama(data):
    p = data["panel"]
    # Fall 2012 class applied during the 2011 title season; the 2012 title came after they enrolled
    assert cell(p, "Alabama", 2012, "fb_during") == 1
    assert cell(p, "Alabama", 2012, "fb_before") == 0      # 2010 season: Auburn, not Alabama
    assert cell(p, "Alabama", 2012, "fb_after") == 1       # 2012 season (placebo for this class)
    # Fall 2013 class: 2012 season during, 2011 season the year before
    assert cell(p, "Alabama", 2013, "fb_during") == 1
    assert cell(p, "Alabama", 2013, "fb_before") == 1


def test_final_four_flags_kentucky(data):
    p = data["panel"]
    # Fall 2013 class: Kentucky won in spring 2012 (before), missed spring 2013 (during),
    # made it in spring 2011 (two before) and spring 2014 (after, placebo)
    assert cell(p, "Kentucky", 2013, "bb_before") == 1
    assert cell(p, "Kentucky", 2013, "bb_during") == 0
    assert cell(p, "Kentucky", 2013, "bb_before2") == 1
    assert cell(p, "Kentucky", 2013, "bb_after") == 1


def test_big_season_counts(data):
    events = data["events"]
    football = events[events["sport"] == "football"]
    assert len(football[football["season"].between(2010, 2023)]) == 44
    assert len(events[events["sport"] == "basketball"]) == 38
    assert events["source"].notna().all()               # every big season has a source


def test_growth_is_missing_across_gaps(data):
    """Penn State has no fall 2020-21 data, so fall 2022 growth must not compare with fall 2019."""
    p = data["panel"]
    assert np.isnan(cell(p, "Penn State", 2022, "g_apps"))
    assert np.isclose(cell(p, "Alabama", 2012, "g_apps"),
                      np.log(cell(p, "Alabama", 2012, "apps") / cell(p, "Alabama", 2011, "apps")))


def test_analysis_sample(data):
    pa = data["pa"]
    assert not pa["break_flag"].any()
    assert "Arizona State University" not in set(pa["school"])
    assert pa.dropna(subset=["ln_apps", "ln_total_exp_t"]).shape[0] == 722
