"""Step 5 tests: where big seasons came from, abnormal growth and the biggest jumps."""

import numpy as np
import pytest

from src import event_study


def test_big_seasons_come_from_big_budgets(data):
    sources, by_quartile = event_study.spend_vs_success(data["spend"], data["events"])
    assert len(sources) == 44
    assert by_quartile["big_seasons"].sum() == 44
    assert by_quartile.loc[by_quartile.fb_quartile == 1, "big_seasons"].iat[0] == 38
    assert sources["fb_rank"].median() == 6


def test_abnormal_growth_sums_to_zero_each_year(data):
    """Leave-one-out: if every school's growth were equal, every abnormal growth would be zero."""
    panel = data["panel"].copy()
    panel["g_apps"] = np.where(panel["g_apps"].notna(), 0.05, np.nan)
    abn = event_study.abnormal_growth(panel).dropna()
    assert np.allclose(abn, 0)


def test_alabama_title_cycles(data):
    abn = event_study.event_table(data["panel"], data["events"])
    bama = abn[(abn.short == "Alabama") & (abn.result == "champion")].set_index("season")
    assert bama.loc[2011, "abn_k0"] == pytest.approx(14, abs=0.5)
    assert bama.loc[2012, "abn_k0"] == pytest.approx(10, abs=0.5)


def test_biggest_jumps(data):
    jumps = event_study.biggest_jumps(data["panel"])
    assert len(jumps) == 12
    assert jumps["jump_pct"].is_monotonic_decreasing
    assert jumps["big_season_just_before"].sum() == 1          # only Clemson, fall 2021
