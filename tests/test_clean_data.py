"""Step 1 tests: text-to-number conversion and the validation checks on the real file."""

import math

import pytest

from src import clean_data


@pytest.mark.parametrize("raw, expected", [
    ("$1,234", 1234.0),
    ("$105,068,152", 105068152.0),
    ("($175,000)", -175000.0),      # accounting-style negative
    ("45.6%", 45.6),
    ("0", 0.0),
    ("2011", 2011.0),
])
def test_to_number_converts_text(raw, expected):
    assert clean_data.to_number(raw) == expected


@pytest.mark.parametrize("raw", ["-", "", "  "])
def test_to_number_missing_values_become_nan(raw):
    assert math.isnan(clean_data.to_number(raw))


def test_file_shape(data):
    df = data["df"]
    assert len(df) == 795                       # 53 schools x 15 fiscal years
    assert df["school"].nunique() == 53
    assert df["fy"].min() == 2011 and df["fy"].max() == 2025


def test_validation_checks_pass(data):
    checks = clean_data.validate(data["df"])    # raises AssertionError if any check fails
    assert checks["max_gap_categories_vs_total_dollars"] < 1
    assert checks["fiscal_year_minus_fall_term"] == [1.0]


def test_missing_football_spending_is_not_zero(data):
    df = data["df"]
    missing = df["football_exp"].isna()
    assert missing.sum() == 9                   # 9 schools in FY2012
    assert set(df.loc[missing, "fy"]) == {2012}
    assert df.loc[missing, "football_pct"].isna().all()   # the 0.0% share is treated as missing too


def test_reporting_break_flags(data):
    adm = data["adm"]
    psu = adm[adm["school"] == "Pennsylvania State University"].set_index("fall")["break_flag"]
    assert not psu.loc[2018] and psu.loc[2019]
    asu = adm[adm["school"] == "Arizona State University"]
    assert asu["break_flag"].all()
