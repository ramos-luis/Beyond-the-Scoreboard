"""
Step 1: load and clean the Knight-Newhouse expense + IPEDS admissions file, then check it.

The raw file stores money and percents as text ("$1,234", "45.6%"), uses "-" for missing values and
puts negative numbers in parentheses ("($175,000)"). We convert everything to numbers, fix the
football-share column, and run checks that prove the cleaned numbers still add up.
"""

import numpy as np
import pandas as pd

from src import config


def to_number(text):
    """Turn one raw cell into a number.

    "$1,234" -> 1234.0 | "($175,000)" -> -175000.0 | "45.6%" -> 45.6 | "-" or "" -> NaN
    """
    s = str(text).strip()
    if s in ("", "-", "nan"):
        return np.nan
    negative = s.startswith("(") and s.endswith(")")
    s = s.strip("()").replace("$", "").replace(",", "").replace("%", "")
    value = float(s)
    return -value if negative else value


def load_clean(path=config.RAW_DATA):
    """Read the raw CSV as text (so nothing is guessed), rename columns and convert to numbers."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = raw.rename(columns=config.RENAME)
    for col in df.columns:
        if col not in config.TEXT_COLS:
            df[col] = df[col].map(to_number)
    df["fy"] = df["fy"].astype(int)
    df["short"] = df["school"].map(config.SHORT_NAMES)

    # "-" in football spending means the number is missing, so the 0.0% share next to it is too
    # (9 schools in FY2012). Leaving it at 0% would look like those schools spent nothing on football.
    df.loc[df["football_exp"].isna(), "football_pct"] = np.nan
    df["nonfootball_exp"] = df["total_exp"] - df["football_exp"]
    return df


def validate(df):
    """Check that the cleaned data agrees with itself. Returns a dict; raises if a check fails."""
    checks = {
        "rows": len(df),
        "schools": df["school"].nunique(),
        "max_gap_categories_vs_total_dollars":
            float((df[config.CATEGORIES].fillna(0).sum(axis=1) - df["total_exp"]).abs().max()),
        "max_gap_football_pct_points":
            float((df["football_exp"] / df["total_exp"] * 100 - df["football_pct"]).abs().max()),
        "max_gap_admit_rate_points":
            float((df["admits"] / df["apps"] * 100 - df["admit_rate"]).abs().max()),
        "max_gap_yield_points":
            float((df["enrolled"] / df["admits"] * 100 - df["yield_rate"]).abs().max()),
        "fiscal_year_minus_fall_term": sorted((df["fy"] - df["fall"]).dropna().unique().tolist()),
        "football_spending_missing_rows": int(df["football_exp"].isna().sum()),
    }
    # The categories must add up to the total to the dollar; ratios are stored rounded to 0.1 points
    assert checks["max_gap_categories_vs_total_dollars"] < 1, "categories do not sum to total spending"
    assert checks["max_gap_football_pct_points"] <= 0.05 + 1e-9, "football % does not match"
    assert checks["max_gap_admit_rate_points"] <= 0.05 + 1e-9, "admit rate does not match"
    assert checks["max_gap_yield_points"] <= 0.05 + 1e-9, "yield does not match"
    assert checks["fiscal_year_minus_fall_term"] == [1.0], "fall term is not fiscal year - 1"
    return checks


def split_tables(df):
    """Split into a spending table (school x fiscal year) and an admissions table (school x fall term).

    The admissions table flags years where IPEDS changed what a school reports (config.REPORTING_BREAKS),
    so those years can be left out of the admissions analysis.
    """
    spend = df[["school", "short", "conference", "fy"] + config.SPEND_COLS].copy()

    adm = df.loc[df["fall"].notna() & df["apps"].notna(),
                 ["school", "short", "conference", "fall"] + config.ADMIT_COLS].copy()
    adm["fall"] = adm["fall"].astype(int)
    first_bad = adm["school"].map(config.REPORTING_BREAKS)
    adm["break_flag"] = first_bad.notna() & (adm["fall"] >= first_bad.fillna(9999))
    return spend, adm
