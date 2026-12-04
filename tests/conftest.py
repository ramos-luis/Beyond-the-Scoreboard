"""Shared test data: load and build everything once, then every test reuses it."""

import pytest

from src import build_panel, clean_data


@pytest.fixture(scope="session")
def data():
    df = clean_data.load_clean()
    spend, adm = clean_data.split_tables(df)
    events = build_panel.load_big_seasons()
    panel = build_panel.build_panel(spend, adm, events)
    return {"df": df, "spend": spend, "adm": adm, "events": events, "panel": panel,
            "pa": build_panel.analysis_sample(panel)}


def cell(panel, short, fall, column):
    """One value from the panel, e.g. cell(panel, "Alabama", 2012, "fb_during")."""
    row = panel[(panel["short"] == short) & (panel["fall"] == fall)]
    assert len(row) == 1, f"expected one row for {short} fall {fall}"
    return row[column].iat[0]
