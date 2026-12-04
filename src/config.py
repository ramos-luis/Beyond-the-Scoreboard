"""
Project settings shared by every step: file paths, column names, school name fixes and chart style.

Keeping these in one place means a change (a new data file, a renamed column, a different color)
is made once instead of in every script.
"""

from pathlib import Path

# ---------------------------------------------------------------------------------------------
# Paths (relative to the repository root, so the code runs on any computer)
# ---------------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "Power_Conference_Athletic_Expenses_2011-2025_Expense_Data.csv"
BIG_SEASONS = ROOT / "data" / "big_seasons.csv"
TABLES_DIR = ROOT / "output" / "tables"
CHARTS_DIR = ROOT / "output" / "charts"

# ---------------------------------------------------------------------------------------------
# Column names: the raw file's long headers -> short snake_case names used in the code
# ---------------------------------------------------------------------------------------------
RENAME = {
    "School": "school",
    "Conference (current)": "conference",
    "Fiscal Year": "fy",
    "Academic Year": "academic_year",
    "Athlete Scholarships and Related Support": "scholarships",
    "Non-Coaching Athletics Staff Compensation": "staff_comp",
    "Coaches Compensation": "coaches_comp",
    "Facilities, Debt Service, and Equipment": "facilities",
    "Game Expenses and Travel": "game_travel",
    "Recruiting": "recruiting",
    "Competition Guarantees - Expenses": "guarantees",
    "Medical": "medical",
    "Other Expenses": "other_exp",
    "Total Coaching Severance": "severance",
    "Excess Transfers Back": "transfers_back",
    "Institutional NIL Revenue Share": "nil_share",
    "Total Athletic Expenses (all sports)": "total_exp",
    "Total Football Spending": "football_exp",
    "Football Coaching Salaries": "football_coach_sal",
    "Football % of Athletic Expenses": "football_pct",
    "IPEDS Fall Term (same academic year)": "fall",
    "IPEDS Undergrad Enrollment (fall)": "undergrad",
    "IPEDS Applications": "apps",
    "IPEDS Admits": "admits",
    "IPEDS First-Year Enrolled": "enrolled",
    "Admit Rate": "admit_rate",
    "Yield": "yield_rate",
}
TEXT_COLS = ["school", "conference", "academic_year"]

# The expense categories that add up to total athletic spending in every row
CATEGORIES = ["scholarships", "staff_comp", "coaches_comp", "facilities", "game_travel", "recruiting",
              "guarantees", "medical", "other_exp", "severance", "transfers_back", "nil_share"]
SPEND_COLS = CATEGORIES + ["total_exp", "football_exp", "football_coach_sal", "nonfootball_exp"]
ADMIT_COLS = ["undergrad", "apps", "admits", "enrolled", "admit_rate", "yield_rate"]

# Spending categories we test one at a time against applications (Finding 4)
TESTED_CATEGORIES = {
    "coaches_comp": "Coaches' pay (all sports)",
    "football_coach_sal": "Football coaches' pay",
    "facilities": "Facilities, debt & equipment",
    "scholarships": "Athlete scholarships",
    "staff_comp": "Support staff pay",
    "recruiting": "Recruiting",
    "game_travel": "Game expenses & travel",
}

# ---------------------------------------------------------------------------------------------
# IPEDS reporting breaks: years where a school's admissions numbers are not comparable
#   Penn State: fall 2019 counts every campus (76,000 undergrads); fall 2020-21 are missing.
#   Arizona State: undergrads jump 59,000 -> 39,000 (2013) -> 63,000 (2020) from reporting changes.
# Value = first fall term that is unusable for that school.
# ---------------------------------------------------------------------------------------------
REPORTING_BREAKS = {
    "Pennsylvania State University": 2019,
    "Arizona State University": 0,      # 0 = every year: left out of the admissions analysis entirely
}

# Short names for charts and tables
SHORT_NAMES = {
    "Auburn University": "Auburn", "Louisiana State University": "LSU",
    "Mississippi State University": "Mississippi State", "Texas A & M University": "Texas A&M",
    "The University of Tennessee": "Tennessee", "University of Alabama": "Alabama",
    "University of Arkansas": "Arkansas", "University of Florida": "Florida",
    "University of Georgia": "Georgia", "University of Kentucky": "Kentucky",
    "University of Mississippi": "Ole Miss", "University of Missouri, Columbia": "Missouri",
    "University of Oklahoma": "Oklahoma", "University of South Carolina": "South Carolina",
    "University of Texas at Austin": "Texas", "Indiana University, Bloomington": "Indiana",
    "Michigan State University": "Michigan State", "Pennsylvania State University": "Penn State",
    "Purdue University": "Purdue", "Rutgers, The State University of New Jersey-New Brunswick": "Rutgers",
    "The Ohio State University": "Ohio State", "University of California, Los Angeles": "UCLA",
    "University of Illinois Urbana-Champaign": "Illinois", "University of Iowa": "Iowa",
    "University of Maryland, College Park": "Maryland", "University of Michigan": "Michigan",
    "University of Minnesota, Twin Cities": "Minnesota", "University of Nebraska-Lincoln": "Nebraska",
    "University of Oregon": "Oregon", "University of Washington": "Washington",
    "University of Wisconsin-Madison": "Wisconsin", "Clemson University": "Clemson",
    "Florida State University": "Florida State", "Georgia Institute of Technology": "Georgia Tech",
    "North Carolina State University": "NC State", "University of California, Berkeley": "Cal",
    "University of Louisville": "Louisville", "University of North Carolina, Chapel Hill": "North Carolina",
    "University of Virginia": "Virginia", "Virginia Polytechnic Institute and State University": "Virginia Tech",
    "Arizona State University": "Arizona State", "Iowa State University": "Iowa State",
    "Kansas State University": "Kansas State", "Oklahoma State University": "Oklahoma State",
    "Texas Tech University": "Texas Tech", "University of Arizona": "Arizona",
    "University of Central Florida": "UCF", "University of Cincinnati": "Cincinnati",
    "University of Colorado Boulder": "Colorado", "University of Houston": "Houston",
    "University of Kansas": "Kansas", "University of Utah": "Utah", "West Virginia University": "West Virginia",
}

# ---------------------------------------------------------------------------------------------
# Chart style (matches the slide deck): one accent color on what each chart is about, gray for context
# ---------------------------------------------------------------------------------------------
STYLE = {
    "crimson": "#9E1B32",     # main accent
    "blue": "#2C7BB6",        # second series when two must be told apart
    "gray": "#AEB6BF",        # context marks
    "gray_text": "#7B8490",
    "ink": "#1F2937",         # main text
    "ink2": "#4B5563",        # secondary text
    "grid": "#E5E7EB",
    "axis": "#C9CED6",
    "background": "#FAFAFA",  # same as the slide background, so charts sit on the slide cleanly
    "font": "Open Sans",
}
