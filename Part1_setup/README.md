# Beyond the Scoreboard: Does University Investment in Athletics Pay Off?

AC 547 Data Analytics for Accounting · Final Project (Track A: Analyze) · University of Alabama

Team: Morgan Beckler, Harrison Delashmit, Robert Philyaw II, Luis Ramos, Evan West

## The question

Does spending more on athletics bring a university more applicants? The reason it might is the
**Flutie effect**: money buys winning teams, and a big season puts the school on national TV in front
of high-school students. We test both links:

```
Athletic spending  ──►  Big seasons  ──►  Applications
```

**Answer in one line:** at 53 public power-conference schools, spending buys big seasons, but neither
the spending nor the big seasons measurably brings in more applicants.

## How to run it

You need Python 3.9 or newer.

```bash
pip install -r requirements.txt     # pandas, numpy, scipy, matplotlib, pytest
python run_analysis.py              # rebuilds every table and chart (about 5 seconds)
pytest                              # runs the 27 checks in tests/
```

`run_analysis.py` prints a plain-English summary of every headline number and saves it to
`output/results_summary.md`.

## Data

| File | What it is |
|---|---|
| `data/raw/Power_Conference_Athletic_Expenses_2011-2025_Expense_Data.csv` | Our merged file: athletic expenses by category from the Knight-Newhouse College Athletics Database (FY2011–FY2025) and admissions from IPEDS (applications, admits, first-year enrollment, fall 2011–2024) for 53 public SEC, Big Ten, ACC and Big 12 schools. 795 school-years. |
| `data/big_seasons.csv` | Every "big season" we use, with a source link on each row. Football: played in the BCS title game (2008–2013 seasons) or reached the College Football Playoff semifinals (2014–2024). Men's basketball: reached the Final Four (2009–2025). |

We use **expenses**, not revenue. Athletic revenue includes money the university itself puts in
(institutional support and student fees), so it would partly measure the university, not the
athletic department.

## What each file does

| Step | File | What it does |
|---|---|---|
| 1 | `src/clean_data.py` | Converts text like `"$1,234"`, `"($175,000)"` and `"45.6%"` to numbers, treats `"-"` as missing, and checks the file against itself (categories add up to total spending to the dollar; football %, admit rate and yield match our recalculation). |
| 2 | `src/build_panel.py` | Builds one row per school per admissions cycle and lines up the budget and big seasons each class could actually see (the timing rule below). |
| 3 | `src/summary_stats.py` | Summary statistics (N, mean, median, SD, min, max), trends, correlation matrices, and comparisons across schools. |
| 4 | `src/regression.py` | The fixed-effects regressions, written with numpy so the math is visible, plus formatted regression tables. |
| 5 | `src/event_study.py` | Where big seasons came from (football budget rank), application growth around each big season, and the biggest one-year jumps. |
| 6 | `src/charts.py` | The presentation charts. |
| | `src/config.py` | File paths, column names, school-name fixes and chart colors in one place. |
| | `run_analysis.py` | Runs steps 1–6 in order and saves everything to `output/`. |

## Method in plain English

**1. The timing rule.** Students entering in fall T apply from about September of T−1 to January of T.
So for the fall T class we use the budget of fiscal year T (July T−1 to June T), the football season
played in fall T−1, and the Final Four of spring T−1. The raw file pairs each fall's admissions with the
*next* fiscal year's budget, which was spent after those students had already applied, so we re-pair it.

**2. Compare each school with itself, and with every other school that same year.** The regression is

```
ln(Applications) = school effect + year effect + b × ln(Athletic budget) + error
```

- The **school effect** absorbs everything permanent about a school (size, location, reputation).
- The **year effect** absorbs everything that hit every school at once (the Common App, test-optional
  admissions in 2021, COVID).
- **b** is what is left: a 10% bigger budget goes with (1.1^b − 1) × 100 % more applications.
- Standard errors are clustered by school, so the confidence ranges account for each school's years
  being related to each other.

**3. Placebo tests.** A budget set, or a season played, *after* a class enrolled cannot have caused that
class's applications. If it "predicts" them anyway, something other than spending is driving the link.

**4. Event study.** For each big season we compare the school's application growth with the average of
all other schools that cycle ("abnormal growth", the same idea as an abnormal stock return).

## Main results

Full numbers: [`output/results_summary.md`](output/results_summary.md) and
[`output/tables/regression_tables.md`](output/tables/regression_tables.md).

1. Athletic spending rose 2.5× (FY2011–FY2025) and applications 2.4× (fall 2011–2024), almost everywhere,
   while first-year enrollment rose only 34%.
2. Within schools, a 10% bigger budget goes with +1.8% applications (95% range −0.7% to +4.5%), not
   statistically different from zero. The budget from the year **after** a class enrolled "predicts" its
   applications just as well (+2.2%), so money seems to follow growing universities, not the reverse.
3. Football spending shows nothing (−0.2% per 10% more), and no spending category stands out.
4. Money does buy big seasons: 38 of 44 big football seasons (2010–2023) came from the top quarter of
   football budgets.
5. Big seasons do not measurably raise applications: +1.6% in the first cycle after a big football
   season (−3.8% to +7.3%) and +1.2% after a Final Four (−4.6% to +7.5%). We can rule out a large Flutie
   effect, not a small one.
6. Alabama: 10 big seasons and 5 national titles, yet 6th of 15 SEC schools in application growth.

## Tests (`pytest`)

| File | Checks |
|---|---|
| `tests/test_clean_data.py` | Number conversion, file shape, validation checks, missing football spending, reporting-break flags |
| `tests/test_build_panel.py` | Budget timing against the raw file, big-season flags for Alabama and Kentucky, growth across data gaps, sample size |
| `tests/test_regression.py` | The regression recovers a known answer on simulated data, matches a second method (Frisch–Waugh–Lovell) on the real data, and the headline numbers on the slides |
| `tests/test_event_study.py` | Big seasons by budget quartile, abnormal growth math, Alabama's title cycles, biggest jumps |

## Limitations

- Public schools only (Knight-Newhouse), so Notre Dame, USC, Duke and Boston College are missing, and
  published effects are larger at private schools.
- Applications are a noisy measure of interest: students apply to more schools than they used to.
- Few big seasons (44 football, 38 Final Fours), concentrated at a few schools.
- Success is all-or-nothing; win percentage or final ranking would be the next step.
- Correlation, not causation, even with fixed effects and placebo checks.
- Penn State (fall 2019 on) and Arizona State are left out of the admissions analysis because IPEDS
  changed which campuses they report.

## Sources

- Knight-Newhouse College Athletics Database (expenses) and IPEDS (admissions): the group's merged file
- [College Football Playoff: BCS all-time results](https://collegefootballplayoff.com/sports/2021/9/7/bcs-history)
- [Sports Illustrated: College Football Playoff history](https://www.si.com/college-football/college-football-playoff-history-full-list-of-champions-brackets-appearances)
- [NBC: History of college football championship games](https://www.nbcnewyork.com/news/sports/ncaaf/history-of-college-football-championship-games/5002701/) (2024–25 semifinalists)
- [Saturday Down South: Final Four appearances by year](https://www.saturdaydownsouth.com/college-basketball/march-madness/final-four/appearances)
- Pope, D. G., & Pope, J. C. (2009). The impact of college sports success on the quantity and quality of
  student applications. *Southern Economic Journal, 75*(3), 750–780.

## AI assistance

Parts of this code and documentation were drafted with help from Claude (Anthropic) and were reviewed,
run and tested by the team. *(Edit this note to match your course's AI policy.)*
