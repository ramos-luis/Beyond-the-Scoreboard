"""
AC 547 Final Project (Track A): Beyond the Scoreboard: Does University Investment in Athletics Pay Off?

One command rebuilds every table and chart in the presentation:

    python run_analysis.py

Steps (each one lives in its own file in src/):
    1. clean_data.py     load the raw file, convert text to numbers, run validation checks
    2. build_panel.py    line up each admissions cycle with the budget and big seasons applicants could see
    3. summary_stats.py  descriptive statistics, trends, correlations, cross-school comparisons
    4. regression.py     fixed-effects regressions (spending -> applications, big seasons -> applications)
    5. event_study.py    where big seasons came from, abnormal growth around each one, biggest jumps
    6. charts.py         the presentation charts

Results go to output/tables (CSV + markdown), output/charts (PNG) and output/results_summary.md.
"""

import numpy as np
import pandas as pd

from src import build_panel, charts, clean_data, config, event_study, regression, summary_stats


def main():
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    config.CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Clean and validate -----------------------------------------------------------------------
    df = clean_data.load_clean()
    checks = clean_data.validate(df)            # stops the run if any check fails
    spend, adm = clean_data.split_tables(df)

    # 2. Analysis dataset -------------------------------------------------------------------------
    events = build_panel.load_big_seasons()
    panel = build_panel.build_panel(spend, adm, events)
    pa = build_panel.analysis_sample(panel)     # drops IPEDS reporting-break years

    # Same 51 schools every year, for trends (Penn State and Arizona State have reporting breaks)
    consistent = ~adm.school.isin(config.REPORTING_BREAKS)
    adm51 = adm[consistent]
    spend51 = spend[~spend.school.isin(config.REPORTING_BREAKS)]

    # 3. Descriptive statistics ---------------------------------------------------------------------
    var_summary = summary_stats.variable_summary(pa)
    start_end = summary_stats.start_vs_end(spend, adm51)          # spending: all 53 schools
    trend_spend, trend_apps = summary_stats.trends(spend51, adm51)
    growth = summary_stats.school_growth(spend, adm[~adm.break_flag])
    corr_raw = summary_stats.correlation_matrix(pa, within=False)
    corr_within = summary_stats.correlation_matrix(pa, within=True)
    cross = summary_stats.cross_section(pa)
    longdiff = summary_stats.long_difference(growth)

    # 4. Regressions -----------------------------------------------------------------------------
    reg = regression.run_all_models(pa)
    table_budget = regression.regression_table(reg, ["A1", "A2", "A3", "A5", "A6", "A7"])
    table_big = regression.regression_table(reg, ["F1", "F2", "F3", "F4", "F5", "F6"])

    # 5. Event study -------------------------------------------------------------------------------
    fb_sources, by_quartile = event_study.spend_vs_success(spend, events)
    events_abn = event_study.event_table(panel, events)
    ev_summary = event_study.event_summary(events_abn)
    jumps = event_study.biggest_jumps(panel)
    ranks = event_study.football_budget_ranks(spend)
    bama_rank = ranks[ranks.short == "Alabama"][["fy", "football_exp", "fb_rank", "n_ranked"]]

    # Save tables ----------------------------------------------------------------------------------
    T = config.TABLES_DIR
    pd.DataFrame([{"check": k, "result": v} for k, v in checks.items()]).to_csv(T / "validation_checks.csv", index=False)
    panel.to_csv(T / "panel_school_by_cycle.csv", index=False)
    var_summary.to_csv(T / "variable_summary.csv", index=False)
    start_end.to_csv(T / "start_vs_end.csv", index=False)
    trend_spend.to_csv(T / "trend_spending.csv", index=False)
    trend_apps.to_csv(T / "trend_applications.csv", index=False)
    growth.to_csv(T / "school_growth.csv", index=False)
    corr_raw.to_csv(T / "correlations_raw.csv")
    corr_within.to_csv(T / "correlations_within_school.csv")
    cross.to_csv(T / "cross_section_by_year.csv", index=False)
    longdiff.to_csv(T / "long_difference.csv", index=False)
    reg.to_csv(T / "regressions_all_models.csv", index=False)
    table_budget.to_csv(T / "regression_table_budget.csv")
    table_big.to_csv(T / "regression_table_big_seasons.csv")
    note = ("Dependent variable: ln(applications). Standard errors clustered by school in parentheses. "
            "*** p<0.01, ** p<0.05, * p<0.10.")
    (T / "regression_tables.md").write_text(
        regression.to_markdown(table_budget, "Table 1. Athletic budget and applications", note) + "\n" +
        regression.to_markdown(table_big, "Table 2. Big seasons and applications", note), encoding="utf-8")
    fb_sources.to_csv(T / "big_seasons_budget_rank.csv", index=False)
    by_quartile.to_csv(T / "big_seasons_by_budget_quartile.csv", index=False)
    events_abn.to_csv(T / "event_abnormal_growth.csv", index=False)
    ev_summary.to_csv(T / "event_summary.csv", index=False)
    jumps.to_csv(T / "biggest_application_jumps.csv", index=False)
    bama_rank.to_csv(T / "alabama_football_budget_rank.csv", index=False)

    results = dict(checks=checks, df=df, spend=spend, adm=adm, panel=panel, pa=pa, events=events,
                   var_summary=var_summary, start_end=start_end, trend_spend=trend_spend, trend_apps=trend_apps,
                   growth=growth, corr_raw=corr_raw, corr_within=corr_within, cross=cross, longdiff=longdiff,
                   reg=reg, fb_sources=fb_sources, by_quartile=by_quartile, events_abn=events_abn,
                   ev_summary=ev_summary, jumps=jumps, bama_rank=bama_rank)

    # 6. Charts ----------------------------------------------------------------------------------
    charts.draw_all(results, config.CHARTS_DIR)

    summary = results_summary(results)
    (config.ROOT / "output" / "results_summary.md").write_text(summary, encoding="utf-8")
    return results, summary


# ---------------------------------------------------------------------------------------------
# Plain-English summary of the headline numbers (every number on the slides is in here)
# ---------------------------------------------------------------------------------------------
def results_summary(R):
    reg, se, g = R["reg"], R["start_end"].set_index("measure"), R["growth"]

    def row(model, term):
        return reg[(reg.model == model) & (reg.term == term)].iloc[0]

    def budget_line(model, term, label):
        r = row(model, term)
        lo, hi = regression.pct_per_10pct([r.ci_low, r.ci_high])
        return (f"- {label}: {regression.pct_per_10pct(r.coef):+.2f}% per 10% bigger budget "
                f"(95% range {lo:+.2f}% to {hi:+.2f}%, p = {r.p:.3f})")

    def dummy_line(model, term, label, outcome_is_pct=True):
        r = row(model, term)
        if outcome_is_pct:
            lo, hi = regression.pct_from_dummy([r.ci_low, r.ci_high])
            return (f"- {label}: {regression.pct_from_dummy(r.coef):+.1f}% "
                    f"(95% range {lo:+.1f}% to {hi:+.1f}%, p = {r.p:.3f})")
        return f"- {label}: {r.coef:+.1f} points (95% range {r.ci_low:+.1f} to {r.ci_high:+.1f}, p = {r.p:.3f})"

    s11, s25 = se.loc["Athletic spending ($M), FY2011"], se.loc["Athletic spending ($M), FY2025"]
    f11, f25 = se.loc["Football spending ($M), FY2011"], se.loc["Football spending ($M), FY2025"]
    a11, a24 = se.loc["Applications, fall 2011"], se.loc["Applications, fall 2024"]
    e11, e24 = se.loc["First-year enrolled, fall 2011"], se.loc["First-year enrolled, fall 2024"]
    y11, y24 = se.loc["Yield (%), fall 2011"], se.loc["Yield (%), fall 2024"]
    r11, r24 = se.loc["Admit rate (%), fall 2011"], se.loc["Admit rate (%), fall 2024"]
    ap = R["trend_apps"].set_index("fall")
    sp = R["trend_spend"].set_index("fy")

    cs = R["cross"]
    c24 = cs[cs.fall == 2024].iloc[0]
    ld = R["longdiff"].set_index("comparison")
    g51 = g[~g.school.isin(config.REPORTING_BREAKS)]

    q = R["by_quartile"]
    fbs = R["fb_sources"]
    top_q = int(q.loc[q.fb_quartile == 1, "big_seasons"].iat[0])
    underdog = fbs.sort_values("fb_rank", ascending=False).iloc[0]

    ev = R["ev_summary"].set_index(["sport", "window"])
    fb_k0, fb_k1 = ev.loc[("football", "first cycle that saw it")], ev.loc[("football", "cycle after that")]
    bb_k0 = ev.loc[("basketball", "first cycle that saw it")]

    j = R["jumps"]
    flagged = j[j.big_season_just_before]

    sec = g[g.conference == "SEC"].sort_values("apps_multiple_11_24", ascending=False).reset_index(drop=True)
    bama = g[g.short == "Alabama"].iloc[0]
    all_rank = int((g51.apps_multiple_11_24 > bama.apps_multiple_11_24).sum() + 1)
    sec_rank = int(sec.index[sec.short == "Alabama"][0] + 1)
    fb_ev = R["events"][R["events"].sport == "football"]
    bama_big = int(((fb_ev.short == "Alabama") & fb_ev.season.between(2010, 2023)).sum())
    bama_titles = fb_ev[(fb_ev.short == "Alabama") & (fb_ev.result == "champion") & fb_ev.season.between(2010, 2023)]
    bama_no1 = int((R["bama_rank"].fb_rank == 1).sum())
    abn = R["events_abn"]
    bama_abn = abn[(abn.short == "Alabama") & (abn.sport == "football") & (abn.result == "champion")]
    adm_b = R["adm"][R["adm"].short == "Alabama"].set_index("fall")
    tenn = g[g.short == "Tennessee"].iloc[0]

    A1 = row("A1", "ln_total_exp_t")
    lines = [
        "# Results summary (generated by run_analysis.py)",
        "",
        "Every number on the slides comes from this file or the tables in output/tables.",
        "",
        "## Data",
        f"- {R['checks']['rows']} school-years, {R['checks']['schools']} public power-conference schools, "
        f"FY{R['spend'].fy.min()}-FY{R['spend'].fy.max()} spending, fall {R['adm'].fall.min()}-{R['adm'].fall.max()} admissions",
        f"- Validation: categories vs total max gap ${R['checks']['max_gap_categories_vs_total_dollars']:.2f}; "
        f"football % max gap {R['checks']['max_gap_football_pct_points']:.3f} pts; admit rate "
        f"{R['checks']['max_gap_admit_rate_points']:.3f} pts; yield {R['checks']['max_gap_yield_points']:.3f} pts; "
        f"FY minus fall term = {R['checks']['fiscal_year_minus_fall_term']}; "
        f"football spending missing in {R['checks']['football_spending_missing_rows']} rows",
        f"- Regression sample: {int(A1.n)} school-cycles at {int(A1.schools)} schools",
        f"- Big seasons in data/big_seasons.csv: {len(R['events'])} "
        f"({int((R['events'].sport == 'football').sum())} football, {int((R['events'].sport == 'basketball').sum())} Final Four)",
        "",
        "## Trends",
        f"- Total athletic spending (53 schools): ${s11['total']/1000:.2f}B (FY2011) -> ${s25['total']/1000:.2f}B (FY2025), "
        f"{s25['total']/s11['total']:.2f}x",
        f"- Median school: ${s11['median']:.0f}M -> ${s25['median']:.0f}M; median football: ${f11['median']:.0f}M -> ${f25['median']:.0f}M",
        f"- Same 51 schools: spending index {sp.loc[2025, 'spend_index']:.0f} (FY2025), applications "
        f"{a11['total']/1e6:.2f}M -> {a24['total']/1e6:.2f}M ({a24['total']/a11['total']:.2f}x, "
        f"+{(a24['total']/a11['total']-1)*100:.0f}%), first-year enrolled +{(e24['total']/e11['total']-1)*100:.0f}%",
        f"- Median yield {y11['median']:.0f}% -> {y24['median']:.0f}%; median admit rate {r11['median']:.0f}% -> {r24['median']:.0f}%",
        "",
        "## Across schools (between)",
        f"- Fall 2024: correlation ln(budget) vs ln(applications) = {c24.corr_budget_apps:.2f}; "
        f"holding enrollment fixed = {c24.corr_holding_enrollment:.2f} ({int(c24.schools)} schools)",
        f"- Range across fall {int(cs.fall.min())}-{int(cs.fall.max())}: {cs.corr_budget_apps.min():.2f} to {cs.corr_budget_apps.max():.2f}",
        f"- Application growth vs budget growth, % terms: r = {ld.loc['application growth vs budget growth (% terms)', 'r']:.2f} "
        f"(p = {ld.loc['application growth vs budget growth (% terms)', 'p']:.2f}, n = {int(ld.loc['application growth vs budget growth', 'n'])}); "
        f"log terms: r = {ld.loc['application growth vs budget growth', 'r']:.2f}",
        f"- Enrollment growth vs budget growth, % terms: r = {ld.loc['enrollment growth vs budget growth (% terms)', 'r']:.2f} "
        f"(p = {ld.loc['enrollment growth vs budget growth (% terms)', 'p']:.2f}); log terms: "
        f"r = {ld.loc['enrollment growth vs budget growth', 'r']:.2f}",
        "",
        "## Within schools: budget and applications (school + year fixed effects, SEs clustered by school)",
        budget_line("A1", "ln_total_exp_t", "A1 budget the year students applied"),
        budget_line("A2", "ln_total_exp_tm1", "A2 budget the year before"),
        budget_line("A3", "ln_total_exp_tp1", "A3 budget the year AFTER they enrolled (placebo)"),
        budget_line("A6", "ln_total_exp_t", "A6 with school-specific trends"),
        budget_line("A7", "ln_total_exp_t", "A7 without fall 2021-22"),
        budget_line("A5", "ln_football_exp_t", "A5 football budget"),
        budget_line("A5", "ln_nonfootball_exp_t", "A5 non-football budget"),
        f"- A1 within R-squared: {A1.r2_within:.3f}",
        "",
        "## Spending categories (budget the year students applied, one at a time)",
    ]
    for k, label in config.TESTED_CATEGORIES.items():
        lines.append(budget_line(f"C-{k}", f"ln_{k}_t", label))
    lines += [
        "",
        "## Does money buy big seasons? (football, 2010-2023 seasons)",
        f"- {top_q} of {int(q.big_seasons.sum())} big seasons came from the top quarter of football budgets",
    ]
    for r in q.itertuples():
        lines.append(f"- Quartile {r.fb_quartile}: {int(r.big_seasons)} of {int(r.school_seasons)} school-seasons = {r.chance_pct:.1f}%")
    lines += [
        f"- Median football-budget rank of big-season schools: {fbs.fb_rank.median():.0f} of {int(fbs.n_ranked.median())}",
        f"- Lowest-ranked big-season school: {underdog.short} {int(underdog.season)} season (rank {int(underdog.fb_rank)} of {int(underdog.n_ranked)})",
        "",
        "## Do big seasons bring applications? (model F3, football and Final Fours together)",
        dummy_line("F3", "fb_after", "Football, cycle before the season (placebo)"),
        dummy_line("F3", "fb_during", "Football, applying during the season"),
        dummy_line("F3", "fb_before", "Football, 1st cycle after"),
        dummy_line("F3", "fb_before2", "Football, 2nd cycle after"),
        dummy_line("F3", "bb_after", "Final Four, a year before (placebo)"),
        dummy_line("F3", "bb_during", "Final Four, same spring"),
        dummy_line("F3", "bb_before", "Final Four, 1st cycle after"),
        dummy_line("F3", "bb_before2", "Final Four, 2nd cycle after"),
        f"- Robustness, football 1st cycle after: trends {regression.pct_from_dummy(row('F5', 'fb_before').coef):+.1f}%, "
        f"no COVID {regression.pct_from_dummy(row('F6', 'fb_before').coef):+.1f}%, "
        f"no big jumps {regression.pct_from_dummy(row('F7', 'fb_before').coef):+.1f}%, "
        f"with budget {regression.pct_from_dummy(row('F4', 'fb_before').coef):+.1f}%",
        f"- Event counts, football cycles during the season: {int(fb_k0.events)} events, beat peers {int(fb_k0.beat_peers)}, "
        f"trailed {int(fb_k0.trailed_peers)}, mean {fb_k0.mean_pts:+.1f} pts (p = {fb_k0.p_value:.2f})",
        f"- Football, the following cycle: beat {int(fb_k1.beat_peers)}, trailed {int(fb_k1.trailed_peers)}, "
        f"mean {fb_k1.mean_pts:+.1f} pts (p = {fb_k1.p_value:.2f})",
        f"- Final Fours, next cycle: {int(bb_k0.events)} events, beat {int(bb_k0.beat_peers)}, trailed {int(bb_k0.trailed_peers)}, "
        f"mean {bb_k0.mean_pts:+.1f} pts (p = {bb_k0.p_value:.2f})",
        dummy_line("O-big-ln_enrolled", "fb_before", "First-year enrollment, 1st cycle after a big football season"),
        dummy_line("O-big-ln_enrolled", "bb_before", "First-year enrollment, 1st cycle after a Final Four"),
        dummy_line("O-big-yield_rate", "bb_during", "Yield, same spring as a Final Four", outcome_is_pct=False),
        dummy_line("O-big-yield_rate", "bb_after", "Yield, the year before a Final Four (placebo)", outcome_is_pct=False),
        dummy_line("O-big-ln_admits", "bb_during", "Admits, same spring as a Final Four"),
        "",
        "## Biggest one-year jumps",
        f"- {len(j) - len(flagged)} of the {len(j)} largest jumps (+{j.jump_pct.min():.0f}% to +{j.jump_pct.max():.0f}%) "
        f"had no big season right before",
    ]
    for r in flagged.itertuples():
        lines.append(f"- Exception: {r.short} fall {int(r.fall)} (+{r.jump_pct:.0f}%), all-school average that cycle "
                     f"+{r.all_school_avg_pct:.0f}%")
    lines += [
        "",
        "## Alabama",
        f"- {bama_big} big football seasons 2010-2023, titles in the {', '.join(str(s) for s in bama_titles.season)} seasons",
        f"- No. 1 football budget in {bama_no1} of {len(R['bama_rank'])} fiscal years",
        f"- Applications {int(bama.apps_2011):,} (fall 2011) -> {int(bama.apps_2024):,} (fall 2024), "
        f"{bama.apps_multiple_11_24:.1f}x: {sec_rank} of {len(sec)} in the SEC, {all_rank} of {len(g51)} overall",
        f"- Tennessee (no big seasons): {tenn.apps_multiple_11_24:.1f}x",
        "- Abnormal growth in the cycle during each title season: " + ", ".join(
            f"{int(r.season)} season {r.abn_k0:+.0f} pts" for r in bama_abn.itertuples()),
        f"- Yield {adm_b.loc[2011, 'yield_rate']:.0f}% -> {adm_b.loc[2024, 'yield_rate']:.0f}%; admit rate "
        f"{adm_b.loc[2011, 'admit_rate']:.0f}% -> {adm_b.loc[2024, 'admit_rate']:.0f}%; first-year class "
        f"+{(adm_b.loc[2024, 'enrolled'] / adm_b.loc[2011, 'enrolled'] - 1) * 100:.0f}%",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    _, text = main()
    print(text)
    print("Tables: output/tables/   Charts: output/charts/")
