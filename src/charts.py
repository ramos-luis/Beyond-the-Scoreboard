"""
Step 6: the charts used in the presentation.

Every chart is drawn from the tables made in the earlier steps, so re-running the analysis redraws
every chart with the same numbers that are on the slides.

Two versions of each chart are saved:
  output/charts/                 with a short label on top and the source underneath (for reading on GitHub)
  output/charts/slide_versions/  the bare chart sized for its spot on the slide (the slide holds the label)

Style (same on every chart): one accent color (crimson) on the thing the slide is about, gray for
everything else, values labeled directly instead of making people read an axis, thin hairlines.
"""

import logging
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402
from matplotlib import font_manager        # noqa: E402

from src import config                     # noqa: E402
from src.regression import pct_from_dummy, pct_per_10pct   # noqa: E402

# ---------------------------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------------------------
BG = "#FAFAFA"            # same as the slide background
INK = "#1A1A1A"           # main text
INK2 = "#595959"          # secondary text
GRID = "#E3E3E3"          # faint gridlines
AXIS = "#BFBFBF"          # axis lines, leader lines
GRAY = "#BFBFBF"          # context bars and dots
GRAY_DARK = "#8C8C8C"     # context lines and placebo marks
ACCENT = "#9E1B32"        # crimson: the thing each chart is about
BLUE = "#2C7BB6"          # second series, only where two series must be told apart

# Without Inter, matplotlib notes that the fallback font has no semibold weight and uses bold. Harmless, so hide it.
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

_installed = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Inter", "Arial", "Helvetica", "DejaVu Sans"] if f in _installed), "DejaVu Sans")
plt.rcParams.update({
    "font.family": FONT, "font.size": 14, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 1,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "axes.facecolor": BG, "figure.facecolor": BG,
})

SOURCE = ("Source: Knight-Newhouse College Athletics Database (expenses); IPEDS (admissions); "
          "CFP and NCAA records (big seasons). Analysis: AC 547 group.")
DPI = 200

# Sizes (inches) of the chart spots on the 13.33 x 7.5 in slides
FULL = (12.13, 4.45)      # chart across the whole slide
SPLIT = (7.75, 4.45)      # chart on the left, commentary on the right
FULL_SHORT = (12.13, 3.95)  # full width, with one line of text under it on the slide


class Canvas:
    """A figure whose plot area is exactly the slide spot; the labeled version adds a top label and a
    source line around it. Axes are placed in inches measured inside the plot area."""

    def __init__(self, size, labeled, label=""):
        self.w, self.h = size
        label_lines = textwrap.wrap(label, width=int(self.w * 8.2)) if labeled else []
        source_lines = textwrap.wrap(SOURCE, width=int(self.w * 13)) if labeled else []
        self.top = 0.3 + 0.27 * len(label_lines) if labeled else 0.0
        self.bottom = 0.15 + 0.19 * len(source_lines) if labeled else 0.0
        self.H = self.h + self.top + self.bottom
        self.fig = plt.figure(figsize=(self.w, self.H), dpi=DPI)
        if labeled:
            self.fig.text(0.02 / self.w, 1 - 0.15 / self.H, "\n".join(label_lines), fontsize=15, color=INK,
                          weight="semibold", va="top", linespacing=1.3)
            self.fig.text(0.02 / self.w, 0.1 / self.H, "\n".join(source_lines), fontsize=10, color=INK2,
                          va="bottom", linespacing=1.35)

    def axes(self, left, bottom, width, height, spines=("left", "bottom")):
        ax = self.fig.add_axes((left / self.w, (self.bottom + bottom) / self.H, width / self.w, height / self.H))
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(side in spines)
        return ax

    def save(self, path):
        self.fig.savefig(path, dpi=DPI, facecolor=BG)
        plt.close(self.fig)
        return path


def signed(value, digits=1):
    """+1.6 / −0.2 with a real minus sign (matches the axis labels)."""
    if round(value, digits) == 0:
        return f"{0:.{digits}f}"
    return f"{value:+.{digits}f}".replace("-", "\u2212")


def _label_value(ax, x, y, text, dx=10, dy=0, **kw):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", va="center",
                fontsize=kw.pop("fontsize", 14), color=kw.pop("color", INK), annotation_clip=False, **kw)


def _dot_whisker(ax, labels, est, lo, hi, colors):
    """Horizontal dot (estimate) with a line (95% range) per row, value written at the right end."""
    ypos = np.arange(len(labels))[::-1]
    for yv, e, l, h, c in zip(ypos, est, lo, hi, colors):
        ax.plot([l, h], [yv, yv], color=c, lw=3, solid_capstyle="round", zorder=2)
        ax.scatter([e], [yv], s=130, color=c, edgecolor=BG, linewidth=2, zorder=3)
        _label_value(ax, h, yv, f"{signed(e)}%", dx=10)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=14, color=INK)
    ax.axvline(0, color=INK2, lw=1.2, zorder=1)
    ax.xaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{signed(v, 0)}%" if v else "0"))


# ---------------------------------------------------------------------------------------------
# The charts
# ---------------------------------------------------------------------------------------------
def chart_trend(sp, ap, path, labeled):
    """Index (2011 = 100) of total athletic spending, applications and first-year enrollment."""
    cv = Canvas(FULL, labeled, "Totals for the same 51 schools, index 2011 = 100")
    ax = cv.axes(0.55, 0.45, 8.6, 3.85, spines=("bottom",))
    spend = sp.set_index("fy")["spend_index"]
    apps = ap.set_index("fall")["apps_index"]
    enr = ap.set_index("fall")["enrolled_index"]
    series = [("Athletic spending", spend, ACCENT), ("Applications", apps, BLUE),
              ("New freshmen", enr, GRAY_DARK)]
    label_x = 2025.75
    for name, s, color in series:
        ax.plot(s.index, s.values, color=color, lw=3, solid_capstyle="round", zorder=3)
        ax.scatter([s.index[-1]], [s.values[-1]], s=70, color=color, edgecolor=BG, linewidth=2, zorder=4)
        ax.plot([s.index[-1] + 0.2, label_x - 0.1], [s.values[-1]] * 2, color=AXIS, lw=1, zorder=1)
        ax.annotate(f"{s.values[-1]:.0f}  {name}", (label_x, s.values[-1]), va="center", fontsize=14,
                    color=INK, annotation_clip=False)
    ax.set_xlim(2010.6, 2025.4)
    ax.set_ylim(75, 275)
    ax.set_yticks([100, 150, 200, 250])
    ax.yaxis.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_xticks(range(2011, 2026, 2))
    ax.tick_params(axis="y", length=0, pad=8)
    # Callouts for the two breaks in the lines
    ax.annotate("COVID budget cuts", (2021, spend.loc[2021]), xytext=(2020.55, spend.loc[2021] - 9),
                fontsize=12, color=ACCENT, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=1, shrinkA=2, shrinkB=5))
    ax.annotate("First test-optional cycle", (2021, apps.loc[2021]), xytext=(2020.7, apps.loc[2021] + 16),
                fontsize=12, color=BLUE, ha="right", va="bottom",
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=1, shrinkA=2, shrinkB=5))
    return cv.save(path)


def chart_scatter(growth, path, labeled):
    """Each school's application growth vs its athletic budget growth (2011-13 avg to 2022-24 avg)."""
    g = growth[~growth.school.isin(config.REPORTING_BREAKS)].dropna(subset=["spend_growth_pct", "apps_growth_pct"])
    x, y = g["spend_growth_pct"].to_numpy(), g["apps_growth_pct"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    cv = Canvas(SPLIT, labeled, "Growth by school, 2011–13 average to 2022–24 average, % (51 schools)")
    ax = cv.axes(1.0, 0.85, 6.45, 3.45)
    ax.scatter(x, y, s=75, color=GRAY, edgecolor=BG, linewidth=1.5, zorder=2)
    xs = np.linspace(x.min() - 5, x.max() + 5, 50)
    ax.plot(xs, intercept + slope * xs, color=GRAY_DARK, lw=1.5, zorder=1)
    offsets = {"Tennessee": (10, 0), "Georgia Tech": (10, 0), "Missouri": (10, 0), "Texas A&M": (10, 0)}
    for row in g[g.short.isin(offsets)].itertuples():
        dx, dy = offsets[row.short]
        ax.annotate(row.short, (row.spend_growth_pct, row.apps_growth_pct), xytext=(dx, dy),
                    textcoords="offset points", fontsize=13, color=INK2, va="center")
    bama = g[g.short == "Alabama"].iloc[0]
    ax.scatter([bama.spend_growth_pct], [bama.apps_growth_pct], s=130, color=ACCENT, edgecolor=BG,
               linewidth=2, zorder=4)
    ax.annotate("Alabama", (bama.spend_growth_pct, bama.apps_growth_pct), xytext=(12, 0),
                textcoords="offset points", fontsize=14, color=ACCENT, weight="semibold", va="center")
    ax.set_xlabel("Athletic budget growth (%)", fontsize=14, labelpad=8)
    ax.set_ylabel("Application growth (%)", fontsize=14, labelpad=8)
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylim(-15, 315)
    ax.set_yticks([0, 100, 200, 300])
    return cv.save(path), float(np.corrcoef(x, y)[0, 1])


def chart_timing(reg, path, labeled):
    """Budget before / during / after the application year vs applications (fixed-effects estimates)."""
    rows = [("A2", "ln_total_exp_tm1", "Budget the year before\nstudents applied"),
            ("A1", "ln_total_exp_t", "Budget the year\nstudents applied"),
            ("A3", "ln_total_exp_tp1", "Budget the year after they\nenrolled (placebo)")]
    d = pd.DataFrame([reg[(reg.model == m) & (reg.term == t)].iloc[0] for m, t, _ in rows])
    cv = Canvas(SPLIT, labeled, "Applications per 10% bigger athletic budget, % (95% range)")
    ax = cv.axes(2.95, 0.6, 4.2, 3.65, spines=("bottom",))
    _dot_whisker(ax, [r[2] for r in rows], pct_per_10pct(d.coef), pct_per_10pct(d.ci_low),
                 pct_per_10pct(d.ci_high), [GRAY_DARK, GRAY_DARK, ACCENT])
    ax.set_xlim(-2, 6)
    ax.set_xticks([-2, 0, 2, 4, 6])
    return cv.save(path)


def chart_categories(reg, path, labeled):
    """Each spending category (budget the year students applied) vs applications."""
    cats = config.TESTED_CATEGORIES
    d = pd.DataFrame([reg[reg.model == f"C-{k}"].iloc[0] for k in cats])
    colors = [ACCENT if k == "facilities" else GRAY_DARK for k in cats]
    cv = Canvas(FULL_SHORT, labeled, "Applications per 10% more spending in each category, % (95% range)")
    ax = cv.axes(3.55, 0.55, 7.6, 3.3, spines=("bottom",))
    _dot_whisker(ax, list(cats.values()), pct_per_10pct(d.coef), pct_per_10pct(d.ci_low),
                 pct_per_10pct(d.ci_high), colors)
    ax.set_xlim(-3, 4)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3, 4])
    return cv.save(path)


def chart_quartiles(by_quartile, path, labeled):
    """Chance of a big football season by where the school's football budget ranked that year."""
    q = by_quartile.copy()
    names = {1: "Top 25%", 2: "Second 25%", 3: "Third 25%", 4: "Bottom 25%"}
    cv = Canvas(SPLIT, labeled, "Chance of a big football season by football budget rank, 2010–2023 seasons")
    ax = cv.axes(0.25, 0.95, 7.3, 3.3, spines=("bottom",))
    x = np.arange(len(q))
    colors = [ACCENT if int(v) == 1 else GRAY for v in q.fb_quartile]
    ax.bar(x, q.chance_pct, width=0.62, color=colors, zorder=2)
    for xi, row in zip(x, q.itertuples()):
        ax.annotate(f"{row.chance_pct:.1f}%", (xi, row.chance_pct), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=16, weight="semibold", color=INK)
        ax.annotate(f"{int(row.big_seasons)} of {int(row.school_seasons)}\nschool-seasons", (xi, 0),
                    xytext=(0, -34), textcoords="offset points", ha="center", va="top", fontsize=12,
                    color=INK2, annotation_clip=False)
    ax.set_xticks(x)
    ax.set_xticklabels([names[int(v)] for v in q.fb_quartile], fontsize=14, color=INK)
    ax.tick_params(axis="x", pad=8)
    ax.set_yticks([])
    ax.set_ylim(0, q.chance_pct.max() * 1.18)
    return cv.save(path)


def chart_events(reg, path, labeled):
    """Applications vs the school's own normal and that year's trend, around big seasons (model F3)."""
    m = reg[reg.model == "F3"].set_index("term")
    panels = [("Football: BCS title game or CFP semifinal", ["fb_after", "fb_during", "fb_before", "fb_before2"],
               ["Cycle\nbefore\n(placebo)", "During\nthe season", "1st cycle\nafter", "2nd cycle\nafter"]),
              ("Men's basketball: Final Four", ["bb_after", "bb_during", "bb_before", "bb_before2"],
               ["Year\nbefore\n(placebo)", "Same\nspring", "1st cycle\nafter", "2nd cycle\nafter"])]
    cv = Canvas(FULL_SHORT, labeled, "Applications vs the school's normal and that year's trend, % (95% range)")
    for i, (title, terms, ticks) in enumerate(panels):
        ax = cv.axes(0.75 + i * 6.15, 0.95, 5.1, 2.5, spines=())
        est, lo, hi = (pct_from_dummy(m.loc[terms, c]) for c in ("coef", "ci_low", "ci_high"))
        xs = np.arange(len(terms))
        for xi, e, l, h in zip(xs, est, lo, hi):
            c = GRAY_DARK if xi == 0 else ACCENT
            ax.plot([xi, xi], [l, h], color=c, lw=3, solid_capstyle="round", zorder=2)
            ax.scatter([xi], [e], s=130, color=c, edgecolor=BG, linewidth=2, zorder=3)
            nudge = (10 if e >= 0 else -10) if abs(e) < 1.2 else 0
            _label_value(ax, xi, e, f"{signed(e)}%", dx=12, dy=nudge, fontsize=13)
        ax.axhline(0, color=INK2, lw=1.2, zorder=1)
        ax.set_xticks(xs)
        ax.set_xticklabels(ticks, fontsize=13, color=INK)
        ax.set_ylim(-10, 10)
        ax.set_yticks([-10, -5, 0, 5, 10])
        ax.set_yticklabels(["−10%", "−5%", "0", "+5%", "+10%"], fontsize=13)
        ax.yaxis.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.5, len(terms) - 0.35)
        ax.text(-0.5, 11.2, title, fontsize=15, color=INK, weight="semibold", ha="left", va="bottom")
    return cv.save(path)


def chart_jumps(jumps, path, labeled):
    """The 12 largest one-year application jumps; crimson = a big season came right before."""
    j = jumps.reset_index(drop=True)
    cv = Canvas(SPLIT, labeled, "Largest one-year jumps in applications, fall 2012–2024 (tick = all-school average)")
    ax = cv.axes(2.55, 0.1, 4.6, 4.25, spines=())
    ypos = np.arange(len(j))[::-1]
    for yv, row in zip(ypos, j.itertuples()):
        c = ACCENT if row.big_season_just_before else GRAY
        ax.barh(yv, row.jump_pct, height=0.62, color=c, zorder=2)
        ax.plot([row.all_school_avg_pct] * 2, [yv - 0.4, yv + 0.4], color=INK, lw=2, zorder=3)
        _label_value(ax, row.jump_pct, yv, f"+{row.jump_pct:.0f}%", dx=8, fontsize=13)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{r.short}, {int(r.fall)}" for r in j.itertuples()], fontsize=13, color=INK)
    ax.set_xticks([])
    ax.set_xlim(0, j.jump_pct.max() * 1.15)
    ax.set_ylim(-0.6, len(j) - 0.4)
    return cv.save(path)


def chart_sec(growth, events, path, labeled):
    """SEC schools: applications fall 2024 / fall 2011, with each school's count of big seasons."""
    sec = growth[growth.conference == "SEC"].sort_values("apps_multiple_11_24").reset_index(drop=True)
    fb = events[(events.sport == "football") & events.season.between(2010, 2023)]
    sec["big"] = sec.school.map(fb.groupby("school").size()).fillna(0).astype(int)
    cv = Canvas(SPLIT, labeled, "SEC applications, fall 2024 ÷ fall 2011, and big football seasons 2010–2023")
    ax = cv.axes(1.95, 0.05, 4.45, 3.95, spines=())
    ypos = np.arange(len(sec))
    for yv, row in zip(ypos, sec.itertuples()):
        bama = row.short == "Alabama"
        ax.barh(yv, row.apps_multiple_11_24, height=0.62, color=ACCENT if bama else GRAY, zorder=2)
        _label_value(ax, row.apps_multiple_11_24, yv, f"{row.apps_multiple_11_24:.1f}×", dx=8, fontsize=13,
                     weight="semibold" if bama else "normal")
        ax.annotate(str(row.big) if row.big else "–", (1.12, yv), xycoords=("axes fraction", "data"),
                    ha="center", va="center", fontsize=13, color=INK if row.big else GRAY_DARK,
                    weight="semibold" if bama else "normal", annotation_clip=False)
    ax.annotate("Big\nseasons", (1.12, len(sec) - 0.35), xycoords=("axes fraction", "data"), ha="center",
                va="bottom", fontsize=12, color=INK2, annotation_clip=False)
    ax.set_yticks(ypos)
    ax.set_yticklabels(sec.short, fontsize=13, color=INK)
    for lab in ax.get_yticklabels():
        if lab.get_text() == "Alabama":
            lab.set_color(ACCENT)
            lab.set_weight("semibold")
    ax.set_xticks([])
    ax.set_xlim(0, sec.apps_multiple_11_24.max() * 1.12)
    ax.set_ylim(-0.6, len(sec) - 0.4)
    return cv.save(path)


def draw_all(results, out_dir):
    """Draw every chart twice (labeled and slide version). Returns the labeled file paths."""
    out_dir = Path(out_dir)
    slide_dir = out_dir / "slide_versions"
    slide_dir.mkdir(parents=True, exist_ok=True)
    R = results
    jobs = [
        ("01_trend_index.png", lambda p, lab: chart_trend(R["trend_spend"], R["trend_apps"], p, lab)),
        ("02_budget_vs_application_growth.png", lambda p, lab: chart_scatter(R["growth"], p, lab)[0]),
        ("03_timing_test.png", lambda p, lab: chart_timing(R["reg"], p, lab)),
        ("04_spending_categories.png", lambda p, lab: chart_categories(R["reg"], p, lab)),
        ("05_big_seasons_by_budget.png", lambda p, lab: chart_quartiles(R["by_quartile"], p, lab)),
        ("06_big_seasons_vs_applications.png", lambda p, lab: chart_events(R["reg"], p, lab)),
        ("07_biggest_application_jumps.png", lambda p, lab: chart_jumps(R["jumps"], p, lab)),
        ("08_sec_alabama.png", lambda p, lab: chart_sec(R["growth"], R["events"], p, lab)),
    ]
    paths = []
    for name, draw in jobs:
        paths.append(draw(out_dir / name, True))
        draw(slide_dir / name, False)
    return paths
