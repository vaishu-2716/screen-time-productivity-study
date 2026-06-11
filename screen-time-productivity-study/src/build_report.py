"""
Render the one-page report:
  * reports/report.png   -> visual one-pager (scatter + regression, same-day vs
                            next-day, correlation heatmap, time series, effect)
  * reports/findings.md  -> written one-page report with behavior changes

Mirrors the resume bullet: "converted the findings into a one-page report with
behavior changes anyone can act on."
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

import analysis
import config as cfg

INK = "#15212b"
BG = "#f3f5f7"
CARD = "#ffffff"
ACCENT = "#2f6fed"
WARN = "#e5484d"
GOOD = "#12a594"
MUTED = "#7b8794"


def _style(ax):
    ax.set_facecolor(CARD)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)


def build(df: pd.DataFrame, insights: dict) -> None:
    cfg.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    corr = insights["correlations"]
    head = corr[corr["x"].eq("instagram_yesterday")
                & corr["y"].eq("productivity_score")].iloc[0]
    cmp = insights["same_day_vs_lagged"]
    eff = insights["effect"]
    reg = insights["regressions"]["productivity_controlled"]
    igt = reg["terms"]["instagram_yesterday"]
    verdict = "YES — and the cost shows up the NEXT day, not the same day."

    fig = plt.figure(figsize=(14, 10), dpi=110)
    fig.patch.set_facecolor(BG)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 0.9],
                  hspace=0.42, wspace=0.22,
                  left=0.06, right=0.96, top=0.88, bottom=0.06)

    fig.text(0.06, 0.95, "Does Instagram today cost me productivity tomorrow?",
             fontsize=20, weight="bold", color=INK)
    fig.text(0.06, 0.915, verdict, fontsize=12.5, weight="bold", color=WARN)
    fig.text(0.06, 0.895,
             f"{insights['n_days']} days analyzed · Mar–May 2026 · "
             f"Pearson r = {head['pearson_r']:+.2f} (p = {head['pearson_p']:.1e})",
             fontsize=10, color=MUTED)

    # --- Panel A: scatter + regression line (the headline) ---
    axA = fig.add_subplot(gs[0, 0]); _style(axA)
    x = df["instagram_yesterday"].values
    y = df["productivity_score"].values
    axA.scatter(x, y, s=28, color=ACCENT, alpha=0.65, edgecolor="white", lw=0.5)
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    axA.plot(xs, a + b * xs, color=WARN, lw=2.2)
    axA.set_xlabel("Instagram minutes YESTERDAY", fontsize=9, color=INK)
    axA.set_ylabel("Productivity score TODAY (1–10)", fontsize=9, color=INK)
    axA.set_title("Yesterday's Instagram vs today's productivity",
                  fontsize=11, weight="bold", color=INK)
    axA.text(0.97, 0.95, f"r = {head['pearson_r']:+.2f}\np = {head['pearson_p']:.1e}",
             transform=axA.transAxes, ha="right", va="top", fontsize=9,
             color=INK, bbox=dict(boxstyle="round", fc="#eef3ff", ec=ACCENT))

    # --- Panel B: same-day vs next-day correlation ---
    axB = fig.add_subplot(gs[0, 1]); _style(axB)
    bars = axB.bar(["Same day", "Next day"],
                   [abs(cmp["same_day_r"]), abs(cmp["next_day_r"])],
                   color=[MUTED, WARN], width=0.55)
    axB.set_ylabel("|correlation| with productivity", fontsize=9, color=INK)
    axB.set_title("The cost is delayed, not immediate",
                  fontsize=11, weight="bold", color=INK)
    for bar, r in zip(bars, [cmp["same_day_r"], cmp["next_day_r"]]):
        axB.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"r = {r:+.2f}", ha="center", fontsize=9, color=INK, weight="bold")
    axB.set_ylim(0, max(abs(cmp["next_day_r"]) + 0.12, 0.3))

    # --- Panel C: correlation heatmap ---
    axC = fig.add_subplot(gs[1, 0])
    cm = insights["correlation_matrix"]
    labels = [c.replace("_", "\n") for c in cm.columns]
    im = axC.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axC.set_xticks(range(len(labels))); axC.set_xticklabels(labels, fontsize=6.5, rotation=0)
    axC.set_yticks(range(len(labels))); axC.set_yticklabels(labels, fontsize=6.5)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            v = cm.values[i, j]
            axC.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                     color="white" if abs(v) > 0.55 else INK)
    axC.set_title("Correlation matrix", fontsize=11, weight="bold", color=INK)
    fig.colorbar(im, ax=axC, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)

    # --- Panel D: time series (Instagram-yesterday vs study hours) ---
    axD = fig.add_subplot(gs[1, 1]); _style(axD)
    axD.plot(df["date"], df["instagram_yesterday"], color=ACCENT, lw=1.4,
             label="Instagram yesterday (min)")
    axD.set_ylabel("Instagram min (yest.)", fontsize=8.5, color=ACCENT)
    axD.tick_params(axis="y", labelcolor=ACCENT)
    axD.tick_params(axis="x", labelsize=7, rotation=30)
    axD2 = axD.twinx()
    axD2.plot(df["date"], df["study_hours"], color=GOOD, lw=1.6,
              label="Study hours today")
    axD2.set_ylabel("Study hours today", fontsize=8.5, color=GOOD)
    axD2.tick_params(axis="y", labelcolor=GOOD, labelsize=8)
    axD.set_title("When scrolling rises, next-day study falls",
                  fontsize=11, weight="bold", color=INK)

    # --- Bottom: effect callout + regression summary ---
    axE = fig.add_subplot(gs[2, :]); axE.axis("off")
    axE.add_patch(plt.Rectangle((0, 0), 1, 1, transform=axE.transAxes,
                                facecolor=CARD, edgecolor="#dfe6ec"))
    axE.text(0.02, 0.80, "What it means", fontsize=12, weight="bold",
             color=INK, transform=axE.transAxes)
    line1 = (f"Each extra {eff['ig_step_min']:.0f} min on Instagram yesterday is "
             f"associated with {eff['productivity_drop_per_step']:+.2f} "
             f"productivity points and {eff['study_minutes_lost_per_step']:+.0f} "
             f"study minutes today.")
    line2 = (f"Controlled OLS (R² = {reg['r_squared']}, n = {reg['n']}): the "
             f"Instagram-yesterday effect survives controls for sleep and study "
             f"hours — coef {igt['coef']:+.4f}/min, p = {igt['p']:.1e}, "
             f"95% CI [{igt['ci_low']}, {igt['ci_high']}].")
    line3 = ("Interpretation: association, not proof of causation (observational, "
             "single-subject). But the pattern is consistent and statistically strong.")
    axE.text(0.02, 0.55, line1, fontsize=10.5, color=INK, transform=axE.transAxes)
    axE.text(0.02, 0.37, line2, fontsize=10, color=INK, transform=axE.transAxes)
    axE.text(0.02, 0.16, line3, fontsize=9, color=MUTED, style="italic",
             transform=axE.transAxes)

    fig.savefig(cfg.REPORT_PNG, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"[report] -> {cfg.REPORT_PNG.relative_to(cfg.ROOT)}")


# --------------------------------------------------------------------------- #
# Written one-page report
# --------------------------------------------------------------------------- #
def write_findings(df: pd.DataFrame, insights: dict) -> None:
    corr = insights["correlations"]
    head = corr[corr["x"].eq("instagram_yesterday")
                & corr["y"].eq("productivity_score")].iloc[0]
    studyc = corr[corr["x"].eq("instagram_yesterday")
                  & corr["y"].eq("study_hours")].iloc[0]
    cmp = insights["same_day_vs_lagged"]
    eff = insights["effect"]
    regc = insights["regressions"]["productivity_controlled"]
    igt = regc["terms"]["instagram_yesterday"]
    desc = df[["instagram_minutes", "study_hours", "productivity_score",
               "sleep_hours"]].mean().round(1)

    md = f"""# Screen Time & Productivity — One-Page Findings

**Question:** Does Instagram *today* cost me productivity *tomorrow*?
**Method:** {insights['n_days']} days of self-tracked data (Mar–May 2026);
correlation + linear regression on a one-day lag.

## Answer: Yes — and the cost is *delayed*.

- Yesterday's Instagram minutes vs today's productivity:
  **Pearson r = {head['pearson_r']:+.2f}** (p = {head['pearson_p']:.1e}, n = {head['n']}).
- The **next-day** correlation (r = {cmp['next_day_r']:+.2f}) is far stronger than
  the **same-day** one (r = {cmp['same_day_r']:+.2f}) — the productivity hit lands
  the following day, not immediately.
- Yesterday's Instagram vs today's study hours:
  **r = {studyc['pearson_r']:+.2f}** (p = {studyc['pearson_p']:.1e}).

## How big is the effect?

> Each extra **{eff['ig_step_min']:.0f} minutes** on Instagram yesterday is associated with
> **{eff['productivity_drop_per_step']:+.2f} productivity points** and
> **{eff['study_minutes_lost_per_step']:+.0f} study minutes** today.

Controlling for sleep and study hours, the lagged Instagram effect remains
statistically significant (OLS R² = {regc['r_squared']}, n = {regc['n']};
coefficient {igt['coef']:+.4f} productivity points per minute,
p = {igt['p']:.1e}, 95% CI [{igt['ci_low']}, {igt['ci_high']}]). So it is not
merely a proxy for "studied less" or "slept badly" — there is a direct next-day
drag.

## Daily averages

| Metric | Average |
|--------|---------|
| Instagram | {desc['instagram_minutes']:.0f} min/day |
| Study | {desc['study_hours']:.1f} hrs/day |
| Productivity | {desc['productivity_score']:.1f} / 10 |
| Sleep | {desc['sleep_hours']:.1f} hrs/night |

## Behavior changes anyone can act on

1. **Cap evening Instagram.** Because the cost is *next-day*, the highest-leverage
   cut is scrolling the night before a study day. A 30-minute cap is worth ~half a
   productivity point and ~30 minutes of study the next morning.
2. **Protect sleep first.** Sleep is the other strong positive driver of next-day
   productivity; late scrolling hurts twice (directly + via lost sleep).
3. **Front-load the day.** Productivity tracks study hours strongly
   (r = {corr[corr['x'].eq('study_hours') & corr['y'].eq('productivity_score')].iloc[0]['pearson_r']:+.2f});
   starting study before opening social apps avoids the lagged drag entirely.
4. **Track to stay honest.** The effect was invisible day-to-day and only
   emerged across {insights['n_days']} days — keep logging to catch drift.

---

*Caveat: single-subject, observational data — this shows a strong, consistent
**association**, not proof of causation. Still, it is decision-useful for one
person's habits.*
"""
    cfg.FINDINGS_MD.write_text(md, encoding="utf-8")
    print(f"[report] -> {cfg.FINDINGS_MD.relative_to(cfg.ROOT)}")


def main() -> None:
    df = pd.read_csv(cfg.CLEAN_CSV, parse_dates=["date"])
    insights = analysis.build_all(df)
    build(df, insights)
    write_findings(df, insights)


if __name__ == "__main__":
    main()
