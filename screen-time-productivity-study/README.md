# Screen Time & Productivity Correlation Study

> I treated my own life as a dataset: **74 days** of screen time vs daily study
> hours, and used correlation + regression to answer one question —
> **does Instagram *today* cost me productivity *tomorrow*?**
>
> **Answer: yes — and the cost shows up the *next* day, not the same day.**

**Tech stack:** Python · Correlation Analysis · Linear Regression
(pandas · scipy · statsmodels · matplotlib)

![One-page report](reports/report.png)

---

## The finding in one line

Each extra **30 minutes on Instagram yesterday** is associated with
**−0.62 productivity points** and **−32 study minutes** today — a relationship
that stays statistically significant even after controlling for sleep and study
hours.

## Key results

| Result | Value |
|--------|-------|
| Days analyzed (next-day pairs) | **69** (from 74 logged days) |
| Instagram-yesterday → productivity-today | **r = −0.52**, p = 5.1×10⁻⁶ |
| Same-day vs next-day correlation | −0.19 (same day) vs **−0.52 (next day)** |
| Instagram-yesterday → study-hours-today | r = −0.51, p < 0.001 |
| Controlled OLS (sleep + study held constant) | R² = 0.76; lag coef = −0.0093/min, p = 0.005, 95% CI [−0.016, −0.003] |

The headline insight isn't just "screen time is bad" — it's that the productivity
cost is **delayed**: the same-day correlation is weak (−0.19), but the *next-day*
correlation is much stronger (−0.52). That points to a specific, actionable
habit change (cap **evening** scrolling before a study day).

> Data is **synthetic** (generated with a fixed seed and a known causal
> structure); the analysis recovers that structure — verified by the test suite.

---

## Quick start

```bash
pip install -r requirements.txt
python src/run_pipeline.py     # generate → clean → analyze → report
pytest -q                       # run the tests
```

Outputs:

```
data/raw/screen_time_log.csv     # self-tracked daily log (mixed-unit, a few gaps)
data/processed/daily_clean.csv   # cleaned + lag feature, analysis-ready
reports/report.png               # one-page visual report
reports/findings.md              # one-page written report + behavior changes
```

---

## Method

1. **Track** — 74 days of Instagram/screen minutes, sleep, study hours, and a
   1–10 productivity self-rating (with realistic logging gaps and mixed units).
2. **Prepare** — parse mixed units (`1h 35m` → 95), then build the
   `instagram_yesterday` **lag feature** on a *calendar* basis so skipped days
   don't misalign the next-day relationship.
3. **Correlate** — Pearson + Spearman, same-day vs next-day, plus a full
   correlation matrix.
4. **Regress** — OLS (statsmodels) with p-values, R², and 95% CIs:
   - `productivity ~ instagram_yesterday` (headline)
   - `productivity ~ instagram_yesterday + sleep + study` (isolate the effect)
   - `study_hours ~ instagram_yesterday + sleep + weekend`
5. **Report** — translate slopes into plain-language effects and a one-page
   report with behavior changes anyone can act on.

See [`reports/findings.md`](reports/findings.md) for the written one-pager and
[`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) for column definitions.

---

## Project structure

```
screen-time-productivity-study/
├── README.md
├── requirements.txt
├── src/
│   ├── config.py          # tracking window + ground-truth model + settings
│   ├── generate_data.py   # synthetic self-tracked log (known causal structure)
│   ├── prepare_data.py    # clean + calendar-correct lag features
│   ├── analysis.py        # correlation + OLS regression (scipy + statsmodels)
│   ├── build_report.py    # one-page report.png + findings.md
│   └── run_pipeline.py    # one-command orchestrator
├── data/{raw,processed}/  # generated datasets (committed)
├── reports/               # report.png + findings.md
├── docs/DATA_DICTIONARY.md
└── tests/test_analysis.py # unit + statistical-conclusion tests
```

## A note on rigor

This is **single-subject, observational** data, so it shows a strong, consistent
**association** — not proof of causation. That caveat is stated in the report.
What makes it a real analysis rather than a toy: a calendar-correct lag, controls
for obvious confounders (sleep, study), reported p-values and confidence
intervals, and a same-day-vs-next-day comparison that turns a vague worry into a
specific, testable claim.

## License

[MIT](LICENSE)
