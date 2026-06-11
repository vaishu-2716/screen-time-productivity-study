"""
Statistical analysis: correlation + linear regression.

Answers the headline question — "does Instagram today cost me productivity
tomorrow?" — and quantifies it:

  * Pearson & Spearman correlations (same-day and lagged)
  * Same-day vs next-day comparison (is the cost immediate or delayed?)
  * OLS regression, simple and with controls (sleep, study)
  * Effect-size translation into plain language (+30 min Instagram -> ...)

Uses statsmodels for proper coefficients, p-values, R², and 95% CIs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

import config as cfg


# --------------------------------------------------------------------------- #
# Correlations
# --------------------------------------------------------------------------- #
def _corr(df: pd.DataFrame, x: str, y: str) -> dict:
    sub = df[[x, y]].dropna()
    r, p = stats.pearsonr(sub[x], sub[y])
    rho, p_s = stats.spearmanr(sub[x], sub[y])
    return {
        "x": x, "y": y, "n": len(sub),
        "pearson_r": round(float(r), 3), "pearson_p": float(p),
        "spearman_r": round(float(rho), 3), "spearman_p": float(p_s),
        "significant": bool(p < cfg.ALPHA),
    }


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        # headline: yesterday's Instagram vs today's outcomes
        ("instagram_yesterday", "productivity_score"),
        ("instagram_yesterday", "study_hours"),
        # same-day comparisons
        ("instagram_minutes", "productivity_score"),
        ("instagram_minutes", "study_hours"),
        # supporting relationships
        ("study_hours", "productivity_score"),
        ("sleep_hours", "productivity_score"),
        ("total_screen_minutes", "study_hours"),
        ("phone_pickups", "productivity_score"),
    ]
    rows = [_corr(df, x, y) for x, y in pairs]
    return pd.DataFrame(rows)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["instagram_yesterday", "instagram_minutes", "total_screen_minutes",
            "phone_pickups", "sleep_hours", "study_hours", "productivity_score"]
    return df[cols].corr(method="pearson").round(2)


def same_day_vs_lagged(df: pd.DataFrame) -> dict:
    """Is the productivity cost immediate (same day) or delayed (next day)?"""
    same = _corr(df, "instagram_minutes", "productivity_score")
    lagged = _corr(df, "instagram_yesterday", "productivity_score")
    return {
        "same_day_r": same["pearson_r"], "same_day_p": same["pearson_p"],
        "next_day_r": lagged["pearson_r"], "next_day_p": lagged["pearson_p"],
        "delayed_effect_stronger": abs(lagged["pearson_r"]) > abs(same["pearson_r"]),
    }


# --------------------------------------------------------------------------- #
# Regression
# --------------------------------------------------------------------------- #
def _ols(df: pd.DataFrame, formula: str) -> dict:
    model = smf.ols(formula, data=df).fit()
    ci = model.conf_int(alpha=cfg.ALPHA)
    terms = {}
    for name in model.params.index:
        terms[name] = {
            "coef": round(float(model.params[name]), 4),
            "p": float(model.pvalues[name]),
            "ci_low": round(float(ci.loc[name, 0]), 4),
            "ci_high": round(float(ci.loc[name, 1]), 4),
            "significant": bool(model.pvalues[name] < cfg.ALPHA),
        }
    return {
        "formula": formula,
        "n": int(model.nobs),
        "r_squared": round(float(model.rsquared), 3),
        "adj_r_squared": round(float(model.rsquared_adj), 3),
        "f_pvalue": float(model.f_pvalue),
        "terms": terms,
    }


def regressions(df: pd.DataFrame) -> dict:
    return {
        # headline: productivity tomorrow explained by Instagram today
        "productivity_simple":
            _ols(df, "productivity_score ~ instagram_yesterday"),
        # isolate the lagged Instagram effect, controlling for sleep & study
        "productivity_controlled":
            _ols(df, "productivity_score ~ instagram_yesterday + sleep_hours + study_hours"),
        # does yesterday's Instagram cut today's study time?
        "study_controlled":
            _ols(df, "study_hours ~ instagram_yesterday + sleep_hours + C(is_weekend)"),
    }


def effect_translation(regs: dict) -> dict:
    """Translate slopes into a '+30 min Instagram' story (plain language)."""
    step = cfg.EFFECT_IG_STEP_MIN
    prod_slope = regs["productivity_simple"]["terms"]["instagram_yesterday"]["coef"]
    study_slope = regs["study_controlled"]["terms"]["instagram_yesterday"]["coef"]
    return {
        "ig_step_min": step,
        "productivity_drop_per_step": round(prod_slope * step, 2),
        "study_minutes_lost_per_step": round(study_slope * step * 60, 1),
        "productivity_slope": prod_slope,
        "study_slope": study_slope,
    }


def descriptive(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["instagram_minutes", "total_screen_minutes", "phone_pickups",
            "sleep_hours", "study_hours", "productivity_score"]
    desc = df[cols].agg(["mean", "std", "min", "max"]).T.round(2)
    desc.columns = ["mean", "std", "min", "max"]
    return desc.reset_index().rename(columns={"index": "metric"})


def build_all(df: pd.DataFrame) -> dict:
    regs = regressions(df)
    return {
        "n_days": len(df),
        "descriptive": descriptive(df),
        "correlations": correlations(df),
        "correlation_matrix": correlation_matrix(df),
        "same_day_vs_lagged": same_day_vs_lagged(df),
        "regressions": regs,
        "effect": effect_translation(regs),
    }


def _print_headline(insights: dict) -> None:
    c = insights["correlations"]
    head = c[c["x"].eq("instagram_yesterday") & c["y"].eq("productivity_score")].iloc[0]
    eff = insights["effect"]
    cmp = insights["same_day_vs_lagged"]
    reg = insights["regressions"]["productivity_controlled"]
    igt = reg["terms"]["instagram_yesterday"]
    print("\n=== Does Instagram today cost productivity tomorrow? ===")
    print(f"Analysis days (lagged pairs): {insights['n_days']}")
    print(f"Pearson r  (IG yesterday -> productivity today): "
          f"{head['pearson_r']:+.3f}  (p={head['pearson_p']:.2e})")
    print(f"Same-day r {cmp['same_day_r']:+.3f}  vs  next-day r {cmp['next_day_r']:+.3f}"
          f"  -> delayed effect stronger: {cmp['delayed_effect_stronger']}")
    print(f"Controlled OLS (R²={reg['r_squared']}): IG-yesterday coef "
          f"{igt['coef']:+.4f}/min (p={igt['p']:.2e}, "
          f"95% CI [{igt['ci_low']}, {igt['ci_high']}])")
    print(f"Plain language: each +{eff['ig_step_min']:.0f} min Instagram yesterday "
          f"-> {eff['productivity_drop_per_step']:+.2f} productivity pts and "
          f"{eff['study_minutes_lost_per_step']:+.0f} study minutes today")


def main() -> None:
    df = pd.read_csv(cfg.CLEAN_CSV, parse_dates=["date"])
    insights = build_all(df)
    _print_headline(insights)


if __name__ == "__main__":
    main()
