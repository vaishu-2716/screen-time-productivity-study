"""
Clean the self-tracked log into an analysis-ready daily table.

Steps:
  1. Parse mixed-unit screen-time strings ("1h 35m" and "95" -> minutes).
  2. Parse dates, sort, and reindex to a *complete* calendar range so the
     day-to-day lag is calendar-correct even across skipped days.
  3. Build the lag feature `instagram_yesterday` (the crux of the headline
     question: does Instagram TODAY cost productivity TOMORROW?).
  4. Drop rows that cannot support the lagged analysis (today unlogged, or
     yesterday unlogged -> lag unknown).

Output: data/processed/daily_clean.csv
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

import config as cfg

_HM_RE = re.compile(r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*m)?", re.IGNORECASE)


def parse_minutes(value) -> float:
    """'1h 35m' -> 95.0 ; '95' -> 95.0 ; '' -> NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    s = str(value).strip().lower()
    if not s:
        return np.nan
    if "h" in s or "m" in s:
        match = _HM_RE.fullmatch(s.replace(" ", ""))
        if match and (match.group(1) or match.group(2)):
            hours = int(match.group(1) or 0)
            mins = int(match.group(2) or 0)
            return float(hours * 60 + mins)
    try:
        return float(re.sub(r"[^0-9.]", "", s))
    except ValueError:
        return np.nan


_MINUTE_COLS = ["instagram_minutes", "other_social_minutes",
                "productive_app_minutes", "total_screen_minutes"]


def prepare() -> pd.DataFrame:
    raw = pd.read_csv(cfg.RAW_LOG_CSV, dtype=str)
    raw["date"] = pd.to_datetime(raw["date"], format="%Y-%m-%d")

    for col in _MINUTE_COLS:
        raw[col] = raw[col].map(parse_minutes)
    for col in ["phone_pickups", "sleep_hours", "study_hours", "productivity_score"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    raw = raw.sort_values("date").set_index("date")

    # Reindex to the full calendar so shift(1) means "the previous calendar
    # day", not "the previous logged row".
    full_range = pd.date_range(raw.index.min(), raw.index.max(), freq="D")
    full = raw.reindex(full_range)

    # Lag feature: yesterday's Instagram minutes (calendar-correct)
    full["instagram_yesterday"] = full["instagram_minutes"].shift(1)

    full = full.reset_index().rename(columns={"index": "date"})
    full["weekday"] = full["date"].dt.day_name()
    full["is_weekend"] = full["date"].dt.weekday >= 5

    before = len(full)
    # keep only rows where TODAY is logged and YESTERDAY's Instagram is known
    clean = full.dropna(subset=["productivity_score", "study_hours",
                                "instagram_yesterday", "sleep_hours"]).copy()

    cols = ["date", "weekday", "is_weekend", "instagram_minutes",
            "instagram_yesterday", "other_social_minutes",
            "productive_app_minutes", "total_screen_minutes", "phone_pickups",
            "sleep_hours", "study_hours", "productivity_score"]
    clean = clean[cols].reset_index(drop=True)

    print(f"[prepare] calendar days spanned : {before}")
    print(f"[prepare] analysis-ready rows   : {len(clean)} "
          f"(lagged pairs, today+yesterday both logged)")
    return clean


def main() -> None:
    df = prepare()
    cfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.CLEAN_CSV, index=False)
    print(f"[prepare] -> {cfg.CLEAN_CSV.relative_to(cfg.ROOT)}")


if __name__ == "__main__":
    main()
