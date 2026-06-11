"""
Generate a self-tracked daily log (~78 days, a few missing) with a KNOWN
causal structure so the analysis can recover it.

Output: data/raw/screen_time_log.csv

Realistic self-logging quirks (so there is light cleaning to do):
  * a handful of skipped days (forgot to log)
  * screen-time entered in mixed units ("95", "1h 35m")
  * productivity occasionally left blank then back-filled note
The underlying truth (config.py) is: yesterday's Instagram lowers today's study
hours and today's productivity score.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta

import config as cfg


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _fmt_minutes(rng: random.Random, minutes: float) -> str:
    """Sometimes log screen time as '1h 35m', sometimes as plain minutes."""
    m = int(round(minutes))
    if rng.random() < 0.35:
        return f"{m // 60}h {m % 60}m"
    return str(m)


def build_rows() -> list[dict]:
    rng = random.Random(cfg.RANDOM_SEED)
    start = date.fromisoformat(cfg.START_DATE)

    # choose which calendar days were "forgotten" (never the first day, since
    # the lag model needs a previous day)
    missing = set(rng.sample(range(1, cfg.N_CALENDAR_DAYS), cfg.N_MISSING_DAYS))

    rows: list[dict] = []
    prev_ig = cfg.IG_BASE_MIN  # seed yesterday's Instagram for day 0

    for i in range(cfg.N_CALENDAR_DAYS):
        d = start + timedelta(days=i)
        is_weekend = d.weekday() >= 5

        # ----- Instagram minutes (today) -----
        ig = rng.gauss(cfg.IG_BASE_MIN, cfg.IG_SD)
        if is_weekend:
            ig += cfg.IG_WEEKEND_BONUS
        if rng.random() < cfg.IG_BINGE_PROB:
            ig += cfg.IG_BINGE_EXTRA
        ig = _clip(ig, cfg.IG_MIN, cfg.IG_MAX)

        # ----- other screen time + total -----
        other_social = _clip(rng.gauss(45, 18), 5, 160)
        productive_apps = _clip(rng.gauss(40, 20), 0, 180)
        total_screen = ig + other_social + productive_apps
        pickups = int(_clip(rng.gauss(
            total_screen * cfg.PICKUPS_PER_SCREEN_MIN, 12), 20, 220))

        # ----- sleep (today) -----
        sleep = _clip(rng.gauss(cfg.SLEEP_MEAN, cfg.SLEEP_SD),
                      cfg.SLEEP_MIN, cfg.SLEEP_MAX)

        # ----- study hours today: depends on YESTERDAY's Instagram -----
        study = (cfg.STUDY_BASE
                 + cfg.STUDY_IG_LAG_COEF * prev_ig
                 + cfg.STUDY_SLEEP_COEF * (sleep - cfg.SLEEP_MEAN)
                 + (cfg.STUDY_WEEKEND_COEF if is_weekend else 0.0)
                 + rng.gauss(0, cfg.STUDY_NOISE_SD))
        study = _clip(study, cfg.STUDY_MIN, cfg.STUDY_MAX)

        # ----- productivity score today (1-10) -----
        prod = (cfg.PROD_BASE
                + cfg.PROD_STUDY_COEF * study
                + cfg.PROD_IG_LAG_COEF * prev_ig
                + cfg.PROD_SLEEP_COEF * (sleep - cfg.SLEEP_MEAN)
                + rng.gauss(0, cfg.PROD_NOISE_SD))
        prod = round(_clip(prod, cfg.PROD_MIN, cfg.PROD_MAX), 1)

        prev_ig = ig  # roll forward for tomorrow's lag

        if i in missing:
            continue  # forgot to log this day

        rows.append({
            "date": d.isoformat(),
            "instagram_minutes": _fmt_minutes(rng, ig),
            "other_social_minutes": _fmt_minutes(rng, other_social),
            "productive_app_minutes": _fmt_minutes(rng, productive_apps),
            "total_screen_minutes": _fmt_minutes(rng, total_screen),
            "phone_pickups": pickups,
            "sleep_hours": round(sleep, 1),
            "study_hours": round(study, 2),
            "productivity_score": prod,
        })
    return rows


def main() -> None:
    rows = build_rows()
    cfg.RAW_DIR.mkdir(parents=True, exist_ok=True)
    fields = ["date", "instagram_minutes", "other_social_minutes",
              "productive_app_minutes", "total_screen_minutes", "phone_pickups",
              "sleep_hours", "study_hours", "productivity_score"]
    with cfg.RAW_LOG_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[generate] logged {len(rows)} days "
          f"({cfg.N_CALENDAR_DAYS - len(rows)} skipped) "
          f"-> {cfg.RAW_LOG_CSV.relative_to(cfg.ROOT)}")


if __name__ == "__main__":
    main()
