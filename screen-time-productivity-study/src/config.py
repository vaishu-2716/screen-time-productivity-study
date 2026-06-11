"""
Central configuration for the Screen Time vs Productivity study.

The data generator encodes a *known* causal structure (these coefficients), and
the analysis layer then tries to recover it with correlation + regression. That
round-trip is what makes the project verifiable: the recovered numbers should
land near the ground truth defined here.

Headline question:
    "Does Instagram today cost me productivity tomorrow?"
=> the effect of yesterday's Instagram minutes on today's study + productivity.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = ROOT / "reports"

RAW_LOG_CSV = RAW_DIR / "screen_time_log.csv"
CLEAN_CSV = PROCESSED_DIR / "daily_clean.csv"
REPORT_PNG = REPORTS_DIR / "report.png"
FINDINGS_MD = REPORTS_DIR / "findings.md"

# --------------------------------------------------------------------------- #
# Tracking window (resume: "tracked 60+ days", Mar 2026 - May 2026)
# --------------------------------------------------------------------------- #
START_DATE = "2026-03-01"
N_CALENDAR_DAYS = 78        # span tracked
N_MISSING_DAYS = 4          # days the user forgot to log => 74 logged (> 60)
RANDOM_SEED = 7             # deterministic => reproduces exactly

# --------------------------------------------------------------------------- #
# Ground-truth data-generating model
# --------------------------------------------------------------------------- #
# Instagram minutes per day
IG_BASE_MIN = 78.0
IG_SD = 26.0
IG_WEEKEND_BONUS = 42.0     # more scrolling on weekends
IG_BINGE_PROB = 0.10        # occasional doom-scroll days
IG_BINGE_EXTRA = 90.0
IG_MIN, IG_MAX = 10.0, 260.0

# Sleep hours per night
SLEEP_MEAN = 6.8
SLEEP_SD = 0.85
SLEEP_MIN, SLEEP_MAX = 4.5, 9.0

# Study hours today = f(Instagram YESTERDAY, sleep today, weekend, noise)
STUDY_BASE = 4.6
STUDY_IG_LAG_COEF = -0.015     # each +1 min IG yesterday -> -0.015 study hrs today
STUDY_SLEEP_COEF = 0.55        # better sleep -> more study
STUDY_WEEKEND_COEF = -0.9      # less study on weekends
STUDY_NOISE_SD = 0.75
STUDY_MIN, STUDY_MAX = 0.0, 10.0

# Productivity score (1-10 self-rating) = f(study today, Instagram YESTERDAY,
# sleep today, noise). Instagram has a direct lagged drag beyond its effect on
# study, capturing the "mental residue" of yesterday's scrolling.
PROD_BASE = 5.4
PROD_STUDY_COEF = 0.68
PROD_IG_LAG_COEF = -0.008      # direct lagged drag of yesterday's Instagram
PROD_SLEEP_COEF = 0.42
PROD_NOISE_SD = 0.85
PROD_MIN, PROD_MAX = 1.0, 10.0

# Phone pickups (descriptive, correlated with total screen time)
PICKUPS_PER_SCREEN_MIN = 0.45

# --------------------------------------------------------------------------- #
# Analysis settings
# --------------------------------------------------------------------------- #
ALPHA = 0.05                # significance level
EFFECT_IG_STEP_MIN = 30.0   # report effects per +30 min of Instagram
