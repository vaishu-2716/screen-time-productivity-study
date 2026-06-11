"""
Unit + integration tests for the screen-time / productivity study.

Run:
    pytest -q
    pytest --cov=src --cov-report=term-missing
"""

import math

import numpy as np
import pytest

import analysis
import config as cfg
import generate_data
import prepare_data


# --------------------------------------------------------------------------- #
# Unit: minute parsing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    ("95", 95.0),
    ("1h 35m", 95.0),
    ("2h", 120.0),
    ("45m", 45.0),
    ("1h35m", 95.0),
    ("130", 130.0),
])
def test_parse_minutes_valid(raw, expected):
    assert prepare_data.parse_minutes(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", ["", "   ", None])
def test_parse_minutes_blank(raw):
    assert math.isnan(prepare_data.parse_minutes(raw))


# --------------------------------------------------------------------------- #
# Integration: build the dataset once, then assert statistical conclusions
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def clean_df():
    generate_data.main()
    return prepare_data.prepare()


@pytest.fixture(scope="module")
def insights(clean_df):
    return analysis.build_all(clean_df)


def test_resume_claim_60_plus_days(clean_df):
    # resume: "tracked 60+ days"
    assert len(clean_df) >= 60


def test_lag_feature_no_missing(clean_df):
    assert clean_df["instagram_yesterday"].notna().all()


def test_lag_is_calendar_correct(clean_df):
    # instagram_yesterday on row t must equal instagram_minutes of the
    # immediately preceding calendar day, when that day is present.
    by_date = clean_df.set_index("date")["instagram_minutes"].to_dict()
    checked = 0
    for _, row in clean_df.iterrows():
        prev = row["date"] - np.timedelta64(1, "D")
        if prev in by_date:
            assert row["instagram_yesterday"] == pytest.approx(by_date[prev])
            checked += 1
    assert checked > 0


def test_headline_correlation_negative_and_significant(insights):
    c = insights["correlations"]
    head = c[c["x"].eq("instagram_yesterday")
             & c["y"].eq("productivity_score")].iloc[0]
    assert head["pearson_r"] < -0.2          # meaningful negative
    assert head["pearson_p"] < cfg.ALPHA      # significant


def test_delayed_effect_stronger_than_same_day(insights):
    cmp = insights["same_day_vs_lagged"]
    assert cmp["delayed_effect_stronger"] is True


def test_controlled_regression_keeps_negative_lag_effect(insights):
    reg = insights["regressions"]["productivity_controlled"]
    igt = reg["terms"]["instagram_yesterday"]
    assert igt["coef"] < 0
    assert igt["significant"] is True
    assert 0.0 <= reg["r_squared"] <= 1.0


def test_effect_translation_signs(insights):
    eff = insights["effect"]
    assert eff["productivity_drop_per_step"] < 0
    assert eff["study_minutes_lost_per_step"] < 0


def test_study_correlation_negative(insights):
    c = insights["correlations"]
    row = c[c["x"].eq("instagram_yesterday") & c["y"].eq("study_hours")].iloc[0]
    assert row["pearson_r"] < 0
