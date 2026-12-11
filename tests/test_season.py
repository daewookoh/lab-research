"""D027 시즌성 피처 테스트 (2026-12-11). 합성 시뮬레이션만 사용."""
import numpy as np
import pandas as pd
import pytest

from src.eval import split as S
from src.features import season as F

TABLE = {"X-AA-SUM": ["summer"], "X-BB-NON": [], "X-CC-HOL": ["holiday"], "X-DD-SW": ["summer", "winter"]}


def test_calendar_features_basic():
    c = F.calendar_features(["2026-02-10", "2026-09-10", "2026-12-05", "2026-06-15"])
    assert list(c.s_month) == ["02", "09", "12", "06"] and list(c.s_quarter) == ["Q1", "Q3", "Q4", "Q2"]
    assert list(c.s_year_end) == ["no", "no", "yes", "no"]
    # 2026 설 2/17, 추석 9/25
    assert c.s_days_to_seollal[0] == 7 and c.s_days_to_chuseok[1] == 15
    assert list(c.s_holiday_window) == ["pre_seollal", "pre_chuseok", "none", "none"]
    assert list(c.s_school_window) == ["yes", "no", "no", "no"]
    assert np.isclose(c.s_month_sin[3] ** 2 + c.s_month_cos[3] ** 2, 1.0)


def test_calendar_features_year_rollover_and_unknown_year():
    c = F.calendar_features(["2026-12-20"])      # 다음 설은 2027-02-07
    assert c.s_days_to_seollal[0] == 49 and c.s_holiday_window[0] == "none"
    with pytest.raises(ValueError):
        F.calendar_features(["2030-01-01"])


def test_months_to_season_and_state():
    assert F.months_to_season(["summer"], 6) == 0 and F.months_to_season(["summer"], 4) == 2 and F.months_to_season(["summer"], 9) == 9
    assert F.months_to_season([], 3) == F.MONTHS_NEUTRAL
    s = F.season_state_features(["X-AA-SUM", "X-BB-NON", "X-DD-SW"], ["2026-04-01", "2026-04-01", "2026-04-01"], TABLE)
    assert list(s.s_season_state) == ["near_season", "neutral", "near_season"]
    assert list(s.s_months_to_season) == [2, F.MONTHS_NEUTRAL, 2]
    assert list(s.s_season_signature) == ["summer", "none", "summer|winter"]
    with pytest.raises(ValueError):
        F.season_state_features(["X-ZZ-NEW"], ["2026-04-01"], TABLE)


def test_add_season_features_not_forbidden_and_real_table():
    df = pd.DataFrame({"listed_date": ["2026-03-01", "2026-07-15"], "category_code": ["FD-PR-SNK", "FD-PR-SNK"], "status": ["sold", "listed"]})
    out = F.add_season_features(df)
    assert set(F.FEATURE_COLUMNS) <= set(out.columns)
    assert not (set(F.FEATURE_COLUMNS) & set(S.forbidden_columns(out.columns)))


def _synth_train(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    key = rng.choice(["summer", "none"], n)
    month = rng.choice(["05", "06", "07"], n)
    # summer 키의 6·7월 등록은 2배 빠름
    fast = (key == "summer") & (month != "05")
    time = rng.exponential(np.where(fast, 30.0, 60.0))
    event = (rng.random(n) < 0.8).astype(int)
    time = np.where(event == 1, time, time * rng.random(n))
    return pd.DataFrame({"s_season_signature": key, "s_month": month, "time": np.maximum(time, 0.5), "event": event})


def test_category_month_index_sign_and_unseen_zero():
    tr = _synth_train()
    idx = F.CategoryMonthIndex(horizon=60, shrink_n=50, min_n=20).fit(tr)
    assert idx.table[("summer", "06")] > 0.05 and idx.table[("summer", "05")] < -0.05
    assert abs(idx.table[("none", "06")]) < 0.1
    te = pd.DataFrame({"s_season_signature": ["summer", "summer", "none"], "s_month": ["06", "09", "07"]})
    v = idx.transform(te)
    assert v[0] == idx.table[("summer", "06")] and v[1] == 0.0
    assert np.isclose(idx.coverage(te), 2 / 3)


def test_category_month_index_shrinks_small_groups():
    tr = _synth_train()
    small = tr[(tr.s_season_signature == "summer") & (tr.s_month == "06")].head(25)
    tr2 = pd.concat([tr[~((tr.s_season_signature == "summer") & (tr.s_month == "06"))], small])
    big = F.CategoryMonthIndex(horizon=60, shrink_n=50, min_n=20, min_at_risk=1).fit(tr)
    sm = F.CategoryMonthIndex(horizon=60, shrink_n=50, min_n=20, min_at_risk=1).fit(tr2)
    assert sm.table[("summer", "06")] < big.table[("summer", "06")]


def test_join_trend_index_lag_and_missing():
    df = pd.DataFrame({"listed_date": ["2026-03-15", "2026-04-02", "2026-04-20"], "category_code": ["A", "A", "B"]})
    trend = pd.DataFrame({"category_code": ["A", "A", "B"], "period": ["2026-02-01", "2026-03-01", "2026-03-01"], "search_index": [40, 60, 70]})
    out = F.join_trend_index(df, trend, lag_months=1)
    assert list(out.s_trend_index) == [40.0, 60.0, 70.0]
    out2 = F.join_trend_index(df, trend, lag_months=2)
    assert np.isnan(out2.s_trend_index[0]) and out2.s_trend_index[1] == 40.0 and np.isnan(out2.s_trend_index[2])
    assert F.join_trend_index(df, None).s_trend_index.isna().all()
    with pytest.raises(ValueError):
        F.join_trend_index(df, trend, lag_months=0)


def test_category_month_index_skips_short_followup_cells():
    tr = _synth_train()
    # 07월 칸의 추적을 전부 20일 미만으로 자르면(cutoff 직전 달) 그 칸은 표에 없어야 한다
    m7 = tr.s_month == "07"
    tr.loc[m7, "time"] = np.minimum(tr.loc[m7, "time"], 19.0)
    tr.loc[m7, "event"] = 0
    idx = F.CategoryMonthIndex(horizon=60, shrink_n=50, min_n=20).fit(tr)
    assert ("summer", "07") not in idx.table and ("summer", "06") in idx.table
    assert idx.transform(pd.DataFrame({"s_season_signature": ["summer"], "s_month": ["07"]}))[0] == 0.0
