"""D027 — 시즌성 피처 설계 (2026-12-11). 등록일(listed_date) × 소분류(category_code) 에서 등록 시점에 알 수 있는 시즌 피처.

네 층으로 나눈다. 위 두 층은 **학습 없이** 달력·카테고리 표만으로 정해지고(시간 분할에서 보지 못한 달에도 값이 나옴),
아래 두 층은 train 또는 외부 데이터로 **추정**한다(보지 못한 (소분류, 달) 은 0 — 결측과 같음).

  A. 달력 피처            calendar_features(dates)
       month(1~12, 범주) · quarter(범주) · month_sin/month_cos(연 주기 1차 조화) · year_end(12월) ·
       days_to_seollal / days_to_chuseok(다음 명절까지 일수, 0~365) · holiday_window(명절 전 0~HOLIDAY_PRE_DAYS 일 → pre_seollal/pre_chuseok, 아니면 none) ·
       school_window(신학기 전 창: 2/1~3/10, 8/1~9/5 → yes/no)
       명절 날짜는 SEOLLAL/CHUSEOK 표(2024~2028, 음력 기준 양력 당일). 표 밖 연도는 ValueError — 조용히 틀린 값을 내지 않는다.
  B. 카테고리 시즌 상태    season_state_features(category_codes, dates)
       season_state(in_season/near_season/off_season/neutral) — score_v0.season_state 와 categories.yaml seasonality 재사용(D023 의 season_v0 와 같은 값) ·
       months_to_season(다음 제철 달까지 개월 수 0~11, 제철이면 0, 시즌 없는 소분류는 MONTHS_NEUTRAL=6 상수) ·
       season_signature(소분류의 seasonality 조합 문자열, 예 "summer|winter" — 30 소분류를 시즌 유형 몇 개로 묶는 풀링 키)
  C. train 추정 지수       CategoryMonthIndex.fit(train) → .transform(df)
       (풀링 키 × 등록월) 별 h 일 안 판매율을 KM 으로 추정해 풀링 키 전체 대비 로그비 log(p_km / p_key) 를 계산하고
       표본 수로 수축(n / (n + shrink_n)). 풀링 키는 기본 season_signature(소분류보다 넓음), category_code 로 바꿀 수 있다.
       train 에 없는 (키, 달) 은 0. **1년 미만 데이터에서는 test 의 달이 train 에 없어 전부 0** — fit 결과 coverage(df) 로 확인한다.
  D. 외부 지수            join_trend_index(df, trend, lag_months)
       data/schema/trend_index.json 레코드(category_code × period(월) × search_index) 를 등록월 − lag 개월의 값으로 조인.
       실데이터·수집 결과가 없으므로(D017b blocked) 합성 점검에서는 쓰지 않고 인터페이스만 둔다(trend_index 결측 → NaN → 모델에서 train 평균 + 결측 더미).

어느 층도 등록일 이후 정보를 읽지 않는다(D014 §3 금지 열 아님). `season_state` 열 이름은 생성기 오라클 열과 같아 금지 목록에 걸리므로
피처 열 이름은 접두사 `s_` 를 붙인다(s_month, s_quarter, …). 실데이터 없음 — 합성 v2 로 개발·점검.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from src.eval.survival import kaplan_meier
from src.reflow.score_v0 import SEASON_MONTHS, season_state
from src.schema import categories as CAT

__all__ = ["SEOLLAL", "CHUSEOK", "HOLIDAY_PRE_DAYS", "MONTHS_NEUTRAL", "calendar_features", "season_state_features",
           "months_to_season", "season_signature", "CategoryMonthIndex", "join_trend_index", "add_season_features", "FEATURE_COLUMNS"]

#: 설날·추석 당일(양력). 한국천문연구원 음력 기준. 2028 은 재확인 필요(연구책임자 확인 사항).
SEOLLAL: dict[int, date] = {2024: date(2024, 2, 10), 2025: date(2025, 1, 29), 2026: date(2026, 2, 17), 2027: date(2027, 2, 7), 2028: date(2028, 1, 27)}
CHUSEOK: dict[int, date] = {2024: date(2024, 9, 17), 2025: date(2025, 10, 6), 2026: date(2026, 9, 25), 2027: date(2027, 9, 15), 2028: date(2028, 10, 3)}
HOLIDAY_PRE_DAYS = 45          #: 명절 전 "선물·제수 수요 창" 길이(가정 — D006 시즌 판정의 near 2개월보다 짧게)
SCHOOL_WINDOWS = ((2, 1, 3, 10), (8, 1, 9, 5))   #: (시작월, 시작일, 끝월, 끝일) 신학기 전 창(가정)
MONTHS_NEUTRAL = 6             #: 시즌 없는 소분류의 months_to_season 상수(0~11 의 중앙)

FEATURE_COLUMNS = ("s_month", "s_quarter", "s_month_sin", "s_month_cos", "s_year_end", "s_days_to_seollal", "s_days_to_chuseok",
                   "s_holiday_window", "s_school_window", "s_season_state", "s_months_to_season", "s_season_signature")


# ----------------------------------------------------------------------------------------------- A. 달력
def _next_holiday_days(d: pd.Timestamp, table: dict[int, date]) -> int:
    """d 이후(당일 포함) 가장 가까운 명절까지 일수."""
    for y in (d.year, d.year + 1):
        if y not in table:
            raise ValueError(f"명절 표에 {y}년이 없음(SEOLLAL/CHUSEOK 는 {min(table)}~{max(table)})")
        h = pd.Timestamp(table[y])
        if h >= d.normalize():
            return int((h - d.normalize()).days)
    raise AssertionError("unreachable")


def calendar_features(dates) -> pd.DataFrame:
    """등록일 → 달력 피처 DataFrame(열 이름 s_*). 학습 없음."""
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    if d.isna().any():
        raise ValueError("등록일에 결측이 있음")
    month = d.dt.month.astype(int)
    ang = 2 * np.pi * (month.to_numpy() - 1) / 12.0
    seol = np.array([_next_holiday_days(x, SEOLLAL) for x in d], dtype=int)
    chu = np.array([_next_holiday_days(x, CHUSEOK) for x in d], dtype=int)
    hw = np.where(seol <= HOLIDAY_PRE_DAYS, "pre_seollal", np.where(chu <= HOLIDAY_PRE_DAYS, "pre_chuseok", "none"))
    md = month * 100 + d.dt.day
    school = np.zeros(len(d), dtype=bool)
    for m0, d0, m1, d1 in SCHOOL_WINDOWS:
        school |= ((md >= m0 * 100 + d0) & (md <= m1 * 100 + d1)).to_numpy()
    return pd.DataFrame({
        "s_month": month.astype(str).str.zfill(2).to_numpy(),
        "s_quarter": ("Q" + d.dt.quarter.astype(str)).to_numpy(),
        "s_month_sin": np.sin(ang), "s_month_cos": np.cos(ang),
        "s_year_end": np.where(month == 12, "yes", "no"),
        "s_days_to_seollal": seol, "s_days_to_chuseok": chu,
        "s_holiday_window": hw,
        "s_school_window": np.where(school, "yes", "no"),
    })


# ----------------------------------------------------------------------------------------------- B. 카테고리 시즌 상태
def _leaf_seasonality(path=None) -> dict[str, list[str]]:
    leaves = CAT.load(path) if path is not None else CAT.load()
    return {lf.code: list(lf.seasonality) for lf in leaves}


def season_signature(seasonality: list[str]) -> str:
    return "|".join(sorted(seasonality)) if seasonality else "none"


def months_to_season(seasonality: list[str], month: int) -> int:
    """다음 제철 달까지 개월 수(제철이면 0). 시즌 없는 소분류는 MONTHS_NEUTRAL."""
    if not seasonality:
        return MONTHS_NEUTRAL
    months = set().union(*(SEASON_MONTHS[s] for s in seasonality))
    for k in range(12):
        if ((month - 1 + k) % 12) + 1 in months:
            return k
    raise AssertionError("unreachable")


def season_state_features(category_codes, dates, seasonality_table: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """소분류 × 등록월 → s_season_state / s_months_to_season / s_season_signature. 모르는 소분류 코드는 ValueError."""
    table = seasonality_table if seasonality_table is not None else _leaf_seasonality()
    codes = pd.Series(category_codes).reset_index(drop=True)
    unknown = sorted(set(codes) - set(table))
    if unknown:
        raise ValueError(f"categories.yaml 에 없는 소분류: {unknown[:5]}")
    m = pd.to_datetime(pd.Series(dates)).reset_index(drop=True).dt.month.to_numpy()
    seas = [table[c] for c in codes]
    return pd.DataFrame({
        "s_season_state": [season_state(s, int(mm)) for s, mm in zip(seas, m)],
        "s_months_to_season": [months_to_season(s, int(mm)) for s, mm in zip(seas, m)],
        "s_season_signature": [season_signature(s) for s in seas],
    })


# ----------------------------------------------------------------------------------------------- C. train 추정 지수
@dataclass
class CategoryMonthIndex:
    """(풀링 키 × 등록월) 의 h 일 안 판매율 로그비 — train 으로만 추정(D014 train_group_stat 와 같은 규율).

    index(key, month) = n/(n+shrink_n) × log( p_km(key, month) / p_km(key) ),  p_km = 1 − S_KM(h).
    양수 = 그 달 등록이 평소보다 빨리 팔림. train 에 없는 (key, month) → 0. p 가 0 이면 floor 로 막는다.
    칸의 추적이 h 에 못 미치면(time ≥ h 인 행이 min_at_risk 미만 — cutoff 직전 달은 as-of 절단으로 전부 짧다) KM 이 h 까지 못 가
    S(h) 가 마지막 관측 시각 값으로 멈춰 판매율이 과소 → 그 칸은 건너뛴다(0). 전체 키 기준값도 같은 규칙.
    """
    horizon: float = 60.0
    key: str = "s_season_signature"      # 또는 "category_code"
    month_col: str = "s_month"
    shrink_n: int = 100
    min_n: int = 20
    min_at_risk: int = 5
    floor: float = 0.01
    table: dict[tuple[str, str], float] = field(default_factory=dict)
    base: dict[str, float] = field(default_factory=dict)
    n: dict[tuple[str, str], int] = field(default_factory=dict)

    def _p(self, time: np.ndarray, event: np.ndarray) -> float | None:
        """h 일 안 판매율(KM). 추적이 h 에 못 미치면 None."""
        if len(time) == 0 or int(np.sum(time >= self.horizon)) < self.min_at_risk:
            return None
        km = kaplan_meier(time, event)
        s = km.survival_at(self.horizon)
        return float(min(max(1.0 - s, self.floor), 1.0 - self.floor))

    def fit(self, train: pd.DataFrame, time_col: str = "time", event_col: str = "event") -> "CategoryMonthIndex":
        self.table, self.base, self.n = {}, {}, {}
        for k, g in train.groupby(self.key):
            base = self._p(g[time_col].to_numpy(float), g[event_col].to_numpy(int))
            if base is None:
                continue
            self.base[k] = base
            for mth, gm in g.groupby(self.month_col):
                n = len(gm)
                self.n[(k, mth)] = n
                if n < self.min_n:
                    continue
                p = self._p(gm[time_col].to_numpy(float), gm[event_col].to_numpy(int))
                if p is None:
                    continue
                self.table[(k, mth)] = float(n / (n + self.shrink_n) * np.log(p / base))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        keys = zip(df[self.key].to_numpy(), df[self.month_col].to_numpy())
        return np.array([self.table.get(kk, 0.0) for kk in keys], dtype=float)

    def coverage(self, df: pd.DataFrame) -> float:
        """df 행 중 train 표에 (키, 달) 이 있는 비율."""
        keys = zip(df[self.key].to_numpy(), df[self.month_col].to_numpy())
        return float(np.mean([kk in self.table for kk in keys])) if len(df) else float("nan")


# ----------------------------------------------------------------------------------------------- D. 외부 지수
def join_trend_index(df: pd.DataFrame, trend: pd.DataFrame | None, lag_months: int = 1,
                     value_col: str = "search_index", out_col: str = "s_trend_index") -> pd.DataFrame:
    """trend_index 레코드(category_code, period=월 1일, search_index) 를 등록월 − lag_months 의 값으로 조인. 없으면 NaN.

    lag_months ≥ 1 이어야 등록 시점에 확정된 달의 지수만 쓴다(당월 지수는 월말에야 확정 — 누출).
    """
    if lag_months < 1:
        raise ValueError("lag_months 는 1 이상(당월 지수는 등록 시점에 미확정)")
    out = df.copy()
    if trend is None or len(trend) == 0:
        out[out_col] = np.nan
        return out
    t = trend[["category_code", "period", value_col]].copy()
    t["period"] = pd.to_datetime(t["period"]).dt.to_period("M")
    t = t.dropna(subset=[value_col]).groupby(["category_code", "period"], as_index=False)[value_col].mean()
    ref = (pd.to_datetime(out["listed_date"]).dt.to_period("M") - lag_months)
    key = pd.DataFrame({"category_code": out["category_code"].to_numpy(), "period": ref.to_numpy()})
    merged = key.merge(t, on=["category_code", "period"], how="left")
    out[out_col] = merged[value_col].to_numpy(float)
    return out


# ----------------------------------------------------------------------------------------------- 묶음
def add_season_features(df: pd.DataFrame, date_col: str = "listed_date", cat_col: str = "category_code",
                        seasonality_table: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """A + B 층을 df 에 붙인다(열 이름 FEATURE_COLUMNS). C·D 는 train 의존이라 따로 호출."""
    a = calendar_features(df[date_col])
    b = season_state_features(df[cat_col], df[date_col], seasonality_table)
    out = df.reset_index(drop=True).copy()
    for part in (a, b):
        for c in part.columns:
            out[c] = part[c].to_numpy()
    return out
