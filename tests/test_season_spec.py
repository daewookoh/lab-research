"""D028 — 시즌 명세(SEASON_SPEC)·ensure_season 테스트 (2026-12-14). 합성 시뮬레이션만 사용."""
import numpy as np
import pandas as pd
import pytest

from src.features import season as F
from src.model import duration_gbm as DG
from src.model import duration_linear as DL
from src.model import grade_clf as GC


def _frame(n: int = 1200, seed: int = 11, censor_at: float = 60.0) -> pd.DataFrame:
    """실제 소분류 코드(categories.yaml) 두 개 — 여름 시즌(FD-PR-BEV: summer|holiday) vs 시즌 없음(FD-PR-RTE). 제철 등록이 빠르게 팔린다."""
    rng = np.random.default_rng(seed)
    cat = rng.choice(["FD-PR-BEV", "FD-PR-RTE"], n)
    listed = pd.Timestamp("2026-03-01") + pd.to_timedelta(rng.integers(0, 150, n), unit="D")       # 3~7월
    b = F.season_state_features(cat, listed)
    eff = np.select([b.s_season_state == "in_season", b.s_season_state == "near_season"], [-0.7, -0.4], 0.0)
    logT = 3.6 + eff + 0.5 * rng.normal(size=n)
    T = np.exp(logT)
    time = np.minimum(T, censor_at)
    event = (T <= censor_at).astype(int)
    return pd.DataFrame({
        "category_code": cat, "brand_tier": "mid", "condition_grade": rng.choice(["S", "C"], n), "packaging_state": "sealed",
        "size_class": "small", "expiry_class": "none", "channel": rng.choice(["open_market", "b2b"], n), "seller_type": "x", "seller_region": "seoul",
        "listed_month": listed.month, "list_price_krw": np.exp(10 + 0.5 * rng.normal(size=n)).astype(int),
        "listed_price_krw": np.exp(9.5 + 0.5 * rng.normal(size=n)).astype(int), "listing_quantity": rng.integers(1, 50, n),
        "listed_date": listed, "acquired_date": listed - pd.to_timedelta(rng.integers(10, 200, n), unit="D"),
        "seller_years": 5.0 + rng.normal(size=n), "time": time, "event": event, "status": np.where(event == 1, "sold", "listed"),
    })


def test_spec_shapes_and_default_unchanged():
    assert len(DL.SPEC_D021.names) == 15 and "listed_month" in DL.SPEC_D021.categorical
    assert len(DL.SEASON_SPEC.names) == 16 and "listed_month" not in DL.SEASON_SPEC.names
    assert "s_season_state" in DL.SEASON_SPEC.categorical and DL.SEASON_SPEC.numeric["s_months_to_season"] == "s_months_to_season"
    assert DL.DEFAULT_SPEC is DL.SPEC_D021          # 교체는 연구책임자 승인 후(12-11 질문 12)
    assert "s_months_to_season" in DL.NUMERIC_TRANSFORMS and DL._NUMERIC_SOURCES["s_months_to_season"] == ("category_code", "listed_date", "s_months_to_season")


def test_ensure_season_adds_columns_once_and_matches_feature_module():
    df = _frame(300)
    assert not any(c in df.columns for c in DL.SEASON_COLUMNS)
    out = DL.ensure_season(df)
    assert all(c in out.columns for c in DL.SEASON_COLUMNS) and not any(c in df.columns for c in DL.SEASON_COLUMNS)   # 원본 불변
    ref = F.season_state_features(df.category_code, df.listed_date)
    assert list(out.s_season_state) == list(ref.s_season_state) and list(out.s_months_to_season) == list(ref.s_months_to_season)
    assert DL.ensure_season(out) is out            # 이미 있으면 그대로
    pre = out.copy(); pre["s_months_to_season"] = 99
    assert DL.ensure_season(pre) is pre and (DL._s_months_to_season(pre) == 99).all()   # 있는 열을 덮어쓰지 않음
    with pytest.raises(KeyError):
        DL.ensure_season(df.drop(columns=["category_code"]))


def test_linear_aft_season_spec_without_precomputed_columns():
    df = _frame(1500)
    m = DL.fit_linear_aft(df, DL.SEASON_SPEC)
    assert "s_months_to_season" in m.enc.names and any(n.startswith("s_season_state=") for n in m.enc.names)
    assert "s_season_state=neutral" in m.enc.aliased or "s_season_state=neutral" not in m.enc.all_names   # neutral ⇔ 시즌 없는 소분류 → 공선 제외
    pre = DL.ensure_season(df)
    np.testing.assert_allclose(m.predict_median(df), m.predict_median(pre))         # 열을 미리 붙여도 같은 예측
    # 범주·수치판을 같이 넣으면 계수가 둘로 나뉘므로(months 0 ⇔ in_season) 복원은 범주만 넣은 명세로 확인: in −.7 / near −.4 (기준 off_season)
    mc = DL.fit_linear_aft(df, DL.SEASON_SPEC.drop("s_months_to_season"))
    assert mc.fit.coef("s_season_state=in_season") == pytest.approx(-0.7, abs=0.15)
    assert mc.fit.coef("s_season_state=near_season") == pytest.approx(-0.4, abs=0.15)
    assert m.fit.loglik == pytest.approx(mc.fit.loglik, abs=3.0)          # 수치판은 범주판 위에 새 정보를 거의 더하지 않음
    base = DL.fit_linear_aft(df, DL.SPEC_D021)
    assert m.fit.loglik > base.fit.loglik + 20


def test_gbm_hazard_and_hgb_grade_accept_season_spec():
    df = _frame(900)
    g = DG.fit_gbm_hazard(df, DL.SEASON_SPEC, params={"max_iter": 60, "learning_rate": 0.1, "min_samples_leaf": 30})
    assert "s_season_state" in g.feature_names and "s_months_to_season" in g.feature_names and "listed_month" not in g.feature_names
    p = g.predict_median(df)
    pre = DL.ensure_season(df)
    np.testing.assert_allclose(p, g.predict_median(pre))
    ins = (pre.s_season_state == "in_season").to_numpy()
    assert np.median(p[ins]) < np.median(p[pre.s_season_state == "off_season"])     # 제철 등록이 더 빠르다
    y = np.where(df.event == 1, np.where(df.time <= 30, "A", "B"), None).astype(object)
    h = GC.fit_hgb_grade(df, y, DL.SEASON_SPEC, params={"max_iter": 15, "max_leaf_nodes": 7})
    assert h.predict_proba(df).shape == (len(df), 4)       # 서열 로지스틱은 fit_encoder 경로라 위 선형 테스트가 덮음


def test_season_spec_rejects_forbidden_and_unknown_category():
    df = _frame(200)
    bad = DL.FeatureSpec(categorical=DL.SEASON_SPEC.categorical + ("season_state",), numeric=DL.SEASON_SPEC.numeric)   # 생성기 오라클 열
    with pytest.raises(ValueError):
        DL.fit_encoder(df, bad)
    df2 = df.copy(); df2.loc[0, "category_code"] = "ZZ-ZZ-ZZZ"
    with pytest.raises(ValueError):
        DL.fit_linear_aft(df2, DL.SEASON_SPEC)
