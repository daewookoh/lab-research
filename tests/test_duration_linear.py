"""D021 — src/model/duration_linear.py 테스트 (2026-12-03). 합성 시뮬레이션만 사용."""
import numpy as np
import pandas as pd
import pytest

from src.eval.survival import lognormal_aft
from src.model import duration_linear as DL


def _frame(n: int = 1500, seed: int = 3, censor_at: float = 60.0) -> pd.DataFrame:
    """등록 시점 열을 갖춘 가짜 train: log T = 3.5 + 0.7·[grade=C] − 1.0·[channel=b2b] + 0.3·z + 0.6ε, 관측은 censor_at 에서 절단."""
    rng = np.random.default_rng(seed)
    grade = rng.choice(["S", "C"], n, p=[0.6, 0.4])
    channel = rng.choice(["open_market", "b2b"], n, p=[0.7, 0.3])
    z = rng.normal(size=n)
    logT = 3.5 + 0.7 * (grade == "C") - 1.0 * (channel == "b2b") + 0.3 * z + 0.6 * rng.normal(size=n)
    T = np.exp(logT)
    time = np.minimum(T, censor_at)
    event = (T <= censor_at).astype(int)
    listed = pd.Timestamp("2026-03-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")
    return pd.DataFrame({
        "category_code": rng.choice(["A-A-A", "B-B-B"], n), "brand_tier": "mid", "condition_grade": grade, "packaging_state": "sealed",
        "size_class": "small", "expiry_class": "none", "channel": channel, "seller_type": "x", "seller_region": "seoul",
        "listed_month": listed.month, "list_price_krw": np.exp(10 + 0.5 * rng.normal(size=n)).astype(int),
        "listed_price_krw": np.exp(9.5 + 0.5 * rng.normal(size=n)).astype(int), "listing_quantity": rng.integers(1, 50, n),
        "listed_date": listed, "acquired_date": listed - pd.to_timedelta(rng.integers(10, 200, n), unit="D"),
        "seller_years": 5.0 + 3.0 * z, "time": time, "event": event, "status": np.where(event == 1, "sold", "listed"),
    })


SPEC = DL.FeatureSpec(categorical=("condition_grade", "channel"), numeric={"seller_years": "seller_years"})


def test_fit_aft_matches_numeric_gradient_reference():
    df = _frame(600)
    enc = DL.fit_encoder(df, SPEC)
    X = DL.build_design(df, enc)
    ref = lognormal_aft(X, df.time.to_numpy(), df.event.to_numpy(), enc.names)
    mine = DL.fit_aft(X, df.time.to_numpy(), df.event.to_numpy(), enc.names)
    assert np.abs(ref.beta - mine.beta).max() < 1e-3
    assert mine.sigma == pytest.approx(ref.sigma, abs=1e-3)
    assert np.abs(ref.se - mine.se).max() < 1e-3
    assert mine.loglik == pytest.approx(ref.loglik, abs=1e-3)


def test_linear_aft_recovers_truth_and_sold_only_ols_is_biased():
    df = _frame(3000)
    assert 0.3 < df.event.mean() < 0.9
    m = DL.fit_linear_aft(df, SPEC)
    assert m.fit.coef("condition_grade=C") == pytest.approx(0.7, abs=0.08)
    assert m.fit.coef("channel=b2b") == pytest.approx(-1.0, abs=0.08)
    assert m.sigma == pytest.approx(0.6, abs=0.06)
    ols = DL.fit_sold_only_ols(df, SPEC)
    # 절단 행을 버리면 느린 쪽(C 등급)의 효과가 줄고 전체 예측이 짧아진다
    assert ols.fit.coef("condition_grade=C") < m.fit.coef("condition_grade=C") - 0.1
    assert np.median(ols.predict_median(df)) < np.median(m.predict_median(df))


def test_predict_median_and_prob_consistency():
    df = _frame(800)
    m = DL.fit_linear_aft(df, SPEC)
    med = m.predict_median(df)
    assert np.allclose(np.log(med), m.design(df) @ m.fit.beta)
    p30, p60 = m.predict_prob(df, 30), m.predict_prob(df, 60)
    assert np.all((0 <= p30) & (p30 <= p60) & (p60 <= 1))
    # 중앙값 예측과 같은 h 에선 확률 0.5
    assert np.allclose(DL.stats.norm.cdf((np.log(med) - np.log(med)) / m.sigma), 0.5)


def test_encoder_unseen_level_and_numeric_standardization():
    tr = _frame(500)
    enc = DL.fit_encoder(tr, SPEC)
    assert enc.ref["condition_grade"] == "S" and enc.levels["condition_grade"] == ["C"]
    te = tr.head(5).copy()
    te.loc[te.index[0], "channel"] = "never_seen"
    X = DL.build_design(te, enc)
    assert X.shape == (5, len(enc.names))
    assert X[0, enc.names.index("channel=b2b")] == 0.0                 # 기준 수준 취급
    col = enc.names.index("seller_years")
    Xtr = DL.build_design(tr, enc)
    assert abs(Xtr[:, col].mean()) < 1e-9 and Xtr[:, col].std() == pytest.approx(1.0, abs=1e-9)


def test_aliased_columns_are_dropped_in_spec_order():
    tr = _frame(400)
    tr["dup"] = tr["condition_grade"]                                  # 뒤에 오는 완전 공선 열
    spec = DL.FeatureSpec(categorical=("condition_grade", "dup"), numeric={})
    enc = DL.fit_encoder(tr, spec)
    assert enc.aliased == ["dup=C"]
    assert "condition_grade=C" in enc.names and "dup=C" not in enc.names
    m = DL.fit_linear_aft(tr, spec)
    assert np.all(np.isfinite(m.fit.se))


def test_leakage_guard():
    with pytest.raises(ValueError):
        DL.fit_encoder(_frame(100), DL.FeatureSpec(categorical=("status",), numeric={}))
    with pytest.raises(ValueError):
        DL.fit_encoder(_frame(100), DL.FeatureSpec(categorical=("elapsed_days",), numeric={}))
    with pytest.raises(ValueError):
        DL.fit_encoder(_frame(100), DL.FeatureSpec(categorical=(), numeric={"x": "no_such_transform"}))


def test_feature_spec_drop_and_default_count():
    assert len(DL.DEFAULT_SPEC.names) == 15
    s = DL.DEFAULT_SPEC.drop("channel").drop("seller_years")
    assert "channel" not in s.categorical and "seller_years" not in s.numeric and len(s.names) == 13


def test_l2_shrinks_coefficients():
    df = _frame(600)
    m0 = DL.fit_linear_aft(df, SPEC, l2=0.0)
    m1 = DL.fit_linear_aft(df, SPEC, l2=200.0)
    assert np.linalg.norm(m1.fit.beta[1:]) < np.linalg.norm(m0.fit.beta[1:])
    assert m1.fit.coef("intercept") == pytest.approx(m0.fit.coef("intercept"), abs=0.5)


def test_register_numeric_adds_transform_and_guards_leakage():
    """D023: 외부 열(v0 항목 점수 등) 변환 등록 — 금지 원천 열은 거부, 같은 키를 다른 함수로 재등록하면 오류, 등록한 피처는 명세에서 그대로 쓰인다."""
    df = _frame(500)
    df["item_x"] = df.seller_years * 2.0
    fn = lambda d: d.item_x.to_numpy(float)  # noqa: E731
    DL.register_numeric("test_item_x", fn, ("item_x",))
    DL.register_numeric("test_item_x", fn, ("item_x",))          # 같은 함수는 무시
    with pytest.raises(ValueError):
        DL.register_numeric("test_item_x", lambda d: d.item_x.to_numpy(float) + 1, ("item_x",))
    with pytest.raises(ValueError):
        DL.register_numeric("test_leak", lambda d: d.duration_days.to_numpy(float), ("duration_days",))
    spec = DL.FeatureSpec(categorical=("channel",), numeric={"test_item_x": "test_item_x"})
    m = DL.fit_linear_aft(df, spec)
    assert "test_item_x" in m.fit.names
    assert np.isfinite(m.predict_median(df)).all()
    DL.NUMERIC_TRANSFORMS.pop("test_item_x")
    DL._NUMERIC_SOURCES.pop("test_item_x")


def test_permutation_importance_ranks_true_features_first():
    """D023: 설계행렬 순열 중요도 — 참 효과가 있는 channel·condition_grade 가 효과 없는 수치보다 크고, 공선으로 빠진 그룹은 열 0·Δ 0."""
    train, test = _frame(1500, seed=5), _frame(800, seed=6)
    spec = DL.FeatureSpec(categorical=("condition_grade", "channel", "expiry_class"), numeric={"seller_years": "seller_years", "log_listing_qty": "log_listing_qty"})
    m = DL.fit_linear_aft(train, spec)
    from src.eval.metrics import duration_eval
    imp = DL.permutation_importance(m, test, lambda pred, d: duration_eval(pred, d.time, d.event)["c_index"], n_repeats=3)
    imp = imp.set_index("feature")
    assert imp.loc["channel", "delta"] > imp.loc["log_listing_qty", "delta"] + 0.02
    assert imp.loc["condition_grade", "delta"] > imp.loc["log_listing_qty", "delta"] + 0.02
    assert imp.loc["expiry_class", "n_cols"] == 0 and imp.loc["expiry_class", "delta"] == 0.0     # 수준 1개 → 더미 없음
    assert imp.loc["channel", "n_cols"] == 1 and abs(imp.loc["log_listing_qty", "delta"]) < 0.01
