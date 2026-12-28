"""D023b — src/model/competing_aft.py 테스트 (2026-12-28). 합성 시뮬레이션만 사용."""
import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

from src.eval.survival import aalen_johansen
from src.model import competing_aft as CA
from src.model import duration_linear as DL

SPEC = DL.FeatureSpec(categorical=("condition_grade", "channel"), numeric={"seller_years": "seller_years"})


def _frame(n: int = 3000, seed: int = 5, w_scale: float = 60.0, cutoff_days: float = 120.0, asof: bool = False) -> pd.DataFrame:
    """T ~ lognormal(3.6 + 0.6·[C] − 0.8·[b2b] + 0.3z, σ .6), W ~ exponential(w_scale × e^{0.5·[b2b]}), 관리 절단 cutoff_days.

    status: 먼저 난 사건(sold / withdrawn), 둘 다 cutoff 뒤면 listed. asof=True 면 time_split 처럼 `asof_censored` 열을 두고
    일부 행을 as-of 절단(status 는 원래 값 유지)해 cause_event 가 이를 걸러내는지 본다.
    """
    rng = np.random.default_rng(seed)
    grade = rng.choice(["S", "C"], n, p=[0.6, 0.4])
    channel = rng.choice(["open_market", "b2b"], n, p=[0.7, 0.3])
    z = rng.normal(size=n)
    T = np.exp(3.6 + 0.6 * (grade == "C") - 0.8 * (channel == "b2b") + 0.3 * z + 0.6 * rng.normal(size=n))
    W = rng.exponential(w_scale * np.exp(0.5 * (channel == "b2b")), size=n)
    first = np.minimum(np.minimum(T, W), cutoff_days)
    status = np.where(first == T, "sold", np.where(first == W, "withdrawn", "listed"))
    listed = pd.Timestamp("2026-03-01") + pd.to_timedelta(rng.integers(0, 60, n), unit="D")
    df = pd.DataFrame({
        "category_code": rng.choice(["A-A-A", "B-B-B"], n), "brand_tier": "mid", "condition_grade": grade, "packaging_state": "sealed",
        "size_class": "small", "expiry_class": "none", "channel": channel, "seller_type": "x", "seller_region": "seoul",
        "listed_month": listed.month, "list_price_krw": np.exp(10 + 0.5 * rng.normal(size=n)).astype(int),
        "listed_price_krw": np.exp(9.5 + 0.5 * rng.normal(size=n)).astype(int), "listing_quantity": rng.integers(1, 50, n),
        "listed_date": listed, "acquired_date": listed - pd.to_timedelta(rng.integers(10, 200, n), unit="D"),
        "seller_years": 5.0 + 3.0 * z, "time": np.maximum(first, 0.5), "status": status, "latent_T": T, "latent_W": W,
    })
    df["event"] = (df.status == "sold").astype(int)
    if asof:
        cut = rng.random(n) < 0.2
        df["asof_censored"] = cut
        df.loc[cut, "time"] = df.loc[cut, "time"] * 0.5
        df.loc[cut, "event"] = 0
    return df


def test_cause_codes_and_cause_event_respect_asof():
    df = _frame(500, asof=True)
    c = CA.cause_codes(df.status)
    assert set(np.unique(c)) <= {0, 1, 2}
    assert (c == 1).sum() == (df.status == "sold").sum()
    ev1 = CA.cause_event(df, 1)
    ev2 = CA.cause_event(df, 2)
    assert np.array_equal(ev1, df.event.to_numpy(float))             # time_split 의 event 와 같음
    assert ev2[df.asof_censored.to_numpy()].sum() == 0                  # as-of 절단 행은 철회 사건도 0
    assert ev2.sum() == ((df.status == "withdrawn") & ~df.asof_censored).sum()
    assert np.all(ev1 + ev2 <= 1)


def test_weibull_gradient_matches_numeric_and_recovers_truth():
    rng = np.random.default_rng(1)
    n = 3000
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    T = np.exp(3.0 + 0.5 * X[:, 1]) * rng.weibull(1 / 0.8, size=n)
    ev = (T < 40).astype(float)
    t = np.minimum(T, 40)
    y = np.log(t)
    theta = np.array([2.5, 0.3, 0.1])
    penal = np.array([0.0, 1.0])
    f = lambda th: CA._weibull_nll_grad(th, X, y, ev, 0.0, penal)[0]
    g = CA._weibull_nll_grad(theta, X, y, ev, 0.0, penal)[1]
    assert np.abs(g - optimize.approx_fprime(theta, f, 1e-6)).max() < 1e-2
    r = CA.fit_weibull_aft(X, t, ev, ["intercept", "x"])
    assert r.beta[0] == pytest.approx(3.0, abs=0.05)
    assert r.beta[1] == pytest.approx(0.5, abs=0.05)
    assert r.sigma == pytest.approx(0.8, abs=0.05)
    assert np.all(np.isfinite(r.se)) and np.all(r.se > 0)
    # exponential 자료면 σ ≈ 1
    Te = rng.exponential(np.exp(3.0 + 0.5 * X[:, 1]))
    re = CA.fit_weibull_aft(X, Te, np.ones(n), ["intercept", "x"])
    assert re.sigma == pytest.approx(1.0, abs=0.05)


def test_simpson_weights_integrate_polynomials():
    u = np.linspace(0, 2, 601)
    w = CA.simpson_weights(len(u), float(u[1] - u[0]))
    assert (u ** 3) @ w == pytest.approx(4.0, abs=1e-9)
    w_even = CA.simpson_weights(600, float(u[1] - u[0]))
    assert w_even.sum() == pytest.approx((u[1] - u[0]) * 599, abs=1e-12)
    assert np.all(CA.simpson_weights(1, 0.1) == 0)


def test_cif_identities_and_no_competing_limit():
    df = _frame(2000)
    m = CA.fit_competing_aft(df, SPEC)
    for h in (30, 60, 120):
        cif = m.predict_cif(df, h)
        net = m.predict_net(df, h)
        cif_w = m.predict_cif_cause(df, h, 2)
        free = m.predict_event_free(df, h)
        assert np.all(cif <= net + 1e-9)                                    # CIF ≤ 순 확률
        assert np.all((cif >= 0) & (cif <= 1))
        assert np.abs(cif + cif_w + free - 1.0).max() < 2e-3                 # 전 원인 CIF 합 + 무사건 = 1 (적분 오차 내)
    # 경쟁 원인이 사실상 없으면(철회 중앙값을 10^6 배로) CIF → 순 확률
    far = CA.CompetingAFT(sale=m.sale, competing={2: CA.CauseModel(2, m.competing[2].enc, m.competing[2].fit, m.competing[2].dist)})
    far.competing[2].fit.beta = far.competing[2].fit.beta.copy()
    far.competing[2].fit.beta[0] += np.log(1e6)
    assert np.abs(far.predict_cif(df, 60) - far.predict_net(df, 60)).max() < 1e-3
    # lognormal 판매 모델의 순 확률은 LinearAFT.predict_prob 와 같은 정의
    lin = DL.LinearAFT(enc=m.sale.enc, fit=m.sale.fit)
    assert np.abs(m.predict_net(df, 60) - lin.predict_prob(df, 60)).max() < 1e-12
    assert np.abs(m.predict_median(df) - lin.predict_median(df)).max() < 1e-9


def test_cif_matches_aalen_johansen_and_weibull_withdraw_is_exponential():
    train = _frame(4000, seed=7)
    test = _frame(3000, seed=8)
    m = CA.fit_competing_aft(train, SPEC, dist_withdraw="weibull")
    assert m.competing[2].dist == "weibull"
    assert m.competing[2].sigma == pytest.approx(1.0, abs=0.08)           # W 는 exponential
    assert m.competing[2].fit.coef("channel=b2b") == pytest.approx(0.5, abs=0.12)
    assert m.sale.fit.coef("condition_grade=C") == pytest.approx(0.6, abs=0.08)
    cause = CA.cause_codes(test.status)
    for h in (30, 60):
        aj = aalen_johansen(test.time.to_numpy(), cause, causes=(1, 2))
        pred_cif = m.predict_cif(test, h).mean()
        pred_net = m.predict_net(test, h).mean()
        true_cif = aj.cif_at(1, h)
        # 모집단 평균 CIF 가 AJ 와 맞고, 순 확률은 그보다 뚜렷이 큼
        assert pred_cif == pytest.approx(true_cif, abs=0.02)
        assert pred_net > true_cif + 0.03
    # 행별 정답: 잠재 T·W 로 "h 안에 판매" 의 실제 발생을 알 수 있으므로 CIF 가 순 확률보다 Brier 가 좋아야 한다
    y60 = ((test.latent_T <= 60) & (test.latent_T < test.latent_W)).to_numpy(float)
    b_cif = np.mean((m.predict_cif(test, 60) - y60) ** 2)
    b_net = np.mean((m.predict_net(test, 60) - y60) ** 2)
    assert b_cif < b_net


def test_fit_competing_aft_rejects_label_mismatch_and_bad_dist():
    df = _frame(500)
    bad = df.copy()
    bad["event"] = 1 - bad["event"]
    with pytest.raises(ValueError):
        CA.fit_competing_aft(bad, SPEC)
    with pytest.raises(ValueError):
        CA.fit_competing_aft(df, SPEC, dist_withdraw="gamma")
    m = CA.fit_competing_aft(df, SPEC, include_disposed=False)
    assert set(m.models) == {1, 2}
    cm = m.predict_cif_median(df.head(50))
    assert cm.shape == (50,) and np.all(np.isnan(cm) | (cm > 0))
    assert m.sale.coef_table().iloc[0]["cause"] == 1
