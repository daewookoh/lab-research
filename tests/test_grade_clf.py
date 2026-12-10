"""D025 등급 분류 모델 베이스라인 테스트 (합성 소형 데이터)."""
import numpy as np
import pandas as pd
import pytest
from scipy import optimize

from src.eval import grade as G
from src.model import grade_clf as GC
from src.model.duration_linear import FeatureSpec


SPEC = FeatureSpec(categorical=("category_code", "channel"), numeric={"log_price_ratio": "log_price_ratio"})


def _toy(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    cat = rng.choice(["X", "Y", "Z"], n)
    ch = rng.choice(["c1", "c2"], n)
    lp = 10000.0
    ratio = rng.uniform(0.5, 1.0, n)
    mu = np.log(40) + 0.6 * (cat == "Z") - 0.5 * (ch == "c2") + 1.0 * np.log(ratio)
    t = np.exp(mu + 0.5 * rng.normal(size=n))
    status = np.where(rng.uniform(size=n) < 0.15, "withdrawn", "sold")
    event = (status == "sold").astype(int)
    time = np.where(event == 1, t, rng.uniform(5, 80, n))
    df = pd.DataFrame({"category_code": cat, "channel": ch, "list_price_krw": lp, "listed_price_krw": lp * ratio,
                       "time": time, "event": event, "status": status,
                       "listed_date": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 200, n), unit="D")})
    return df, G.outcome_grade(df.time, df.event, df.status)


def test_decide_rules():
    p = np.array([[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4], [0.3, 0.26, 0.24, 0.2]])
    assert list(GC.decide(p, "argmax")) == ["A", "D", "A"]
    assert list(GC.decide(p, "median")) == ["B", "C", "B"]
    assert list(GC.decide(p, "cost", cost=GC.step_cost_matrix(1.0))) == list(GC.decide(p, "median"))   # 절대 비용 = 중앙값
    assert list(GC.decide(p, "weights", weights=[1, 1, 1, 5])) == ["C", "D", "D"] or GC.decide(p, "weights", weights=[1, 1, 1, 5])[1] == "D"
    with pytest.raises(ValueError):
        GC.decide(p, "weights")


def test_ordinal_gradient_matches_numeric():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 4))
    y = rng.integers(0, 4, 100)
    th = rng.normal(size=4 + 3)
    g = GC._ord_nll_grad(th, X, y, 0.1)[1]
    num = optimize.approx_fprime(th, lambda t: GC._ord_nll_grad(t, X, y, 0.1)[0], 1e-6)
    assert np.abs(g - num).max() < 1e-3


def test_ordinal_logit_fits_and_probs_sum_to_one():
    df, y = _toy()
    m = GC.fit_ordinal_logit(df, y, SPEC)
    assert m.converged and np.all(np.diff(m.cuts) > 0)
    p = m.predict_proba(df)
    assert p.shape == (len(df), 4) and np.allclose(p.sum(axis=1), 1.0)
    # 할인 폭이 클수록(ratio 작을수록) 빨리 팔림 → log_price_ratio 의 β > 0 (느린 쪽)
    beta = dict(zip(m.names, m.beta))
    assert beta["log_price_ratio"] > 0
    # 서열 median 결정이 다수 클래스보다 낫다
    f1 = GC.classification_report(y[GC.labeled_mask(y)], GC.decide(p, "median")[GC.labeled_mask(y)], GC.GR)["macro_f1"]
    assert f1 > 0.3


def test_multinomial_and_hgb_shapes_and_unlabeled_excluded():
    df, y = _toy()
    y = y.copy()
    y[:50] = None
    mm = GC.fit_multinomial(df, y, SPEC)
    hg = GC.fit_hgb_grade(df, y, SPEC, params={"max_iter": 20})
    assert mm.n_train == hg.n_train == int(GC.labeled_mask(y).sum())
    for m in (mm, hg):
        p = m.predict_proba(df)
        assert p.shape == (len(df), 4) and np.allclose(p.sum(axis=1), 1.0)


def test_full_followup_mask():
    df, _ = _toy()
    m = GC.full_followup_only(df, "2026-07-01", 90)
    assert m.sum() == int((df.listed_date <= pd.Timestamp("2026-04-02")).sum())


def test_tune_weights_improves_or_keeps_train_f1():
    df, y = _toy()
    m = GC.fit_multinomial(df, y, SPEC)
    p = m.predict_proba(df)
    w, f1 = GC.tune_weights(p, y)
    base = GC.classification_report(y[GC.labeled_mask(y)], GC.decide(p, "argmax")[GC.labeled_mask(y)], GC.GR)["macro_f1"]
    assert w[0] == 1.0 and f1 >= base - 1e-9


def test_survival_grade_probs_from_stub():
    class Stub:
        def predict_prob(self, df, h):
            return np.full(len(df), 1 - np.exp(-h / 60.0))
    p = GC.survival_grade_probs(Stub(), pd.DataFrame({"x": [0, 1]}))
    assert p.shape == (2, 4) and np.allclose(p.sum(axis=1), 1.0) and p[0, 3] == pytest.approx(np.exp(-1.5))


def test_prob_scores_keys():
    y = np.array(["A", "D", None], dtype=object)
    s = GC.prob_scores(np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7], [0.25] * 4]), y)
    assert s["n"] == 2 and s["logloss"] == pytest.approx(-np.log(0.7)) and s["true_rate"]["D"] == 0.5
