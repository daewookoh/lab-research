"""src/eval/survival.py 테스트 (D010). KM 손계산 대조, OLS·AFT 가 시뮬레이션 정답을 복원하는지."""
import numpy as np
import pytest

from src.eval.survival import design_matrix, kaplan_meier, lognormal_aft, ols


def test_km_hand_computed():
    # 시각 1(사건), 2(절단), 3(사건), 3(사건), 5(절단) → S(1)=4/5, S(3)=4/5*(1-2/3)=4/15
    t = np.array([1, 2, 3, 3, 5])
    e = np.array([1, 0, 1, 1, 0])
    km = kaplan_meier(t, e)
    assert list(km.times) == [1, 3]
    assert km.survival == pytest.approx([0.8, 0.8 * (1 - 2 / 3)])
    assert km.median == 3
    assert km.survival_at(0) == 1.0 and km.survival_at(2.5) == pytest.approx(0.8)


def test_km_no_censoring_matches_empirical_median():
    rng = np.random.default_rng(0)
    t = rng.lognormal(np.log(30), 0.7, 500)
    km = kaplan_meier(t, np.ones(500, int))
    assert km.median == pytest.approx(np.sort(t)[249], rel=1e-9) or km.median == pytest.approx(np.sort(t)[250], rel=1e-9)


def test_km_median_none_when_mostly_censored():
    km = kaplan_meier(np.array([1, 2, 3, 4]), np.array([1, 0, 0, 0]))
    assert km.median is None


def test_design_matrix_shapes_and_names():
    g = np.array(["S", "A", "B", "S"])
    X, names = design_matrix({"grade": (g, "S")}, {"x": np.array([1.0, 2.0, 3.0, 4.0])})
    assert names == ["intercept", "grade=A", "grade=B", "x"]
    assert X.shape == (4, 4)
    X2, names2 = design_matrix({"grade": (g, "S")}, fixed_effects=np.array(["L1", "L2", "L1", "L2"]))
    assert names2[:2] == ["fe:L1", "fe:L2"] and X2[:, 0].tolist() == [1, 0, 1, 0]


def _simulate(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    grade = rng.choice(["S", "A", "B", "C"], n, p=[0.4, 0.3, 0.2, 0.1])
    beta = {"S": 0.0, "A": 0.1, "B": 0.35, "C": 0.7}
    x = rng.normal(0, 0.3, n)
    logT = np.log(30) + np.array([beta[g] for g in grade]) + 1.0 * x + rng.normal(0, 0.7, n)
    T = np.exp(logT)
    C = rng.uniform(1, 150, n)           # 독립 중도절단(관측창)
    time = np.minimum(T, C)
    event = (T <= C).astype(int)
    X, names = design_matrix({"grade": (grade, "S")}, {"x": x})
    return X, names, T, time, event


def test_ols_recovers_on_uncensored():
    X, names, T, _, _ = _simulate()
    fit = ols(X, np.log(T), names)
    assert fit.coef("grade=C") == pytest.approx(0.7, abs=0.08)
    assert fit.coef("x") == pytest.approx(1.0, abs=0.08)
    assert fit.sigma == pytest.approx(0.7, abs=0.05)


def test_aft_recovers_under_censoring_better_than_event_only_ols():
    X, names, T, time, event = _simulate()
    assert 0.3 < event.mean() < 0.9
    naive = ols(X[event == 1], np.log(time[event == 1]), names)
    aft = lognormal_aft(X, time, event, names)
    for term, truth in [("grade=C", 0.7), ("x", 1.0)]:
        assert abs(aft.coef(term) - truth) < abs(naive.coef(term) - truth)
        assert aft.coef(term) == pytest.approx(truth, abs=0.1)
    assert aft.sigma == pytest.approx(0.7, abs=0.06)
    assert aft.loglik is not None and np.all(np.isfinite(aft.se))


# ---------------------------------------------------------------- D012 C-index
def test_concordance_hand_computed():
    from src.eval.survival import concordance_index
    # 시각 1(사건) 2(절단) 3(사건) 4(사건) ; risk 높을수록 빨리 팔린다고 예측
    t = np.array([1, 2, 3, 4]); e = np.array([1, 0, 1, 1])
    # 쌍: (1,2)(1,3)(1,4) + (3,4) = 4쌍. 2(절단)는 3·4 와 비교 불가.
    c, n = concordance_index(t, e, np.array([4.0, 3.0, 2.0, 1.0]))
    assert n == 4 and c == 1.0
    c, n = concordance_index(t, e, np.array([1.0, 2.0, 3.0, 4.0]))
    assert c == 0.0
    c, n = concordance_index(t, e, np.array([1.0, 1.0, 1.0, 1.0]))
    assert c == 0.5


def test_concordance_recovers_signal_under_censoring():
    from src.eval.survival import concordance_index
    rng = np.random.default_rng(3)
    n = 2000
    x = rng.normal(size=n)
    T = np.exp(np.log(30) - 0.6 * x + 0.5 * rng.normal(size=n))   # x 클수록 빨리 팔림
    C = rng.uniform(5, 120, n)
    obs = np.minimum(T, C); ev = (T <= C).astype(int)
    c_true, _ = concordance_index(T, np.ones(n, int), x)
    c_cens, _ = concordance_index(obs, ev, x)
    assert 0.7 < c_true < 0.85
    assert abs(c_cens - c_true) < 0.03            # 절단 반영 C 는 완전관측 C 와 거의 같아야 한다
    c_rand, _ = concordance_index(obs, ev, rng.normal(size=n))
    assert abs(c_rand - 0.5) < 0.03


# ----------------------------------------------------------------------------------------------- D021b (2026-12-02)
def test_aalen_johansen_hand_computed():
    from src.eval.survival import aalen_johansen
    # t=5 판매 / t=10 판매·철회 동시 / t=20 절단 / t=30 판매 / t=40 철회
    t = np.array([5, 10, 10, 20, 30, 40])
    c = np.array([1, 2, 1, 0, 1, 2])
    aj = aalen_johansen(t, c)
    assert list(aj.times) == [5, 10, 30, 40]
    # CIF1: 1/6 → +5/6·1/5 = 1/3 → +1/2·1/2 = 7/12 ; CIF2: 0 → 1/6 → 1/6 → +1/4 = 5/12 ; S: 5/6, 1/2, 1/4, 0
    assert aj.cif[1] == pytest.approx([1 / 6, 1 / 3, 7 / 12, 7 / 12])
    assert aj.cif[2] == pytest.approx([0, 1 / 6, 1 / 6, 5 / 12])
    assert aj.survival == pytest.approx([5 / 6, 1 / 2, 1 / 4, 0])
    assert aj.cif[1] + aj.cif[2] + aj.survival == pytest.approx(np.ones(4))     # 합 = 1
    assert aj.cif_at(1, 4.9) == 0.0 and aj.cif_at(1, 25) == pytest.approx(1 / 3) and aj.survival_at(100) == 0.0
    assert aj.n_by_cause == {1: 3, 2: 2}


def test_aalen_johansen_reduces_to_km_without_competing_and_net_exceeds_cif():
    from src.eval.survival import aalen_johansen, kaplan_meier
    rng = np.random.default_rng(5)
    t = rng.exponential(30, 400).round()
    e = rng.integers(0, 2, 400)
    aj = aalen_johansen(t, e)                                  # 원인 1 뿐
    km = kaplan_meier(t, e)
    assert aj.cif[1] == pytest.approx(1 - km.survival)
    # 경쟁 원인을 넣으면 CIF ≤ 1 − KM(경쟁을 절단으로 본 순 확률)
    c = np.where(e == 1, rng.choice([1, 2], 400, p=[0.6, 0.4]), 0)
    aj2 = aalen_johansen(t, c)
    km_net = kaplan_meier(t, (c == 1).astype(int))
    for h in (10, 30, 60):
        assert aj2.cif_at(1, h) <= 1 - km_net.survival_at(h) + 1e-12


def test_lognormal_event_prob_median_is_half():
    from src.eval.survival import lognormal_event_prob
    p = lognormal_event_prob([60, 30, 120], 1.0, 60)
    assert p[0] == pytest.approx(0.5)
    assert p[1] > 0.5 > p[2]
