"""D056 — 경쟁위험 판매 CIF → 등급 확률(competing_grade_probs) · 철회율 혼합 · 등급 보정 테스트 (2026-12-30). 합성 시뮬레이션만."""
import numpy as np
import pandas as pd
import pytest

from src.eval import grade as G
from src.model import competing_aft as CA
from src.model import grade_clf as GC
from src.model.duration_linear import FeatureSpec
from tests.test_competing_aft import _frame

SPEC = FeatureSpec(categorical=("condition_grade", "channel"), numeric={"seller_years": "seller_years"})


class _StubCIF:
    """predict_cif(df, h) 가 h 에 단조인 가짜 모델 — 행마다 다른 기울기."""

    def __init__(self, rate):
        self.rate = np.asarray(rate, float)

    def predict_cif(self, df, h):
        return 0.8 * (1.0 - np.exp(-self.rate * h))        # 끝내 팔릴 확률 .8 → P(D) ≥ .2


def test_competing_grade_probs_matches_cif_differences_and_sums_to_one():
    stub = _StubCIF([0.01, 0.03, 0.1])
    df = pd.DataFrame(index=range(3))
    p = GC.competing_grade_probs(stub, df, (30.0, 60.0, 90.0))
    assert p.shape == (3, 4)
    assert np.allclose(p.sum(axis=1), 1.0)
    c30, c60, c90 = (stub.predict_cif(df, h) for h in (30, 60, 90))
    assert np.allclose(p[:, 0], c30) and np.allclose(p[:, 1], c60 - c30) and np.allclose(p[:, 2], c90 - c60)
    assert np.allclose(p[:, 3], 1 - c90)
    assert (p[:, 3] >= 0.2 - 1e-9).all()                     # 끝내 안 팔릴 .2 는 D 에 남는다


def test_competing_grade_probs_d_equals_one_minus_cif90_on_fitted_model():
    df = _frame(2500, seed=11)
    m = CA.fit_competing_aft(df, SPEC, dist_withdraw="weibull")
    p = GC.competing_grade_probs(m, df.head(200), G.DEFAULT_BOUNDS)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(p[:, 3], 1.0 - m.predict_cif(df.head(200), 90.0), atol=1e-9)
    # 순(net) 등급 확률은 철회를 절단으로 보므로 D 가 CIF 판보다 작아야 한다(철회가 있는 한)
    net = G.grade_probs_lognormal(np.log(m.predict_median(df.head(200))), m.sale.sigma, G.DEFAULT_BOUNDS)
    assert (p[:, 3] >= net[:, 3] - 1e-9).all()
    assert p[:, 3].mean() > net[:, 3].mean() + 0.02


def test_competing_grade_probs_tracks_l1_d_rate_better_than_net():
    """시뮬레이션 정답(T, W 둘 다 알려짐)으로 L1 라벨을 만들면 CIF 판 P̄(D) 가 순 확률보다 실제 D 비율에 가깝다."""
    df = _frame(4000, seed=3, cutoff_days=400.0)
    m = CA.fit_competing_aft(df, SPEC, dist_withdraw="weibull")
    y = G.outcome_grade(df.time, df.event, df.status, G.DEFAULT_BOUNDS, withdrawn_as="D")
    p_cif = GC.competing_grade_probs(m, df, G.DEFAULT_BOUNDS)
    p_net = G.grade_probs_lognormal(np.log(m.predict_median(df)), m.sale.sigma, G.DEFAULT_BOUNDS)
    s_cif, s_net = GC.prob_scores(p_cif, y), GC.prob_scores(p_net, y)
    true_d = s_cif["true_rate"]["D"]
    assert abs(s_cif["mean_prob"]["D"] - true_d) < abs(s_net["mean_prob"]["D"] - true_d)
    assert s_cif["logloss"] < s_net["logloss"]
    r = GC.class_reliability(p_cif, y, "D")
    assert r["n"] == GC.labeled_mask(y).sum() and 0 <= r["ece"] <= 1 and len(r["bins"]) >= 5
    assert r["ece"] < GC.class_reliability(p_net, y, "D")["ece"]


def test_mix_withdraw_rate_and_reliability_edge_cases():
    p = np.array([[0.5, 0.3, 0.15, 0.05], [0.1, 0.2, 0.3, 0.4]])
    q = GC.mix_withdraw_rate(p, 0.2)
    assert np.allclose(q.sum(axis=1), 1.0)
    assert np.allclose(q[:, 3], 0.8 * p[:, 3] + 0.2)
    assert np.allclose(q[:, :3], 0.8 * p[:, :3])
    # 라벨 None 제외 + 예측이 전부 같아도(분위 경계 1개) 동작
    y = np.array(["A", None, "D", "D"], dtype=object)
    pp = np.tile([0.25, 0.25, 0.25, 0.25], (4, 1))
    r = GC.class_reliability(pp, y, "D", n_bins=4)
    assert r["n"] == 3 and len(r["bins"]) == 1 and abs(r["pred_mean"] - 0.25) < 1e-9 and abs(r["true_rate"] - 2 / 3) < 1e-9
    assert abs(r["ece"] - abs(0.25 - 2 / 3)) < 1e-9
    with pytest.raises(KeyError):
        GC.class_reliability(pp, y, "E")
