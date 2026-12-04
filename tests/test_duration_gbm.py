"""D022 — src/model/duration_gbm.py 테스트 (2026-12-04). 합성 시뮬레이션만 사용."""
import numpy as np
import pandas as pd
import pytest

from src.eval import metrics as M
from src.model import duration_gbm as G
from src.model import duration_linear as DL
from tests.test_duration_linear import SPEC, _frame


def _with_seller(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    out["seller_id"] = rng.choice([f"s{i}" for i in range(40)], len(df))
    return out


def test_expand_person_period_labels_and_weights():
    grid = (0, 10, 20, 30)
    t = np.array([5.0, 15.0, 25.0, 35.0, 20.0, 12.0])
    e = np.array([1, 1, 0, 1, 0, 0])
    rows, ks, ys, ws = G.expand_person_period(t, e, grid, partial="half")
    pp = pd.DataFrame({"row": rows, "k": ks, "y": ys, "w": ws}).sort_values(["row", "k"]).reset_index(drop=True)
    # 행 0: sold 5일 → 구간 0 라벨 1 ; 행 1: sold 15 → (0,0),(1,1) ; 행 3: sold 35 > 30 → 마지막 구간에 1
    assert pp[pp.row == 0].y.tolist() == [1]
    assert pp[pp.row == 1][["k", "y"]].values.tolist() == [[0, 0], [1, 1]]
    assert pp[pp.row == 3][["k", "y"]].values.tolist() == [[0, 0], [1, 0], [2, 1]]
    # 행 2: 절단 25 → 구간 0·1 완전(0, w1), 구간 2 부분(0, w.5) ; 행 4: 절단 정확히 20 → 구간 0·1 완전, 구간 2 없음
    assert pp[pp.row == 2][["k", "y", "w"]].values.tolist() == [[0, 0, 1.0], [1, 0, 1.0], [2, 0, 0.5]]
    assert pp[pp.row == 4][["k", "w"]].values.tolist() == [[0, 1.0], [1, 1.0]]
    assert int(ys.sum()) == int(e.sum())
    _, _, _, w_ex = G.expand_person_period(t, e, grid, partial="exclude")
    _, _, _, w_in = G.expand_person_period(t, e, grid, partial="include")
    assert (w_ex == 1).all() and (w_in == 1).all() and len(w_ex) < len(w_in) == len(ws)
    with pytest.raises(ValueError):
        G.expand_person_period(t, e, grid, partial="other")


def test_hazard_matches_life_table_without_features():
    """피처가 없고 트리가 분할할 게 interval_start 뿐이면 구간별 위험률 ≈ 가중 생명표 추정치."""
    df = _frame(3000, seed=1)
    spec = DL.FeatureSpec(categorical=(), numeric={})
    m = G.fit_gbm_hazard(df, spec, params={"max_iter": 300, "learning_rate": 0.1, "min_samples_leaf": 5, "max_leaf_nodes": 7})
    h = m.predict_hazard(df.head(1))[0]
    rows, ks, ys, ws = G.expand_person_period(df.time.to_numpy(), df.event.to_numpy())
    for k in range(len(G.GRID) - 1):
        if (ks == k).sum() >= 50:
            lt = np.average(ys[ks == k], weights=ws[ks == k])
            assert abs(h[k] - lt) < 0.03


def test_survival_median_prob_consistency():
    df = _frame(1200, seed=2)
    m = G.fit_gbm_hazard(df, SPEC)
    S = m.predict_survival(df.head(50))
    assert S.shape == (50, m.n_intervals)
    assert (np.diff(S, axis=1) <= 1e-12).all() and (S >= 0).all() and (S <= 1).all()
    med = m.predict_median(df.head(50))
    p_at_med = m.predict_prob(df.head(50), 1.0)            # 1일 안 판매 확률은 중앙값 확률보다 작아야 함
    assert (p_at_med < 0.5).all()
    for i in (0, 7, 23):
        # P(T ≤ 중앙값) ≈ .5 (보간이라 근사)
        p = 1.0 - m._survival_at(S[i:i + 1], float(med[i]))[0]
        assert abs(p - 0.5) < 0.02
    assert (m.predict_prob(df.head(50), 30) <= m.predict_prob(df.head(50), 60) + 1e-12).all()
    assert (med > 0).all() and (med <= G.MAX_DAYS).all()


def test_recovers_direction_of_effects_and_beats_constant():
    df = _frame(2500, seed=4)
    m = G.fit_gbm_hazard(df, SPEC, params={"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 7, "min_samples_leaf": 50})
    med = m.predict_median(df)
    assert np.median(med[df.channel == "b2b"]) < np.median(med[df.channel == "open_market"])     # b2b 가 빠름(β −1.0)
    assert np.median(med[df.condition_grade == "C"]) > np.median(med[df.condition_grade == "S"])  # C 등급이 느림(+0.7)
    c = M.duration_eval(med, df.time, df.event)["c_index"]
    lin = DL.fit_linear_aft(df, SPEC)
    c_lin = M.duration_eval(lin.predict_median(df), df.time, df.event)["c_index"]
    assert c > 0.65 and c > c_lin - 0.03


def test_unseen_category_level_is_missing_branch_not_error():
    df = _frame(800, seed=5)
    m = G.fit_gbm_hazard(df, SPEC)
    new = df.head(5).copy()
    new["condition_grade"] = "Z"
    F = m.frame(new)
    assert F.condition_grade.isna().all()
    assert np.isfinite(m.predict_median(new)).all()


def test_seller_encoder_oof_and_shrinkage():
    df = _with_seller(_frame(1500, seed=6))
    enc, oof = G.fit_seller_encoder(df, m=10.0, min_n=3, n_folds=5, seed=0)
    assert len(oof) == len(df) and np.isfinite(oof).all()
    full = enc.transform(df)
    assert not np.allclose(oof, full)                       # OOF 값은 전체 통계와 달라야 함(자기 행 제외)
    # 판매자가 많을수록 전체 중앙값에서 멀어질 수 있고, 모르는 판매자는 전체 중앙값
    other = df.head(3).copy()
    other["seller_id"] = "unknown"
    assert np.allclose(enc.transform(other), enc.global_log_med)
    m = G.fit_gbm_hazard(df, SPEC, seller_te=True)
    assert "seller_te" in m.feature_names
    assert np.isfinite(m.predict_median(df.head(10))).all()


def test_forbidden_columns_rejected():
    df = _frame(300)
    bad = DL.FeatureSpec(categorical=("condition_grade", "elapsed_days"), numeric={})
    df["elapsed_days"] = 10
    with pytest.raises(ValueError):
        G.fit_gbm_hazard(df, bad)


def test_inner_time_split_respects_outer_asof():
    df = _frame(2000, seed=7)
    outer = pd.Timestamp("2026-04-15")
    tr = df[df.listed_date < outer].copy()
    end = tr.listed_date + pd.to_timedelta(tr.time, unit="D")
    fut = end >= outer
    tr.loc[fut, "time"] = (outer - tr.listed_date[fut]).dt.days.astype(float)
    tr.loc[fut, "event"] = 0
    isp = G.inner_time_split(tr, "2026-03-20", 10, outer)
    assert (isp.train.listed_date < pd.Timestamp("2026-03-20")).all()
    assert (isp.test.listed_date >= pd.Timestamp("2026-03-20")).all() and (isp.test.listed_date <= outer - pd.Timedelta(days=10)).all()
    # inner-val 라벨은 outer as-of 라벨 그대로, inner-train 은 inner cutoff 에서 다시 절단
    assert isp.test.time.max() <= (outer - pd.Timestamp("2026-03-20")).days
    assert (isp.train.time <= (pd.Timestamp("2026-03-20") - isp.train.listed_date).dt.days + 1e-9).all()
    assert isp.train.event.sum() <= tr.event.sum()


def test_sold_only_gbm_runs_and_is_biased_short():
    df = _frame(2000, seed=8, censor_at=40.0)
    so = G.fit_sold_only_gbm(df, SPEC)
    m = G.fit_gbm_hazard(df, SPEC)
    assert np.median(so.predict_median(df)) < np.median(m.predict_median(df))     # 절단을 버리면 짧은 쪽으로
