"""D024 재유통 등급 라벨·변환 테스트."""
import numpy as np
import pytest

from src.eval import grade as G


def test_outcome_grade_ladder_and_unlabeled():
    time = [10, 45, 75, 120, 20, 20, 200, 50]
    event = [1, 1, 1, 1, 0, 0, 0, 0]
    status = ["sold", "sold", "sold", "sold", "listed", "withdrawn", "listed", "partially_sold"]
    y = G.outcome_grade(time, event, status)
    assert list(y) == ["A", "B", "C", "D", None, "D", "D", None]
    y2 = G.outcome_grade(time, event, status, withdrawn_as=None)
    assert y2[5] is None and y2[6] == "D"


def test_outcome_grade_boundaries_inclusive():
    y = G.outcome_grade([30, 31, 60, 61, 90, 91], [1] * 6, ["sold"] * 6)
    assert list(y) == ["A", "B", "B", "C", "C", "D"]


def test_outcome_grade_recovery_downgrade():
    y = G.outcome_grade([10, 10, 10], [1, 1, 1], ["sold"] * 3, recovery=[1.5, 0.8, np.nan], min_recovery=1.0, loss_grade="C")
    assert list(y) == ["A", "C", "A"]


def test_grade_from_cuts_both_directions():
    assert list(G.grade_from_cuts([80, 70, 50, 10], (75, 60, 45))) == ["A", "B", "C", "D"]
    assert list(G.grade_from_cuts([10, 45, 75, 120], (30, 60, 90), descending=False)) == ["A", "B", "C", "D"]


def test_grade_probs_sum_to_one_and_monotone():
    p = G.grade_probs_lognormal(np.log([10.0, 45.0, 200.0]), sigma=0.8)
    assert p.shape == (3, 4)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p[0, 0] > p[2, 0] and p[2, 3] > p[0, 3]
    assert list(G.argmax_grade(p)) == ["A", "B", "D"]
    # 로그정규 꼬리 때문에 중앙값 40일(B 구간)도 argmax 는 A — 중앙값 구간과 argmax 가 다를 수 있음(문서 §3)
    assert G.argmax_grade(G.grade_probs_lognormal(np.log([40.0]), sigma=0.8))[0] == "A"
    # 가중치로 소수 등급을 띄우면 경계 행이 움직인다
    assert G.argmax_grade(p, weights=[1, 1, 1, 50])[1] == "D"


def test_tune_cuts_recovers_separable_cuts():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, 600)
    y = G.grade_from_cuts(x, (75, 60, 45))
    cuts, f1 = G.tune_cuts(x, y, descending=True, n_grid=30)
    assert f1 > 0.9
    assert cuts[0] > cuts[1] > cuts[2]
    assert abs(cuts[0] - 75) < 6 and abs(cuts[2] - 45) < 6


def test_ordinal_report_perfect_and_offset():
    r = G.ordinal_report(["A", "B", "C", "D"], ["A", "B", "C", "D"])
    assert r["qwk"] == pytest.approx(1.0) and r["mae_steps"] == 0 and r["adjacent_acc"] == 1.0
    r2 = G.ordinal_report(["A", "B", "C", "D"] * 5, ["B", "C", "D", "D"] * 5)
    assert r2["adjacent_acc"] == 1.0 and r2["accuracy"] == 0.25 and 0 < r2["qwk"] < 1
    assert G.ordinal_report([], [])["n"] == 0


def test_label_counts_includes_none():
    assert G.label_counts(np.array(["A", None, "D", "D"], dtype=object)) == {"A": 1, "B": 0, "C": 0, "D": 2, "None": 1}
