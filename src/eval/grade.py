"""재유통 등급(A/B/C/D) 라벨·예측 변환 (D024, 2026-12-09).

두 층을 분리한다.
  (1) **라벨** — 관측 결과(판매 시점·철회·회수율)에서 정답 등급을 매긴다: `outcome_grade`.
      등급은 "등록 후 h 일 안에 팔렸는가" 의 사다리(기본 30/60/90일)이며, 마지막 경계(90일)까지 팔리지 않았고
      아직 관측 중(listed·partially_sold, 관측 < 90일)이면 **라벨 불가(None)** 로 둔다 — 절단 행을 빠른 쪽으로 몰지 않기 위해.
      철회·폐기는 "그 등록이 판매 없이 끝났다" 이므로 기본은 D(실패)지만 `withdrawn_as` 로 바꿀 수 있다(Q-D D1 답변 대기).
  (2) **예측 → 등급** — 점수(v0 총점)·중앙값 예측·로그정규 확률에서 등급을 매긴다: `grade_from_cuts`, `grade_probs_lognormal`,
      `argmax_grade`, `tune_cuts`.
평가는 `metrics.classification_report`(macro F1) 에 더해 서열 지표 `ordinal_report`(QWK·단계 MAE·인접 적중)를 쓴다.
"""
from __future__ import annotations

from itertools import product
from typing import Sequence

import numpy as np
from scipy import stats

from src.eval.metrics import classification_report

GRADES: tuple[str, ...] = ("A", "B", "C", "D")
DEFAULT_BOUNDS: tuple[float, ...] = (30.0, 60.0, 90.0)          # A ≤30 / B ≤60 / C ≤90 / D >90(미판매)
FAIL_STATUSES: tuple[str, ...] = ("withdrawn", "disposed")      # 판매 없이 끝난 등록
OPEN_STATUSES: tuple[str, ...] = ("listed", "partially_sold")   # 아직 관측 중


def _arr(x, dtype=float) -> np.ndarray:
    return np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=dtype)


def grade_from_time(t: float, bounds: Sequence[float] = DEFAULT_BOUNDS) -> str:
    """판매기간 t(일) → 등급. bounds 오름차순, t ≤ bounds[i] 인 첫 i 의 등급, 전부 넘으면 마지막 등급."""
    for g, b in zip(GRADES, bounds):
        if t <= b:
            return g
    return GRADES[len(bounds)]


def outcome_grade(time, event, status, bounds: Sequence[float] = DEFAULT_BOUNDS, withdrawn_as: str | None = "D",
                  recovery=None, min_recovery: float | None = None, loss_grade: str = "D") -> np.ndarray:
    """관측 결과 → 정답 등급(object 배열, 라벨 불가는 None).

    - event=1(판매): time 으로 사다리 등급. recovery 와 min_recovery 를 주면 회수율 < min_recovery 인 판매는 loss_grade 로 내린다(L2).
    - event=0 & time > bounds[-1]: 마지막 경계까지 안 팔림 → D (status 무관).
    - event=0 & time ≤ bounds[-1] & status ∈ FAIL_STATUSES: withdrawn_as ("D" 또는 None=라벨 불가).
    - event=0 & time ≤ bounds[-1] & status ∈ OPEN_STATUSES: None (추적 부족).
    """
    t, e = _arr(time), _arr(event, int)
    st = np.asarray(status, dtype=object)
    rec = None if recovery is None else _arr(recovery)
    last = float(bounds[-1])
    out = np.empty(len(t), dtype=object)
    for i in range(len(t)):
        if e[i] == 1:
            g = grade_from_time(t[i], bounds)
            if rec is not None and min_recovery is not None and np.isfinite(rec[i]) and rec[i] < min_recovery:
                g = max(g, loss_grade)      # 문자 순서 A<B<C<D — 한 단계 아래가 아니라 loss_grade 까지
            out[i] = g
        elif t[i] > last:
            out[i] = GRADES[len(bounds)]
        elif st[i] in FAIL_STATUSES:
            out[i] = withdrawn_as
        else:
            out[i] = None
    return out


def grade_from_cuts(x, cuts: Sequence[float], descending: bool = True) -> np.ndarray:
    """점수 x 와 내림차순 경계 cuts(예: v0 의 75/60/45)로 등급. descending=False 면 x 가 작을수록 좋은 양(예: 예측 일수)으로 보고 오름차순 경계."""
    x = _arr(x)
    out = np.empty(len(x), dtype=object)
    for i, v in enumerate(x):
        g = GRADES[len(cuts)]
        for gi, c in zip(GRADES, cuts):
            if (v >= c) if descending else (v <= c):
                g = gi
                break
        out[i] = g
    return out


def grade_probs_lognormal(log_median, sigma: float, bounds: Sequence[float] = DEFAULT_BOUNDS, floor_days: float = 0.5) -> np.ndarray:
    """로그정규 AFT 의 (log 중앙값, σ) → 등급별 순(net) 확률 (n × 4): P(T≤b1), P(b1<T≤b2), P(b2<T≤b3), P(T>b3)."""
    mu = _arr(log_median)
    cdf = np.column_stack([stats.norm.cdf((np.log(max(b, floor_days)) - mu) / sigma) for b in bounds])
    probs = np.column_stack([cdf[:, 0], *[cdf[:, i] - cdf[:, i - 1] for i in range(1, len(bounds))], 1.0 - cdf[:, -1]])
    return np.clip(probs, 0.0, 1.0)


def argmax_grade(probs: np.ndarray, weights: Sequence[float] | None = None) -> np.ndarray:
    """등급 확률(n × 4) → 가중 argmax 등급. weights 로 클래스 가중(예: 1/사전확률)을 곱해 소수 등급을 살린다."""
    p = np.asarray(probs, dtype=float)
    if weights is not None:
        p = p * np.asarray(weights, dtype=float)[None, :]
    return np.array([GRADES[i] for i in p.argmax(axis=1)], dtype=object)


def tune_cuts(x, y, descending: bool = True, n_grid: int = 25, qlo: float = 0.02, qhi: float = 0.98) -> tuple[tuple[float, ...], float]:
    """train 에서 macro F1 을 최대로 하는 경계 3개를 분위수 격자(단조 제약)로 전수 탐색. 반환 (cuts, macro_f1).

    격자는 x 의 [qlo, qhi] 분위수 n_grid 점. 조합 C(n_grid, 3) — n_grid 25 면 2,300 조합."""
    x, y = _arr(x), np.asarray(y, dtype=object)
    keep = np.array([v is not None for v in y]) & np.isfinite(x)
    x, y = x[keep], y[keep]
    grid = np.unique(np.quantile(x, np.linspace(qlo, qhi, n_grid)))
    best, best_f1 = None, -1.0
    for combo in product(range(len(grid)), repeat=3):
        if not (combo[0] < combo[1] < combo[2]):
            continue
        cuts = tuple(float(grid[i]) for i in (reversed(combo) if descending else combo))
        f1 = classification_report(y, grade_from_cuts(x, cuts, descending), GRADES)["macro_f1"]
        if f1 > best_f1:
            best, best_f1 = cuts, f1
    return best, best_f1


def ordinal_report(y_true, y_pred, labels: Sequence[str] = GRADES) -> dict:
    """서열 지표: quadratic weighted kappa, 단계 MAE(|rank 차|), 인접 적중률(|rank 차| ≤ 1), 정확 적중률. 라벨 밖 값은 제외."""
    idx = {lab: i for i, lab in enumerate(labels)}
    pairs = [(idx[a], idx[b]) for a, b in zip(y_true, y_pred) if a in idx and b in idx]
    if not pairs:
        return {"n": 0, "qwk": float("nan"), "mae_steps": float("nan"), "adjacent_acc": float("nan"), "accuracy": float("nan")}
    a = np.array([p[0] for p in pairs])
    b = np.array([p[1] for p in pairs])
    k = len(labels)
    O = np.zeros((k, k))
    for i, j in zip(a, b):
        O[i, j] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    den = (W * E).sum()
    qwk = 1.0 - (W * O).sum() / den if den > 0 else float("nan")
    d = np.abs(a - b)
    return {"n": int(len(a)), "qwk": float(qwk), "mae_steps": float(d.mean()), "adjacent_acc": float((d <= 1).mean()),
            "accuracy": float((d == 0).mean())}


def label_counts(y, labels: Sequence[str] = GRADES) -> dict:
    y = np.asarray(y, dtype=object)
    out = {lab: int((y == lab).sum()) for lab in labels}
    out["None"] = int(sum(v is None for v in y))
    return out
