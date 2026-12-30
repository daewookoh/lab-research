"""D025 — 재유통 등급(A/B/C/D) 분류 모델 베이스라인 (2026-12-10).

D024 에서 정한 정답 등급 L1(`grade.outcome_grade`: 30/60/90일 사다리, 철회=D, 관측<90일 미판매는 라벨 불가)을 타깃으로
세 갈래의 "등급 확률(n × 4)" 을 만들고, 확률 → 등급 **결정 규칙**을 분리해 비교한다.

  (a) 직접 분류 — 라벨 있는 행만으로 학습
      MultinomialGrade   다항 로지스틱(선형 AFT 와 같은 설계행렬 — `duration_linear.Encoder`), 클래스 가중 옵션.
      HGBGrade           HistGradientBoostingClassifier 다중분류(D022 GBM 과 같은 범주 프레임 — `duration_gbm._frame`).
      OrdinalLogit       누적 링크(proportional odds) 서열 로지스틱: P(Y ≤ j | x) = σ(θ_j − xβ), θ 단조는 log 증분으로 보장. 해석적 기울기 MLE.
  (b) 생존 모델의 등급 확률 — 전 행(절단 포함)으로 학습한 D021 선형 AFT·D022 GBM 의 S(t) 를 경계에서 잘라 4 칸으로
      `grade.grade_probs_lognormal`(AFT), `survival_grade_probs`(GBM S 행렬). 둘 다 **순(net)** 확률 — 철회를 절단으로 본 것이라
      L1(철회=D) 라벨과는 정의가 다르다(D 확률 과소). 직접 분류와 비교할 때 이 차이가 드러나야 정상.
      `competing_grade_probs`(D056, 12-30) — D023b 경쟁위험 모델의 **판매 CIF** 를 경계에서 잘라 4 칸으로: P(D) = 1 − CIF(b3) 는
      "b3 일 안에 (철회보다 먼저) 팔리지 않을 확률" 이라 L1(철회=D) 라벨의 정의와 정확히 같다. 전 행(절단 포함) 학습이면서 라벨 정의가 맞는 유일한 확률.
  (c) 결정 규칙 — `decide(probs, rule)`:
      "argmax"   최대 확률 (D024 §2: 로그정규 꼬리 때문에 C 소멸 — 금지 권고)
      "median"   누적확률이 .5 를 처음 넘는 등급 = |등급 차| 절대 비용의 베이즈 결정
      "cost"     비용 행렬(정답 i, 예측 j) 기대비용 최소
      "weights"  클래스 가중 argmax — `tune_weights` 로 train(또는 OOF) macro F1 을 좌표 탐색해 얻은 가중

학습 행 선택: 라벨 있는 행만 쓰면 cutoff 직전 등록은 "빨리 팔린 것(A)·철회(D)" 만 남고 미판매 진행 중은 빠진다(선택 편향).
`full_followup_only(train, cutoff, h)` 로 등록일 ≤ cutoff − h 행만 남기는 옵션을 둔다 — 점검 스크립트에서 둘을 비교.

입력 DataFrame 은 split.time_split 의 train/test. 실데이터 없음 — 합성 v2 로 개발·점검.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import optimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.eval.grade import GRADES, DEFAULT_BOUNDS
from src.eval.metrics import classification_report
from src.model.duration_gbm import CatCodes, _check_spec, _frame
from src.model.duration_linear import DEFAULT_SPEC, Encoder, FeatureSpec, _with_season, build_design, fit_encoder

__all__ = ["labeled_mask", "full_followup_only", "MultinomialGrade", "fit_multinomial", "HGBGrade", "fit_hgb_grade",
           "OrdinalLogit", "fit_ordinal_logit", "survival_grade_probs", "competing_grade_probs", "mix_withdraw_rate", "decide",
           "tune_weights", "step_cost_matrix", "prob_scores", "class_reliability", "DEFAULT_HGB_PARAMS"]

GR = list(GRADES)
_IDX = {g: i for i, g in enumerate(GR)}

#: D022 1차 탐색에서 고른 값에 가깝게(잎 7·lr .03·L2 1), 다중분류라 그루 수는 200.
DEFAULT_HGB_PARAMS: dict = {"learning_rate": 0.03, "max_iter": 200, "max_leaf_nodes": 7, "min_samples_leaf": 50, "l2_regularization": 1.0}


# ----------------------------------------------------------------------------------------------- 학습 행 선택
def labeled_mask(y) -> np.ndarray:
    return np.array([v is not None for v in y], dtype=bool)


def _y_idx(y) -> np.ndarray:
    return np.array([_IDX[v] for v in y], dtype=int)


def full_followup_only(train: pd.DataFrame, cutoff, h_days: int, listed_col: str = "listed_date") -> np.ndarray:
    """등록일 ≤ cutoff − h 인 행 마스크 — 라벨 마지막 경계(h 일)까지 추적이 보장된 행만(선택 편향 제거용)."""
    lim = pd.Timestamp(cutoff) - pd.Timedelta(days=h_days)
    return (pd.to_datetime(train[listed_col]) <= lim).to_numpy()


# ----------------------------------------------------------------------------------------------- (a-1) 다항 로지스틱
@dataclass
class MultinomialGrade:
    enc: Encoder
    clf: LogisticRegression
    n_train: int = 0
    class_weight: object = None

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = build_design(df, self.enc)[:, 1:]          # 절편 열 제외(sklearn 이 자체 절편)
        p = self.clf.predict_proba(X)
        out = np.zeros((len(df), 4))
        for k, c in enumerate(self.clf.classes_):
            out[:, int(c)] = p[:, k]
        return out


def fit_multinomial(train: pd.DataFrame, y_train, spec: FeatureSpec = DEFAULT_SPEC, C: float = 1.0,
                    class_weight: object = None, max_iter: int = 2000) -> MultinomialGrade:
    """라벨 있는 행만으로 다항 로지스틱(L2, C). class_weight="balanced" 면 1/사전확률 가중 우도."""
    keep = labeled_mask(y_train)
    tr = train[keep]
    enc = fit_encoder(tr, spec)
    X = build_design(tr, enc)[:, 1:]
    clf = LogisticRegression(C=C, max_iter=max_iter, class_weight=class_weight)
    clf.fit(X, _y_idx(np.asarray(y_train, dtype=object)[keep]))
    return MultinomialGrade(enc=enc, clf=clf, n_train=int(keep.sum()), class_weight=class_weight)


# ----------------------------------------------------------------------------------------------- (a-2) HistGB 다중분류
@dataclass
class HGBGrade:
    spec: FeatureSpec
    cats: CatCodes
    booster: HistGradientBoostingClassifier
    params: dict
    feature_names: list[str] = field(default_factory=list)
    n_train: int = 0

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        F = _frame(df, self.spec, self.cats, None, None)
        p = self.booster.predict_proba(F[self.feature_names])
        out = np.zeros((len(df), 4))
        for k, c in enumerate(self.booster.classes_):
            out[:, int(c)] = p[:, k]
        return out


def fit_hgb_grade(train: pd.DataFrame, y_train, spec: FeatureSpec = DEFAULT_SPEC, params: dict | None = None,
                  class_weight: object = None, seed: int = 0) -> HGBGrade:
    _check_spec(spec)
    keep = labeled_mask(y_train)
    tr = _with_season(train[keep], spec)
    cats = CatCodes({c: sorted(tr[c].astype(str).unique().tolist()) for c in spec.categorical})
    F = _frame(tr, spec, cats, None, None)
    names = list(F.columns)
    p = {**DEFAULT_HGB_PARAMS, **(params or {})}
    booster = HistGradientBoostingClassifier(
        learning_rate=p["learning_rate"], max_iter=p["max_iter"], max_leaf_nodes=p["max_leaf_nodes"],
        min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2_regularization"],
        categorical_features=[c in spec.categorical for c in names], early_stopping=False, random_state=seed,
        class_weight=class_weight)
    booster.fit(F[names], _y_idx(np.asarray(y_train, dtype=object)[keep]))
    return HGBGrade(spec=spec, cats=cats, booster=booster, params=p, feature_names=names, n_train=int(keep.sum()))


# ----------------------------------------------------------------------------------------------- (a-3) 서열 로지스틱
def _sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _unpack(theta: np.ndarray, k: int):
    """theta = [β(k), c0, d1, d2] → β, 임계 θ_1<θ_2<θ_3 (θ_1 = c0, θ_j = θ_{j−1} + exp(d_{j−1}))."""
    beta = theta[:k]
    c0, d = theta[k], theta[k + 1:]
    cuts = np.concatenate([[c0], c0 + np.cumsum(np.exp(d))])
    return beta, cuts


def _ord_nll_grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray, l2: float):
    n, k = X.shape
    beta, cuts = _unpack(theta, k)
    J = len(cuts) + 1
    eta = X @ beta
    # 상·하 경계: a = θ_y − η (y=J−1 이면 +∞), b = θ_{y−1} − η (y=0 이면 −∞)
    big = 1e6
    cut_hi = np.concatenate([cuts, [big]])
    cut_lo = np.concatenate([[-big], cuts])
    a = cut_hi[y] - eta
    b = cut_lo[y] - eta
    Fa, Fb = _sigmoid(a), _sigmoid(b)
    p = np.maximum(Fa - Fb, 1e-12)
    nll = -float(np.sum(np.log(p))) + 0.5 * l2 * float(beta @ beta)
    fa, fb = Fa * (1 - Fa), Fb * (1 - Fb)
    # d log p / dη = −(fa − fb)/p ; d log p / dθ_j = fa/p [j = y] − fb/p [j = y − 1]
    dlogp_deta = -(fa - fb) / p
    g_beta = X.T @ dlogp_deta * -1.0 + l2 * beta        # nll 의 기울기 = −Σ d log p
    g_cuts = np.zeros(len(cuts))
    hi_idx = y                                            # θ_y 가 존재하면(y < J−1)
    m_hi = y < J - 1
    np.add.at(g_cuts, hi_idx[m_hi], -(fa / p)[m_hi])
    lo_idx = y - 1
    m_lo = y > 0
    np.add.at(g_cuts, lo_idx[m_lo], (fb / p)[m_lo])
    # θ 재매개변수 체인 룰: θ_j = c0 + Σ_{i<j} exp(d_i) → ∂/∂c0 = Σ_j g_j, ∂/∂d_i = exp(d_i) Σ_{j>i} g_j
    g_c0 = float(g_cuts.sum())
    d = theta[k + 1:]
    tail = np.cumsum(g_cuts[::-1])[::-1]                  # Σ_{j≥i} g_j
    g_d = np.exp(d) * tail[1:]
    return nll, np.concatenate([g_beta, [g_c0], g_d])


@dataclass
class OrdinalLogit:
    enc: Encoder
    beta: np.ndarray
    cuts: np.ndarray
    names: list[str]
    l2: float = 0.0
    n_train: int = 0
    converged: bool = True
    loglik: float = float("nan")

    def linear(self, df: pd.DataFrame) -> np.ndarray:
        return build_design(df, self.enc)[:, 1:] @ self.beta

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        eta = self.linear(df)
        cum = np.column_stack([_sigmoid(c - eta) for c in self.cuts])          # P(Y ≤ j), j = 0..2
        cum = np.column_stack([np.zeros(len(eta)), cum, np.ones(len(eta))])
        return np.clip(np.diff(cum, axis=1), 0.0, 1.0)

    def coef_table(self) -> pd.DataFrame:
        """β > 0 이면 η 커짐 → P(Y ≤ j) 작아짐 → 느린(D 쪽) 등급. exp(β) 는 "한 단계 이상 나쁜 등급" 의 누적 오즈비."""
        return pd.DataFrame({"name": self.names, "beta": self.beta, "exp_beta": np.exp(self.beta)})


def fit_ordinal_logit(train: pd.DataFrame, y_train, spec: FeatureSpec = DEFAULT_SPEC, l2: float = 1e-3, maxiter: int = 3000) -> OrdinalLogit:
    """라벨 있는 행만으로 proportional-odds 서열 로지스틱 MLE (L-BFGS-B, 해석적 기울기, β 에 작은 L2)."""
    keep = labeled_mask(y_train)
    tr = train[keep]
    enc = fit_encoder(tr, spec)
    X = build_design(tr, enc)[:, 1:]
    names = enc.names[1:]
    y = _y_idx(np.asarray(y_train, dtype=object)[keep])
    k = X.shape[1]
    # 초기값: β 0, 임계는 사전 누적확률의 로짓
    cum = np.cumsum(np.bincount(y, minlength=4) / len(y))[:3]
    cum = np.clip(cum, 1e-3, 1 - 1e-3)
    th0 = np.log(cum / (1 - cum))
    theta0 = np.concatenate([np.zeros(k), [th0[0]], np.log(np.maximum(np.diff(th0), 1e-3))])
    res = optimize.minimize(_ord_nll_grad, theta0, args=(X, y, l2), jac=True, method="L-BFGS-B",
                            options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-7})
    beta, cuts = _unpack(res.x, k)
    nll = _ord_nll_grad(res.x, X, y, 0.0)[0]
    return OrdinalLogit(enc=enc, beta=beta, cuts=cuts, names=names, l2=l2, n_train=int(keep.sum()), converged=bool(res.success), loglik=-nll)


# ----------------------------------------------------------------------------------------------- (b) 생존 모델 → 등급 확률
def survival_grade_probs(model, df: pd.DataFrame, bounds: Sequence[float] = DEFAULT_BOUNDS) -> np.ndarray:
    """S(t) 를 주는 모델(duration_gbm.GBMHazard: predict_prob(df, h) = 1 − S(h)) → 순(net) 등급 확률 n × 4."""
    cdf = np.column_stack([model.predict_prob(df, float(b)) for b in bounds])
    cdf = np.clip(np.maximum.accumulate(cdf, axis=1), 0.0, 1.0)                 # 단조 보정
    probs = np.column_stack([cdf[:, 0], *[cdf[:, i] - cdf[:, i - 1] for i in range(1, len(bounds))], 1.0 - cdf[:, -1]])
    return np.clip(probs, 0.0, 1.0)


def competing_grade_probs(model, df: pd.DataFrame, bounds: Sequence[float] = DEFAULT_BOUNDS) -> np.ndarray:
    """경쟁위험 모델(competing_aft.CompetingAFT: predict_cif(df, h) = P(T ≤ h, T < W | x)) → L1 정의와 일치하는 등급 확률 n × 4.

    P(A) = CIF(b1), P(B) = CIF(b2) − CIF(b1), P(C) = CIF(b3) − CIF(b2), **P(D) = 1 − CIF(b3)**
    = P(b3 일까지 철회가 먼저) + P(b3 일까지 무사건) + (폐기가 모델에 없으면 폐기도 '무사건' 쪽) — L1 의 D(철회·미판매) 와 같은 사건.
    CIF 는 h 에 단조 증가지만 수치 적분 오차 방지로 단조 보정한다. 순(net) 확률과 달리 D 를 과소 예측하지 않아야 정상.
    """
    cif = np.column_stack([model.predict_cif(df, float(b)) for b in bounds])
    cif = np.clip(np.maximum.accumulate(cif, axis=1), 0.0, 1.0)
    probs = np.column_stack([cif[:, 0], *[cif[:, i] - cif[:, i - 1] for i in range(1, len(bounds))], 1.0 - cif[:, -1]])
    return np.clip(probs, 0.0, 1.0)


def mix_withdraw_rate(probs_net: np.ndarray, w_rate: float) -> np.ndarray:
    """D025 §3 의 상수 철회율 혼합 P' = (1 − w)·P_net + w·1[D] — 순 확률을 L1 쪽으로 옮기는 가장 단순한 보정(비교 기준선)."""
    p = np.asarray(probs_net, dtype=float) * (1.0 - w_rate)
    p[:, -1] += w_rate
    return np.clip(p, 0.0, 1.0)


# ----------------------------------------------------------------------------------------------- (c) 결정 규칙
def step_cost_matrix(power: float = 1.0, k: int = 4) -> np.ndarray:
    """비용(정답 i, 예측 j) = |i − j|^power. power 1 = 절대 단계 비용(베이즈 결정 = 중앙값), 2 = 제곱(= 기대값 반올림에 가까움)."""
    return np.array([[abs(i - j) ** power for j in range(k)] for i in range(k)], dtype=float)


def decide(probs: np.ndarray, rule: str = "median", cost: np.ndarray | None = None, weights: Sequence[float] | None = None) -> np.ndarray:
    """등급 확률(n × 4) → 등급. rule ∈ {"argmax", "median", "cost", "weights"}."""
    p = np.asarray(probs, dtype=float)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    if rule == "argmax":
        idx = p.argmax(axis=1)
    elif rule == "median":
        idx = (np.cumsum(p, axis=1) >= 0.5 - 1e-12).argmax(axis=1)
    elif rule == "cost":
        if cost is None:
            cost = step_cost_matrix(1.0)
        idx = (p @ np.asarray(cost, dtype=float)).argmin(axis=1)
    elif rule == "weights":
        if weights is None:
            raise ValueError("weights 필요")
        idx = (p * np.asarray(weights, dtype=float)[None, :]).argmax(axis=1)
    else:
        raise ValueError(f"알 수 없는 규칙 {rule}")
    return np.array([GR[i] for i in idx], dtype=object)


def tune_weights(probs: np.ndarray, y, n_rounds: int = 3, grid: Sequence[float] = (0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5, 3.2, 4.0, 5.0),
                 metric: str = "macro_f1") -> tuple[np.ndarray, float]:
    """클래스 가중 argmax 의 가중(4개, A 고정 1)을 좌표 탐색으로 macro F1 최대화. 라벨 None 행 제외. 반환 (가중, 점수).

    D024 의 1/사전확률 가중(전부 C)과 달리 데이터로 고른다. train 에서 고르면 과적합 가능 — 점검에서 OOF/롤링으로 확인."""
    y = np.asarray(y, dtype=object)
    keep = labeled_mask(y)
    p, yt = np.asarray(probs)[keep], y[keep]

    def score(w):
        return classification_report(yt, decide(p, "weights", weights=w), GR)[metric]

    w = np.ones(4)
    best = score(w)
    for _ in range(n_rounds):
        improved = False
        for j in range(1, 4):
            for g in grid:
                cand = w.copy()
                cand[j] = g
                s = score(cand)
                if s > best + 1e-9:
                    best, w, improved = s, cand, True
        if not improved:
            break
    return w, float(best)


# ----------------------------------------------------------------------------------------------- 확률 품질
def prob_scores(probs: np.ndarray, y) -> dict:
    """라벨 있는 행의 다중 로그손실·Brier(4 클래스 합)·클래스별 평균 예측확률 vs 실제 비율(확률 정의 차이 진단)."""
    y = np.asarray(y, dtype=object)
    keep = labeled_mask(y)
    p = np.asarray(probs, dtype=float)[keep]
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    yi = _y_idx(y[keep])
    onehot = np.eye(4)[yi]
    ll = -float(np.mean(np.log(np.maximum(p[np.arange(len(yi)), yi], 1e-12))))
    brier = float(np.mean(np.sum((p - onehot) ** 2, axis=1)))
    return {"n": int(len(yi)), "logloss": ll, "brier": brier,
            "mean_prob": {g: float(p[:, i].mean()) for i, g in enumerate(GR)},
            "true_rate": {g: float(onehot[:, i].mean()) for i, g in enumerate(GR)}}


def class_reliability(probs: np.ndarray, y, grade: str = "D", n_bins: int = 10) -> dict:
    """한 등급의 확률 보정 — 십분위(예측확률 분위) 안 평균 예측 vs 실제 비율, ECE(가중 |차|), 분리도 Brier. 라벨 None 행 제외.

    D 등급에 쓰면 "순 확률의 D 과소" 가 몇 분위에서 얼마나인지 보인다. bins 는 [{lo, hi, n, pred_mean, true_rate}] (분위 경계는 예측값 분위수)."""
    y = np.asarray(y, dtype=object)
    keep = labeled_mask(y)
    p = np.asarray(probs, dtype=float)[keep]
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    pk = p[:, _IDX[grade]]
    yk = (y[keep] == grade).astype(float)
    edges = np.unique(np.quantile(pk, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, pk, side="right") - 1, 0, max(len(edges) - 2, 0))
    bins, ece = [], 0.0
    for b in range(max(len(edges) - 1, 1)):
        m = idx == b
        if not m.any():
            continue
        pm, tr = float(pk[m].mean()), float(yk[m].mean())
        bins.append({"lo": float(edges[b]), "hi": float(edges[min(b + 1, len(edges) - 1)]), "n": int(m.sum()), "pred_mean": pm, "true_rate": tr})
        ece += m.mean() * abs(pm - tr)
    return {"grade": grade, "n": int(len(pk)), "ece": float(ece), "brier": float(np.mean((pk - yk) ** 2)),
            "pred_mean": float(pk.mean()), "true_rate": float(yk.mean()), "bins": bins}
