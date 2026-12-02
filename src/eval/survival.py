"""우측 중도절단 판매기간을 다루는 최소 도구 (D010, 2026-11-17).

실행 환경에 lifelines·statsmodels 를 설치할 수 없어(패키지 저장소 차단) numpy/scipy 만으로 구현했다.
- kaplan_meier(): 생존함수 추정 + 중앙값
- aalen_johansen(): 경쟁위험 누적발생함수(CIF) — 판매·철회·폐기를 서로 다른 원인으로 두고 "실제로 팔릴 확률" 을 잰다 (D021b)
- lognormal_event_prob(): 로그정규 점추정 + σ → P(T ≤ h)
- ols(): 더미 설계행렬 최소제곱 (log 판매기간 회귀)
- lognormal_aft(): 로그정규 AFT 회귀 MLE — log T = Xβ + σ·ε, ε ~ N(0,1), 중도절단 행은 생존확률 1−Φ(z) 로 기여
  (합성 v1 의 잠재 T 가 lognormal × 승수 이므로 모형이 정확히 맞는 경우. 실데이터에선 Weibull·Cox 와 비교해야 함)

모두 작은 데이터(수천 행) 전제. 입력은 numpy 배열.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass
class KMResult:
    times: np.ndarray      # 사건 발생 시각(오름차순)
    survival: np.ndarray   # 각 시각 직후의 S(t)
    n_at_risk: np.ndarray
    n_events: np.ndarray
    n: int
    n_event: int

    @property
    def median(self) -> float | None:
        """S(t) ≤ 0.5 가 되는 첫 시각. 끝까지 0.5 위면 None(추정 불가)."""
        idx = np.nonzero(self.survival <= 0.5)[0]
        return float(self.times[idx[0]]) if len(idx) else None

    def survival_at(self, t: float) -> float:
        idx = np.searchsorted(self.times, t, side="right") - 1
        return 1.0 if idx < 0 else float(self.survival[idx])


def kaplan_meier(time: np.ndarray, event: np.ndarray) -> KMResult:
    """time: 관측 기간, event: 1=사건(판매), 0=중도절단."""
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    order = np.argsort(time, kind="stable")
    time, event = time[order], event[order]
    uniq = np.unique(time[event == 1])
    surv, risk, ev = [], [], []
    s = 1.0
    for t in uniq:
        n_risk = int(np.sum(time >= t))
        d = int(np.sum((time == t) & (event == 1)))
        s *= 1.0 - d / n_risk
        surv.append(s)
        risk.append(n_risk)
        ev.append(d)
    return KMResult(uniq, np.array(surv), np.array(risk), np.array(ev), int(len(time)), int(event.sum()))


@dataclass
class AJResult:
    """Aalen–Johansen 경쟁위험 누적발생함수(CIF) 추정 결과 (D021b, 2026-12-02).

    times: 어떤 원인이든 사건이 난 시각(오름차순), survival: 전체 사건 없음 확률 S(t)(모든 원인을 사건으로 본 KM),
    cif: {원인: 각 시각 직후의 CIF_k(t)}. 모든 원인의 CIF 합 + S(t) = 1.
    """
    times: np.ndarray
    survival: np.ndarray
    cif: dict[int, np.ndarray]
    n_at_risk: np.ndarray
    n: int
    n_by_cause: dict[int, int]

    def cif_at(self, cause: int, t: float) -> float:
        idx = np.searchsorted(self.times, t, side="right") - 1
        return 0.0 if idx < 0 else float(self.cif[cause][idx])

    def survival_at(self, t: float) -> float:
        idx = np.searchsorted(self.times, t, side="right") - 1
        return 1.0 if idx < 0 else float(self.survival[idx])


def aalen_johansen(time: np.ndarray, cause: np.ndarray, causes: tuple[int, ...] | None = None) -> AJResult:
    """경쟁위험 누적발생함수 (Aalen–Johansen). time: 관측 기간, cause: 0=중도절단, 1,2,… = 사건 원인(판매·철회·폐기).

    CIF_k(t) = Σ_{t_j ≤ t} S(t_j−) · d_kj / n_j — 원인 k 의 사건이 t 까지 "실제로 일어날" 확률. 경쟁 사건을 절단으로 취급한
    1 − KM 은 "경쟁 사건이 없었다면" 의 순(net) 확률이라 CIF 보다 크다(둘의 차이가 경쟁 사건의 몫). 경쟁 원인이 없으면 CIF = 1 − KM.
    """
    time = np.asarray(time, dtype=float)
    cause = np.asarray(cause, dtype=int)
    if causes is None:
        causes = tuple(int(c) for c in np.unique(cause) if c != 0)
    order = np.argsort(time, kind="stable")
    time, cause = time[order], cause[order]
    uniq = np.unique(time[cause != 0])
    s_prev = 1.0
    surv, risk = [], []
    cif = {k: [] for k in causes}
    acc = {k: 0.0 for k in causes}
    for t in uniq:
        n_risk = int(np.sum(time >= t))
        at_t = time == t
        d_all = int(np.sum(at_t & (cause != 0)))
        for k in causes:
            d_k = int(np.sum(at_t & (cause == k)))
            acc[k] += s_prev * d_k / n_risk
            cif[k].append(acc[k])
        s_prev *= 1.0 - d_all / n_risk
        surv.append(s_prev)
        risk.append(n_risk)
    return AJResult(uniq, np.array(surv), {k: np.array(v) for k, v in cif.items()}, np.array(risk), int(len(time)),
                    {k: int(np.sum(cause == k)) for k in causes})


def lognormal_event_prob(median_days: np.ndarray, sigma: float, horizon: float, floor_days: float = 0.5) -> np.ndarray:
    """로그정규 AFT 점추정(중앙값 T̂)과 σ 에서 P(T ≤ horizon) = Φ((log h − log T̂)/σ). CIF 보정 평가(D021b)의 예측 확률."""
    med = np.maximum(np.asarray(median_days, dtype=float), floor_days)
    return stats.norm.cdf((np.log(max(horizon, floor_days)) - np.log(med)) / sigma)


def design_matrix(cat_cols: dict[str, tuple[np.ndarray, str]], num_cols: dict[str, np.ndarray] | None = None,
                  fixed_effects: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    """더미 설계행렬. cat_cols: {이름: (값 배열, 기준 수준)}. fixed_effects 는 고정효과 그룹 라벨(절편 대신 그룹별 절편)."""
    cols, names = [], []
    if fixed_effects is None:
        cols.append(np.ones(len(next(iter(cat_cols.values()))[0]) if cat_cols else len(next(iter(num_cols.values())))))
        names.append("intercept")
    else:
        fe = np.asarray(fixed_effects)
        for g in sorted(np.unique(fe)):
            cols.append((fe == g).astype(float))
            names.append(f"fe:{g}")
    for name, (vals, ref) in cat_cols.items():
        vals = np.asarray(vals)
        for lv in sorted(np.unique(vals)):
            if lv == ref:
                continue
            cols.append((vals == lv).astype(float))
            names.append(f"{name}={lv}")
    for name, vals in (num_cols or {}).items():
        cols.append(np.asarray(vals, dtype=float))
        names.append(name)
    return np.column_stack(cols), names


@dataclass
class FitResult:
    names: list[str]
    beta: np.ndarray
    se: np.ndarray
    sigma: float
    n: int
    loglik: float | None = None

    def coef(self, name: str) -> float:
        return float(self.beta[self.names.index(name)])

    def table(self, only_prefix: tuple[str, ...] = ()) -> list[tuple[str, float, float]]:
        out = []
        for n, b, s in zip(self.names, self.beta, self.se):
            if only_prefix and not n.startswith(only_prefix):
                continue
            out.append((n, float(b), float(s)))
        return out


def ols(X: np.ndarray, y: np.ndarray, names: list[str]) -> FitResult:
    y = np.asarray(y, dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = max(1, X.shape[0] - X.shape[1])
    s2 = float(resid @ resid / dof)
    cov = s2 * np.linalg.pinv(X.T @ X)
    return FitResult(names, beta, np.sqrt(np.diag(cov)), float(np.sqrt(s2)), int(len(y)))


def lognormal_aft(X: np.ndarray, time: np.ndarray, event: np.ndarray, names: list[str],
                  init: FitResult | None = None) -> FitResult:
    """log T = Xβ + σ ε, ε~N(0,1). event=1 행은 밀도, 0 행은 생존확률. BFGS 로 MLE, SE 는 수치 헤시안 역행렬."""
    y = np.log(np.maximum(np.asarray(time, dtype=float), 0.5))
    ev = np.asarray(event, dtype=float)
    k = X.shape[1]

    def nll(theta):
        beta, log_s = theta[:k], theta[k]
        s = np.exp(log_s)
        z = (y - X @ beta) / s
        ll = ev * (stats.norm.logpdf(z) - log_s) + (1 - ev) * stats.norm.logsf(z)
        return -float(np.sum(ll))

    if init is None:
        init = ols(X, y, names)
    theta0 = np.concatenate([init.beta, [np.log(max(init.sigma, 1e-3))]])
    res = optimize.minimize(nll, theta0, method="BFGS", options={"gtol": 1e-6, "maxiter": 2000})
    theta = res.x
    # 수치 헤시안
    h = 1e-4
    H = np.zeros((k + 1, k + 1))
    f0 = nll(theta)
    for i in range(k + 1):
        for j in range(i, k + 1):
            ei, ej = np.zeros(k + 1), np.zeros(k + 1)
            ei[i], ej[j] = h, h
            fij = nll(theta + ei + ej)
            fi = nll(theta + ei)
            fj = nll(theta + ej)
            H[i, j] = H[j, i] = (fij - fi - fj + f0) / (h * h)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        se = np.full(k + 1, np.nan)
    return FitResult(names, theta[:k], se[:k], float(np.exp(theta[k])), int(len(y)), loglik=-float(res.fun))


def concordance_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray, tie_tol: float = 0.0) -> tuple[float, int]:
    """Harrell C-index (D012, 2026-11-19). 우측 중도절단을 반영한 순위 일치율.

    risk 가 **클수록 사건(판매)이 빨리** 일어난다고 예측하는 점수(Re-Flow 총점처럼). 비교 가능한 쌍 = 사건이 먼저 난 쪽이
    사건(event=1)이고 그 시각이 다른 쪽의 관측 시각보다 짧은 쌍. 일치 = 먼저 팔린 쪽의 risk 가 더 큼, risk 동점은 0.5.
    돌려주는 값: (C, 비교 가능한 쌍 수). 0.5 = 무정보, 1 = 완전 일치. 메모리 때문에 사건 행 단위로 벡터화(O(n_event·n)).
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)
    risk = np.asarray(risk, dtype=float)
    conc = 0.0
    n_pairs = 0
    for i in np.nonzero(event == 1)[0]:
        later = time > time[i]                       # i 가 먼저 팔렸고 j 는 그보다 오래 관측(사건이든 절단이든)
        if not later.any():
            continue
        d = risk[i] - risk[later]
        conc += float(np.sum(d > tie_tol) + 0.5 * np.sum(np.abs(d) <= tie_tol))
        n_pairs += int(later.sum())
    return (conc / n_pairs if n_pairs else float("nan")), n_pairs
