"""D023b — 경쟁위험 원인별 AFT → 판매 CIF(누적발생함수) 예측 (2026-12-28).

D021b 에서 "철회·폐기를 절단으로 본 순(net) P(T ≤ h)" 와 "실제로 팔릴 확률"(Aalen–Johansen 판매 CIF) 의 차이가 60일 .09 임을 봤고
(합성 v2: 순 .626 vs CIF .537), 모델 예측도 순 확률(`LinearAFT.predict_prob`)이라 CIF 기준 보정 오차(ECE)가 남았다.
이 모듈은 원인별(cause-specific) AFT 두 개 — 판매 시각 T 모델 + 철회 시각 W 모델 — 를 같은 등록 시점 피처로 맞추고,
잠재 사건 시각이 공변량 조건부 독립이라는 가정 아래 판매 CIF 를 수치 적분으로 예측한다:

    CIF_sale(h | x) = ∫_0^h f_T(t | x) · S_W(t | x) [· S_D(t | x)] dt        (f: 밀도, S: 생존함수)

로그 시각 u = log t 로 치환하면 피적분함수는 "log T 의 밀도 × 경쟁 원인 생존함수" 라 격자가 단순해진다(Simpson, 기본 601점).
독립 가정은 합성 생성기(W ~ exponential, T ⊥ W | 공변량·판매자)에선 정확히 맞고, 실데이터에선 검증 불가(식별 불능)한 가정임을 보고서에 적는다.

구성
  CAUSE_CODES / cause_codes()  status → 원인 코드(0 절단 / 1 판매 / 2 철회 / 3 폐기 — D021b 와 같음).
  cause_event()                train 의 as-of 절단(`asof_censored`)을 존중한 원인별 사건 지시자.
  fit_weibull_aft()            Weibull AFT MLE(해석적 기울기) — log T = Xβ + σε, ε ~ Gumbel(min). σ=1 이면 exponential(상수 위험).
                               생성기의 철회 시각이 exponential 이라 철회 모델의 정확 명세용. 반환형은 duration_linear.fit_aft 와 같다.
  CauseModel                   원인 하나의 AFT(lognormal 또는 weibull): log 시각 밀도·생존함수·중앙값·순 확률.
  CompetingAFT                 판매 모델 + 경쟁 원인 모델들 → predict_cif(df, h) (판매 CIF), predict_net(df, h) (순 확률, 비교용),
                               predict_cif_cause(df, h, cause) (임의 원인의 CIF), predict_event_free(df, h) (전 원인 무사건 확률).
  fit_competing_aft()          time_split 의 train(`time`·`status`·`asof_censored`) → CompetingAFT. 철회 명세·분포는 따로 줄 수 있다.

입력 DataFrame 은 split.time_split 이 돌려주는 train/test. 실데이터 없음 — 합성 v2·v2.1b 로 개발·점검.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.eval.survival import FitResult, ols
from src.model.duration_linear import DEFAULT_SPEC, Encoder, FeatureSpec, build_design, fit_aft, fit_encoder

__all__ = ["CAUSE_CODES", "cause_codes", "cause_event", "fit_weibull_aft", "CauseModel", "CompetingAFT", "fit_competing_aft",
           "simpson_weights"]

#: status → 원인 코드. listed·partially_sold 는 관리적 절단(0). D021b `metrics_censor_check.py` 의 CAUSE 와 같다.
CAUSE_CODES: dict[str, int] = {"sold": 1, "withdrawn": 2, "disposed": 3}
_EULER = 0.5772156649015329


def cause_codes(status) -> np.ndarray:
    """status 열 → 원인 코드 배열(0 절단 / 1 판매 / 2 철회 / 3 폐기)."""
    return pd.Series(status).map(CAUSE_CODES).fillna(0).astype(int).to_numpy()


def cause_event(df: pd.DataFrame, cause: int, status_col: str = "status") -> np.ndarray:
    """원인 `cause` 의 사건 지시자(1/0). train 이 as-of 절단됐으면(`asof_censored` 열) 절단된 행은 어떤 원인이든 0.

    time_split 은 `event`(판매)만 as-of 로 덮어쓰고 `status` 는 원래 값을 남기므로, 철회 사건은 여기서 `asof_censored` 로 걸러야 한다.
    """
    ev = (cause_codes(df[status_col]) == cause).astype(float)
    if "asof_censored" in df.columns:
        ev = np.where(df["asof_censored"].to_numpy(bool), 0.0, ev)
    return ev


# ----------------------------------------------------------------------------------------------- Weibull AFT (해석적 기울기)
def _weibull_nll_grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray, ev: np.ndarray, l2: float, penal: np.ndarray):
    """log T = Xβ + σε, ε ~ 표준 Gumbel(min): 사건 ll = z − e^z − log σ, 절단 ll = −e^z, z = (y − Xβ)/σ."""
    k = X.shape[1]
    beta, log_s = theta[:k], theta[k]
    s = np.exp(log_s)
    z = np.clip((y - X @ beta) / s, -50.0, 50.0)
    ez = np.exp(z)
    ll = ev * (z - ez - log_s) + (1 - ev) * (-ez)
    nll = -float(np.sum(ll)) + 0.5 * l2 * float(np.sum(penal * beta * beta))
    # d ll/dβ = (e^z − ev)·x/σ ; d ll/d log σ = z(e^z − ev) − ev
    w = ez - ev
    g_beta = -(X.T @ w) / s + l2 * penal * beta
    g_logs = -float(np.sum(z * w - ev))
    return nll, np.concatenate([g_beta, [g_logs]])


def fit_weibull_aft(X: np.ndarray, time: np.ndarray, event: np.ndarray, names: list[str], l2: float = 0.0,
                    floor_days: float = 0.5, maxiter: int = 5000) -> FitResult:
    """Weibull AFT MLE(해석적 기울기, L2 벌점은 절편 제외). `fit_aft`(로그정규) 와 같은 입력·반환형.

    σ 는 Weibull 형상의 역수(1/k): σ = 1 이면 exponential(상수 위험), σ < 1 이면 위험 증가, σ > 1 이면 감소.
    중앙값 = exp(Xβ + σ·log log 2). SE 는 벌점 포함 목적함수의 수치 헤시안 역행렬.
    """
    y = np.log(np.maximum(np.asarray(time, dtype=float), floor_days))
    ev = np.asarray(event, dtype=float)
    k = X.shape[1]
    penal = np.ones(k)
    if names and names[0] == "intercept":
        penal[0] = 0.0
    init = ols(X, y, names)
    # Gumbel(min) 의 평균 −γσ, 표준편차 πσ/√6 → OLS 절편·잔차로 초기화
    s0 = max(init.sigma * np.sqrt(6) / np.pi, 1e-3)
    beta0 = init.beta.copy()
    if names and names[0] == "intercept":
        beta0[0] += _EULER * s0
    theta0 = np.concatenate([beta0, [np.log(s0)]])
    res = optimize.minimize(_weibull_nll_grad, theta0, args=(X, y, ev, l2, penal), jac=True, method="L-BFGS-B",
                            options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8})
    theta = res.x
    h = 1e-5
    H = np.zeros((k + 1, k + 1))
    for i in range(k + 1):
        e = np.zeros(k + 1)
        e[i] = h
        gp = _weibull_nll_grad(theta + e, X, y, ev, l2, penal)[1]
        gm = _weibull_nll_grad(theta - e, X, y, ev, l2, penal)[1]
        H[i] = (gp - gm) / (2 * h)
    H = 0.5 * (H + H.T)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        se = np.full(k + 1, np.nan)
    nll_val = _weibull_nll_grad(theta, X, y, ev, 0.0, penal)[0]
    return FitResult(names, theta[:k], se[:k], float(np.exp(theta[k])), int(len(y)), loglik=-float(nll_val))


# ----------------------------------------------------------------------------------------------- 원인 하나의 모델
@dataclass
class CauseModel:
    """원인 하나의 AFT. dist: 'lognormal'(ε ~ N) 또는 'weibull'(ε ~ Gumbel min). 둘 다 log T = Xβ + σε."""
    cause: int
    enc: Encoder
    fit: FitResult
    dist: str = "lognormal"
    n_event: int = 0

    @property
    def sigma(self) -> float:
        return self.fit.sigma

    def log_scale(self, df: pd.DataFrame) -> np.ndarray:
        return build_design(df, self.enc) @ self.fit.beta

    def predict_median(self, df: pd.DataFrame) -> np.ndarray:
        """일 단위 중앙값. 로그정규 exp(μ), Weibull exp(μ + σ log log 2)."""
        mu = self.log_scale(df)
        return np.exp(mu if self.dist == "lognormal" else mu + self.sigma * np.log(np.log(2.0)))

    def _z(self, u: np.ndarray, mu: np.ndarray) -> np.ndarray:
        return (u[None, :] - mu[:, None]) / self.sigma

    def log_density_u(self, u: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """U = log T 의 밀도 g(u | μ) — (n, G). 로그정규 φ(z)/σ, Weibull exp(z − e^z)/σ."""
        z = self._z(u, mu)
        if self.dist == "lognormal":
            return stats.norm.pdf(z) / self.sigma
        z = np.clip(z, -50.0, 50.0)
        return np.exp(z - np.exp(z)) / self.sigma

    def survival_u(self, u: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """S(e^u | μ) — (n, G). 로그정규 1−Φ(z), Weibull exp(−e^z)."""
        z = self._z(u, mu)
        if self.dist == "lognormal":
            return stats.norm.sf(z)
        return np.exp(-np.exp(np.clip(z, -50.0, 50.0)))

    def predict_prob(self, df: pd.DataFrame, horizon: float, floor_days: float = 0.5) -> np.ndarray:
        """순(net) P(T ≤ h) — 경쟁 원인을 절단으로 본 확률(LinearAFT.predict_prob 와 같은 정의)."""
        u = np.array([np.log(max(horizon, floor_days))])
        return 1.0 - self.survival_u(u, self.log_scale(df))[:, 0]

    def coef_table(self) -> pd.DataFrame:
        rows = []
        for n, b, s in zip(self.fit.names, self.fit.beta, self.fit.se):
            feat = n.split("=")[0] if "=" in n else n
            rows.append({"cause": self.cause, "name": n, "feature": feat, "beta": float(b), "se": float(s),
                         "z": float(b / s) if s and np.isfinite(s) and s > 0 else float("nan"), "exp_beta": float(np.exp(b))})
        return pd.DataFrame(rows)


def simpson_weights(n: int, h: float) -> np.ndarray:
    """등간격 Simpson 가중치(n 은 홀수 점 수). n 이 짝수면 마지막 구간을 사다리꼴로 보탠다."""
    if n < 2:
        return np.zeros(n)
    m = n if n % 2 == 1 else n - 1
    w = np.ones(m)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    w *= h / 3.0
    if m == n:
        return w
    out = np.zeros(n)
    out[:m] = w
    out[m - 1] += h / 2.0
    out[m] += h / 2.0
    return out


# ----------------------------------------------------------------------------------------------- 경쟁위험 모델
@dataclass
class CompetingAFT:
    """판매 모델(cause 1) + 경쟁 원인 모델들(cause → CauseModel). 잠재 시각이 공변량 조건부 독립이라는 가정으로 CIF 를 적분한다."""
    sale: CauseModel
    competing: dict[int, CauseModel] = field(default_factory=dict)
    n_grid: int = 601
    floor_days: float = 0.5
    tail_sd: float = 10.0        # 적분 하한 = min(μ) − tail_sd·σ (밀도가 0 인 영역)

    @property
    def models(self) -> dict[int, CauseModel]:
        return {self.sale.cause: self.sale, **self.competing}

    def _grid(self, horizon: float, mus: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        hi = np.log(max(horizon, self.floor_days))
        lo = min(float(mus[k].min()) - self.tail_sd * m.sigma for k, m in self.models.items())
        lo = min(lo, hi - 1.0)
        u = np.linspace(lo, hi, self.n_grid)
        return u, simpson_weights(self.n_grid, float(u[1] - u[0]))

    def _cif(self, df: pd.DataFrame, horizon: float, cause: int) -> np.ndarray:
        mus = {k: m.log_scale(df) for k, m in self.models.items()}
        u, w = self._grid(horizon, mus)
        integrand = self.models[cause].log_density_u(u, mus[cause])
        for k, m in self.models.items():
            if k != cause:
                integrand = integrand * m.survival_u(u, mus[k])
        return np.clip(integrand @ w, 0.0, 1.0)

    def predict_cif(self, df: pd.DataFrame, horizon: float) -> np.ndarray:
        """판매 CIF — h 일 안에 (철회·폐기보다 먼저) 실제로 팔릴 확률 P(T ≤ h, T < W, T < D | x)."""
        return self._cif(df, horizon, self.sale.cause)

    def predict_cif_cause(self, df: pd.DataFrame, horizon: float, cause: int) -> np.ndarray:
        """임의 원인의 CIF(철회 CIF 등)."""
        return self._cif(df, horizon, cause)

    def predict_event_free(self, df: pd.DataFrame, horizon: float) -> np.ndarray:
        """h 일까지 어떤 사건도 없을 확률 Π_k S_k(h | x). 모든 원인의 CIF 합 + 이 값 = 1."""
        u = np.array([np.log(max(horizon, self.floor_days))])
        out = np.ones(len(df))
        for m in self.models.values():
            out = out * m.survival_u(u, m.log_scale(df))[:, 0]
        return out

    def predict_net(self, df: pd.DataFrame, horizon: float) -> np.ndarray:
        """순(net) 판매 확률 — 경쟁 원인 무시(기존 LinearAFT.predict_prob 와 같음). CIF ≤ net."""
        return self.sale.predict_prob(df, horizon, self.floor_days)

    def predict_median(self, df: pd.DataFrame) -> np.ndarray:
        """판매 모델의 중앙값(D013 규약의 점추정, 경쟁 원인 무시)."""
        return self.sale.predict_median(df)

    def predict_cif_median(self, df: pd.DataFrame, horizons=(7, 14, 30, 45, 60, 90, 120, 180, 270, 365)) -> np.ndarray:
        """판매 CIF 가 .5 를 넘는 첫 지평(일). 끝까지 못 넘으면 NaN — '실제로 팔릴 확률이 반을 넘는 날'. 보고용 보조 지표."""
        out = np.full(len(df), np.nan)
        done = np.zeros(len(df), bool)
        for h in horizons:
            c = self.predict_cif(df, h)
            hit = (~done) & (c >= 0.5)
            out[hit] = h
            done |= hit
        return out


def _fit_cause(train: pd.DataFrame, cause: int, spec: FeatureSpec, dist: str, l2: float, time_col: str, status_col: str,
               floor_days: float) -> CauseModel:
    enc = fit_encoder(train, spec)
    X = build_design(train, enc)
    ev = cause_event(train, cause, status_col)
    t = train[time_col].to_numpy(float)
    fitter = fit_aft if dist == "lognormal" else fit_weibull_aft
    if dist not in ("lognormal", "weibull"):
        raise ValueError(f"dist 는 lognormal 또는 weibull: {dist}")
    fit = fitter(X, t, ev, enc.names, l2=l2, floor_days=floor_days)
    return CauseModel(cause=cause, enc=enc, fit=fit, dist=dist, n_event=int(ev.sum()))


def fit_competing_aft(train: pd.DataFrame, spec: FeatureSpec = DEFAULT_SPEC, spec_withdraw: FeatureSpec | None = None,
                      dist_sale: str = "lognormal", dist_withdraw: str = "lognormal", include_disposed: bool = False,
                      dist_disposed: str = "weibull", l2: float = 0.0, time_col: str = "time", status_col: str = "status",
                      floor_days: float = 0.5, n_grid: int = 601) -> CompetingAFT:
    """train(time_split 의 train: `time`·`status`·`asof_censored`) → 판매 AFT + 철회 AFT(+ 선택 폐기 AFT).

    spec_withdraw 가 None 이면 판매와 같은 명세. 폐기(cause 3)는 합성 v2 에서 .3% 라 기본은 절단으로 둔다(include_disposed=False).
    판매 모델의 사건은 `cause_event(train, 1)` — time_split 의 `event` 열과 같아야 하며 다르면 오류(라벨 불일치 방지).
    """
    if "event" in train.columns:
        ev_sale = cause_event(train, CAUSE_CODES["sold"], status_col)
        if not np.array_equal(ev_sale, train["event"].to_numpy(float)):
            raise ValueError("train 의 event 열과 status 기반 판매 사건이 다름 — time_split 결과를 그대로 넣어야 한다")
    sale = _fit_cause(train, CAUSE_CODES["sold"], spec, dist_sale, l2, time_col, status_col, floor_days)
    comp = {CAUSE_CODES["withdrawn"]: _fit_cause(train, CAUSE_CODES["withdrawn"], spec_withdraw or spec, dist_withdraw, l2,
                                                 time_col, status_col, floor_days)}
    if include_disposed:
        comp[CAUSE_CODES["disposed"]] = _fit_cause(train, CAUSE_CODES["disposed"], spec_withdraw or spec, dist_disposed, l2,
                                                   time_col, status_col, floor_days)
    return CompetingAFT(sale=sale, competing=comp, n_grid=n_grid, floor_days=floor_days)
