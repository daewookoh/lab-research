"""D021 — 판매기간 선형 베이스라인: 로그정규 AFT(log T = Xβ + σε) + 등록 시점 피처 (2026-12-03).

"선형회귀" 를 판매기간에 그대로 쓰면 절단 행을 버리거나(sold-only OLS, 선택 편향 — D013 Fig 2) 절단을 사건으로 취급하게 되므로,
같은 선형 설계행렬을 쓰되 우도를 로그정규 AFT 로 바꾼 것이 이 모듈의 "선형 베이스라인" 이다. sold-only OLS 는 편향 대조군으로만 둔다.

구성
  FeatureSpec        등록 시점에 알 수 있는 피처 15개(범주 10 + 수치 5)의 기본 명세(DEFAULT_SPEC). 수치는 train 평균·표준편차로 표준화,
                     범주는 train 최빈 수준을 기준(ref)으로 한 더미. test 에만 있는 수준은 기준 수준으로(전부 0).
  Encoder            train 으로만 만든 인코딩 상태(수준 목록·기준·평균·표준편차). D014 §3 금지 열은 `assert_no_leakage` 로 막고,
                     이 모델의 추가 금지 열(`elapsed_days`: 스냅샷일 − 등록일 = 관측 창 길이, 등록 시점에 모름)을 더한다.
  fit_aft()          로그정규 AFT MLE — survival.lognormal_aft 와 같은 우도에 **해석적 기울기** + L2 벌점(절편 제외, 기본 0) 을 더한 버전.
                     설계행렬 열이 60개를 넘으면 수치 기울기 BFGS 가 느려서 따로 둔다. SE 는 기울기의 수치 미분(헤시안) 역행렬.
  LinearAFT          학습된 모델: predict_median(df) → 일 단위 중앙값 예측(D013 규약), predict_prob(df, h) → 순(net) P(T ≤ h) = Φ((log h − log T̂)/σ)
                     (D021b: 철회 모형이 없으므로 CIF 가 아니라 순 확률임을 보고서에 표기), coef_table() → 계수·SE·z.
  fit_linear_aft()   train DataFrame + spec → LinearAFT (인코더 학습 → 설계행렬 → fit_aft).
  fit_sold_only_ols()같은 설계행렬로 sold 행만 log T 최소제곱(편향 대조군).

입력 DataFrame 은 split.time_split 이 돌려주는 train/test(`time`, `event` 열 포함). 실데이터 없음 — 합성 v2 로 개발·점검.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, stats

from src.eval.split import assert_no_leakage
from src.eval.survival import FitResult, ols

__all__ = ["FeatureSpec", "DEFAULT_SPEC", "SPEC_D021", "SEASON_SPEC", "SEASON_COLUMNS", "MODEL_FORBIDDEN", "Encoder", "fit_encoder",
           "build_design", "ensure_season", "fit_aft", "LinearAFT", "fit_linear_aft", "fit_sold_only_ols", "register_numeric",
           "permutation_importance"]

#: 이 모델의 추가 금지 열(D014 §3 목록에 더함). `elapsed_days` 는 생성기의 "등록일 → 스냅샷일" 일수 = 관측 창 길이라 등록 시점엔 모른다.
#: `buy_date`·`acquired_date`·`listed_date` 는 날짜 자체 대신 파생 수치(보유일수·등록월)로만 쓴다.
MODEL_FORBIDDEN: frozenset[str] = frozenset({"elapsed_days", "listed_date", "buy_date", "acquired_date", "expiry_date"})


@dataclass(frozen=True)
class FeatureSpec:
    """범주 피처 이름 목록 + 수치 피처 {이름: 변환}. 변환은 DataFrame → 1차원 배열(결측은 NaN 으로 두면 train 평균으로 채움)."""
    categorical: tuple[str, ...]
    numeric: dict[str, str]          # 이름 → 변환 키(NUMERIC_TRANSFORMS)

    @property
    def names(self) -> tuple[str, ...]:
        return self.categorical + tuple(self.numeric)

    def drop(self, name: str) -> "FeatureSpec":
        """피처 하나를 뺀 명세(ablation 용)."""
        return FeatureSpec(tuple(c for c in self.categorical if c != name), {k: v for k, v in self.numeric.items() if k != name})


def _log_list_price(df: pd.DataFrame) -> np.ndarray:
    return np.log(np.maximum(df.list_price_krw.to_numpy(float), 100.0))


def _log_price_ratio(df: pd.DataFrame) -> np.ndarray:
    """등록가 / 정상가 의 로그 — 할인 폭. 등록가는 운영자 결정이지만 등록 시점엔 알려진 값(채널 추천 모델에선 타깃, 여기선 허용 — D014 §3)."""
    return np.log(np.maximum(df.listed_price_krw.to_numpy(float), 100.0) / np.maximum(df.list_price_krw.to_numpy(float), 100.0))


def _log_listing_qty(df: pd.DataFrame) -> np.ndarray:
    return np.log1p(np.maximum(df.listing_quantity.to_numpy(float), 0.0))


def _log1p_holding_days(df: pd.DataFrame) -> np.ndarray:
    """매입(취득)일 → 등록일 보유 일수. 등록 시점에 알려진 과거 정보. 음수(데이터 오류)는 0 으로."""
    d = (pd.to_datetime(df.listed_date) - pd.to_datetime(df.acquired_date)).dt.days.to_numpy(float)
    return np.log1p(np.maximum(np.nan_to_num(d, nan=0.0), 0.0))


def _seller_years(df: pd.DataFrame) -> np.ndarray:
    return df.seller_years.to_numpy(float)


#: D027 B 층 시즌 피처 열(등록일 × 소분류 seasonality 표에서 학습 없이 정해짐). df 에 없으면 `ensure_season` 이 붙인다.
SEASON_COLUMNS: tuple[str, ...] = ("s_season_state", "s_months_to_season")


def ensure_season(df: pd.DataFrame) -> pd.DataFrame:
    """`s_season_state`·`s_months_to_season` 가 없으면 `features.season.season_state_features` 로 붙여서 돌려준다(있으면 그대로).

    등록일(listed_date)·소분류(category_code) 만 읽으므로 등록 시점 정보(D014 §3 통과). 열 이름 `s_` 접두사는 생성기 오라클 열 `season_state` 와 구분.
    """
    if all(c in df.columns for c in SEASON_COLUMNS):
        return df
    from src.features.season import season_state_features     # 지연 import(features → eval.survival, 순환 없음)
    b = season_state_features(df["category_code"], df["listed_date"])
    out = df.copy()
    for c in SEASON_COLUMNS:
        if c not in out.columns:
            out[c] = b[c].to_numpy()
    return out


def _s_months_to_season(df: pd.DataFrame) -> np.ndarray:
    """다음 제철 달까지 개월 수(0~11, 시즌 없는 소분류는 6) — D027 B 층 수치판. 표준화는 인코더가 한다."""
    return ensure_season(df).s_months_to_season.to_numpy(float)


NUMERIC_TRANSFORMS = {
    "log_list_price": _log_list_price,
    "log_price_ratio": _log_price_ratio,
    "log_listing_qty": _log_listing_qty,
    "log1p_holding_days": _log1p_holding_days,
    "seller_years": _seller_years,
    "s_months_to_season": _s_months_to_season,
}

#: D021 명세: 범주 10 + 수치 5 = 15 피처. `listed_month` 는 시즌 더미였으나 D027 §1 에서 시간 분할 test 에 기여한 적이 없음이 확인됨(등록 이력 1년 미만).
SPEC_D021 = FeatureSpec(
    categorical=("category_code", "brand_tier", "condition_grade", "packaging_state", "size_class", "expiry_class",
                 "channel", "seller_type", "seller_region", "listed_month"),
    numeric={"log_list_price": "log_list_price", "log_price_ratio": "log_price_ratio", "log_listing_qty": "log_listing_qty",
             "log1p_holding_days": "log1p_holding_days", "seller_years": "seller_years"},
)

#: D028 시즌 명세(D027 §6 제안): 14(`listed_month` 제거) + `s_season_state`(범주) + `s_months_to_season`(수치) = 16 피처.
#: 두 시즌 열은 df 에 없으면 fit_encoder/build_design 이 `ensure_season` 으로 붙인다.
SEASON_SPEC = FeatureSpec(
    categorical=tuple(c for c in SPEC_D021.categorical if c != "listed_month") + ("s_season_state",),
    numeric={**SPEC_D021.numeric, "s_months_to_season": "s_months_to_season"},
)

#: 기본 명세. D028(12-14) 결과로 교체 여부를 결정 — 연구책임자 승인(12-11 질문 12) 전까지는 D021 명세를 유지한다.
DEFAULT_SPEC = SPEC_D021

#: 각 수치 피처가 읽는 원천 열(누출 검사용).
_NUMERIC_SOURCES = {
    "log_list_price": ("list_price_krw",), "log_price_ratio": ("listed_price_krw", "list_price_krw"),
    "log_listing_qty": ("listing_quantity",), "log1p_holding_days": ("listed_date", "acquired_date"), "seller_years": ("seller_years",),
    "s_months_to_season": ("category_code", "listed_date", "s_months_to_season"),
}


def register_numeric(key: str, fn, sources: tuple[str, ...]) -> None:
    """수치 변환을 추가 등록한다(D023: v0 항목 점수·시세 비율 등 외부 열). `sources` 는 변환이 읽는 원천 열 — 누출 검사(D014 §3)를 거친다.

    같은 키를 다른 함수로 다시 등록하면 오류(점검 스크립트끼리 정의가 엇갈리는 것을 막기 위해). 같은 함수면 무시.
    """
    if key in NUMERIC_TRANSFORMS and NUMERIC_TRANSFORMS[key] is not fn:
        raise ValueError(f"수치 변환 {key} 는 이미 다른 함수로 등록돼 있음")
    assert_no_leakage(sources)
    NUMERIC_TRANSFORMS[key] = fn
    _NUMERIC_SOURCES[key] = tuple(sources)


@dataclass
class Encoder:
    spec: FeatureSpec
    levels: dict[str, list] = field(default_factory=dict)      # 범주 → 더미 수준(기준 제외, 정렬)
    ref: dict[str, object] = field(default_factory=dict)       # 범주 → 기준 수준(train 최빈)
    num_mean: dict[str, float] = field(default_factory=dict)
    num_sd: dict[str, float] = field(default_factory=dict)
    n_train: int = 0
    aliased: list[str] = field(default_factory=list)          # train 설계행렬에서 다른 열의 선형결합이라 뺀 열(예: 소분류 1개 = 유통기한 등급 1개)

    @property
    def all_names(self) -> list[str]:
        out = ["intercept"]
        for c in self.spec.categorical:
            out += [f"{c}={lv}" for lv in self.levels[c]]
        out += list(self.spec.numeric)
        return out

    @property
    def names(self) -> list[str]:
        return [n for n in self.all_names if n not in self.aliased]


def _check_columns(spec: FeatureSpec) -> None:
    """피처가 읽는 원천 열이 D014 금지 목록·모델 추가 금지 목록에 없는지 확인한다(설계행렬을 만들기 전에 실패)."""
    src_cols = set(spec.categorical)
    for n, key in spec.numeric.items():
        if key not in NUMERIC_TRANSFORMS:
            raise ValueError(f"알 수 없는 수치 변환: {n} → {key}")
        src_cols |= set(_NUMERIC_SOURCES[key])
    assert_no_leakage(src_cols)                      # D014 §3 목록(결과·잠재·식별자)
    # 파생 수치가 날짜 열을 읽는 것은 허용(보유일수). 날짜·관측 창 열 그 자체를 범주 피처로 쓰는 것만 막는다.
    bad = sorted(set(spec.categorical) & MODEL_FORBIDDEN)
    if bad:
        raise ValueError(f"모델 추가 금지 열(D021): {bad}")


def fit_encoder(train: pd.DataFrame, spec: FeatureSpec = DEFAULT_SPEC) -> Encoder:
    """train 으로만 인코딩 상태를 만든다. 범주 기준 수준 = train 최빈, 수치 표준화 = train 평균·표준편차(결측은 평균)."""
    _check_columns(spec)
    train = _with_season(train, spec)
    enc = Encoder(spec=spec, n_train=int(len(train)))
    for c in spec.categorical:
        vals = train[c].astype(str) if train[c].dtype != object else train[c]
        counts = vals.value_counts()
        ref = counts.index[0]
        enc.ref[c] = ref
        enc.levels[c] = sorted(lv for lv in counts.index if lv != ref)
    for n, key in spec.numeric.items():
        x = NUMERIC_TRANSFORMS[key](train)
        mu = float(np.nanmean(x))
        sd = float(np.nanstd(x))
        enc.num_mean[n] = mu
        enc.num_sd[n] = sd if sd > 1e-9 else 1.0
    enc.aliased = _aliased_columns(_design_all(train, enc), enc.all_names)
    return enc


def _aliased_columns(X: np.ndarray, names: list[str], tol: float = 1e-6) -> list[str]:
    """열 순서대로 그람–슈미트를 돌려 앞선 열들의 선형결합인 열을 찾는다(뒤쪽 열이 빠짐 — 명세 순서가 우선순위).

    완전 공선(예: 유통기한 등급이 소분류에 의해 결정되면 expiry 더미 = 소분류 더미의 합)이면 MLE 가 식별되지 않아 SE 가 NaN 이 되므로 미리 뺀다.
    """
    Q: list[np.ndarray] = []
    out = []
    for j in range(X.shape[1]):
        x = X[:, j].astype(float)
        nx = np.linalg.norm(x)
        if nx == 0:
            out.append(names[j])
            continue
        r = x.copy()
        for q in Q:
            r -= (q @ r) * q
        for q in Q:                                 # 재직교화(수치 안정)
            r -= (q @ r) * q
        nr = np.linalg.norm(r)
        if nr <= tol * nx:
            out.append(names[j])
        else:
            Q.append(r / nr)
    return out


def _with_season(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    """명세가 시즌 열(SEASON_COLUMNS)을 쓰면 df 에 없을 때 붙인다."""
    if any(c in spec.categorical or c in spec.numeric for c in SEASON_COLUMNS):
        return ensure_season(df)
    return df


def _design_all(df: pd.DataFrame, enc: Encoder) -> np.ndarray:
    df = _with_season(df, enc.spec)
    cols = [np.ones(len(df))]
    for c in enc.spec.categorical:
        vals = (df[c].astype(str) if df[c].dtype != object else df[c]).to_numpy()
        for lv in enc.levels[c]:
            cols.append((vals == lv).astype(float))
    for n, key in enc.spec.numeric.items():
        x = NUMERIC_TRANSFORMS[key](df)
        x = np.where(np.isnan(x), enc.num_mean[n], x)
        cols.append((x - enc.num_mean[n]) / enc.num_sd[n])
    return np.column_stack(cols)


def build_design(df: pd.DataFrame, enc: Encoder) -> np.ndarray:
    """인코더로 설계행렬(절편 + 더미 + 표준화 수치, 공선 열 제외). test 에만 있는 범주 수준은 전부 0(기준 수준 취급)."""
    X = _design_all(df, enc)
    if not enc.aliased:
        return X
    keep = [i for i, n in enumerate(enc.all_names) if n not in enc.aliased]
    return X[:, keep]


# ----------------------------------------------------------------------------------------------- 로그정규 AFT (해석적 기울기)
def _nll_grad(theta: np.ndarray, X: np.ndarray, y: np.ndarray, ev: np.ndarray, l2: float, penal: np.ndarray):
    k = X.shape[1]
    beta, log_s = theta[:k], theta[k]
    s = np.exp(log_s)
    z = (y - X @ beta) / s
    logsf = stats.norm.logsf(z)
    ll = ev * (stats.norm.logpdf(z) - log_s) + (1 - ev) * logsf
    nll = -float(np.sum(ll)) + 0.5 * l2 * float(np.sum(penal * beta * beta))
    # d ll / dβ: 사건 z·x/s, 절단 λ(z)·x/s (λ = pdf/sf) ; d ll / d log s: 사건 z²−1, 절단 λ(z)·z
    lam = np.exp(stats.norm.logpdf(z) - logsf)
    w = np.where(ev == 1, z, lam)
    g_beta = -(X.T @ w) / s + l2 * penal * beta
    g_logs = -float(np.sum(np.where(ev == 1, z * z - 1.0, lam * z)))
    return nll, np.concatenate([g_beta, [g_logs]])


def fit_aft(X: np.ndarray, time: np.ndarray, event: np.ndarray, names: list[str], l2: float = 0.0,
            floor_days: float = 0.5, maxiter: int = 5000) -> FitResult:
    """로그정규 AFT MLE (해석적 기울기, L2 벌점은 절편 제외). survival.lognormal_aft 와 같은 우도·같은 반환형.

    l2 > 0 이면 벌점 우도 최대화(ridge). SE 는 벌점 포함 목적함수의 수치 헤시안(기울기의 중앙차분) 역행렬 — ridge 면 보수적이지 않음에 주의.
    """
    y = np.log(np.maximum(np.asarray(time, dtype=float), floor_days))
    ev = np.asarray(event, dtype=float)
    k = X.shape[1]
    penal = np.ones(k)
    if names and names[0] == "intercept":
        penal[0] = 0.0
    init = ols(X, y, names)
    theta0 = np.concatenate([init.beta, [np.log(max(init.sigma, 1e-3))]])
    res = optimize.minimize(_nll_grad, theta0, args=(X, y, ev, l2, penal), jac=True, method="L-BFGS-B",
                            options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8})
    theta = res.x
    h = 1e-5
    H = np.zeros((k + 1, k + 1))
    for i in range(k + 1):
        e = np.zeros(k + 1)
        e[i] = h
        gp = _nll_grad(theta + e, X, y, ev, l2, penal)[1]
        gm = _nll_grad(theta - e, X, y, ev, l2, penal)[1]
        H[i] = (gp - gm) / (2 * h)
    H = 0.5 * (H + H.T)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        se = np.full(k + 1, np.nan)
    nll_val = _nll_grad(theta, X, y, ev, 0.0, penal)[0]      # 보고용 로그우도는 벌점 없이
    return FitResult(names, theta[:k], se[:k], float(np.exp(theta[k])), int(len(y)), loglik=-float(nll_val))


# ----------------------------------------------------------------------------------------------- 모델 객체
@dataclass
class LinearAFT:
    enc: Encoder
    fit: FitResult
    l2: float = 0.0
    converged: bool = True

    @property
    def sigma(self) -> float:
        return self.fit.sigma

    def design(self, df: pd.DataFrame) -> np.ndarray:
        return build_design(df, self.enc)

    def predict_log_median(self, df: pd.DataFrame) -> np.ndarray:
        return self.design(df) @ self.fit.beta

    def predict_median(self, df: pd.DataFrame) -> np.ndarray:
        """일 단위 중앙값 예측 T̂ = exp(Xβ) (로그정규의 중앙값; D013 규약 '중앙값 예측 고정')."""
        return np.exp(self.predict_log_median(df))

    def predict_prob(self, df: pd.DataFrame, horizon: float, floor_days: float = 0.5) -> np.ndarray:
        """순(net) P(T ≤ h) = Φ((log h − Xβ)/σ). 철회·폐기를 절단으로 본 확률 — CIF 가 아님(D021b §7-4)."""
        return stats.norm.cdf((np.log(max(horizon, floor_days)) - self.predict_log_median(df)) / self.sigma)

    def coef_table(self) -> pd.DataFrame:
        """계수표: name, beta, se, z, exp_beta(판매기간 승수 — 1 보다 크면 느림), feature(원 피처 이름)."""
        rows = []
        for n, b, s in zip(self.fit.names, self.fit.beta, self.fit.se):
            feat = n.split("=")[0] if "=" in n else n
            rows.append({"name": n, "feature": feat, "beta": float(b), "se": float(s),
                         "z": float(b / s) if s and np.isfinite(s) and s > 0 else float("nan"), "exp_beta": float(np.exp(b))})
        return pd.DataFrame(rows)


def fit_linear_aft(train: pd.DataFrame, spec: FeatureSpec = DEFAULT_SPEC, l2: float = 0.0,
                   time_col: str = "time", event_col: str = "event") -> LinearAFT:
    """train(as-of 절단된 `time`·`event` 포함) → 로그정규 AFT 선형 모델."""
    enc = fit_encoder(train, spec)
    X = build_design(train, enc)
    fit = fit_aft(X, train[time_col].to_numpy(), train[event_col].to_numpy(), enc.names, l2=l2)
    return LinearAFT(enc=enc, fit=fit, l2=l2)


def permutation_importance(model: LinearAFT, df: pd.DataFrame, metric, n_repeats: int = 3, seed: int = 0) -> pd.DataFrame:
    """순열 중요도(D023): 설계행렬에서 피처 그룹(범주면 더미 열 전부, 수치면 그 열)을 **같은 순열**로 섞고 metric(pred_median, df) 하락을 잰다.

    D022 `GBMHazard.feature_importance` 와 같은 정의(피처 단위 섞기, 평균·표준편차)라 두 모델을 같은 test 에서 비교할 수 있다.
    공선으로 빠진 열만 있는 그룹(예: 합성 v2 의 expiry_class)은 설계행렬에 열이 없어 Δ 0 — `n_cols` 0 으로 표시.
    """
    rng = np.random.default_rng(seed)
    X = model.design(df)
    names = model.enc.names
    base = float(metric(np.exp(X @ model.fit.beta), df))
    rows = []
    for feat in model.enc.spec.names:
        cols = [j for j, n in enumerate(names) if n == feat or n.startswith(feat + "=")]
        vals = []
        for _ in range(n_repeats):
            if not cols:
                vals.append(0.0)
                continue
            Xp = X.copy()
            perm = rng.permutation(len(df))
            Xp[:, cols] = X[perm][:, cols]
            vals.append(base - float(metric(np.exp(Xp @ model.fit.beta), df)))
        rows.append({"feature": feat, "delta": float(np.mean(vals)), "sd": float(np.std(vals)), "n_cols": len(cols)})
    return pd.DataFrame(rows).sort_values("delta", ascending=False).reset_index(drop=True)


def fit_sold_only_ols(train: pd.DataFrame, spec: FeatureSpec = DEFAULT_SPEC, time_col: str = "time",
                      event_col: str = "event", floor_days: float = 0.5) -> LinearAFT:
    """편향 대조군: sold(event=1) 행만으로 log T 최소제곱. 절단 행을 버리므로 짧은 쪽으로 치우친다(D013 Fig 2). σ 는 잔차 표준편차."""
    enc = fit_encoder(train, spec)
    sold = train[train[event_col] == 1]
    X = build_design(sold, enc)
    fit = ols(X, np.log(np.maximum(sold[time_col].to_numpy(float), floor_days)), enc.names)
    return LinearAFT(enc=enc, fit=fit, l2=0.0)
