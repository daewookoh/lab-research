"""D022 — 판매기간 트리 베이스라인: 이산시간 위험(discrete-time hazard) 그래디언트 부스팅 (2026-12-04).

백로그 D022 는 "LightGBM 베이스라인" 이지만 실행 환경에 `lightgbm` 을 설치할 수 없어(네트워크 차단, 11-30·12-04 재확인)
scikit-learn `HistGradientBoostingClassifier`(같은 히스토그램 기반 리프별 부스팅, 범주 피처 네이티브 지원)로 구현한다.
모듈 이름은 `duration_gbm` 으로 두고, LightGBM 이 설치되는 환경에서는 `_make_booster` 만 바꾸면 된다.

왜 이산시간 위험인가
  HistGB 에는 절단 우도(AFT·Cox)가 없다. sold 행만 회귀하면 D021 의 sold-only OLS 처럼 선택 편향이 생긴다(ECE .28, 편향 −.21).
  그래서 판매기간을 구간 격자(GRID, 일)로 자르고 "구간 k 에 들어왔을 때 그 구간 안에서 팔릴 확률" h_k(x) 를 이진 분류로 학습한다
  (person-period 전개, Singer & Willett 2003). 절단 행은 완전히 관측된 구간을 0 으로, 관측이 중간에 끊긴 마지막 구간은
  0 에 가중치 0.5 로 넣는다(보험수리 생명표 관행 — 빼면 위로, 1 로 넣으면 아래로 치우침; `partial`). sold 행은 판매 구간에 1, 그 앞 구간에 0.
  생존함수 S(t_k) = Π_{j≤k}(1 − h_j), 중앙값은 S 가 .5 를 지나는 구간 안에서 로그-선형 보간, P(T ≤ h) 는 S 보간.
  격자 끝(GRID[-1]) 을 넘는 꼬리는 마지막 구간의 위험률을 상수 위험(지수)로 연장해 중앙값을 닫는다(상한 MAX_DAYS).

구성
  GRID                 구간 경계(일). 합성 v2 중앙값 ≈ 50일, H=60 평가 → 0~56일은 7일, 그 뒤 점점 넓게, 300일까지 17구간.
  expand_person_period 행 × 구간 전개 → (피처 DataFrame + `interval_start` 열, 라벨, 원 행 인덱스).
  SellerEncoder        판매자 타깃 인코딩(D014 §5-4: **as-of train 으로만**). 값 = 판매자별 KM 중앙값의 로그를 전체 중앙값으로
                       축소(shrink, m=10)한 것. train 안에서는 자기 행의 결과가 자기 피처가 되지 않도록 5-fold out-of-fold.
  GBMHazard            학습된 모델: predict_survival(df) → S 행렬(n × K), predict_median(df) → 일, predict_prob(df, h) → 순 P(T ≤ h)
                       (철회·폐기는 절단 — CIF 아님, D021b §7-4), feature_importance(df) → 순열 중요도(검증 C 기준, D023 입력).
  fit_gbm_hazard()     train DataFrame + 파라미터 → GBMHazard.
  fit_sold_only_gbm()  편향 대조군: sold 행만 log T 회귀(HistGradientBoostingRegressor).
  inner_time_split()   D014 §5-6: 하이퍼파라미터 탐색용 train 안 시간 분할(train 의 마지막 달을 validation, as-of).

입력 DataFrame 은 split.time_split 이 돌려주는 train/test(`time`, `event` 열 포함). 실데이터 없음 — 합성 v2 로 개발·점검.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from src.eval.split import as_of_censor, assert_no_leakage, time_split
from src.eval.survival import kaplan_meier
from src.model.duration_linear import DEFAULT_SPEC, MODEL_FORBIDDEN, NUMERIC_TRANSFORMS, FeatureSpec, _NUMERIC_SOURCES, _with_season

__all__ = ["GRID", "MAX_DAYS", "DEFAULT_PARAMS", "PARTIAL_MODES", "expand_person_period", "SellerEncoder", "fit_seller_encoder",
           "GBMHazard", "fit_gbm_hazard", "fit_sold_only_gbm", "inner_time_split", "BACKEND"]

BACKEND = "sklearn.HistGradientBoosting"     # lightgbm 설치 불가 환경(2026-12-04 확인)

#: 구간 경계(일). 구간 k = (GRID[k], GRID[k+1]]. 17 구간.
GRID: tuple[float, ...] = (0, 7, 14, 21, 28, 35, 42, 49, 56, 70, 84, 98, 112, 140, 168, 210, 252, 300)
MAX_DAYS = 730.0

#: 1차 탐색 전 기본값(HistGB 기본에 가깝게, 리프 최소 표본만 person-period 전개를 감안해 키움).
DEFAULT_PARAMS: dict = {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 15, "min_samples_leaf": 50, "l2_regularization": 0.0}


# ----------------------------------------------------------------------------------------------- 피처 프레임
def _check_spec(spec: FeatureSpec) -> None:
    src_cols = set(spec.categorical)
    for n, key in spec.numeric.items():
        if key not in NUMERIC_TRANSFORMS:
            raise ValueError(f"알 수 없는 수치 변환: {n} → {key}")
        src_cols |= set(_NUMERIC_SOURCES[key])
    assert_no_leakage(src_cols)
    bad = sorted(set(spec.categorical) & MODEL_FORBIDDEN)
    if bad:
        raise ValueError(f"모델 추가 금지 열(D021): {bad}")


@dataclass
class CatCodes:
    """범주 → 정수 코드(train 수준 기준). train 에 없는 수준·결측은 -1 → HistGB 가 결측으로 다룬다(별도 가지)."""
    levels: dict[str, list] = field(default_factory=dict)

    def encode(self, col: str, values: pd.Series) -> np.ndarray:
        lv = {v: i for i, v in enumerate(self.levels[col])}
        return np.array([lv.get(v, -1) for v in values.astype(str)], dtype=float)


def _frame(df: pd.DataFrame, spec: FeatureSpec, cats: CatCodes, seller: "SellerEncoder | None", seller_values: np.ndarray | None) -> pd.DataFrame:
    df = _with_season(df, spec)        # D028: 시즌 명세면 s_ 열을 붙인다(없을 때만)
    cols: dict[str, np.ndarray] = {}
    for c in spec.categorical:
        x = cats.encode(c, df[c])
        cols[c] = np.where(x < 0, np.nan, x)
    for n, key in spec.numeric.items():
        cols[n] = NUMERIC_TRANSFORMS[key](df)
    if seller is not None:
        cols["seller_te"] = seller_values if seller_values is not None else seller.transform(df)
    return pd.DataFrame(cols, index=df.index)


# ----------------------------------------------------------------------------------------------- 판매자 타깃 인코딩
@dataclass
class SellerEncoder:
    key: str
    global_log_med: float
    seller_log_med: dict = field(default_factory=dict)     # 판매자 → 축소된 log 중앙값
    seller_n: dict = field(default_factory=dict)
    m: float = 10.0
    min_n: int = 3

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.key].map(self.seller_log_med).fillna(self.global_log_med).to_numpy(float)


def _km_log_median(g: pd.DataFrame, fallback: float) -> float:
    km = kaplan_meier(g.time.to_numpy(), g.event.to_numpy())
    return float(np.log(km.median)) if km.median is not None and km.median > 0 else fallback


def _fit_te(train: pd.DataFrame, key: str, m: float, min_n: int) -> SellerEncoder:
    gmed = _km_log_median(train, float(np.log(max(train.time.median(), 1.0))))
    enc = SellerEncoder(key=key, global_log_med=gmed, m=m, min_n=min_n)
    for k, g in train.groupby(key):
        n = len(g)
        if n < min_n:
            continue
        lm = _km_log_median(g, gmed)
        enc.seller_log_med[k] = (n * lm + m * gmed) / (n + m)
        enc.seller_n[k] = n
    return enc


def fit_seller_encoder(train: pd.DataFrame, key: str = "seller_id", m: float = 10.0, min_n: int = 3, n_folds: int = 5,
                       seed: int = 0) -> tuple[SellerEncoder, np.ndarray]:
    """train 으로 판매자 인코더를 만들고, train 행 자체에 쓸 **out-of-fold** 값도 돌려준다.

    반환 (encoder, oof_values): encoder 는 test 변환용(전체 train 통계), oof_values 는 train 각 행을 자기 fold 를 뺀 통계로 인코딩한 값
    (자기 결과가 자기 피처가 되는 train 안 누출 방지). fold 는 행 단위 무작위(판매자는 fold 마다 다른 행으로 남음).
    """
    full = _fit_te(train, key, m, min_n)
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, n_folds, len(train))
    oof = np.empty(len(train))
    for f in range(n_folds):
        enc_f = _fit_te(train[fold != f], key, m, min_n)
        oof[fold == f] = enc_f.transform(train[fold == f])
    return full, oof


# ----------------------------------------------------------------------------------------------- person-period 전개
PARTIAL_MODES = ("half", "exclude", "include")


def expand_person_period(time: np.ndarray, event: np.ndarray, grid: tuple[float, ...] = GRID,
                         partial: str = "half") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(row_index, interval_index, label, weight) 를 돌려준다.

    행 i 는 구간 k(GRID[k] < t ≤ GRID[k+1]) 중 GRID[k] < time_i 인 구간에 들어간다.
    sold: time 이 속한 구간까지(그 구간 라벨 1, 앞은 0, 가중치 1). 절단: GRID[k+1] ≤ time 인 완전 관측 구간은 0(가중치 1),
    관측이 구간 중간에 끊긴 **부분 관측 구간**은 `partial` 로 처리:
      "half"    (기본) 0 으로 넣되 가중치 0.5 — 보험수리(actuarial) 생명표 관행: 구간 중간 절단은 평균 절반 노출.
      "exclude" 뺀다 — 노출을 버려 위험률이 **위로** 치우침(관측 창 끝 구간에서 심함: 그 구간의 절단 행이 거의 다 부분 관측).
      "include" 0 으로 넣고 가중치 1 — Singer–Willett 관행(절단을 구간 끝으로 미룸), 위험률이 **아래로** 치우침.
    time 이 GRID[-1] 을 넘는 sold 행은 마지막 구간에 1 로(꼬리를 마지막 구간에 합침).
    """
    if partial not in PARTIAL_MODES:
        raise ValueError(f"partial 은 {PARTIAL_MODES} 중 하나")
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    g = np.asarray(grid, dtype=float)
    K = len(g) - 1
    rows, ks, ys, ws = [], [], [], []
    for k in range(K):
        lo, hi = g[k], g[k + 1]
        if k == K - 1:
            in_k = t > lo
        else:
            in_k = (t > lo) & (t <= hi)
        full = (t > hi) if k < K - 1 else np.zeros_like(in_k)      # 마지막 구간 너머는 없음(꼬리를 마지막 구간에 합침)
        sel_event = in_k & (e == 1)
        sel_zero = full | (in_k & (e == 0) & (t >= hi))       # 절단 행의 완전 관측 구간
        sel_part = in_k & (e == 0) & (t < hi)                 # 절단 행의 부분 관측 구간
        parts = [(sel_zero, 0, 1.0), (sel_event, 1, 1.0)]
        if partial == "half":
            parts.append((sel_part, 0, 0.5))
        elif partial == "include":
            parts.append((sel_part, 0, 1.0))
        for sel, y, w in parts:
            idx = np.nonzero(sel)[0]
            rows.append(idx)
            ks.append(np.full(len(idx), k))
            ys.append(np.full(len(idx), y))
            ws.append(np.full(len(idx), w))
    return np.concatenate(rows), np.concatenate(ks), np.concatenate(ys), np.concatenate(ws)


# ----------------------------------------------------------------------------------------------- 모델
def _make_booster(params: dict, categorical_mask: list[bool], seed: int):
    p = {**DEFAULT_PARAMS, **params}
    return HistGradientBoostingClassifier(
        learning_rate=p["learning_rate"], max_iter=p["max_iter"], max_leaf_nodes=p["max_leaf_nodes"],
        min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2_regularization"],
        categorical_features=categorical_mask, early_stopping=False, random_state=seed)


@dataclass
class GBMHazard:
    spec: FeatureSpec
    cats: CatCodes
    seller: SellerEncoder | None
    booster: object
    params: dict
    grid: tuple[float, ...] = GRID
    feature_names: list[str] = field(default_factory=list)
    n_train: int = 0
    n_pp: int = 0                    # person-period 행 수
    partial: str = "half"

    @property
    def n_intervals(self) -> int:
        return len(self.grid) - 1

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        return _frame(df, self.spec, self.cats, self.seller, None)

    def predict_hazard(self, df: pd.DataFrame, frame: pd.DataFrame | None = None) -> np.ndarray:
        """h(n × K): 구간별 조건부 판매 확률."""
        F = self.frame(df) if frame is None else frame
        n, K = len(F), self.n_intervals
        rep = pd.DataFrame(np.repeat(F.to_numpy(float), K, axis=0), columns=F.columns)
        rep["interval_start"] = np.tile(np.asarray(self.grid[:-1], dtype=float), n)
        h = self.booster.predict_proba(rep[self.feature_names])[:, 1]
        return h.reshape(n, K)

    def predict_survival(self, df: pd.DataFrame, frame: pd.DataFrame | None = None) -> np.ndarray:
        """S(n × K): S[:, k] = P(T > GRID[k+1])."""
        return np.cumprod(1.0 - self.predict_hazard(df, frame), axis=1)

    def _survival_at(self, S: np.ndarray, t: float) -> np.ndarray:
        """S(t) 를 격자 사이 로그-선형 보간(격자 끝 너머는 마지막 구간 위험률 상수 연장)."""
        g = np.asarray(self.grid, dtype=float)
        S_full = np.column_stack([np.ones(len(S)), S])          # S(g[0]=0) = 1
        if t <= 0:
            return np.ones(len(S))
        if t >= g[-1]:
            rate = -np.log(np.maximum(S[:, -1] / np.maximum(S_full[:, -2], 1e-12), 1e-12)) / (g[-1] - g[-2])
            return S[:, -1] * np.exp(-rate * (t - g[-1]))
        k = int(np.searchsorted(g, t, side="right") - 1)        # g[k] ≤ t < g[k+1]
        w = (t - g[k]) / (g[k + 1] - g[k])
        logS = np.log(np.maximum(S_full, 1e-12))
        return np.exp((1 - w) * logS[:, k] + w * logS[:, k + 1])

    def predict_prob(self, df: pd.DataFrame, horizon: float, frame: pd.DataFrame | None = None) -> np.ndarray:
        """순(net) P(T ≤ h) = 1 − S(h). 철회·폐기를 절단으로 본 확률 — CIF 가 아님."""
        return 1.0 - self._survival_at(self.predict_survival(df, frame), float(horizon))

    def predict_median(self, df: pd.DataFrame, frame: pd.DataFrame | None = None, q: float = 0.5) -> np.ndarray:
        """S 가 q 를 처음 지나는 구간 안에서 로그-선형 보간한 분위수(기본 중앙값, 일). 격자 끝까지 S > q 면 지수 꼬리로 닫고 MAX_DAYS 상한."""
        S = self.predict_survival(df, frame)
        g = np.asarray(self.grid, dtype=float)
        S_full = np.column_stack([np.ones(len(S)), S])
        logS = np.log(np.maximum(S_full, 1e-12))
        out = np.empty(len(S))
        cross = S < q
        first = np.where(cross.any(axis=1), cross.argmax(axis=1), -1)
        for i in range(len(S)):
            k = first[i]
            if k < 0:
                rate = (logS[i, -2] - logS[i, -1]) / (g[-1] - g[-2])
                out[i] = min(g[-1] + (logS[i, -1] - np.log(q)) / max(rate, 1e-9), MAX_DAYS)
            else:
                a, b = logS[i, k], logS[i, k + 1]              # S(g[k]) ≥ q > S(g[k+1])
                w = (a - np.log(q)) / max(a - b, 1e-12)
                out[i] = g[k] + w * (g[k + 1] - g[k])
        return out

    def feature_importance(self, df: pd.DataFrame, metric, n_repeats: int = 3, seed: int = 0) -> pd.DataFrame:
        """순열 중요도: 피처 하나를 섞었을 때 metric(pred_median, df) 가 얼마나 떨어지는지(평균·표준편차)."""
        rng = np.random.default_rng(seed)
        F = self.frame(df)
        base = float(metric(self.predict_median(df, F), df))
        rows = []
        for col in F.columns:
            vals = []
            for _ in range(n_repeats):
                Fp = F.copy()
                Fp[col] = rng.permutation(Fp[col].to_numpy())
                vals.append(base - float(metric(self.predict_median(df, Fp), df)))
            rows.append({"feature": col, "delta": float(np.mean(vals)), "sd": float(np.std(vals))})
        return pd.DataFrame(rows).sort_values("delta", ascending=False).reset_index(drop=True)


def fit_gbm_hazard(train: pd.DataFrame, spec: FeatureSpec = DEFAULT_SPEC, params: dict | None = None, seller_te: bool = False,
                   grid: tuple[float, ...] = GRID, partial: str = "half", seed: int = 0, time_col: str = "time",
                   event_col: str = "event") -> GBMHazard:
    """train(as-of 절단 `time`·`event`) → 이산시간 위험 GBM."""
    _check_spec(spec)
    train = _with_season(train, spec)
    cats = CatCodes({c: sorted(train[c].astype(str).unique().tolist()) for c in spec.categorical})
    seller, oof = (None, None)
    if seller_te:
        seller, oof = fit_seller_encoder(train, seed=seed)
    F = _frame(train, spec, cats, seller, oof)
    rows, ks, ys, ws = expand_person_period(train[time_col].to_numpy(), train[event_col].to_numpy(), grid, partial)
    pp = F.iloc[rows].reset_index(drop=True)
    pp["interval_start"] = np.asarray(grid, dtype=float)[ks]
    names = list(pp.columns)
    mask = [c in spec.categorical for c in names]
    booster = _make_booster(params or {}, mask, seed)
    booster.fit(pp[names], ys, sample_weight=ws)
    return GBMHazard(spec=spec, cats=cats, seller=seller, booster=booster, params={**DEFAULT_PARAMS, **(params or {})}, grid=grid,
                     feature_names=names, n_train=int(len(train)), n_pp=int(len(pp)), partial=partial)


@dataclass
class SoldOnlyGBM:
    """편향 대조군: sold 행만 log T 회귀(HistGradientBoostingRegressor). 절단 행을 버린다."""
    spec: FeatureSpec
    cats: CatCodes
    booster: object
    feature_names: list[str]
    sigma: float

    def predict_median(self, df: pd.DataFrame) -> np.ndarray:
        F = _frame(df, self.spec, self.cats, None, None)
        return np.exp(self.booster.predict(F[self.feature_names]))


def fit_sold_only_gbm(train: pd.DataFrame, spec: FeatureSpec = DEFAULT_SPEC, params: dict | None = None, seed: int = 0,
                      time_col: str = "time", event_col: str = "event", floor_days: float = 0.5) -> SoldOnlyGBM:
    _check_spec(spec)
    train = _with_season(train, spec)
    p = {**DEFAULT_PARAMS, **(params or {})}
    cats = CatCodes({c: sorted(train[c].astype(str).unique().tolist()) for c in spec.categorical})
    sold = train[train[event_col] == 1]
    F = _frame(sold, spec, cats, None, None)
    names = list(F.columns)
    y = np.log(np.maximum(sold[time_col].to_numpy(float), floor_days))
    reg = HistGradientBoostingRegressor(learning_rate=p["learning_rate"], max_iter=p["max_iter"], max_leaf_nodes=p["max_leaf_nodes"],
                                        min_samples_leaf=p["min_samples_leaf"], l2_regularization=p["l2_regularization"],
                                        categorical_features=[c in spec.categorical for c in names], early_stopping=False, random_state=seed)
    reg.fit(F[names], y)
    resid = y - reg.predict(F[names])
    return SoldOnlyGBM(spec, cats, reg, names, float(np.std(resid)))


# ----------------------------------------------------------------------------------------------- train 안 검증 분할
def inner_time_split(train: pd.DataFrame, cutoff, min_followup_days: int, outer_cutoff):
    """D014 §5-6: 하이퍼파라미터 탐색은 train 안에서 다시 시간 분할한다 — test 는 한 번만 본다.

    train 행은 이미 outer_cutoff 에서 as-of 절단된 라벨(`time`·`event`)을 갖고 있으므로, 원래 `status`·`observed_at` 로 되돌리지 않고
    inner cutoff 에서 다시 as-of 절단한다: inner-train = 등록일 < cutoff, 라벨은 cutoff 에서 절단; inner-val = cutoff ≤ 등록일 ≤
    outer_cutoff − H, 라벨은 outer as-of 라벨 그대로(outer_cutoff 까지 최소 H 일 추적).
    """
    d = train.copy()
    d["_end"] = pd.to_datetime(d.listed_date) + pd.to_timedelta(d.time, unit="D")
    d["_status"] = np.where(d.event == 1, "sold", "censored")
    sp = time_split(d, cutoff, min_followup_days=min_followup_days, observed_max=outer_cutoff, end_col="_end", event_col="_status",
                    event_value="sold")
    return sp
