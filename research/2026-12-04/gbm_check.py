"""D022 — 판매기간 트리 베이스라인(이산시간 위험 HistGradientBoosting) + 파라미터 1차 탐색을 합성 v2 로 점검한다 (2026-12-04). 전부 합성 데이터.

실행: python research/2026-12-04/gbm_check.py   (저장소 루트에서, 약 3~5분)
입력: data/synth/v2_flat.csv.gz, data/synth/params_v2.yaml (오라클 천장용 소분류 기본 중앙값)
출력: research/2026-12-04/gbm_check.txt, fig1_search.png, fig2_calibration_h.png, fig3_importance.png, search_results.csv

점검 항목(gbm.md 의 번호와 같음):
  1. 설정: 백엔드(lightgbm 설치 불가 → sklearn HistGB), 구간 격자, person-period 전개 크기, 피처 16(15 + interval_start), train 안 검증 분할(D014 §5-6).
  2. 파라미터 1차 탐색(inner-val C 기준, ECE60 순 병기) — 96 조합.
  3. P1(cutoff 07-01, H=60) 예측기 비교: 상수·소분류 KM·선형 AFT(15)·GBM 기본·GBM 탐색·GBM 탐색 + 판매자 TE·sold-only GBM(대조군)·선형+GBM 평균·오라클 승수 천장
     — v2 형식(C + sold ±20% + ECE60 순·CIF) 주, v1 형식 병기. 판매자 클러스터 부트스트랩 CI + ΔC 짝 CI.
  4. P2 롤링 4 fold(05-01~08-01, H=60; 파라미터는 §2 에서 고정).
  5. h=30/60/90 판매 확률 출력 — 보정(ECE 순·CIF) GBM vs 선형 AFT(로그정규).
  6. 순열 중요도(inner-val, D023 입력 미리보기).
  7. 격자 민감도(월 단위 거친 격자 vs 기본).
  8. 절단 처리 대조: 절단 행의 부분 관측 구간을 0 으로 넣는 변형(Singer–Willett 관행) vs 제외(기본).
"""
from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import metrics as M  # noqa: E402
from src.eval import split as S  # noqa: E402
from src.eval.survival import kaplan_meier, lognormal_aft, lognormal_event_prob  # noqa: E402
from src.model import duration_gbm as G  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cc4"]
CAUSE = {"sold": 1, "withdrawn": 2, "disposed": 3}
N_BOOT = 200
H_MAIN = 60
CUTOFF = "2026-07-01"
INNER_CUTOFF, INNER_H = "2026-05-01", 30


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


# ---------------------------------------------------------------- 0. 적재
df = pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")
df["listed_date"] = pd.to_datetime(df.listed_date)
df["observed_at"] = pd.to_datetime(df.observed_at)
df["cause"] = df.status.map(CAUSE).fillna(0).astype(int)
PARAMS = yaml.safe_load((ROOT / "data/synth/params_v2.yaml").read_text(encoding="utf-8"))
BASE_MED = {k: float(v["median_days"]) for k, v in PARAMS["leaves"].items()}
SPEC = DL.DEFAULT_SPEC
say("# D022 판매기간 트리 베이스라인(이산시간 위험 GBM) 점검 — 2026-12-04 (전부 합성 데이터 v2 seed 20261118)")
say(f"거래 {len(df)} / 등록일 {df.listed_date.min().date()} ~ {df.listed_date.max().date()} / 관측 기준일 {df.observed_at.max().date()}")


def oracle_mult(d: pd.DataFrame) -> np.ndarray:
    return d.category_code.map(BASE_MED).to_numpy(float) * d.latent_mult_total.to_numpy(float)


def evaluate(pred: np.ndarray, prob60: np.ndarray, test: pd.DataFrame) -> dict:
    """v1·v2 지표 묶음. prob60 = 모델 자체의 순 P(T ≤ 60) (GBM 은 S 보간, AFT 는 로그정규)."""
    r = M.duration_eval(pred, test.time, test.event, status=test.status)
    r["within_7d"] = M.within_pct(test.time[test.event == 1], pred[test.event.to_numpy() == 1], 0.20, 7.0)
    c60 = M.cif_calibration(prob60, test.time.to_numpy(), test.cause.to_numpy(), 60)
    r["ece60"], r["ece60_net"] = c60["ece"], c60["ece_net"]
    r["_bins"] = c60["bins"]
    return r


def fmt_v2(r: dict) -> str:
    return f"C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} (∨7일 {r['within_7d']:.3f}) | ECE60 순 {r['ece60_net']:.3f} / CIF {r['ece60']:.3f} | log편향 {r['mean_log_ratio']:+.2f}"


def fmt_v1(r: dict) -> str:
    return f"±20% {r['within_pct']:.3f} | 절단적중 v1 {r['censored_hit']:.3f} | 합산 v1 {r['hit_all']:.3f} | C {r['c_index']:.3f} | MAPE {r['mape']:.0f}%"


# ---------------------------------------------------------------- 1. 설정
say(f"\n## 1. 설정 — 백엔드 {G.BACKEND} (lightgbm import 실패, 네트워크 차단으로 설치 불가 — 11-30 과 같음)")
sp1 = S.time_split(df, CUTOFF, min_followup_days=H_MAIN)
tr, te = sp1.train, sp1.test
say(f"  P1 train {len(tr)} (절단율 {1 - tr.event.mean():.3f}) / test {len(te)} (절단율 {1 - te.event.mean():.3f})")
say(f"  구간 격자 {len(G.GRID) - 1}개: {list(map(int, G.GRID))} 일 ; 꼬리(>{int(G.GRID[-1])}일)는 마지막 구간 위험률 상수 연장, 중앙값 상한 {int(G.MAX_DAYS)}일")
rows, ks, ys, ws = G.expand_person_period(tr.time.to_numpy(), tr.event.to_numpy())
say(f"  person-period 전개: {len(tr)} 행 → {len(rows)} 행 (행당 평균 {len(rows) / len(tr):.1f} 구간), 양성(판매) {int(ys.sum())} = train sold {int(tr.event.sum())} ✔ "
    f"; 절단 행의 부분 관측 마지막 구간 {int((ws == 0.5).sum())} 행은 0·가중치 .5(보험수리 관행, §8 대조) ; train 최대 관측 {tr.time.max():.0f}일 → 그 뒤 구간은 학습 자료 없음(외삽)")
km_tr = kaplan_meier(tr.time.to_numpy(), tr.event.to_numpy())
say("  구간별 train 위험률(가중 라벨 평균; 자료 없음은 –): " + ", ".join(
    f"{int(G.GRID[k])}~{int(G.GRID[k + 1])} " + (f"{np.average(ys[ks == k], weights=ws[ks == k]):.3f}" if (ks == k).any() else "–") for k in range(len(G.GRID) - 1)))
m_def = G.fit_gbm_hazard(tr)
say(f"  피처 {len(m_def.feature_names)}: {', '.join(m_def.feature_names)} (범주 10 은 정수 코드 + HistGB categorical_features, train 에 없는 수준은 결측 가지)")
say(f"  금지 열 검사: D014 목록 + 모델 추가 금지 {sorted(DL.MODEL_FORBIDDEN)} 통과 (duration_linear 의 _check 재사용)")
isp = G.inner_time_split(tr, INNER_CUTOFF, INNER_H, pd.Timestamp(CUTOFF))
itr, iva = isp.train, isp.test
iva["cause"] = iva.event.astype(int)          # inner 라벨은 outer as-of 라벨 → 원인도 거기서(판매 1 / 그 외 절단 0); 원래 status 의 cause 를 쓰면 안 됨
say(f"  train 안 검증 분할(D014 §5-6): inner cutoff {INNER_CUTOFF}, H={INNER_H}(outer 07-01 까지의 추적이라 60 은 불가) → inner-train {len(itr)} (절단율 {1 - itr.event.mean():.3f}, "
    f"as-of 절단 {isp.n_train_asof_censored}) / inner-val {len(iva)} (등록 {iva.listed_date.min().date()}~{iva.listed_date.max().date()}, 절단율 {1 - iva.event.mean():.3f}) ; test 는 §3 에서 한 번만")

# ---------------------------------------------------------------- 2. 탐색
say("\n## 2. 파라미터 1차 탐색 — inner-val C 기준(동률이면 ECE60 순), 96 조합")
grid = {"learning_rate": [0.03, 0.1], "max_iter": [100, 300], "max_leaf_nodes": [7, 15, 31], "min_samples_leaf": [20, 50, 100, 200], "l2_regularization": [0.0, 1.0]}
keys = list(grid)
t1 = time.time()
res = []
for combo in itertools.product(*grid.values()):
    p = dict(zip(keys, combo))
    m = G.fit_gbm_hazard(itr, params=p)
    F = m.frame(iva)
    pred = m.predict_median(iva, F)
    r = M.duration_eval(pred, iva.time, iva.event)
    c = M.cif_calibration(m.predict_prob(iva, 60, F), iva.time.to_numpy(), iva.cause.to_numpy(), 60)
    res.append({**p, "val_c": r["c_index"], "val_within": r["within_pct"], "val_ece60_net": c["ece_net"], "n_pp": m.n_pp})
RES = pd.DataFrame(res).sort_values(["val_c", "val_ece60_net"], ascending=[False, True]).reset_index(drop=True)
RES.to_csv(OUT / "search_results.csv", index=False)
BEST = {k: RES.iloc[0][k] for k in keys}
BEST = {k: (int(v) if k in ("max_iter", "max_leaf_nodes", "min_samples_leaf") else float(v)) for k, v in BEST.items()}
say(f"  {len(RES)} 조합 {time.time() - t1:.0f}초 ; inner-val C 범위 {RES.val_c.min():.3f}~{RES.val_c.max():.3f}, ECE60 순 범위 {RES.val_ece60_net.min():.3f}~{RES.val_ece60_net.max():.3f}")
say("  상위 8:")
for r in RES.head(8).itertuples():
    say(f"    lr {r.learning_rate:.2f} iter {int(r.max_iter):3d} leaves {int(r.max_leaf_nodes):2d} min_leaf {int(r.min_samples_leaf):3d} l2 {r.l2_regularization:.0f} → C {r.val_c:.3f} ±20% {r.val_within:.3f} ECE60순 {r.val_ece60_net:.3f}")
d_row = RES[(RES.learning_rate == 0.1) & (RES.max_iter == 300) & (RES.max_leaf_nodes == 15) & (RES.min_samples_leaf == 50) & (RES.l2_regularization == 0)]
say(f"  기본값(lr .1, iter 200, leaves 15, min_leaf 50, l2 0) 에 가장 가까운 격자점(iter 300): C {d_row.val_c.iloc[0]:.3f} ECE60순 {d_row.val_ece60_net.iloc[0]:.3f} (순위 {d_row.index[0] + 1}/{len(RES)})")
say("  파라미터별 평균 inner-val C(주효과):")
for k in keys:
    g = RES.groupby(k).val_c.agg(["mean", "max"])
    say(f"    {k:18s} " + " | ".join(f"{v}: 평균 {g.loc[v, 'mean']:.3f} 최대 {g.loc[v, 'max']:.3f}" for v in g.index))
say(f"  선택: {BEST}")
lin_i = DL.fit_linear_aft(itr)
say(f"  (같은 inner-val 에서 선형 AFT C {M.duration_eval(lin_i.predict_median(iva), iva.time, iva.event)['c_index']:.3f})")

fig1, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
ax = axes[0]
for i, (lr, g) in enumerate(RES.groupby("learning_rate")):
    ax.scatter(g.min_samples_leaf + (i - 0.5) * 6, g.val_c, s=14, color=C[i], alpha=0.7, label=f"lr {lr}")
ax.set_xlabel("min_samples_leaf (jittered by learning rate)")
ax.set_ylabel("inner-val C-index")
ax.set_title("96 configs: val C vs min_samples_leaf", fontsize=9)
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
ax = axes[1]
ax.scatter(RES.val_ece60_net, RES.val_c, s=14, color=C[0], alpha=0.6)
ax.scatter([RES.val_ece60_net.iloc[0]], [RES.val_c.iloc[0]], s=60, facecolors="none", edgecolors=C[1], lw=1.5, label="selected")
ax.set_xlabel("inner-val ECE60 (net)")
ax.set_ylabel("inner-val C-index")
ax.set_title("C vs calibration trade-off", fontsize=9)
ax.legend(fontsize=7)
ax.grid(alpha=0.3)
fig1.suptitle("D022 Fig 1 — hyper-parameter search on inner validation (train < 07-01, inner cutoff 05-01, H=30, synthetic v2)", fontsize=9)
fig1.tight_layout()
fig1.savefig(OUT / "fig1_search.png")
plt.close(fig1)


# ---------------------------------------------------------------- 3. P1
def fit_predictors(train: pd.DataFrame) -> dict:
    km = kaplan_meier(train.time, train.event)
    gmed = km.median if km.median is not None else float(train.time.max())
    sub = S.train_group_stat(train, "category_code", lambda g: kaplan_meier(g.time, g.event).median, default=gmed, min_n=20)
    sub_pred_tr = np.log(train.category_code.map(sub).fillna(gmed).to_numpy())
    aft_sub = lognormal_aft(np.column_stack([np.ones(len(train)), sub_pred_tr]), train.time.to_numpy(), train.event.to_numpy(), ["i", "s"])
    Xo = np.column_stack([np.ones(len(train)), np.log(oracle_mult(train))])
    aft_or = lognormal_aft(Xo, train.time.to_numpy(), train.event.to_numpy(), ["i", "o"])
    return {"const": gmed, "sub": sub, "sigma_const": aft_sub.sigma, "sigma_sub": aft_sub.sigma, "sigma_or": aft_or.sigma,
            "lin": DL.fit_linear_aft(train), "gbm_def": G.fit_gbm_hazard(train), "gbm": G.fit_gbm_hazard(train, params=BEST),
            "gbm_te": G.fit_gbm_hazard(train, params=BEST, seller_te=True), "sold_gbm": G.fit_sold_only_gbm(train, params=BEST)}


NAMES = ["상수(train KM)", "소분류 KM 중앙값", "선형 AFT(15 피처)", "GBM 기본", "GBM 탐색", "GBM 탐색 + 판매자 TE", "sold-only GBM(대조군)", "선형+GBM 평균(log)", "오라클 승수(천장)"]


def predict(p: dict, test: pd.DataFrame) -> tuple[dict, dict]:
    """(중앙값 예측, 순 P(T≤60)) 두 사전."""
    med, pr = {}, {}
    med["상수(train KM)"] = np.full(len(test), p["const"])
    pr["상수(train KM)"] = lognormal_event_prob(med["상수(train KM)"], p["sigma_const"], 60)
    med["소분류 KM 중앙값"] = test.category_code.map(p["sub"]).fillna(p["const"]).to_numpy()
    pr["소분류 KM 중앙값"] = lognormal_event_prob(med["소분류 KM 중앙값"], p["sigma_sub"], 60)
    med["선형 AFT(15 피처)"] = p["lin"].predict_median(test)
    pr["선형 AFT(15 피처)"] = p["lin"].predict_prob(test, 60)
    for key, name in (("gbm_def", "GBM 기본"), ("gbm", "GBM 탐색"), ("gbm_te", "GBM 탐색 + 판매자 TE")):
        F = p[key].frame(test)
        med[name] = p[key].predict_median(test, F)
        pr[name] = p[key].predict_prob(test, 60, F)
    med["sold-only GBM(대조군)"] = p["sold_gbm"].predict_median(test)
    pr["sold-only GBM(대조군)"] = lognormal_event_prob(med["sold-only GBM(대조군)"], p["sold_gbm"].sigma, 60)
    med["선형+GBM 평균(log)"] = np.exp(0.5 * (np.log(med["선형 AFT(15 피처)"]) + np.log(med["GBM 탐색"])))
    pr["선형+GBM 평균(log)"] = 0.5 * (pr["선형 AFT(15 피처)"] + pr["GBM 탐색"])
    med["오라클 승수(천장)"] = oracle_mult(test)
    pr["오라클 승수(천장)"] = lognormal_event_prob(med["오라클 승수(천장)"], p["sigma_or"], 60)
    return med, pr


say(f"\n## 3. P1 (cutoff {CUTOFF}, H={H_MAIN}) — 예측기 9종 (GBM 탐색 = §2 선택 파라미터로 전체 train 재학습)")
t1 = time.time()
P1 = fit_predictors(tr)
med1, pr1 = predict(P1, te)
R1 = {n: evaluate(med1[n], pr1[n], te) for n in NAMES}
say(f"  학습 {time.time() - t1:.0f}초 ; GBM person-period {P1['gbm'].n_pp} 행, 판매자 TE: train 판매자 {len(P1['gbm_te'].seller.seller_log_med)}명 인코딩(min_n 3, m 10, OOF 5-fold)")
say("  [v2 형식 — D021b §7 제안: C + sold ±20% + ECE60(순·CIF)]")
for n in NAMES:
    say(f"    {n:22s} {fmt_v2(R1[n])}")
say("  [v1 형식 — D013·D014 표와 이어짐]")
for n in NAMES:
    say(f"    {n:22s} {fmt_v1(R1[n])}")
say(f"  GBM 탐색 중앙값 예측 분포(일): p1/p10/p50/p90/p99 = " + "/".join(f"{v:.0f}" for v in np.percentile(med1["GBM 탐색"], [1, 10, 50, 90, 99]))
    + f" ; 선형 AFT = " + "/".join(f"{v:.0f}" for v in np.percentile(med1["선형 AFT(15 피처)"], [1, 10, 50, 90, 99]))
    + f" ; 격자 끝(300일) 너머로 연장된 예측 {int((med1['GBM 탐색'] > G.GRID[-1]).sum())}건, 상한({int(G.MAX_DAYS)}) 도달 {int((med1['GBM 탐색'] >= G.MAX_DAYS).sum())}건")
say(f"  예측 상관(log 중앙값): 선형 AFT vs GBM 탐색 Spearman {pd.Series(med1['선형 AFT(15 피처)']).corr(pd.Series(med1['GBM 탐색']), method='spearman'):.3f}, "
    f"vs 오라클 승수: 선형 {pd.Series(med1['선형 AFT(15 피처)']).corr(pd.Series(med1['오라클 승수(천장)']), method='spearman'):.3f} / GBM {pd.Series(med1['GBM 탐색']).corr(pd.Series(med1['오라클 승수(천장)']), method='spearman'):.3f}")


def c_fn(t, e, p):
    return M.duration_eval(p, t, e)["c_index"]


def dc_fn(t, e, pa, pb):
    return c_fn(t, e, pa) - c_fn(t, e, pb)


say(f"  판매자 클러스터 부트스트랩 95% CI ({N_BOOT}회, test 판매자 {te.seller_id.nunique()}명):")
for n in ("선형 AFT(15 피처)", "GBM 탐색", "GBM 탐색 + 판매자 TE", "선형+GBM 평균(log)"):
    pc, lc, hc = S.cluster_bootstrap_ci(c_fn, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), med1[n], n_boot=N_BOOT, seed=0)
    say(f"    {n:22s} C {pc:.3f} [{lc:.3f},{hc:.3f}]")
for a_, b_ in (("GBM 탐색", "선형 AFT(15 피처)"), ("GBM 탐색", "소분류 KM 중앙값"), ("GBM 탐색 + 판매자 TE", "GBM 탐색"), ("선형+GBM 평균(log)", "선형 AFT(15 피처)")):
    pd_, ld, hd = S.cluster_bootstrap_ci(dc_fn, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), med1[a_], med1[b_], n_boot=N_BOOT, seed=0)
    say(f"    ΔC {a_} − {b_}: {pd_:+.3f} [{ld:+.3f},{hd:+.3f}]")

# ---------------------------------------------------------------- 4. P2
say("\n## 4. P2 롤링 4 fold (cutoff 05-01~08-01, H=60; GBM 파라미터는 §2 의 07-01 inner 선택값으로 고정) — 평균[최소, 최대]")
rows4 = []
for cut in S.monthly_cutoffs("2026-05-01", "2026-08-01"):
    sp = S.time_split(df, cut, min_followup_days=H_MAIN)
    p = fit_predictors(sp.train)
    m_, pr_ = predict(p, sp.test)
    for n in NAMES:
        r = evaluate(m_[n], pr_[n], sp.test)
        rows4.append({"cutoff": cut.strftime("%m-%d"), "pred": n, "n_train": len(sp.train), "n_test": len(sp.test), "c_index": r["c_index"],
                      "within_pct": r["within_pct"], "ece60_net": r["ece60_net"], "ece60": r["ece60"]})
R4 = pd.DataFrame(rows4)
for cut, g in R4.groupby("cutoff", sort=True):
    g = g.set_index("pred")
    say(f"  cutoff {cut}: train {int(g.n_train.iloc[0]):5d} test {int(g.n_test.iloc[0]):5d} | " + " | ".join(
        f"{n.split('(')[0].strip()} C {g.loc[n, 'c_index']:.3f} ECE60순 {g.loc[n, 'ece60_net']:.3f}" for n in ("소분류 KM 중앙값", "선형 AFT(15 피처)", "GBM 탐색", "GBM 탐색 + 판매자 TE", "선형+GBM 평균(log)")))
agg = R4.groupby("pred")[["c_index", "within_pct", "ece60_net", "ece60"]].agg(["mean", "min", "max"])
for n in NAMES:
    a_ = agg.loc[n]
    say(f"  4 fold {n:22s}: C {a_[('c_index', 'mean')]:.3f} [{a_[('c_index', 'min')]:.3f},{a_[('c_index', 'max')]:.3f}] | sold ±20% {a_[('within_pct', 'mean')]:.3f} | "
        f"ECE60 순 {a_[('ece60_net', 'mean')]:.3f} [{a_[('ece60_net', 'min')]:.3f},{a_[('ece60_net', 'max')]:.3f}] CIF {a_[('ece60', 'mean')]:.3f}")
piv = R4.pivot(index="cutoff", columns="pred", values="c_index")
say(f"  fold 별 순위: GBM 탐색 > 선형 AFT 인 fold {int((piv['GBM 탐색'] > piv['선형 AFT(15 피처)']).sum())}/4 ; 평균 > 선형 AFT {int((piv['선형+GBM 평균(log)'] > piv['선형 AFT(15 피처)']).sum())}/4 ; "
    f"GBM+TE > GBM {int((piv['GBM 탐색 + 판매자 TE'] > piv['GBM 탐색']).sum())}/4 ; GBM 탐색 > 소분류 KM {int((piv['GBM 탐색'] > piv['소분류 KM 중앙값']).sum())}/4")

# ---------------------------------------------------------------- 5. h=30/60/90
say("\n## 5. h = 30/60/90 일 판매 확률 출력 — 보정 ECE(순·CIF), P1 test (GBM 은 S 보간, 선형 AFT 는 로그정규 Φ)")
say("    h    | GBM 탐색 ECE 순 / CIF | 선형 AFT 순 / CIF | 소분류 KM 순 / CIF | 관측 순(1−KM) / CIF | GBM 예측 평균 / 선형 예측 평균")
cal = {}
for h in (30, 60, 90):
    out = {}
    for n, pr in (("GBM 탐색", P1["gbm"].predict_prob(te, h)), ("선형 AFT(15 피처)", P1["lin"].predict_prob(te, h)),
                  ("소분류 KM 중앙값", lognormal_event_prob(med1["소분류 KM 중앙값"], P1["sigma_sub"], h))):
        out[n] = M.cif_calibration(pr, te.time.to_numpy(), te.cause.to_numpy(), h)
    cal[h] = out
    g, l_, s_ = out["GBM 탐색"], out["선형 AFT(15 피처)"], out["소분류 KM 중앙값"]
    say(f"    {h:3d}  | {g['ece_net']:.3f} / {g['ece']:.3f}           | {l_['ece_net']:.3f} / {l_['ece']:.3f}       | {s_['ece_net']:.3f} / {s_['ece']:.3f}        | {g['overall_net']:.3f} / {g['overall_cif']:.3f}         | {g['overall_pred']:.3f} / {l_['overall_pred']:.3f}")
say("  (CIF 쪽 ECE 가 h 와 함께 커지는 것은 두 모델 공통 — 순 확률 모델이라 철회를 못 봄, D021b §7-4·D023b)")
fig2, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=130)
for ax, h in zip(axes, (30, 60, 90)):
    ax.plot([0, 1], [0, 1], color="#999", lw=0.8)
    for n, col, mk in (("소분류 KM 중앙값", C[2], "s"), ("선형 AFT(15 피처)", C[0], "o"), ("GBM 탐색", C[1], "^")):
        b = cal[h][n]["bins"]
        ax.plot([x["pred_mean"] for x in b], [x["net"] for x in b], mk + "-", color=col, ms=4, label=f"{n} ECE(net) {cal[h][n]['ece_net']:.3f}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(f"predicted net P(sale ≤ {h}d)")
    ax.set_ylabel(f"observed net 1−KM at {h}d")
    ax.set_title(f"h = {h}", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper left")
    ax.grid(alpha=0.3)
fig2.suptitle("D022 Fig 2 — calibration of sale-probability outputs by decile (P1: cutoff 07-01, H=60, synthetic v2)", fontsize=9)
fig2.tight_layout()
fig2.savefig(OUT / "fig2_calibration_h.png")
plt.close(fig2)

# ---------------------------------------------------------------- 6. 순열 중요도
say("\n## 6. 순열 중요도 (inner-val, 3회 평균, 기준 = C-index 하락) — D023 입력 미리보기 (test 는 쓰지 않음)")
m_i = G.fit_gbm_hazard(itr, params=BEST, seller_te=True)
imp = m_i.feature_importance(iva, lambda pred, d: M.duration_eval(pred, d.time, d.event)["c_index"], n_repeats=3)
base_c_i = M.duration_eval(m_i.predict_median(iva), iva.time, iva.event)["c_index"]
say(f"  기준 inner-val C {base_c_i:.3f} (GBM 탐색 + TE)")
for r in imp.itertuples():
    say(f"    {r.feature:20s} ΔC {-r.delta:+.3f} ± {r.sd:.3f}")
say("  (D021 ablation 순서 채널 > 브랜드 > 가격비 > 등급 과 비교. `interval_start` 는 기저 위험(구간 효과)이라 빼면 S 가 평평해져 당연히 큼)")
fig3, ax = plt.subplots(figsize=(7, 5), dpi=130)
ax.barh(imp.feature[::-1], imp.delta[::-1], xerr=imp.sd[::-1], color=C[0])
ax.set_xlabel("permutation importance: drop in inner-val C-index")
ax.set_title("D022 Fig 3 — permutation importance (GBM + seller TE, inner-val, synthetic v2)", fontsize=9)
ax.grid(alpha=0.3, axis="x")
fig3.tight_layout()
fig3.savefig(OUT / "fig3_importance.png")
plt.close(fig3)

# ---------------------------------------------------------------- 7. 격자 민감도
say("\n## 7. 격자 민감도 (P1, GBM 탐색 파라미터)")
grids = {"기본 17구간(7일→점증)": G.GRID, "주 단위 균등 20구간(7일×20, 140일)": tuple(range(0, 141, 7)) + (210, 300),
         "거친 6구간(30일)": (0, 30, 60, 90, 120, 180, 300), "촘촘 3일(0~60)+기본": tuple(range(0, 61, 3)) + (70, 84, 98, 112, 140, 168, 210, 252, 300)}
for name, gr in grids.items():
    m = G.fit_gbm_hazard(tr, params=BEST, grid=gr)
    F = m.frame(te)
    r = evaluate(m.predict_median(te, F), m.predict_prob(te, 60, F), te)
    say(f"    {name:28s} K {len(gr) - 1:2d} pp {m.n_pp:6d} → C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | ECE60 순 {r['ece60_net']:.3f} / CIF {r['ece60']:.3f}")

# ---------------------------------------------------------------- 8. 절단 처리 대조
say("\n## 8. 절단 행의 부분 관측 구간 처리 (P1, GBM 탐색 파라미터) — half(기본, 0·가중치 .5) vs exclude(뺌) vs include(0·가중치 1)")
for mode in G.PARTIAL_MODES:
    m = G.fit_gbm_hazard(tr, params=BEST, partial=mode)
    F = m.frame(te)
    pm = m.predict_median(te, F)
    r = evaluate(pm, m.predict_prob(te, 60, F), te)
    _, ks_, ys_, ws_ = G.expand_person_period(tr.time.to_numpy(), tr.event.to_numpy(), partial=mode)
    hz = " ".join(f"{np.average(ys_[ks_ == k], weights=ws_[ks_ == k]):.2f}" for k in range(8, 13) if (ks_ == k).any())
    say(f"    {mode:8s} pp {m.n_pp:6d} → C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | ECE60 순 {r['ece60_net']:.3f} / CIF {r['ece60']:.3f} | "
        f"예측 중앙값 중위 {np.median(pm):.1f}일 p90 {np.percentile(pm, 90):.0f} | train 위험률 56~140일 구간: {hz}")
say("  (exclude 는 관측 창 끝(112~140일)에서 위험률이 .9 까지 치솟아 긴 예측을 전부 112~140일로 눌렀고(첫 실행에서 확인), include 는 반대로 낮춤. half 를 기본으로 둠)")

say(f"\n소요 {time.time() - T0:.0f}초. 그림: fig1_search.png, fig2_calibration_h.png, fig3_importance.png ; 탐색표 search_results.csv")
(OUT / "gbm_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
