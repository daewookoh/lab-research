"""D025 — 등급 분류 모델 베이스라인 + 혼동행렬 점검 (2026-12-10). 전부 합성 데이터 v2.

실행: python research/2026-12-10/grade_clf_check.py   (저장소 루트에서, 약 5분)
입력: data/synth/v2_flat.csv.gz, research/2026-11-19/scores_v0_v2.csv.gz (D012 등록 시점 v0 점수)
출력: research/2026-12-10/grade_clf_check.txt, fig1_f1_by_model.png, fig2_confusion.png, fig3_prob_vs_rate.png,
      model_table.csv, rolling_table.csv, bounds_table.csv

점검 항목(grade_clf.md 의 번호와 같음):
  1. 학습 행 선택 — 라벨 있는 행만 쓸 때 cutoff 직전 등록의 라벨 분포가 어떻게 치우치는지(선택 편향), 추적 보장 행만으로 제한한 경우와 비교.
  2. P1 test(H=90, L1) 에서 모델 × 결정 규칙 비교: 직접 분류 3종(다항·HGB·서열) × {argmax, median, balanced/가중} ,
     생존 모델 2종(선형 AFT·GBM 위험) × {median, 경계 재조정, 가중} , v0 D006, 오라클. macro F1·QWK·정확도·혼동행렬·클러스터 CI.
  3. 확률 품질 — 로그손실·Brier·클래스별 평균 예측확률 vs 실제 비율(순 확률 vs L1 라벨의 정의 차이).
  4. 경계 민감도 (21,45,90) — 12-09 노트 6-1 약속.
  5. P2 롤링 4 fold (H=90).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import grade as G  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import split as S  # noqa: E402
from src.model import duration_gbm as DG  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402
from src.model import grade_clf as GC  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cc4", "#888888"]
CUTOFF = "2026-07-01"
H = 90
BOUNDS = G.DEFAULT_BOUNDS
V0_CUTS = (75.0, 60.0, 45.0)
GR = list(G.GRADES)
GBM_PARAMS = {"learning_rate": 0.03, "max_iter": 300, "max_leaf_nodes": 7, "min_samples_leaf": 200, "l2_regularization": 1.0}   # D022 선택


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def cnt_str(y) -> str:
    c = G.label_counts(y)
    n = max(sum(v for k, v in c.items() if k != "None"), 1)
    return " ".join(f"{k} {v}({v / n:.2f})" for k, v in c.items() if k != "None") + f" | 라벨불가 {c['None']}"


def eval_grade(y_true, y_pred) -> dict:
    keep = GC.labeled_mask(y_true)
    rep = M.classification_report(y_true[keep], y_pred[keep], GR)
    od = G.ordinal_report(y_true[keep], y_pred[keep])
    return {"n": rep["n"], "macro_f1": rep["macro_f1"], "accuracy": rep["accuracy"], "qwk": od["qwk"], "adjacent": od["adjacent_acc"],
            **{f"f1_{g}": rep["per_class"][g]["f1"] for g in GR}, "cm": rep["cm"], "pred_counts": G.label_counts(y_pred[keep])}


def fmt(r: dict) -> str:
    return (f"macro F1 {r['macro_f1']:.3f} | QWK {r['qwk']:.3f} | 정확도 {r['accuracy']:.3f} | F1 A/B/C/D "
            f"{r['f1_A']:.2f}/{r['f1_B']:.2f}/{r['f1_C']:.2f}/{r['f1_D']:.2f} | 예측 " + " ".join(f"{g} {r['pred_counts'][g]}" for g in GR))


def mf1(y, p):
    return M.classification_report(y, p, GR)["macro_f1"]


def dmf1(y, p1, p2):
    return mf1(y, p2) - mf1(y, p1)


# ---------------------------------------------------------------- 0. 적재
flat = pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")
sc = pd.read_csv(ROOT / "research/2026-11-19/scores_v0_v2.csv.gz")
df = flat.merge(sc[["transaction_id", "total"]], on="transaction_id", how="inner")
df["listed_date"] = pd.to_datetime(df.listed_date)
df["observed_at"] = pd.to_datetime(df.observed_at)
say("# D025 등급 분류 모델 베이스라인 점검 — 2026-12-10 (전부 합성 데이터 v2 seed 20261118 + D012 v0 점수)")
sp = S.time_split(df, CUTOFF, min_followup_days=H)
tr, te = sp.train, sp.test
y_tr = G.outcome_grade(tr.time, tr.event, tr.status, BOUNDS, withdrawn_as="D")
y_te = G.outcome_grade(te.time, te.event, te.status, BOUNDS, withdrawn_as="D")
say(f"P1 cutoff {CUTOFF}, H={H}: train {len(tr)} (라벨 {GC.labeled_mask(y_tr).sum()}) / test {len(te)} (라벨 {GC.labeled_mask(y_te).sum()})")
say(f"  train 라벨 분포(as-of): {cnt_str(y_tr)}")
say(f"  test  라벨 분포:        {cnt_str(y_te)}")

# ---------------------------------------------------------------- 1. 학습 행 선택(선택 편향)
say("\n## 1. 학습 행 선택 — 라벨 있는 행만 쓰면 cutoff 직전 등록이 치우치는가")
ff = GC.full_followup_only(tr, CUTOFF, H)
days_to_cut = (pd.Timestamp(CUTOFF) - tr.listed_date).dt.days.to_numpy()
for lo, hi in [(0, 30), (30, 60), (60, 90), (90, 180), (180, 10_000)]:
    m = (days_to_cut >= lo) & (days_to_cut < hi)
    say(f"  등록일이 cutoff 전 {lo:3d}~{hi if hi < 10_000 else '∞':>3}일: 행 {m.sum():5d} | {cnt_str(y_tr[m])}")
say(f"  → 추적 보장 행(등록 ≤ cutoff − 90일) {ff.sum()} / {len(tr)} ; 라벨 분포 {cnt_str(y_tr[ff])}")
say(f"  → 전체 라벨 행 {GC.labeled_mask(y_tr).sum()} 의 분포 {cnt_str(y_tr)} — 직전 90일 행은 A 과대·D(미판매) 과소")


def fit_direct(train, y, spec=DL.DEFAULT_SPEC, hgb_seed=0):
    return {
        "다항 로지스틱": GC.fit_multinomial(train, y, spec),
        "다항 로지스틱(balanced)": GC.fit_multinomial(train, y, spec, class_weight="balanced"),
        "HGB 분류": GC.fit_hgb_grade(train, y, spec, seed=hgb_seed),
        "HGB 분류(balanced)": GC.fit_hgb_grade(train, y, spec, class_weight="balanced", seed=hgb_seed),
        "서열 로지스틱": GC.fit_ordinal_logit(train, y, spec),
    }


t1 = time.time()
y_tr_ff = np.where(ff, y_tr, None)
m_all = fit_direct(tr, y_tr)
m_ff = fit_direct(tr, y_tr_ff)
say(f"  (직접 분류 5종 × 2 학습 {time.time() - t1:.0f}s ; 서열 로지스틱 수렴 {m_all['서열 로지스틱'].converged}/{m_ff['서열 로지스틱'].converged}, "
    f"n_train 전체 {m_all['서열 로지스틱'].n_train} / 추적 보장 {m_ff['서열 로지스틱'].n_train})")
say("  test macro F1 / QWK (median 결정) — 전체 라벨 행 학습 vs 추적 보장 행 학습:")
rows_sel = []
for name in m_all:
    ra = eval_grade(y_te, GC.decide(m_all[name].predict_proba(te), "median"))
    rf = eval_grade(y_te, GC.decide(m_ff[name].predict_proba(te), "median"))
    pa, pf = GC.prob_scores(m_all[name].predict_proba(te), y_te), GC.prob_scores(m_ff[name].predict_proba(te), y_te)
    say(f"    {name:24s}: 전체 {ra['macro_f1']:.3f}/{ra['qwk']:.3f} (logloss {pa['logloss']:.3f}, P̄(A) {pa['mean_prob']['A']:.3f}) | "
        f"추적 보장 {rf['macro_f1']:.3f}/{rf['qwk']:.3f} (logloss {pf['logloss']:.3f}, P̄(A) {pf['mean_prob']['A']:.3f}) | 실제 A 비율 {pa['true_rate']['A']:.3f}")
    rows_sel.append({"model": name, "f1_all": ra["macro_f1"], "f1_ff": rf["macro_f1"], "logloss_all": pa["logloss"], "logloss_ff": pf["logloss"]})
USE_FF = np.mean([r["logloss_ff"] < r["logloss_all"] for r in rows_sel]) >= 0.5
say(f"  → 이후 직접 분류는 {'추적 보장 행' if USE_FF else '전체 라벨 행'} 학습을 쓴다(로그손실 기준 다수결)")
MD = m_ff if USE_FF else m_all
Y_FIT = y_tr_ff if USE_FF else y_tr

# ---------------------------------------------------------------- 2. 모델 × 결정 규칙
say("\n## 2. P1 test (H=90, L1) — 모델 × 결정 규칙")
t1 = time.time()
lin = DL.fit_linear_aft(tr, DL.DEFAULT_SPEC)
gbm = DG.fit_gbm_hazard(tr, DL.DEFAULT_SPEC, params=GBM_PARAMS, seed=0)
say(f"  (생존 모델 학습 {time.time() - t1:.0f}s — 선형 AFT σ {lin.sigma:.3f}, GBM person-period {gbm.n_pp})")
PROB_TR: dict[str, np.ndarray] = {}
PROB_TE: dict[str, np.ndarray] = {}
for name, m in MD.items():
    PROB_TR[name], PROB_TE[name] = m.predict_proba(tr), m.predict_proba(te)
PROB_TR["선형 AFT(순 확률)"] = G.grade_probs_lognormal(lin.predict_log_median(tr), lin.sigma, BOUNDS)
PROB_TE["선형 AFT(순 확률)"] = G.grade_probs_lognormal(lin.predict_log_median(te), lin.sigma, BOUNDS)
PROB_TR["GBM 위험(순 확률)"] = GC.survival_grade_probs(gbm, tr, BOUNDS)
PROB_TE["GBM 위험(순 확률)"] = GC.survival_grade_probs(gbm, te, BOUNDS)

PRED: dict[str, np.ndarray] = {}
PRED["v0 D006 경계(75/60/45)"] = G.grade_from_cuts(te.total, V0_CUTS)
v0_cuts, _ = G.tune_cuts(tr.total.to_numpy(float), y_tr, descending=True, n_grid=25)
PRED["v0 train 재조정"] = G.grade_from_cuts(te.total, v0_cuts)
aft_cuts, _ = G.tune_cuts(lin.predict_log_median(tr), y_tr, descending=False, n_grid=25)
PRED["선형 AFT 경계 재조정(D024)"] = G.grade_from_cuts(lin.predict_log_median(te), aft_cuts, descending=False)
gbm_cuts, _ = G.tune_cuts(np.log(gbm.predict_median(tr)), y_tr, descending=False, n_grid=25)
PRED["GBM 중앙값 경계 재조정"] = G.grade_from_cuts(np.log(gbm.predict_median(te)), gbm_cuts, descending=False)
WEIGHTS: dict[str, np.ndarray] = {}
for name in PROB_TE:
    p_te = PROB_TE[name]
    PRED[f"{name} · argmax"] = GC.decide(p_te, "argmax")
    PRED[f"{name} · median"] = GC.decide(p_te, "median")
    w, f1w = GC.tune_weights(PROB_TR[name], Y_FIT if name in MD else y_tr)
    WEIGHTS[name] = w
    PRED[f"{name} · 가중(train)"] = GC.decide(p_te, "weights", weights=w)
PRED["오라클 잠재 T"] = G.grade_from_cuts(te.latent_T_days, BOUNDS, descending=False)
PRED["다수 클래스 B"] = np.full(len(te), "B", dtype=object)

RES: dict[str, dict] = {}
rows2 = []
say(f"  {'모델 · 결정':40s}: 지표")
for name, yp in PRED.items():
    r = eval_grade(y_te, yp)
    RES[name] = r
    say(f"  {name:40s}: {fmt(r)}")
    rows2.append({"split": "P1", "model": name, **{k: v for k, v in r.items() if k not in ("cm", "pred_counts")}})
say("  train 가중(A 고정 1): " + " ; ".join(f"{n} {np.round(w, 2).tolist()}" for n, w in WEIGHTS.items()))
say(f"  v0 재조정 경계 {tuple(round(c, 1) for c in v0_cuts)} ; AFT 재조정 경계(일) {tuple(round(float(np.exp(c)), 1) for c in aft_cuts)} ; "
    f"GBM 재조정 경계(일) {tuple(round(float(np.exp(c)), 1) for c in gbm_cuts)}")
pd.DataFrame(rows2).to_csv(OUT / "model_table.csv", index=False)

# 비오라클 상위 / CI
non = [n for n in RES if not n.startswith("오라클") and not n.startswith("다수")]
top = sorted(non, key=lambda n: RES[n]["macro_f1"], reverse=True)
say("  비오라클 순위(macro F1) 상위 8: " + " > ".join(f"{n} {RES[n]['macro_f1']:.3f}" for n in top[:8]))
keep = GC.labeled_mask(y_te)
yt = y_te[keep]
sid = te.seller_id.to_numpy()[keep]
BEST = top[0]
REF = "선형 AFT 경계 재조정(D024)"
V0 = "v0 D006 경계(75/60/45)"
ci_best = S.cluster_bootstrap_ci(mf1, sid, yt, PRED[BEST][keep], n_boot=300)
ci_ref = S.cluster_bootstrap_ci(mf1, sid, yt, PRED[REF][keep], n_boot=300)
ci_d = S.cluster_bootstrap_ci(dmf1, sid, yt, PRED[REF][keep], PRED[BEST][keep], n_boot=300)
ci_dv = S.cluster_bootstrap_ci(dmf1, sid, yt, PRED[V0][keep], PRED[BEST][keep], n_boot=300)
say(f"  판매자 클러스터 부트스트랩 95% CI: {BEST} {ci_best[0]:.3f} [{ci_best[1]:.3f},{ci_best[2]:.3f}] ; {REF} {ci_ref[0]:.3f} [{ci_ref[1]:.3f},{ci_ref[2]:.3f}]")
say(f"  짝 차이: 최선 − AFT 재조정 {ci_d[0]:+.3f} [{ci_d[1]:+.3f},{ci_d[2]:+.3f}] ; 최선 − v0 D006 {ci_dv[0]:+.3f} [{ci_dv[1]:+.3f},{ci_dv[2]:+.3f}]")
# 직접 분류 최선 vs 생존 최선
best_direct = max([n for n in non if n.split(" · ")[0] in MD], key=lambda n: RES[n]["macro_f1"])
best_surv = max([n for n in non if n.split(" · ")[0] not in MD and not n.startswith("v0")], key=lambda n: RES[n]["macro_f1"])
ci_ds = S.cluster_bootstrap_ci(dmf1, sid, yt, PRED[best_surv][keep], PRED[best_direct][keep], n_boot=300)
say(f"  직접 분류 최선 {best_direct} {RES[best_direct]['macro_f1']:.3f} vs 생존 변환 최선 {best_surv} {RES[best_surv]['macro_f1']:.3f} : "
    f"짝 차이 {ci_ds[0]:+.3f} [{ci_ds[1]:+.3f},{ci_ds[2]:+.3f}]")
# 혼동행렬
CM_SHOW = [V0, REF, best_direct, best_surv]
for name in CM_SHOW:
    say(f"  혼동행렬 {name} (행=정답 A/B/C/D, 열=예측):")
    for i, g in enumerate(GR):
        say(f"    {g} " + " ".join(f"{x:5d}" for x in RES[name]["cm"][i]))
# 서열 로지스틱 계수 상위
ol = MD["서열 로지스틱"]
ct = ol.coef_table().assign(abs_beta=lambda d: d.beta.abs()).sort_values("abs_beta", ascending=False)
say("  서열 로지스틱 |β| 상위 8 (β>0 = 느린 등급 쪽, exp β = 누적 오즈비): " + " ; ".join(f"{r.name} {r.beta:+.2f}" for r in ct.head(8).itertuples()))
say(f"  서열 임계 θ {np.round(ol.cuts, 2).tolist()} ; 선형 AFT 와 서열 로지스틱 선형 예측치 상관(test) {np.corrcoef(lin.predict_log_median(te), ol.linear(te))[0, 1]:.3f}")

# ---------------------------------------------------------------- 3. 확률 품질
say("\n## 3. 확률 품질 (test 라벨 행) — 로그손실 · Brier · 평균 예측확률 vs 실제 비율")
rows3 = []
for name, p in PROB_TE.items():
    s = GC.prob_scores(p, y_te)
    say(f"  {name:24s}: logloss {s['logloss']:.3f} | Brier {s['brier']:.3f} | P̄ A/B/C/D " + "/".join(f"{s['mean_prob'][g]:.3f}" for g in GR)
        + " | 실제 " + "/".join(f"{s['true_rate'][g]:.3f}" for g in GR))
    rows3.append({"model": name, **{k: v for k, v in s.items() if k in ("logloss", "brier")}, **{f"p_{g}": s["mean_prob"][g] for g in GR}})
say("  → 순 확률(AFT·GBM) 은 철회를 절단으로 보므로 D 를 과소·A 를 과대 예측하는 것이 정의상 당연 — L1 라벨(철회=D) 과 맞춘 직접 분류가 로그손실에서 앞서야 정상")
# 순 확률을 철회 비율로 보정: P_L1(D) ≈ P_net(D) + (1−P_net(D))·w, w = train 에서 90일 안 철회 비율
w_rate = float(np.mean(tr.status.isin(["withdrawn", "disposed"]) & (tr.time <= H)))
p = PROB_TE["선형 AFT(순 확률)"].copy()
adj = p * (1 - w_rate)
adj[:, 3] += w_rate
s_adj = GC.prob_scores(adj, y_te)
r_adj = eval_grade(y_te, GC.decide(adj, "median"))
say(f"  선형 AFT 순 확률에 상수 철회율 w={w_rate:.3f} 혼합(P' = (1−w)P + w·1[D]) → logloss {s_adj['logloss']:.3f}, P̄(D) {s_adj['mean_prob']['D']:.3f}, median 결정 macro F1 {r_adj['macro_f1']:.3f} / QWK {r_adj['qwk']:.3f}")
PRED["선형 AFT 철회율 혼합 · median"] = GC.decide(adj, "median")
RES["선형 AFT 철회율 혼합 · median"] = r_adj

# ---------------------------------------------------------------- 4. 경계 민감도
say("\n## 4. 경계 민감도 — (21,45,90): 라벨·모델 모두 그 경계로 다시")
rows4 = []
for b in [(30.0, 60.0, 90.0), (21.0, 45.0, 90.0)]:
    ytr_b = G.outcome_grade(tr.time, tr.event, tr.status, b, withdrawn_as="D")
    yte_b = G.outcome_grade(te.time, te.event, te.status, b, withdrawn_as="D")
    ytr_fit = np.where(ff, ytr_b, None) if USE_FF else ytr_b
    mods = {"다항 로지스틱": GC.fit_multinomial(tr, ytr_fit), "HGB 분류": GC.fit_hgb_grade(tr, ytr_fit, seed=0), "서열 로지스틱": GC.fit_ordinal_logit(tr, ytr_fit)}
    cand = {}
    for n, m in mods.items():
        cand[f"{n} · median"] = GC.decide(m.predict_proba(te), "median")
        w, _ = GC.tune_weights(m.predict_proba(tr), ytr_fit)
        cand[f"{n} · 가중"] = GC.decide(m.predict_proba(te), "weights", weights=w)
    p_aft = G.grade_probs_lognormal(lin.predict_log_median(te), lin.sigma, b)
    cand["선형 AFT · median"] = GC.decide(p_aft, "median")
    cuts_b, _ = G.tune_cuts(lin.predict_log_median(tr), ytr_b, descending=False, n_grid=25)
    cand["선형 AFT · 재조정"] = G.grade_from_cuts(lin.predict_log_median(te), cuts_b, descending=False)
    cand["v0 D006"] = PRED[V0]
    cand["오라클 T"] = G.grade_from_cuts(te.latent_T_days, b, descending=False)
    say(f"  경계 {tuple(int(x) for x in b)} 라벨 분포 {cnt_str(yte_b)}")
    say("    " + " | ".join(f"{n} {eval_grade(yte_b, v)['macro_f1']:.3f}/{eval_grade(yte_b, v)['qwk']:.3f}" for n, v in cand.items()))
    for n, v in cand.items():
        r = eval_grade(yte_b, v)
        rows4.append({"bounds": "/".join(str(int(x)) for x in b), "model": n, "macro_f1": r["macro_f1"], "qwk": r["qwk"]})
pd.DataFrame(rows4).to_csv(OUT / "bounds_table.csv", index=False)

# ---------------------------------------------------------------- 5. 롤링
say("\n## 5. P2 롤링 4 fold (cutoff 05-01~08-01, H=90, L1) — macro F1 / QWK")
rows5 = []
ROLL = ["v0 D006", "선형 AFT 재조정", "선형 AFT median", "GBM 위험 median", "다항 median", "다항 가중", "HGB median", "HGB 가중", "서열 median", "서열 가중", "오라클 T"]
for cut in S.monthly_cutoffs("2026-05-01", "2026-08-01"):
    s = S.time_split(df, cut, min_followup_days=H)
    a, b_ = s.train, s.test
    ya = G.outcome_grade(a.time, a.event, a.status, BOUNDS, withdrawn_as="D")
    yb = G.outcome_grade(b_.time, b_.event, b_.status, BOUNDS, withdrawn_as="D")
    ya_fit = np.where(GC.full_followup_only(a, cut, H), ya, None) if USE_FF else ya
    la = DL.fit_linear_aft(a, DL.DEFAULT_SPEC)
    ga = DG.fit_gbm_hazard(a, DL.DEFAULT_SPEC, params=GBM_PARAMS, seed=0)
    mm = {"다항": GC.fit_multinomial(a, ya_fit), "HGB": GC.fit_hgb_grade(a, ya_fit, seed=0), "서열": GC.fit_ordinal_logit(a, ya_fit)}
    pr = {"v0 D006": G.grade_from_cuts(b_.total, V0_CUTS)}
    cuts_a, _ = G.tune_cuts(la.predict_log_median(a), ya, descending=False, n_grid=25)
    pr["선형 AFT 재조정"] = G.grade_from_cuts(la.predict_log_median(b_), cuts_a, descending=False)
    pr["선형 AFT median"] = GC.decide(G.grade_probs_lognormal(la.predict_log_median(b_), la.sigma, BOUNDS), "median")
    pr["GBM 위험 median"] = GC.decide(GC.survival_grade_probs(ga, b_, BOUNDS), "median")
    for n, m in mm.items():
        pr[f"{n} median"] = GC.decide(m.predict_proba(b_), "median")
        w, _ = GC.tune_weights(m.predict_proba(a), ya_fit)
        pr[f"{n} 가중"] = GC.decide(m.predict_proba(b_), "weights", weights=w)
    pr["오라클 T"] = G.grade_from_cuts(b_.latent_T_days, BOUNDS, descending=False)
    line = f"  cutoff {cut.strftime('%m-%d')}: train {len(a):5d} test {len(b_):5d} (라벨 {GC.labeled_mask(yb).sum():5d}) |"
    for n in ROLL:
        r = eval_grade(yb, pr[n])
        rows5.append({"cutoff": cut.strftime("%m-%d"), "model": n, "n_labeled": r["n"], "macro_f1": r["macro_f1"], "qwk": r["qwk"], "accuracy": r["accuracy"]})
    g = {x["model"]: x for x in rows5 if x["cutoff"] == cut.strftime("%m-%d")}
    say(line + " ".join(f" {n} {g[n]['macro_f1']:.3f}" for n in ROLL if n != "오라클 T"))
R5 = pd.DataFrame(rows5)
R5.to_csv(OUT / "rolling_table.csv", index=False)
agg = R5.groupby("model")[["macro_f1", "qwk"]].agg(["mean", "min", "max"])
for n in ROLL:
    x = agg.loc[n]
    say(f"  4 fold {n:16s}: macro F1 {x[('macro_f1', 'mean')]:.3f} [{x[('macro_f1', 'min')]:.3f},{x[('macro_f1', 'max')]:.3f}] | QWK {x[('qwk', 'mean')]:.3f} [{x[('qwk', 'min')]:.3f},{x[('qwk', 'max')]:.3f}]")
piv = R5.pivot(index="cutoff", columns="model", values="macro_f1")
best_roll = agg[("macro_f1", "mean")].drop("오라클 T").idxmax()
best_direct_roll = agg[("macro_f1", "mean")].loc[[n for n in ROLL if n.split(" ")[0] in ("다항", "HGB", "서열")]].idxmax()
say(f"  4 fold 평균 최선(비오라클) {best_roll} ; 직접 분류 최선 {best_direct_roll} ; fold 별 {best_direct_roll} > 선형 AFT 재조정 "
    f"{int((piv[best_direct_roll] > piv['선형 AFT 재조정']).sum())}/4 ; 서열 median > 다항 median {int((piv['서열 median'] > piv['다항 median']).sum())}/4 ; "
    f"HGB median > 다항 median {int((piv['HGB median'] > piv['다항 median']).sum())}/4 ; 가중 > median(같은 모델, 3 모델 × 4 fold) "
    f"{int(sum((piv[f'{m} 가중'] > piv[f'{m} median']).sum() for m in ('다항', 'HGB', '서열')))}/12")

# ---------------------------------------------------------------- 그림
fig, ax = plt.subplots(figsize=(10, 4.8))
names = [n for n in RES if n not in ("다수 클래스 B",)]
vals = [RES[n]["macro_f1"] for n in names]
qwk = [RES[n]["qwk"] for n in names]
x = np.arange(len(names))
ax.bar(x - 0.2, vals, 0.4, color=C[0], label="macro F1")
ax.bar(x + 0.2, qwk, 0.4, color=C[1], label="QWK")
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=60, ha="right", fontsize=6.5)
ax.set_title("D025 모델 × 결정 규칙 — P1 test (H=90, L1), 합성 v2")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig1_f1_by_model.png", dpi=130)
plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(14, 4.2))
for ax, name in zip(axes, CM_SHOW):
    cm = RES[name]["cm"]
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(GR); ax.set_yticklabels(GR)
    ax.set_xlabel("예측"); ax.set_ylabel("정답 (L1)")
    ax.set_title(f"{name}\nmacro F1 {RES[name]['macro_f1']:.3f} / QWK {RES[name]['qwk']:.3f}", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig2_confusion.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
R3 = pd.DataFrame(rows3).set_index("model")
tr_rate = [np.mean(yt == g) for g in GR]
w = 0.8 / (len(R3) + 1)
for i, (n, r) in enumerate(R3.iterrows()):
    ax.bar(np.arange(4) + (i - len(R3) / 2) * w, [r[f"p_{g}"] for g in GR], w, color=C[i], label=f"{n} (logloss {r.logloss:.2f})")
ax.bar(np.arange(4) + (len(R3) - len(R3) / 2) * w, tr_rate, w, color="black", label="실제 비율 (L1)")
ax.set_xticks(range(4)); ax.set_xticklabels(GR)
ax.set_ylabel("test 평균 예측확률")
ax.set_title("클래스별 평균 예측확률 vs 실제 비율 — 순 확률은 D 과소")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig3_prob_vs_rate.png", dpi=130)
plt.close(fig)

say(f"\n(소요 {time.time() - T0:.0f}s)")
(OUT / "grade_clf_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
