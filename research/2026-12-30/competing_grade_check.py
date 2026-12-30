"""D056 (D023b 2/2 잔여) — 등급 D 확률 = 1 − 판매 CIF 로 L1 등급 F1·QWK 재측정 (2026-12-30). 전부 합성 데이터(v2 seed 20261118 · v2.1b seed 20261222).

실행: python research/2026-12-30/competing_grade_check.py   (저장소 루트에서, 약 3~4분)
입력: data/synth/v2.parquet, data/synth/v2_1b.parquet, research/2026-11-19/scores_v0_v2.csv.gz (D012 v0 점수 — v0 기준선용)
출력: research/2026-12-30/competing_grade_check.txt, fig1_f1_qwk.png, fig2_reliability_d.png, fig3_rolling.png,
      prob_table.csv, model_table.csv, paired_ci_table.csv, reliability_table.csv, bounds_table.csv, swr_table.csv, rolling_table.csv

점검 항목(competing_grade.md 의 번호와 같음):
  1. P1(cutoff 07-01, H=90) L1 라벨에서 등급 확률 4종의 확률 품질 — 순 Φ(선형 AFT 16) / 순 + 상수 철회율 혼합(D025 §3) / **CIF(경쟁위험 Weibull W)** / 서열 로지스틱:
     다중 로그손실·Brier·클래스별 평균 예측확률 vs 실제 비율, D 등급 십분위 보정(ECE_D).
  2. 확률 × 결정 규칙(argmax·median·cost·train 가중·경계 재조정) → macro F1·QWK·정확도·혼동행렬, 판매자 클러스터 부트스트랩 짝 CI.
     기준점: D028 16 명세 — AFT 재조정 .377 / 서열 median .385(QWK .462) / AFT 순확률 median .332 ; D025 철회율 혼합 ; 오라클 T(.835)·오라클 min(T,W).
  3. 경계 민감도 (21,45,90) — CIF 모델은 재학습 없이 확률만 다시 자른다.
  4. v2.1b — 철회 모델에 `seller_withdraw_rate` 를 더한 CIF 등급 확률: 로그손실·F1·QWK 변화 + 판매자 철회율 삼분위별 P̄(D) vs 실제 D 비율.
  5. P2 롤링 4 fold(05~08-01, H=90): macro F1·QWK·로그손실 — AFT 재조정 / AFT 순 median / 혼합 median / CIF median / CIF 재조정 / 서열 median.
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
from src.model import competing_aft as CA  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402
from src.model import grade_clf as GC  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a5cc4", "#888888", "#444444"]
CUTOFF, H = "2026-07-01", 90
BOUNDS = G.DEFAULT_BOUNDS
V0_CUTS = (75.0, 60.0, 45.0)
GR = list(G.GRADES)
N_BOOT = 300
SHRINK_A = 10.0
ROLL = S.monthly_cutoffs("2026-05-01", "2026-08-01")
SPEC16 = DL.SEASON_SPEC


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["listed_date"] = pd.to_datetime(d.listed_date)
    d["observed_at"] = pd.to_datetime(d.observed_at)
    d["cause"] = CA.cause_codes(d.status)
    return d


def cnt_str(y) -> str:
    c = G.label_counts(y)
    n = max(sum(v for k, v in c.items() if k != "None"), 1)
    return " ".join(f"{k} {v}({v / n:.2f})" for k, v in c.items() if k != "None") + f" | 라벨불가 {c['None']}"


def eval_grade(y_true, y_pred) -> dict:
    rep = M.classification_report(y_true, y_pred, GR)
    od = G.ordinal_report(y_true, y_pred)
    return {"n": rep["n"], "macro_f1": rep["macro_f1"], "accuracy": rep["accuracy"], "qwk": od["qwk"], "adjacent": od["adjacent_acc"],
            **{f"f1_{g}": rep["per_class"][g]["f1"] for g in GR}, "cm": rep["cm"], "pred_counts": G.label_counts(y_pred)}


def fmt(r: dict) -> str:
    return (f"macro F1 {r['macro_f1']:.3f} | QWK {r['qwk']:.3f} | 정확도 {r['accuracy']:.3f} | F1 A/B/C/D "
            f"{r['f1_A']:.2f}/{r['f1_B']:.2f}/{r['f1_C']:.2f}/{r['f1_D']:.2f} | 예측 " + " ".join(f"{g} {r['pred_counts'][g]}" for g in GR))


def mf1(y, p):
    return M.classification_report(y, p, GR)["macro_f1"]


def dmf1(y, p1, p2):
    return mf1(y, p2) - mf1(y, p1)


def qwk(y, p):
    return G.ordinal_report(y, p)["qwk"]


def dqwk(y, p1, p2):
    return qwk(y, p2) - qwk(y, p1)


def ll_of(y, p):
    return GC.prob_scores(p, y)["logloss"]


def dll(y, p1, p2):
    return ll_of(y, p2) - ll_of(y, p1)


def withdraw_rate_train(tr: pd.DataFrame, h: float = H) -> float:
    """D025 §3 과 같은 정의: train 에서 h 일 안 철회·폐기 비율(as-of 절단 행 제외하지 않음 — D025 재현)."""
    return float(np.mean(tr.status.isin(["withdrawn", "disposed"]) & (tr.time <= h)))


def add_seller_withdraw_rate(sp: S.TimeSplit, a: float = SHRINK_A) -> tuple[pd.DataFrame, pd.DataFrame]:
    """D034b·D023b 와 같은 정의: train 의 as-of 철회 사건으로 판매자별 수축 철회율(train 행은 LOO, test 행은 train 전체)."""
    tr = sp.train.copy()
    tr["ev_w"] = CA.cause_event(tr, 2)
    p0 = float(tr.ev_w.mean())
    agg = tr.groupby("seller_id").ev_w.agg(["sum", "count"])
    k = agg["sum"].reindex(tr.seller_id).to_numpy(); n = agg["count"].reindex(tr.seller_id).to_numpy()
    tr["seller_withdraw_rate"] = (k - tr.ev_w.to_numpy() + a * p0) / (n - 1 + a)
    te = sp.test.copy()
    k = agg["sum"].reindex(te.seller_id).fillna(0).to_numpy(); n = agg["count"].reindex(te.seller_id).fillna(0).to_numpy()
    te["seller_withdraw_rate"] = (k + a * p0) / (n + a)
    return tr.drop(columns=["ev_w"]), te


def fit_all(tr: pd.DataFrame, y_tr, spec=SPEC16, spec_w=None) -> dict:
    """등급 확률을 내는 모델 4종: 선형 AFT(순), 경쟁위험(CIF), 서열 로지스틱 + train 철회율."""
    t1 = time.time()
    lin = DL.fit_linear_aft(tr, spec)
    cmp_ = CA.fit_competing_aft(tr, spec, spec_withdraw=spec_w, dist_withdraw="weibull")
    ol = GC.fit_ordinal_logit(tr, y_tr, spec)
    return {"lin": lin, "cmp": cmp_, "ol": ol, "w_rate": withdraw_rate_train(tr), "sec": time.time() - t1}


def probs_of(models: dict, df: pd.DataFrame, bounds=BOUNDS) -> dict[str, np.ndarray]:
    lin, cmp_, ol = models["lin"], models["cmp"], models["ol"]
    net = G.grade_probs_lognormal(lin.predict_log_median(df), lin.sigma, bounds)
    return {"순 Φ (선형 AFT 16)": net,
            "순 + 철회율 혼합 (D025)": GC.mix_withdraw_rate(net, models["w_rate"]),
            "CIF (경쟁위험, Weibull W)": GC.competing_grade_probs(cmp_, df, bounds),
            "서열 로지스틱 16": ol.predict_proba(df)}


DL.register_numeric("seller_withdraw_rate", lambda d: d.seller_withdraw_rate.to_numpy(float), ("seller_withdraw_rate",))
SPEC16_SWR = DL.FeatureSpec(categorical=SPEC16.categorical, numeric={**SPEC16.numeric, "seller_withdraw_rate": "seller_withdraw_rate"})

say("# D056 (D023b 2/2 잔여) 등급 D 확률 = 1 − 판매 CIF 로 L1 등급 재측정 — 2026-12-30 (전부 합성 데이터: v2 seed 20261118 · v2.1b seed 20261222, 기준일 2026-11-18)")
sc = pd.read_csv(ROOT / "research/2026-11-19/scores_v0_v2.csv.gz")[["transaction_id", "total"]]
v2 = prep(pd.read_parquet(ROOT / "data/synth/v2.parquet")).merge(sc, on="transaction_id", how="inner")
v21b = prep(pd.read_parquet(ROOT / "data/synth/v2_1b.parquet"))
say(f"v2 n {len(v2)} (v0 점수 조인 후) / v2.1b n {len(v21b)} ; 상태 v2 " + " / ".join(f"{s} {v:.3f}" for s, v in v2.status.value_counts(normalize=True).items()))

# ---------------------------------------------------------------- 1. 확률 품질
say(f"\n## 1. P1(cutoff {CUTOFF}, H={H}) L1 라벨 — 등급 확률 4종의 확률 품질")
sp = S.time_split(v2, CUTOFF, min_followup_days=H)
tr, te = sp.train, sp.test
y_tr = G.outcome_grade(tr.time, tr.event, tr.status, BOUNDS, withdrawn_as="D")
y_te = G.outcome_grade(te.time, te.event, te.status, BOUNDS, withdrawn_as="D")
keep = GC.labeled_mask(y_te)
yt, sid = y_te[keep], te.seller_id.to_numpy()[keep]
say(f"train {len(tr)} (as-of 절단 {sp.n_train_asof_censored}, 라벨 {GC.labeled_mask(y_tr).sum()}) / test {len(te)} (라벨 {keep.sum()}) ; test 분포 {cnt_str(y_te)}")
d_src = te[keep].assign(y=yt)
d_w = (d_src.y == "D") & d_src.status.isin(["withdrawn", "disposed"]) & (d_src.time <= H)
say(f"  test D {int((yt == 'D').sum())} 중 철회·폐기 {int(d_w.sum())} ({d_w.sum() / max((yt == 'D').sum(), 1):.2f}) / 90일 넘겨 미판매 {int((yt == 'D').sum() - d_w.sum())}")
MD = fit_all(tr, y_tr)
say(f"  (학습 {MD['sec']:.0f}s — 선형 AFT σ {MD['lin'].sigma:.3f} ; 경쟁위험 판매 σ {MD['cmp'].sale.sigma:.3f} · 철회 Weibull σ_w {MD['cmp'].competing[2].sigma:.3f} 사건 {MD['cmp'].competing[2].n_event} ; "
    f"서열 수렴 {MD['ol'].converged} ; train 90일 철회율 w {MD['w_rate']:.3f})")
PROB_TE = probs_of(MD, te)
PROB_TR = probs_of(MD, tr)
rows1, rel_rows = [], []
REL = {}
for name, p in PROB_TE.items():
    s = GC.prob_scores(p, y_te)
    r = GC.class_reliability(p, y_te, "D")
    REL[name] = r
    say(f"  {name:28s}: logloss {s['logloss']:.3f} | Brier {s['brier']:.3f} | P̄ A/B/C/D " + "/".join(f"{s['mean_prob'][g]:.3f}" for g in GR)
        + " | 실제 " + "/".join(f"{s['true_rate'][g]:.3f}" for g in GR) + f" | D 보정 ECE_D {r['ece']:.3f} Brier_D {r['brier']:.3f}")
    rows1.append({"model": name, "logloss": s["logloss"], "brier": s["brier"], **{f"p_{g}": s["mean_prob"][g] for g in GR},
                  **{f"true_{g}": s["true_rate"][g] for g in GR}, "ece_D": r["ece"], "brier_D": r["brier"]})
    for b in r["bins"]:
        rel_rows.append({"model": name, **b})
pd.DataFrame(rows1).to_csv(OUT / "prob_table.csv", index=False)
pd.DataFrame(rel_rows).to_csv(OUT / "reliability_table.csv", index=False)
say("  D 십분위 보정(예측 P(D) 평균 → 실제 D 비율), 순 vs CIF:")
for name in ("순 Φ (선형 AFT 16)", "CIF (경쟁위험, Weibull W)"):
    say(f"    {name:28s}: " + " ".join(f"{b['pred_mean']:.2f}→{b['true_rate']:.2f}" for b in REL[name]["bins"]))
say("  짝 로그손실 차이(판매자 클러스터 부트스트랩):")
ci_rows = []


def paired_ll(a: str, b: str, pa, pb, data="v2", y=yt, g=sid, k=keep):
    d, lo, hi = S.cluster_bootstrap_ci(dll, g, y, pb[k], pa[k], n_boot=N_BOOT)
    ci_rows.append({"data": data, "metric": "logloss", "a": a, "b": b, "delta": d, "lo": lo, "hi": hi})
    say(f"    Δlogloss({a} − {b}) {d:+.3f} [{lo:+.3f},{hi:+.3f}]")


paired_ll("CIF", "순 Φ", PROB_TE["CIF (경쟁위험, Weibull W)"], PROB_TE["순 Φ (선형 AFT 16)"])
paired_ll("CIF", "혼합", PROB_TE["CIF (경쟁위험, Weibull W)"], PROB_TE["순 + 철회율 혼합 (D025)"])
paired_ll("CIF", "서열", PROB_TE["CIF (경쟁위험, Weibull W)"], PROB_TE["서열 로지스틱 16"])

# ---------------------------------------------------------------- 2. 확률 × 결정 규칙
say(f"\n## 2. P1 test (H={H}, L1) — 확률 × 결정 규칙 → macro F1 · QWK")
t2 = time.time()
PRED: dict[str, np.ndarray] = {}
PRED["v0 D006 경계(75/60/45)"] = G.grade_from_cuts(te.total, V0_CUTS)
lin = MD["lin"]
aft_cuts, _ = G.tune_cuts(lin.predict_log_median(tr), y_tr, descending=False, n_grid=25)
PRED["선형 AFT 경계 재조정 (D028)"] = G.grade_from_cuts(lin.predict_log_median(te), aft_cuts, descending=False)
# CIF 모델의 점수 재조정: CIF90(클수록 좋은 등급, 내림차순 경계) 과 CIF 중앙값 역할의 log 판매 중앙값(같은 판매 모델이라 AFT 와 동일 — 생략)
cif90_tr, cif90_te = PROB_TR["CIF (경쟁위험, Weibull W)"][:, :3].sum(axis=1), PROB_TE["CIF (경쟁위험, Weibull W)"][:, :3].sum(axis=1)
cif_cuts, _ = G.tune_cuts(cif90_tr, y_tr, descending=True, n_grid=25)
PRED["CIF90 경계 재조정"] = G.grade_from_cuts(cif90_te, cif_cuts, descending=True)
WEIGHTS = {}
for name in PROB_TE:
    p_te = PROB_TE[name]
    PRED[f"{name} · argmax"] = GC.decide(p_te, "argmax")
    PRED[f"{name} · median"] = GC.decide(p_te, "median")
    PRED[f"{name} · cost²"] = GC.decide(p_te, "cost", cost=GC.step_cost_matrix(2.0))
    w, _ = GC.tune_weights(PROB_TR[name], y_tr)
    WEIGHTS[name] = w
    PRED[f"{name} · 가중(train)"] = GC.decide(p_te, "weights", weights=w)
PRED["오라클 잠재 T"] = G.grade_from_cuts(te.latent_T_days, BOUNDS, descending=False)
orc = np.where(te.latent_W_days.to_numpy() < te.latent_T_days.to_numpy(), 1e9, te.latent_T_days.to_numpy())
PRED["오라클 min(T, W)"] = G.grade_from_cuts(orc, BOUNDS, descending=False)
RES, rows2 = {}, []
for name, yp in PRED.items():
    r = eval_grade(yt, yp[keep])
    RES[name] = r
    say(f"  {name:44s}: {fmt(r)}")
    rows2.append({"split": "P1", "model": name, **{k: v for k, v in r.items() if k not in ("cm", "pred_counts")}})
pd.DataFrame(rows2).to_csv(OUT / "model_table.csv", index=False)
say("  train 가중(A 고정 1): " + " ; ".join(f"{n} {np.round(w, 2).tolist()}" for n, w in WEIGHTS.items()))
say(f"  AFT 재조정 경계(일) {tuple(round(float(np.exp(c)), 1) for c in aft_cuts)} ; CIF90 재조정 경계(확률, 내림차순) {tuple(round(c, 3) for c in cif_cuts)}")
non = [n for n in RES if not n.startswith("오라클")]
top = sorted(non, key=lambda n: RES[n]["macro_f1"], reverse=True)
say("  비오라클 macro F1 상위 8: " + " > ".join(f"{n} {RES[n]['macro_f1']:.3f}" for n in top[:8]))
topq = sorted(non, key=lambda n: RES[n]["qwk"], reverse=True)
say("  비오라클 QWK 상위 5: " + " > ".join(f"{n} {RES[n]['qwk']:.3f}" for n in topq[:5]))


def paired(a: str, b: str, data="v2", y=yt, g=sid, k=keep, pred=PRED):
    f = S.cluster_bootstrap_ci(dmf1, g, y, pred[b][k], pred[a][k], n_boot=N_BOOT)
    q = S.cluster_bootstrap_ci(dqwk, g, y, pred[b][k], pred[a][k], n_boot=N_BOOT)
    ci_rows.append({"data": data, "metric": "macro_f1", "a": a, "b": b, "delta": f[0], "lo": f[1], "hi": f[2]})
    ci_rows.append({"data": data, "metric": "qwk", "a": a, "b": b, "delta": q[0], "lo": q[1], "hi": q[2]})
    say(f"    Δ({a} − {b}): F1 {f[0]:+.3f} [{f[1]:+.3f},{f[2]:+.3f}] | QWK {q[0]:+.3f} [{q[1]:+.3f},{q[2]:+.3f}]")


say(f"  짝 차이(판매자 클러스터 부트스트랩 {N_BOOT}):")
CIFm, NETm, MIXm, OLm = "CIF (경쟁위험, Weibull W) · median", "순 Φ (선형 AFT 16) · median", "순 + 철회율 혼합 (D025) · median", "서열 로지스틱 16 · median"
paired(CIFm, NETm)
paired(CIFm, MIXm)
paired(CIFm, OLm)
paired("CIF (경쟁위험, Weibull W) · argmax", "순 Φ (선형 AFT 16) · argmax")
paired("CIF90 경계 재조정", "선형 AFT 경계 재조정 (D028)")
paired("CIF (경쟁위험, Weibull W) · 가중(train)", "순 Φ (선형 AFT 16) · 가중(train)")
best_cif = max([n for n in non if n.startswith("CIF")], key=lambda n: RES[n]["macro_f1"])
best_other = max([n for n in non if not n.startswith("CIF")], key=lambda n: RES[n]["macro_f1"])
paired(best_cif, best_other)
paired(best_cif, "v0 D006 경계(75/60/45)")
say(f"  → CIF 최선 {best_cif} {RES[best_cif]['macro_f1']:.3f} vs 그 외 최선 {best_other} {RES[best_other]['macro_f1']:.3f}")
for name in (NETm, MIXm, CIFm, OLm):
    say(f"  혼동행렬 {name} (행=정답 A/B/C/D, 열=예측):")
    for i, g in enumerate(GR):
        say(f"    {g} " + " ".join(f"{x:5d}" for x in RES[name]["cm"][i]))
say(f"  (§2 소요 {time.time() - t2:.0f}초)")

# ---------------------------------------------------------------- 3. 경계 민감도
say("\n## 3. 경계 민감도 (21,45,90) — 라벨·확률 모두 그 경계로(모델 재학습 없음)")
rows3 = []
for b in [(30.0, 60.0, 90.0), (21.0, 45.0, 90.0)]:
    ytr_b = G.outcome_grade(tr.time, tr.event, tr.status, b, withdrawn_as="D")
    yte_b = G.outcome_grade(te.time, te.event, te.status, b, withdrawn_as="D")
    kb = GC.labeled_mask(yte_b)
    pb_te = probs_of(MD, te, b)
    pb_tr = probs_of(MD, tr, b)
    cand = {}
    for name in ("순 Φ (선형 AFT 16)", "순 + 철회율 혼합 (D025)", "CIF (경쟁위험, Weibull W)"):
        cand[f"{name} · median"] = GC.decide(pb_te[name], "median")
        w, _ = GC.tune_weights(pb_tr[name], ytr_b)
        cand[f"{name} · 가중"] = GC.decide(pb_te[name], "weights", weights=w)
    cuts_b, _ = G.tune_cuts(lin.predict_log_median(tr), ytr_b, descending=False, n_grid=25)
    cand["선형 AFT 재조정"] = G.grade_from_cuts(lin.predict_log_median(te), cuts_b, descending=False)
    cand["오라클 min(T, W)"] = G.grade_from_cuts(orc, b, descending=False)
    say(f"  경계 {tuple(int(x) for x in b)} 라벨 분포 {cnt_str(yte_b)}")
    for n, v in cand.items():
        r = eval_grade(yte_b[kb], v[kb])
        s = GC.prob_scores(pb_te[n.split(' · ')[0]], yte_b)["logloss"] if " · " in n else float("nan")
        rows3.append({"bounds": "/".join(str(int(x)) for x in b), "model": n, "macro_f1": r["macro_f1"], "qwk": r["qwk"], "logloss": s})
        say(f"    {n:40s}: F1 {r['macro_f1']:.3f} / QWK {r['qwk']:.3f}" + (f" / logloss {s:.3f}" if np.isfinite(s) else ""))
pd.DataFrame(rows3).to_csv(OUT / "bounds_table.csv", index=False)

# ---------------------------------------------------------------- 4. v2.1b + seller_withdraw_rate
say(f"\n## 4. v2.1b — 철회 모델에 as-of 판매자 철회율(seller_withdraw_rate)을 더한 CIF 등급 확률")
t4 = time.time()
sp21 = S.time_split(v21b, CUTOFF, min_followup_days=H)
tr21, te21 = add_seller_withdraw_rate(sp21)
y21_tr = G.outcome_grade(tr21.time, tr21.event, tr21.status, BOUNDS, withdrawn_as="D")
y21_te = G.outcome_grade(te21.time, te21.event, te21.status, BOUNDS, withdrawn_as="D")
k21 = GC.labeled_mask(y21_te)
yt21, sid21 = y21_te[k21], te21.seller_id.to_numpy()[k21]
say(f"  train {len(tr21)} / test {len(te21)} (라벨 {k21.sum()}) ; test 분포 {cnt_str(y21_te)} ; swr test 범위 {te21.seller_withdraw_rate.min():.3f}~{te21.seller_withdraw_rate.max():.3f}")
MD21 = fit_all(tr21, y21_tr)
MD21s = {**MD21, "cmp": CA.fit_competing_aft(tr21, SPEC16, spec_withdraw=SPEC16_SWR, dist_withdraw="weibull")}
P21 = probs_of(MD21, te21)
P21["CIF + swr(철회 모델)"] = GC.competing_grade_probs(MD21s["cmp"], te21, BOUNDS)
P21_tr = probs_of(MD21, tr21)
P21_tr["CIF + swr(철회 모델)"] = GC.competing_grade_probs(MD21s["cmp"], tr21, BOUNDS)
bsw = {r.name: (r.beta, r.se) for r in MD21s["cmp"].competing[2].coef_table().itertuples()}.get("seller_withdraw_rate", (np.nan, np.nan))
say(f"  철회 Weibull σ_w {MD21['cmp'].competing[2].sigma:.3f} → +swr σ_w {MD21s['cmp'].competing[2].sigma:.3f}, β(swr) {bsw[0]:+.3f}±{bsw[1]:.3f}")
rows4, PRED21 = [], {}
for name, p in P21.items():
    s = GC.prob_scores(p, y21_te)
    rD = GC.class_reliability(p, y21_te, "D")
    PRED21[f"{name} · median"] = GC.decide(p, "median")
    w, _ = GC.tune_weights(P21_tr[name], y21_tr)
    PRED21[f"{name} · 가중"] = GC.decide(p, "weights", weights=w)
    rm = eval_grade(yt21, PRED21[f"{name} · median"][k21])
    rw = eval_grade(yt21, PRED21[f"{name} · 가중"][k21])
    say(f"  {name:28s}: logloss {s['logloss']:.3f} | P̄(D) {s['mean_prob']['D']:.3f} (실제 {s['true_rate']['D']:.3f}) ECE_D {rD['ece']:.3f} | median F1 {rm['macro_f1']:.3f} QWK {rm['qwk']:.3f} | 가중 F1 {rw['macro_f1']:.3f} QWK {rw['qwk']:.3f}")
    rows4.append({"data": "v2.1b", "model": name, "logloss": s["logloss"], "p_D": s["mean_prob"]["D"], "true_D": s["true_rate"]["D"], "ece_D": rD["ece"],
                  "f1_median": rm["macro_f1"], "qwk_median": rm["qwk"], "f1_weighted": rw["macro_f1"], "qwk_weighted": rw["qwk"]})
pd.DataFrame(rows4).to_csv(OUT / "swr_table.csv", index=False)
say(f"  짝 차이(클러스터 부트스트랩 {N_BOOT}):")
kw21 = dict(data="v2.1b", y=yt21, g=sid21, k=k21)
paired_ll("CIF+swr", "CIF", P21["CIF + swr(철회 모델)"], P21["CIF (경쟁위험, Weibull W)"], **kw21)
paired_ll("CIF", "순 Φ", P21["CIF (경쟁위험, Weibull W)"], P21["순 Φ (선형 AFT 16)"], **kw21)
paired("CIF + swr(철회 모델) · median", "CIF (경쟁위험, Weibull W) · median", pred=PRED21, **kw21)
paired("CIF + swr(철회 모델) · 가중", "CIF (경쟁위험, Weibull W) · 가중", pred=PRED21, **kw21)
paired("CIF (경쟁위험, Weibull W) · median", "순 Φ (선형 AFT 16) · median", pred=PRED21, **kw21)
paired("CIF (경쟁위험, Weibull W) · median", "서열 로지스틱 16 · median", pred=PRED21, **kw21)
te21l = te21[k21].assign(y=yt21, net=P21["순 Φ (선형 AFT 16)"][k21, 3], cif=P21["CIF (경쟁위험, Weibull W)"][k21, 3], cif_swr=P21["CIF + swr(철회 모델)"][k21, 3],
                          ol=P21["서열 로지스틱 16"][k21, 3])
te21l["swr_tert"] = pd.qcut(te21l.seller_withdraw_rate, 3, labels=["swr 하위", "swr 중위", "swr 상위"])
gg = te21l.assign(isD=(te21l.y == "D").astype(float)).groupby("swr_tert", observed=True)[["isD", "net", "cif", "cif_swr", "ol"]].mean()
say("  판매자 철회율 삼분위별 실제 D 비율 vs P̄(D) (순 / CIF / CIF+swr / 서열):")
for k_, r in gg.iterrows():
    say(f"    {k_}: 실제 {r.isD:.3f} | 순 {r.net:.3f} | CIF {r.cif:.3f} | CIF+swr {r.cif_swr:.3f} | 서열 {r.ol:.3f}")
say(f"  (§4 소요 {time.time() - t4:.0f}초)")

# ---------------------------------------------------------------- 5. 롤링
say(f"\n## 5. P2 롤링 4 fold(v2, cutoff {', '.join(c.strftime('%m-%d') for c in ROLL)}, H={H}, L1) — macro F1 / QWK / 로그손실")
t5 = time.time()
rows5 = []
RNAMES = ["선형 AFT 재조정", "순 median", "혼합 median", "CIF median", "CIF 가중", "CIF90 재조정", "서열 median", "오라클 min(T,W)"]
for cut in ROLL:
    s = S.time_split(v2, cut, min_followup_days=H)
    a, b_ = s.train, s.test
    ya = G.outcome_grade(a.time, a.event, a.status, BOUNDS, withdrawn_as="D")
    yb = G.outcome_grade(b_.time, b_.event, b_.status, BOUNDS, withdrawn_as="D")
    kb = GC.labeled_mask(yb)
    md = fit_all(a, ya)
    pa, pb = probs_of(md, a), probs_of(md, b_)
    pr, llv = {}, {}
    cuts_a, _ = G.tune_cuts(md["lin"].predict_log_median(a), ya, descending=False, n_grid=25)
    pr["선형 AFT 재조정"] = G.grade_from_cuts(md["lin"].predict_log_median(b_), cuts_a, descending=False)
    pr["순 median"] = GC.decide(pb["순 Φ (선형 AFT 16)"], "median"); llv["순 median"] = ll_of(yb, pb["순 Φ (선형 AFT 16)"])
    pr["혼합 median"] = GC.decide(pb["순 + 철회율 혼합 (D025)"], "median"); llv["혼합 median"] = ll_of(yb, pb["순 + 철회율 혼합 (D025)"])
    pr["CIF median"] = GC.decide(pb["CIF (경쟁위험, Weibull W)"], "median"); llv["CIF median"] = ll_of(yb, pb["CIF (경쟁위험, Weibull W)"])
    w, _ = GC.tune_weights(pa["CIF (경쟁위험, Weibull W)"], ya)
    pr["CIF 가중"] = GC.decide(pb["CIF (경쟁위험, Weibull W)"], "weights", weights=w)
    c9a, c9b = pa["CIF (경쟁위험, Weibull W)"][:, :3].sum(axis=1), pb["CIF (경쟁위험, Weibull W)"][:, :3].sum(axis=1)
    cc, _ = G.tune_cuts(c9a, ya, descending=True, n_grid=25)
    pr["CIF90 재조정"] = G.grade_from_cuts(c9b, cc, descending=True)
    pr["서열 median"] = GC.decide(pb["서열 로지스틱 16"], "median"); llv["서열 median"] = ll_of(yb, pb["서열 로지스틱 16"])
    ob = np.where(b_.latent_W_days.to_numpy() < b_.latent_T_days.to_numpy(), 1e9, b_.latent_T_days.to_numpy())
    pr["오라클 min(T,W)"] = G.grade_from_cuts(ob, BOUNDS, descending=False)
    for n in RNAMES:
        r = eval_grade(yb[kb], pr[n][kb])
        rows5.append({"cutoff": cut.strftime("%m-%d"), "model": n, "n_labeled": r["n"], "macro_f1": r["macro_f1"], "qwk": r["qwk"], "accuracy": r["accuracy"], "logloss": llv.get(n, np.nan)})
    g_ = {x["model"]: x for x in rows5 if x["cutoff"] == cut.strftime("%m-%d")}
    say(f"  cutoff {cut.strftime('%m-%d')}: train {len(a):5d} test {len(b_):5d} (라벨 {kb.sum():5d}, σ_w {md['cmp'].competing[2].sigma:.2f}) | "
        + " ".join(f"{n} {g_[n]['macro_f1']:.3f}" for n in RNAMES if not n.startswith("오라클")) + " | logloss 순 {:.3f} 혼합 {:.3f} CIF {:.3f} 서열 {:.3f}".format(
            g_["순 median"]["logloss"], g_["혼합 median"]["logloss"], g_["CIF median"]["logloss"], g_["서열 median"]["logloss"]))
R5 = pd.DataFrame(rows5); R5.to_csv(OUT / "rolling_table.csv", index=False)
agg = R5.groupby("model")[["macro_f1", "qwk", "logloss"]].agg(["mean", "min", "max"])
for n in RNAMES:
    x = agg.loc[n]
    say(f"  4 fold {n:16s}: macro F1 {x[('macro_f1', 'mean')]:.3f} [{x[('macro_f1', 'min')]:.3f},{x[('macro_f1', 'max')]:.3f}] | QWK {x[('qwk', 'mean')]:.3f} [{x[('qwk', 'min')]:.3f},{x[('qwk', 'max')]:.3f}]"
        + (f" | logloss {x[('logloss', 'mean')]:.3f}" if np.isfinite(x[('logloss', 'mean')]) else ""))
piv = R5.pivot(index="cutoff", columns="model", values="macro_f1")
pivq = R5.pivot(index="cutoff", columns="model", values="qwk")
pivl = R5.pivot(index="cutoff", columns="model", values="logloss")
say(f"  fold 별 CIF median > 순 median F1 {int((piv['CIF median'] > piv['순 median']).sum())}/4 · QWK {int((pivq['CIF median'] > pivq['순 median']).sum())}/4 · logloss 낮음 {int((pivl['CIF median'] < pivl['순 median']).sum())}/4 ; "
    f"CIF median > 혼합 median F1 {int((piv['CIF median'] > piv['혼합 median']).sum())}/4 · logloss {int((pivl['CIF median'] < pivl['혼합 median']).sum())}/4 ; "
    f"CIF median > 서열 median F1 {int((piv['CIF median'] > piv['서열 median']).sum())}/4 · QWK {int((pivq['CIF median'] > pivq['서열 median']).sum())}/4 · logloss {int((pivl['CIF median'] < pivl['서열 median']).sum())}/4 ; "
    f"CIF median > AFT 재조정 F1 {int((piv['CIF median'] > piv['선형 AFT 재조정']).sum())}/4 ; CIF90 재조정 > AFT 재조정 F1 {int((piv['CIF90 재조정'] > piv['선형 AFT 재조정']).sum())}/4")
best_roll = agg[("macro_f1", "mean")].drop("오라클 min(T,W)").idxmax()
say(f"  4 fold 평균 최선(비오라클, F1) {best_roll} ; QWK 최선 {agg[('qwk', 'mean')].drop('오라클 min(T,W)').idxmax()} ; 로그손실 최선 {agg[('logloss', 'mean')].dropna().idxmin()} ({time.time() - t5:.0f}s)")
CI = pd.DataFrame(ci_rows); CI.to_csv(OUT / "paired_ci_table.csv", index=False)

# ---------------------------------------------------------------- 그림
fig, ax = plt.subplots(figsize=(11, 4.8), dpi=130)
names = [n for n in RES]
x = np.arange(len(names))
ax.bar(x - 0.2, [RES[n]["macro_f1"] for n in names], 0.4, color=[C[0] if n.startswith("CIF") else C[6] for n in names], label="macro F1 (blue = CIF)")
ax.bar(x + 0.2, [RES[n]["qwk"] for n in names], 0.4, color=[C[1] if n.startswith("CIF") else C[3] for n in names], label="QWK (orange = CIF)")
ax.set_xticks(x); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=6)
ax.set_title("D056 Fig 1 — grade probability × decision rule, P1 test (H=90, L1), synthetic v2", fontsize=9); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT / "fig1_f1_qwk.png"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=130)
ax = axes[0]
for i, (name, col) in enumerate(zip(PROB_TE, (C[6], C[3], C[0], C[2]))):
    b = pd.DataFrame(REL[name]["bins"])
    ax.plot(b.pred_mean, b.true_rate, "o-", ms=3, color=col, label=f"{name} (ECE_D {REL[name]['ece']:.3f})")
ax.plot([0, 1], [0, 1], "--", color="k", lw=0.7); ax.set_xlabel("predicted P(D)"); ax.set_ylabel("observed D rate (L1)"); ax.set_title("P(D) reliability, v2 P1", fontsize=9); ax.legend(fontsize=6)
ax = axes[1]
R1 = pd.DataFrame(rows1).set_index("model")
w_ = 0.8 / (len(R1) + 1)
for i, (n, r) in enumerate(R1.iterrows()):
    ax.bar(np.arange(4) + (i - len(R1) / 2) * w_, [r[f"p_{g}"] for g in GR], w_, color=(C[6], C[3], C[0], C[2])[i], label=f"{n} (logloss {r.logloss:.3f})")
ax.bar(np.arange(4) + (len(R1) - len(R1) / 2) * w_, [R1.iloc[0][f"true_{g}"] for g in GR], w_, color="black", label="observed rate (L1)")
ax.set_xticks(range(4)); ax.set_xticklabels(GR); ax.set_ylabel("mean predicted probability"); ax.set_title("class mean probability vs observed", fontsize=9); ax.legend(fontsize=6)
fig.suptitle("D056 Fig 2 — D-grade calibration: net vs competing-risk CIF (synthetic v2, H=90)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig2_reliability_d.png"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), dpi=130)
show = ["선형 AFT 재조정", "순 median", "혼합 median", "CIF median", "CIF90 재조정", "서열 median"]
for ax, (col, ttl) in zip(axes, (("macro_f1", "macro F1"), ("qwk", "QWK"), ("logloss", "multiclass log loss"))):
    pv = R5.pivot(index="cutoff", columns="model", values=col)
    for i, n in enumerate(show):
        if pv[n].notna().any():
            ax.plot(pv.index, pv[n], "o-", ms=3, color=C[i], label=n)
    ax.set_title(ttl, fontsize=9); ax.legend(fontsize=6); ax.tick_params(labelsize=7)
fig.suptitle("D056 Fig 3 — rolling folds (H=90, L1), synthetic v2", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig3_rolling.png"); plt.close(fig)

say(f"\n총 소요 {time.time() - T0:.0f}초")
(OUT / "competing_grade_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
