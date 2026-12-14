"""D028 — 시즌성 반영 모델 재학습 + 비교 (2026-12-14). 전부 합성 데이터 v2.

실행: python research/2026-12-14/season_ablation_check.py   (저장소 루트에서, 약 10~15분)
입력: data/synth/v2_flat.csv.gz, research/2026-11-19/scores_v0_v2.csv.gz (D012 등록 시점 v0 총점 — 등급 대조)
출력: research/2026-12-14/season_ablation_check.txt, fig1_delta_c.png, fig2_importance.png, fig3_grade_rolling.png,
      spec_table.csv, paired_ci_table.csv, importance_table.csv, grade_table.csv, rolling_table.csv

점검 항목(season_ablation.md 의 번호와 같음):
  1. P1(cutoff 07-01, H=60) 선형 AFT · GBM 을 명세 5종으로 재학습: D021 15 / 14 / SEASON 16(14 + s_season_state + s_months_to_season) /
     16 − s_season_state / 16 − s_months_to_season. C·sold ±20%·ECE60(순·CIF) + 짝 클러스터 CI.
  2. 피처 중요도 표 갱신(D023 §4 와 같은 2×2: 순열·ablation × 선형·GBM) — SEASON 16 명세 기준.
  3. 등급 F1(D024 L1, H=90): 15 vs 16 명세 × (선형 AFT 경계 재조정 · GBM 중앙값 경계 재조정 · 서열 로지스틱 median) + v0 D006 대조.
  4. P2 롤링 4 fold(H=60): 선형·GBM × 15/16.
  5. DEFAULT_SPEC 교체 결정 근거 정리(문서).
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
from src.eval.survival import lognormal_event_prob  # noqa: E402
from src.model import duration_gbm as DG  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402
from src.model import grade_clf as GC  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cc4", "#888888"]
CAUSE = {"sold": 1, "withdrawn": 2, "disposed": 3}
H_MAIN, H_GRADE = 60, 90
CUTOFF = "2026-07-01"
ROLL = S.monthly_cutoffs("2026-05-01", "2026-08-01")
GBM_PARAMS = {"learning_rate": 0.03, "max_iter": 300, "max_leaf_nodes": 7, "min_samples_leaf": 200, "l2_regularization": 1.0}   # D022 선택
GR = list(G.GRADES)
V0_CUTS = (75.0, 60.0, 45.0)


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


SPEC15 = DL.SPEC_D021
SPEC14 = SPEC15.drop("listed_month")
SPEC16 = DL.SEASON_SPEC
SPECS: dict[str, DL.FeatureSpec] = {
    "15 (D021)": SPEC15,
    "14 (−listed_month)": SPEC14,
    "16 SEASON (14+state+months)": SPEC16,
    "16 − s_season_state": SPEC16.drop("s_season_state"),
    "16 − s_months_to_season": SPEC16.drop("s_months_to_season"),
}

# ---------------------------------------------------------------- 0. 적재
flat = pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")
sc = pd.read_csv(ROOT / "research/2026-11-19/scores_v0_v2.csv.gz")
sc = sc[sc.eval_mode == "as_of_listing"][["transaction_id", "total"]]
df = flat.merge(sc, on="transaction_id", how="inner")
df["listed_date"] = pd.to_datetime(df.listed_date)
df["observed_at"] = pd.to_datetime(df.observed_at)
df["cause"] = df.status.map(CAUSE).fillna(0).astype(int)
assert not set(DL.SEASON_COLUMNS) & set(df.columns), "원본 flat 엔 s_ 열이 없어야 함(모델이 붙이는지 확인)"
say("# D028 시즌성 반영 모델 재학습 + 비교 — 2026-12-14 (전부 합성 데이터 v2 seed 20261118 + D012 v0 총점 대조)")
say(f"거래 {len(df)} / 등록일 {df.listed_date.min().date()} ~ {df.listed_date.max().date()} / 명세: " + " ; ".join(f"{k} {len(v.names)}피처" for k, v in SPECS.items()))
say("시즌 열은 df 에 없고 모델(fit_encoder / GBM _frame)이 `ensure_season` 으로 붙인다 — D027 B 층 재사용, 학습 없음.")


def evaluate(pred: np.ndarray, prob60: np.ndarray, test: pd.DataFrame) -> dict:
    r = M.duration_eval(pred, test.time, test.event, status=test.status)
    c60 = M.cif_calibration(prob60, test.time.to_numpy(), test.cause.to_numpy(), H_MAIN)
    r["ece60_net"], r["ece60_cif"] = c60["ece_net"], c60["ece"]
    return r


def c_of(pred, d):
    return M.duration_eval(pred, d.time, d.event)["c_index"]


def dc(t, e, x, y):
    return M.duration_eval(x, t, e)["c_index"] - M.duration_eval(y, t, e)["c_index"]


# ---------------------------------------------------------------- 1. P1 재학습
say(f"\n## 1. P1 (cutoff {CUTOFF}, H={H_MAIN}) — 선형 AFT · GBM × 명세 5종")
sp = S.time_split(df, CUTOFF, min_followup_days=H_MAIN)
tr, te = sp.train, sp.test
say(f"train {len(tr)} / test {len(te)} (test 중 sold {int(te.event.sum())})")
LIN: dict[str, DL.LinearAFT] = {}
GBM: dict[str, DG.GBMHazard] = {}
PRED: dict[tuple[str, str], np.ndarray] = {}
rows1 = []
for name, spec in SPECS.items():
    t1 = time.time()
    m = DL.fit_linear_aft(tr, spec)
    LIN[name] = m
    p = m.predict_median(te)
    PRED[("linear", name)] = p
    r = evaluate(p, lognormal_event_prob(p, m.sigma, H_MAIN), te)
    rows1.append({"model": "linear AFT", "spec": name, "n_cols": len(m.enc.names), "c_index": r["c_index"], "within_pct": r["within_pct"],
                  "ece60_net": r["ece60_net"], "ece60_cif": r["ece60_cif"], "sigma": m.sigma, "loglik": m.fit.loglik, "sec": time.time() - t1})
    say(f"  선형 AFT {name:30s} 열 {len(m.enc.names):3d} | C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | ECE60 순 {r['ece60_net']:.3f} / CIF {r['ece60_cif']:.3f} | "
        f"σ {m.sigma:.3f} | loglik {m.fit.loglik:.1f} ({time.time() - t1:.0f}s)")
for name, spec in SPECS.items():
    t1 = time.time()
    g = DG.fit_gbm_hazard(tr, spec, params=GBM_PARAMS, seed=0)
    GBM[name] = g
    p = g.predict_median(te)
    PRED[("gbm", name)] = p
    r = evaluate(p, g.predict_prob(te, H_MAIN), te)
    rows1.append({"model": "GBM hazard", "spec": name, "n_cols": len(g.feature_names), "c_index": r["c_index"], "within_pct": r["within_pct"],
                  "ece60_net": r["ece60_net"], "ece60_cif": r["ece60_cif"], "sigma": np.nan, "loglik": np.nan, "sec": time.time() - t1})
    say(f"  GBM 위험  {name:30s} 열 {len(g.feature_names):3d} | C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | ECE60 순 {r['ece60_net']:.3f} / CIF {r['ece60_cif']:.3f} | "
        f"pp {g.n_pp} ({time.time() - t1:.0f}s)")
T1 = pd.DataFrame(rows1); T1.to_csv(OUT / "spec_table.csv", index=False)
# 평균 앙상블(D022 §: 선형+GBM 평균 .730)
for name in ("15 (D021)", "16 SEASON (14+state+months)"):
    p = np.exp(0.5 * (np.log(PRED[("linear", name)]) + np.log(PRED[("gbm", name)])))
    PRED[("avg", name)] = p
    say(f"  선형·GBM 로그 평균 {name:30s} C {c_of(p, te):.3f}")
# 계수
mS = LIN["16 SEASON (14+state+months)"]
ct = mS.coef_table()
say(f"  SEASON 선형 계수(기준 {mS.enc.ref['s_season_state']}, 공선 제외 {mS.enc.aliased}): " + " ; ".join(
    f"{r.name} {r.beta:+.3f}±{r.se:.3f}" for r in ct[ct.name.str.startswith("s_")].itertuples()))
say("  (D027 단독 투입 때 in −.705 / near −.550 / months β +.287 — 둘을 같이 넣으면 같은 표의 범주·수치판이라 계수가 나뉘어 개별 값은 해석하지 않는다)")

say("  짝 ΔC 판매자 클러스터 부트스트랩 95% CI (200회):")
PAIRS = [(("linear", "16 SEASON (14+state+months)"), ("linear", "15 (D021)")), (("linear", "16 SEASON (14+state+months)"), ("linear", "14 (−listed_month)")),
         (("gbm", "16 SEASON (14+state+months)"), ("gbm", "15 (D021)")), (("gbm", "16 SEASON (14+state+months)"), ("gbm", "14 (−listed_month)")),
         (("linear", "16 SEASON (14+state+months)"), ("linear", "16 − s_season_state")), (("linear", "16 SEASON (14+state+months)"), ("linear", "16 − s_months_to_season")),
         (("gbm", "16 SEASON (14+state+months)"), ("gbm", "16 − s_season_state")), (("gbm", "16 SEASON (14+state+months)"), ("gbm", "16 − s_months_to_season")),
         (("gbm", "16 SEASON (14+state+months)"), ("linear", "16 SEASON (14+state+months)")), (("gbm", "15 (D021)"), ("linear", "15 (D021)")),
         (("avg", "16 SEASON (14+state+months)"), ("linear", "16 SEASON (14+state+months)"))]
ci_rows = []
for a, b in PAIRS:
    d_, lo, hi = S.cluster_bootstrap_ci(dc, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), PRED[a], PRED[b], n_boot=200, seed=0)
    ci_rows.append({"a_model": a[0], "a_spec": a[1], "b_model": b[0], "b_spec": b[1], "dC": d_, "lo": lo, "hi": hi})
    say(f"    [{a[0]} {a[1]}] − [{b[0]} {b[1]}] ΔC {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
CI = pd.DataFrame(ci_rows); CI.to_csv(OUT / "paired_ci_table.csv", index=False)

fig1, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=130)
for ax, metric, lab in ((axes[0], "c_index", "C-index"), (axes[1], "within_pct", "sold ±20% hit")):
    w = 0.38
    x = np.arange(len(SPECS))
    for i, mdl in enumerate(("linear AFT", "GBM hazard")):
        v = T1[T1.model == mdl].set_index("spec").loc[list(SPECS)][metric]
        ax.bar(x + (i - 0.5) * w, v, w, color=C[i], label=mdl)
    ax.set_xticks(x); ax.set_xticklabels([k.split(" (")[0] for k in SPECS], fontsize=7, rotation=15)
    ax.set_ylabel(lab); ax.legend(fontsize=7)
    lo = T1[metric].min(); ax.set_ylim(lo - 0.02, T1[metric].max() + 0.01)
fig1.suptitle("D028 Fig 1 — feature spec × model, P1 test H=60 (synthetic v2)", fontsize=9)
fig1.tight_layout(); fig1.savefig(OUT / "fig1_delta_c.png"); plt.close(fig1)

# ---------------------------------------------------------------- 2. 중요도 표 갱신
say("\n## 2. 피처 중요도 갱신 — SEASON 16 명세, P1 test (ΔC 하락량; 순열 3회 평균 / ablation 재학습)")
t2 = time.time()
base_lin, base_gbm = LIN["16 SEASON (14+state+months)"], GBM["16 SEASON (14+state+months)"]
C_lin, C_gbm = c_of(PRED[("linear", "16 SEASON (14+state+months)")], te), c_of(PRED[("gbm", "16 SEASON (14+state+months)")], te)
perm_lin = DL.permutation_importance(base_lin, te, c_of, n_repeats=3).set_index("feature")
perm_gbm = base_gbm.feature_importance(te, c_of, n_repeats=3).set_index("feature")
abl_lin, abl_gbm = {}, {}
for f in SPEC16.names:
    if f == "expiry_class":            # 소분류와 완전 공선 — 설계행렬에 열이 없음(D021)
        abl_lin[f], abl_gbm[f] = 0.0, np.nan
        continue
    m = DL.fit_linear_aft(tr, SPEC16.drop(f))
    abl_lin[f] = C_lin - c_of(m.predict_median(te), te)
    g = DG.fit_gbm_hazard(tr, SPEC16.drop(f), params=GBM_PARAMS, seed=0)
    abl_gbm[f] = C_gbm - c_of(g.predict_median(te), te)
IMP = pd.DataFrame({"perm_linear": perm_lin.reindex(SPEC16.names).delta, "perm_gbm": perm_gbm.reindex(SPEC16.names).delta,
                    "ablation_linear": pd.Series(abl_lin), "ablation_gbm": pd.Series(abl_gbm)}).loc[list(SPEC16.names)]
IMP = IMP.sort_values("perm_linear", ascending=False)
IMP.to_csv(OUT / "importance_table.csv")
OLD = pd.read_csv(ROOT / "research/2026-12-08/importance_table.csv", index_col=0)
say(f"  (소요 {time.time() - t2:.0f}초) 피처                  순열·선형  순열·GBM  ablation·선형  ablation·GBM   | D023(15 명세) 순열·선형")
for f, r in IMP.iterrows():
    old = f"{OLD.loc[f, 'perm_linear']:+.3f}" if f in OLD.index else "   (신규)"
    say(f"    {f:22s} {r.perm_linear:+.3f}    {r.perm_gbm:+.3f}    {r.ablation_linear:+.3f}         {r.ablation_gbm:+.3f}        | {old}")
both = IMP.dropna()
say("  순위 상관(Spearman): " + " ; ".join(f"{a}~{b} {both[a].corr(both[b], method='spearman'):.2f}"
                                       for a, b in (("perm_linear", "perm_gbm"), ("perm_linear", "ablation_linear"), ("perm_gbm", "ablation_gbm"))))
sea = IMP.loc[["s_season_state", "s_months_to_season"]]
say(f"  시즌 두 열 합산: 순열·선형 {sea.perm_linear.sum():+.3f} / 순열·GBM {sea.perm_gbm.sum():+.3f} ; ablation 은 서로 대체하므로 개별 값이 작음 — "
    f"둘 다 뺀 ablation(=14) 선형 {C_lin - c_of(PRED[('linear', '14 (−listed_month)')], te):+.3f} / GBM {C_gbm - c_of(PRED[('gbm', '14 (−listed_month)')], te):+.3f}")
# 순위 변화 (D023 15 명세 순열·선형 vs 오늘)
common = [f for f in IMP.index if f in OLD.index]
rk_old = OLD.loc[common, "perm_linear"].rank(ascending=False)
rk_new = IMP.loc[common, "perm_linear"].rank(ascending=False)
say("  D023 대비 순열·선형 순위 변화(공통 14 피처): " + " ; ".join(f"{f} {int(rk_old[f])}→{int(rk_new[f])}" for f in common if rk_old[f] != rk_new[f]) or "  없음")

fig2, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=130)
for ax, (a, b, title) in zip(axes, (("perm_linear", "perm_gbm", "permutation"), ("ablation_linear", "ablation_gbm", "ablation (retrain)"))):
    y = np.arange(len(IMP))
    ax.barh(y + 0.2, IMP[a], 0.4, color=C[0], label="linear AFT")
    ax.barh(y - 0.2, IMP[b].fillna(0), 0.4, color=C[1], label="GBM hazard")
    ax.set_yticks(y); ax.set_yticklabels(IMP.index, fontsize=7); ax.invert_yaxis(); ax.axvline(0, color="#999", lw=0.8)
    ax.set_xlabel("ΔC"); ax.set_title(title, fontsize=9); ax.legend(fontsize=7)
fig2.suptitle("D028 Fig 2 — importance, SEASON 16 spec, P1 test (synthetic v2)", fontsize=9)
fig2.tight_layout(); fig2.savefig(OUT / "fig2_importance.png"); plt.close(fig2)

# ---------------------------------------------------------------- 3. 등급 F1
say(f"\n## 3. 등급 F1 (D024 L1 30/60/90, 철회=D, P1 cutoff {CUTOFF} H={H_GRADE}) — 15 vs 16 명세")
t3 = time.time()
spg = S.time_split(df, CUTOFF, min_followup_days=H_GRADE)
trg, teg = spg.train, spg.test
y_tr = G.outcome_grade(trg.time, trg.event, trg.status, G.DEFAULT_BOUNDS, withdrawn_as="D")
y_te = G.outcome_grade(teg.time, teg.event, teg.status, G.DEFAULT_BOUNDS, withdrawn_as="D")
keep = GC.labeled_mask(y_te)
yt, sid = y_te[keep], teg.seller_id.to_numpy()[keep]
say(f"train {len(trg)} (라벨 {GC.labeled_mask(y_tr).sum()}) / test {len(teg)} (라벨 {keep.sum()}) ; test 분포 " + " ".join(f"{g} {v}" for g, v in G.label_counts(yt).items() if g != 'None'))


def eval_grade(y_true, y_pred) -> dict:
    rep = M.classification_report(y_true, y_pred, GR)
    od = G.ordinal_report(y_true, y_pred)
    return {"macro_f1": rep["macro_f1"], "qwk": od["qwk"], "accuracy": rep["accuracy"], **{f"f1_{g}": rep["per_class"][g]["f1"] for g in GR},
            "pred": G.label_counts(y_pred)}


def mf1(y, p):
    return M.classification_report(y, p, GR)["macro_f1"]


def dmf1(y, p1, p2):
    return mf1(y, p2) - mf1(y, p1)


GPRED: dict[str, np.ndarray] = {}
GPRED["v0 D006 경계(75/60/45)"] = G.grade_from_cuts(teg.total, V0_CUTS)
GCUTS: dict[str, tuple] = {}
for name in ("15 (D021)", "16 SEASON (14+state+months)"):
    spec = SPECS[name]
    lin = DL.fit_linear_aft(trg, spec)
    cuts, _ = G.tune_cuts(lin.predict_log_median(trg), y_tr, descending=False, n_grid=25)
    GCUTS[f"AFT {name}"] = tuple(round(float(np.exp(c)), 1) for c in cuts)
    GPRED[f"선형 AFT 경계 재조정 · {name}"] = G.grade_from_cuts(lin.predict_log_median(teg), cuts, descending=False)
    pr = G.grade_probs_lognormal(lin.predict_log_median(teg), lin.sigma, G.DEFAULT_BOUNDS)
    GPRED[f"선형 AFT 순확률 median · {name}"] = GC.decide(pr, "median")
    gbm = DG.fit_gbm_hazard(trg, spec, params=GBM_PARAMS, seed=0)
    lm_tr, lm_te = np.log(gbm.predict_median(trg)), np.log(gbm.predict_median(teg))
    cuts, _ = G.tune_cuts(lm_tr, y_tr, descending=False, n_grid=25)
    GCUTS[f"GBM {name}"] = tuple(round(float(np.exp(c)), 1) for c in cuts)
    GPRED[f"GBM 중앙값 경계 재조정 · {name}"] = G.grade_from_cuts(lm_te, cuts, descending=False)
    ol = GC.fit_ordinal_logit(trg, y_tr, spec)
    GPRED[f"서열 로지스틱 median · {name}"] = GC.decide(ol.predict_proba(teg), "median")
GPRED["오라클 잠재 T"] = G.grade_from_cuts(teg.latent_T_days, G.DEFAULT_BOUNDS, descending=False)
rows3 = []
GRES = {}
for name, yp in GPRED.items():
    r = eval_grade(yt, yp[keep])
    GRES[name] = r
    rows3.append({"model": name, **{k: v for k, v in r.items() if k != "pred"}})
    say(f"  {name:48s}: macro F1 {r['macro_f1']:.3f} | QWK {r['qwk']:.3f} | 정확도 {r['accuracy']:.3f} | F1 A/B/C/D "
        f"{r['f1_A']:.2f}/{r['f1_B']:.2f}/{r['f1_C']:.2f}/{r['f1_D']:.2f} | 예측 " + " ".join(f"{g} {r['pred'][g]}" for g in GR))
say("  재조정 경계(일): " + " ; ".join(f"{k} {v}" for k, v in GCUTS.items()))
pd.DataFrame(rows3).to_csv(OUT / "grade_table.csv", index=False)
say("  짝 macro F1 차이 (16 − 15, 판매자 클러스터 부트스트랩 300회):")
grade_ci = []
for fam in ("선형 AFT 경계 재조정", "선형 AFT 순확률 median", "GBM 중앙값 경계 재조정", "서열 로지스틱 median"):
    a, b = f"{fam} · 16 SEASON (14+state+months)", f"{fam} · 15 (D021)"
    d_, lo, hi = S.cluster_bootstrap_ci(dmf1, sid, yt, GPRED[b][keep], GPRED[a][keep], n_boot=300)
    grade_ci.append({"family": fam, "dF1": d_, "lo": lo, "hi": hi})
    say(f"    {fam:24s}: {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
best16 = max([n for n in GRES if n.endswith("16 SEASON (14+state+months)")], key=lambda n: GRES[n]["macro_f1"])
d_, lo, hi = S.cluster_bootstrap_ci(dmf1, sid, yt, GPRED["v0 D006 경계(75/60/45)"][keep], GPRED[best16][keep], n_boot=300)
say(f"  16 명세 최선 {best16} {GRES[best16]['macro_f1']:.3f} − v0 D006 {GRES['v0 D006 경계(75/60/45)']['macro_f1']:.3f}: {d_:+.3f} [{lo:+.3f}, {hi:+.3f}] "
    f"(D025 최선 GBM 재조정 .373 / AFT 재조정 .365)")
say(f"  (소요 {time.time() - t3:.0f}초)")

# ---------------------------------------------------------------- 4. 롤링
say(f"\n## 4. P2 롤링 4 fold (H={H_MAIN}) — C, 선형·GBM × 15/16")
t4 = time.time()
ROLL_SPECS = ["15 (D021)", "16 SEASON (14+state+months)"]
rr = []
for c in ROLL:
    s = S.time_split(df, c, min_followup_days=H_MAIN)
    row = {"cutoff": str(c.date()), "n_train": len(s.train), "n_test": len(s.test)}
    for name in ROLL_SPECS:
        m = DL.fit_linear_aft(s.train, SPECS[name])
        row[f"linear {name}"] = c_of(m.predict_median(s.test), s.test)
        g = DG.fit_gbm_hazard(s.train, SPECS[name], params=GBM_PARAMS, seed=0)
        row[f"gbm {name}"] = c_of(g.predict_median(s.test), s.test)
    rr.append(row)
    say(f"  cutoff {row['cutoff']} (train {row['n_train']} / test {row['n_test']}): " + " | ".join(f"{k} {v:.3f}" for k, v in row.items() if k.startswith(('linear', 'gbm'))))
RR = pd.DataFrame(rr); RR.to_csv(OUT / "rolling_table.csv", index=False)
cols = [k for k in RR.columns if k.startswith(("linear", "gbm"))]
say("  평균: " + " | ".join(f"{k} {RR[k].mean():.3f}" for k in cols))
say(f"  선형 16 > 15: {int((RR['linear 16 SEASON (14+state+months)'] > RR['linear 15 (D021)']).sum())}/4 ; GBM 16 > 15: {int((RR['gbm 16 SEASON (14+state+months)'] > RR['gbm 15 (D021)']).sum())}/4 ; "
    f"선형 16 > GBM 16: {int((RR['linear 16 SEASON (14+state+months)'] > RR['gbm 16 SEASON (14+state+months)']).sum())}/4")
say(f"  (소요 {time.time() - t4:.0f}초)")

fig3, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=130)
ax = axes[0]
for i, k in enumerate(cols):
    ax.plot(RR.cutoff, RR[k], marker="o", color=C[i], lw=1.2, label=k.replace(" (14+state+months)", "").replace(" (D021)", ""))
ax.set_xlabel("rolling cutoff (H=60)"); ax.set_ylabel("C-index"); ax.legend(fontsize=7); ax.set_title("rolling folds", fontsize=9)
ax = axes[1]
fams = ["선형 AFT 경계 재조정", "선형 AFT 순확률 median", "GBM 중앙값 경계 재조정", "서열 로지스틱 median"]
x = np.arange(len(fams)); w = 0.38
ax.bar(x - w / 2, [GRES[f"{f} · 15 (D021)"]["macro_f1"] for f in fams], w, color=C[7], label="15 (D021)")
ax.bar(x + w / 2, [GRES[f"{f} · 16 SEASON (14+state+months)"]["macro_f1"] for f in fams], w, color=C[2], label="16 SEASON")
ax.axhline(GRES["v0 D006 경계(75/60/45)"]["macro_f1"], color=C[1], lw=0.8, ls="--", label="v0 D006")
ax.set_xticks(x); ax.set_xticklabels(["AFT recal.", "AFT median", "GBM recal.", "ordinal median"], fontsize=7)
ax.set_ylabel("macro F1 (L1, H=90)"); ax.legend(fontsize=7); ax.set_title("grade F1 by spec", fontsize=9)
ax.set_ylim(0.15, 0.45)
fig3.suptitle("D028 Fig 3 — rolling C and grade F1, 15 vs 16 spec (synthetic v2)", fontsize=9)
fig3.tight_layout(); fig3.savefig(OUT / "fig3_grade_rolling.png"); plt.close(fig3)

say(f"\n소요 {time.time() - T0:.0f}초. 그림: fig1_delta_c.png, fig2_importance.png, fig3_grade_rolling.png ; 표: spec_table.csv, paired_ci_table.csv, importance_table.csv, grade_table.csv, rolling_table.csv")
(OUT / "season_ablation_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
