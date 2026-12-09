"""D024 — 재유통 등급(A/B/C/D) 라벨링 기준 정의 점검 (2026-12-09). 전부 합성 데이터 v2.

실행: python research/2026-12-09/grade_labels_check.py   (저장소 루트에서, 약 2~3분)
입력: data/synth/v2_flat.csv.gz, research/2026-11-19/scores_v0_v2.csv.gz (D012 등록 시점 v0 점수·등급)
출력: research/2026-12-09/grade_labels_check.txt, fig1_label_dist.png, fig2_f1_by_predictor.png, fig3_confusion.png,
      label_table.csv, predictor_table.csv, rolling_table.csv

점검 항목(grade_labels.md 의 번호와 같음):
  1. 라벨 후보 4개(L0 D013 임시 / L1 판매시점 사다리 / L1w 철회=라벨불가 / L2 L1+회수율) 의 분포·라벨 가능 비율·후보 간 일치(κ),
     L1 의 D 가 무엇으로 구성되는지(철회·미판매·…), 오라클 잠재 T 로 본 "빠른데 철회된" 비율, 경계 민감도.
  2. 같은 P1 test 에서 예측기 → 등급 변환 9종의 macro F1·QWK·혼동행렬 (v0 D006 경계 / v0 train 재조정 / 소분류 KM / 선형 AFT 중앙값 구간 /
     AFT 확률 argmax / 가중 argmax / AFT 재조정 / 오라클 T / 오라클 T+W).
  3. 라벨 정의를 바꿔도(L0·L1w·L2) 예측기 순위가 유지되는가.
  4. P2 롤링 4 fold (H=90).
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
from src.eval.survival import kaplan_meier  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cc4"]
CUTOFF = "2026-07-01"
H_LABEL = 90                     # 라벨 마지막 경계 = 최소 추적 기간
BOUNDS = G.DEFAULT_BOUNDS
V0_CUTS = (75.0, 60.0, 45.0)     # D006 §4 가정
GR = list(G.GRADES)


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def cnt_str(y) -> str:
    c = G.label_counts(y)
    n = sum(v for k, v in c.items() if k != "None")
    return " ".join(f"{k} {v}({v / n:.2f})" for k, v in c.items() if k != "None") + f" | 라벨불가 {c['None']}"


# ---------------------------------------------------------------- 0. 적재
flat = pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")
sc = pd.read_csv(ROOT / "research/2026-11-19/scores_v0_v2.csv.gz")
df = flat.merge(sc[["transaction_id", "total", "grade_v0"]], on="transaction_id", how="inner")
df["listed_date"] = pd.to_datetime(df.listed_date)
df["observed_at"] = pd.to_datetime(df.observed_at)
say("# D024 재유통 등급 라벨링 기준 점검 — 2026-12-09 (전부 합성 데이터 v2 seed 20261118 + D012 등록 시점 v0 점수)")
say(f"거래 {len(df)} / 관측 기준일 {df.observed_at.max().date()} / status: " + ", ".join(f"{k} {v}" for k, v in df.status.value_counts().items()))

sp = S.time_split(df, CUTOFF, min_followup_days=H_LABEL)
tr, te = sp.train, sp.test
sp60 = S.time_split(df, CUTOFF, min_followup_days=60)
say(f"P1 (cutoff {CUTOFF}): H=90 train {len(tr)} / test {len(te)} (등록일 {te.listed_date.min().date()}~{te.listed_date.max().date()}) ; "
    f"H=60 test 는 {len(sp60.test)} — 라벨 경계 90일 때문에 test 최소 추적을 90일로 올리면 test 가 {len(sp60.test)} → {len(te)} 로 준다")


# ---------------------------------------------------------------- 1. 라벨 후보
say("\n## 1. 라벨 후보 — P1 test (H=90) 에서의 분포")


def label_L0(d: pd.DataFrame) -> np.ndarray:
    """D013 임시 라벨: 관측 결과 ≤30/≤60/≤90/>90, 90일 미만 절단은 제외(status 무관)."""
    out = np.empty(len(d), dtype=object)
    for i, (t, e) in enumerate(zip(d.time, d.event)):
        out[i] = "D" if t > 90 else (None if e == 0 else G.grade_from_time(t, BOUNDS))
    return out


def labels_all(d: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        "L0 D013임시": label_L0(d),
        "L1 사다리(철회=D)": G.outcome_grade(d.time, d.event, d.status, BOUNDS, withdrawn_as="D"),
        "L1w 사다리(철회=불가)": G.outcome_grade(d.time, d.event, d.status, BOUNDS, withdrawn_as=None),
        "L2 L1+회수율<1→D": G.outcome_grade(d.time, d.event, d.status, BOUNDS, withdrawn_as="D", recovery=d.recovery_rate, min_recovery=1.0),
    }


LAB_TE = labels_all(te)
LAB_TR = labels_all(tr)
rows1 = []
for name, y in LAB_TE.items():
    say(f"  {name:22s} test: {cnt_str(y)}")
    c = G.label_counts(y)
    rows1.append({"label": name, "split": "test", **c})
for name, y in LAB_TR.items():
    say(f"  {name:22s} train(as-of): {cnt_str(y)}")
    rows1.append({"label": name, "split": "train", **G.label_counts(y)})
pd.DataFrame(rows1).to_csv(OUT / "label_table.csv", index=False)

# L1 의 D 구성
y1 = LAB_TE["L1 사다리(철회=D)"]
dmask = y1 == "D"
comp = te[dmask].assign(kind=np.where(te[dmask].event == 1, "sold>90", np.where(te[dmask].time > 90, "미판매 관측>90(" + te[dmask].status + ")", te[dmask].status + "≤90")))
say(f"  L1 의 D {int(dmask.sum())} 건 구성: " + ", ".join(f"{k} {v}" for k, v in comp.kind.value_counts().items()))
# 오라클: 철회로 D 가 된 행의 잠재 T 분포 — '빠른데 철회' 비율
wd = te[dmask & te.status.isin(["withdrawn", "disposed"]) & (te.time <= 90)]
lat_grade = np.array([G.grade_from_time(t, BOUNDS) for t in wd.latent_T_days], dtype=object)
say(f"  그중 철회·폐기 ≤90일 {len(wd)} 건의 잠재 T(오라클) 등급: {G.label_counts(lat_grade)} → "
    f"잠재 T ≤90 (팔릴 수 있었던 등록) {np.mean(wd.latent_T_days <= 90):.2f} ; 합성에선 철회 W 가 T 와 독립(exponential)이라 이 비율은 생성기 가정의 반영")
# 후보 간 일치
say("  후보 간 일치(둘 다 라벨 있는 행, Cohen κ / 정확 일치):")
names = list(LAB_TE)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = LAB_TE[names[i]], LAB_TE[names[j]]
        keep = np.array([(x is not None) and (y is not None) for x, y in zip(a, b)])
        rep = G.ordinal_report(a[keep], b[keep])
        po = rep["accuracy"]
        # Cohen κ (비가중)
        ca, cb = pd.Series(a[keep]).value_counts(normalize=True), pd.Series(b[keep]).value_counts(normalize=True)
        pe = sum(ca.get(g, 0) * cb.get(g, 0) for g in GR)
        kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
        say(f"    {names[i]:22s} vs {names[j]:22s}: n {keep.sum():5d} | 일치 {po:.3f} | κ {kappa:.3f}")
# 경계 민감도 (L1)
say("  경계 민감도 (L1, test 분포):")
sold_t = te[te.event == 1].time
q = np.quantile(sold_t, [1 / 3, 2 / 3])
for b in [(30, 60, 90), (21, 45, 90), (14, 30, 90), (30, 60, 120), (float(q[0]), float(q[1]), 90)]:
    H = int(b[-1])
    d = te if H <= 90 else S.time_split(df, CUTOFF, min_followup_days=H).test
    y = G.outcome_grade(d.time, d.event, d.status, b, withdrawn_as="D")
    say(f"    경계 {tuple(round(x) for x in b)!s:16s} (H={H}, n {len(d)}): {cnt_str(y)}")
# 소분류별 A 비율 범위
sub_a = pd.Series(y1).groupby(te.category_code.to_numpy()).apply(lambda s: np.mean([v == "A" for v in s if v is not None]))
sub_d = pd.Series(y1).groupby(te.category_code.to_numpy()).apply(lambda s: np.mean([v == "D" for v in s if v is not None]))
say(f"  소분류별(30개) L1 A 비율 {sub_a.min():.2f}~{sub_a.max():.2f} (중앙값 {sub_a.median():.2f}), D 비율 {sub_d.min():.2f}~{sub_d.max():.2f} — 등급은 절대 기준이라 소분류 간 편차가 크다(§4 상대 등급 논의)")

# ---------------------------------------------------------------- 2. 예측기 → 등급
say("\n## 2. 예측기 → 등급 변환 — P1 test (H=90), 주 라벨 L1")


def fit_all(train: pd.DataFrame, y_train: np.ndarray) -> dict:
    km = kaplan_meier(train.time, train.event)
    gmed = km.median if km.median is not None else float(train.time.max())
    sub = S.train_group_stat(train, "category_code", lambda g: kaplan_meier(g.time, g.event).median, default=gmed, min_n=20)
    lin = DL.fit_linear_aft(train, DL.DEFAULT_SPEC)
    keep = np.array([v is not None for v in y_train])
    prior = np.array([np.mean(y_train[keep] == g) for g in GR])
    v0_cuts, v0_f1_tr = G.tune_cuts(train.total.to_numpy(float), y_train, descending=True, n_grid=25)
    lm_tr = lin.predict_log_median(train)
    aft_cuts, aft_f1_tr = G.tune_cuts(lm_tr, y_train, descending=False, n_grid=25)
    return {"gmed": gmed, "sub": sub, "lin": lin, "prior": prior, "v0_cuts": v0_cuts, "v0_f1_tr": v0_f1_tr,
            "aft_cuts": aft_cuts, "aft_f1_tr": aft_f1_tr}


def predict_all(p: dict, d: pd.DataFrame) -> dict[str, np.ndarray]:
    lin = p["lin"]
    lm = lin.predict_log_median(d)
    probs = G.grade_probs_lognormal(lm, lin.sigma, BOUNDS)
    sub_med = d.category_code.map(p["sub"]).fillna(p["gmed"]).to_numpy(float)
    # 오라클 T+W: 생성기의 첫 사건
    first = np.minimum.reduce([d.latent_T_days.to_numpy(float), d.latent_W_days.to_numpy(float), d.latent_D_days.to_numpy(float)])
    orc_full = np.array([G.grade_from_time(t, BOUNDS) if f == t else "D" for t, f in zip(d.latent_T_days, first)], dtype=object)
    return {
        "v0 D006 경계(75/60/45)": G.grade_from_cuts(d.total, V0_CUTS),
        "v0 train 재조정": G.grade_from_cuts(d.total, p["v0_cuts"]),
        "소분류 KM 중앙값 구간": G.grade_from_cuts(sub_med, BOUNDS, descending=False),
        "선형 AFT 중앙값 구간": G.grade_from_cuts(np.exp(lm), BOUNDS, descending=False),
        "선형 AFT 확률 argmax": G.argmax_grade(probs),
        "선형 AFT 가중 argmax(1/사전)": G.argmax_grade(probs, weights=1.0 / np.maximum(p["prior"], 1e-3)),
        "선형 AFT train 재조정": G.grade_from_cuts(lm, p["aft_cuts"], descending=False),
        "오라클 잠재 T 구간(천장)": G.grade_from_cuts(d.latent_T_days, BOUNDS, descending=False),
        "오라클 T+W(완전)": orc_full,
    }


def eval_grade(y_true, y_pred) -> dict:
    keep = np.array([v is not None for v in y_true])
    rep = M.classification_report(y_true[keep], y_pred[keep], GR)
    od = G.ordinal_report(y_true[keep], y_pred[keep])
    return {"n": rep["n"], "macro_f1": rep["macro_f1"], "accuracy": rep["accuracy"], "weighted_f1": rep["weighted_f1"],
            "qwk": od["qwk"], "adjacent": od["adjacent_acc"], "mae_steps": od["mae_steps"],
            **{f"f1_{g}": rep["per_class"][g]["f1"] for g in GR}, "cm": rep["cm"], "pred_counts": G.label_counts(y_pred[keep])}


def fmt(r: dict) -> str:
    return (f"macro F1 {r['macro_f1']:.3f} | 정확도 {r['accuracy']:.3f} | QWK {r['qwk']:.3f} | 인접 {r['adjacent']:.3f} | "
            f"F1 A/B/C/D {r['f1_A']:.2f}/{r['f1_B']:.2f}/{r['f1_C']:.2f}/{r['f1_D']:.2f}")


Y_MAIN = "L1 사다리(철회=D)"
P = fit_all(tr, LAB_TR[Y_MAIN])
say(f"  train L1 사전확률 A/B/C/D {np.round(P['prior'], 3).tolist()} ; v0 재조정 경계 {tuple(round(c, 1) for c in P['v0_cuts'])} (train macro F1 {P['v0_f1_tr']:.3f}) ; "
    f"AFT 재조정 경계(일) {tuple(round(float(np.exp(c)), 1) for c in P['aft_cuts'])} (train macro F1 {P['aft_f1_tr']:.3f}) ; σ {P['lin'].sigma:.3f}")
PR = predict_all(P, te)
rows2 = []
RES = {}
for name, yp in PR.items():
    r = eval_grade(LAB_TE[Y_MAIN], yp)
    RES[name] = r
    say(f"  {name:28s}: {fmt(r)} | 예측 분포 " + " ".join(f"{g} {r['pred_counts'][g]}" for g in GR))
    rows2.append({"label": Y_MAIN, "predictor": name, **{k: v for k, v in r.items() if k not in ("cm", "pred_counts")}})
maj = np.full(len(te), "B", dtype=object)
r = eval_grade(LAB_TE[Y_MAIN], maj)
say(f"  {'대조: 다수 클래스 B':28s}: {fmt(r)}")
rows2.append({"label": Y_MAIN, "predictor": "다수 클래스", **{k: v for k, v in r.items() if k not in ("cm", "pred_counts")}})
# 혼동행렬 2개
for name in ("v0 D006 경계(75/60/45)", "선형 AFT 확률 argmax", "선형 AFT 가중 argmax(1/사전)"):
    say(f"  혼동행렬 {name} (행=정답 A/B/C/D, 열=예측):")
    for i, g in enumerate(GR):
        say(f"    {g} " + " ".join(f"{x:5d}" for x in RES[name]["cm"][i]))
# 판매자 클러스터 부트스트랩 CI (macro F1) — v0 D006 vs AFT 가중 argmax, 짝 차이
keep = np.array([v is not None for v in LAB_TE[Y_MAIN]])
yt = LAB_TE[Y_MAIN][keep]
lm_te = P["lin"].predict_log_median(te)


def mf1(y, p):
    return M.classification_report(y, p, GR)["macro_f1"]


def dmf1(y, p1, p2):
    return mf1(y, p2) - mf1(y, p1)


sid = te.seller_id.to_numpy()[keep]
ci_v0 = S.cluster_bootstrap_ci(mf1, sid, yt, PR["v0 D006 경계(75/60/45)"][keep], n_boot=300)
ci_v0t = S.cluster_bootstrap_ci(mf1, sid, yt, PR["v0 train 재조정"][keep], n_boot=300)
ci_am = S.cluster_bootstrap_ci(mf1, sid, yt, PR["선형 AFT 확률 argmax"][keep], n_boot=300)
ci_at = S.cluster_bootstrap_ci(mf1, sid, yt, PR["선형 AFT train 재조정"][keep], n_boot=300)
ci_d1 = S.cluster_bootstrap_ci(dmf1, sid, yt, PR["v0 D006 경계(75/60/45)"][keep], PR["선형 AFT train 재조정"][keep], n_boot=300)
ci_d2 = S.cluster_bootstrap_ci(dmf1, sid, yt, PR["v0 train 재조정"][keep], PR["선형 AFT 확률 argmax"][keep], n_boot=300)
say(f"  판매자 클러스터 부트스트랩 95% CI(macro F1): v0 D006 {ci_v0[0]:.3f} [{ci_v0[1]:.3f},{ci_v0[2]:.3f}] ; v0 재조정 {ci_v0t[0]:.3f} [{ci_v0t[1]:.3f},{ci_v0t[2]:.3f}] ; "
    f"AFT argmax {ci_am[0]:.3f} [{ci_am[1]:.3f},{ci_am[2]:.3f}] ; AFT 재조정 {ci_at[0]:.3f} [{ci_at[1]:.3f},{ci_at[2]:.3f}]")
say(f"  짝 차이: AFT 재조정 − v0 D006 {ci_d1[0]:+.3f} [{ci_d1[1]:+.3f},{ci_d1[2]:+.3f}] ; AFT argmax − v0 재조정 {ci_d2[0]:+.3f} [{ci_d2[1]:+.3f},{ci_d2[2]:+.3f}]")
# 경계를 바꾸면(더 고른 클래스) 변환이 쉬워지는가 — 경계 3종 × 예측기 4종 (train 재조정 없음)
say("  경계 대안별 macro F1 / QWK (라벨 L1, 같은 경계로 예측 변환; v0 는 D006 경계 고정):")
for b in [(30.0, 60.0, 90.0), (21.0, 45.0, 90.0), (14.0, 30.0, 90.0)]:
    yb = G.outcome_grade(te.time, te.event, te.status, b, withdrawn_as="D")
    pb = G.grade_probs_lognormal(lm_te, P["lin"].sigma, b)
    cand = {"v0 D006": PR["v0 D006 경계(75/60/45)"], "AFT 중앙값 구간": G.grade_from_cuts(np.exp(lm_te), b, descending=False),
            "AFT argmax": G.argmax_grade(pb), "오라클 T": G.grade_from_cuts(te.latent_T_days, b, descending=False)}
    say(f"    경계 {tuple(int(x) for x in b)!s:14s}: " + " | ".join(f"{n} {eval_grade(yb, v)['macro_f1']:.3f}/{eval_grade(yb, v)['qwk']:.3f}" for n, v in cand.items()))
# 중앙값 구간 vs argmax 가 다른 행 — 로그정규 꼬리
diff = PR["선형 AFT 중앙값 구간"] != PR["선형 AFT 확률 argmax"]
say(f"  중앙값 구간과 확률 argmax 가 다른 행 {diff.mean():.3f} (σ {P['lin'].sigma:.2f} 의 로그정규에선 P(T≤30) 이 중앙값 30~{float(np.exp(np.median(lm_te[diff]))):.0f}일 구간에서도 가장 큼)")

# ---------------------------------------------------------------- 3. 라벨 정의 변경 시 순위
say("\n## 3. 라벨 정의를 바꿨을 때 — 같은 예측(train 조정은 L1 기준 고정) 의 macro F1 / QWK")
hdr = f"  {'예측기':28s}" + "".join(f" | {n[:18]:18s}" for n in LAB_TE)
say(hdr)
for name, yp in PR.items():
    cells = []
    for ln, y in LAB_TE.items():
        r = eval_grade(y, yp)
        cells.append(f"{r['macro_f1']:.3f} / {r['qwk']:.3f}")
        if ln != Y_MAIN:
            rows2.append({"label": ln, "predictor": name, **{k: v for k, v in r.items() if k not in ("cm", "pred_counts")}})
    say(f"  {name:28s}" + "".join(f" | {c:18s}" for c in cells))
R2 = pd.DataFrame(rows2)
R2.to_csv(OUT / "predictor_table.csv", index=False)
rank = {ln: R2[(R2.label == ln) & ~R2.predictor.str.startswith("오라클") & (R2.predictor != "다수 클래스")].sort_values("macro_f1", ascending=False).predictor.tolist() for ln in LAB_TE}
say("  비오라클 예측기 순위(macro F1):")
for ln, rk in rank.items():
    say(f"    {ln:22s}: " + " > ".join(x.split("(")[0] for x in rk))

# ---------------------------------------------------------------- 4. P2 롤링
say("\n## 4. P2 롤링 4 fold (cutoff 05-01~08-01, H=90, 라벨 L1) — macro F1 / QWK")
rows4 = []
USE = ["v0 D006 경계(75/60/45)", "v0 train 재조정", "소분류 KM 중앙값 구간", "선형 AFT 중앙값 구간", "선형 AFT 확률 argmax",
       "선형 AFT 가중 argmax(1/사전)", "선형 AFT train 재조정", "오라클 잠재 T 구간(천장)"]
for cut in S.monthly_cutoffs("2026-05-01", "2026-08-01"):
    s = S.time_split(df, cut, min_followup_days=H_LABEL)
    ytr = G.outcome_grade(s.train.time, s.train.event, s.train.status, BOUNDS, withdrawn_as="D")
    yte = G.outcome_grade(s.test.time, s.test.event, s.test.status, BOUNDS, withdrawn_as="D")
    p = fit_all(s.train, ytr)
    pr = predict_all(p, s.test)
    line = f"  cutoff {cut.strftime('%m-%d')}: train {len(s.train):5d} test {len(s.test):5d} (라벨 {sum(v is not None for v in yte):5d}) |"
    for n in USE:
        r = eval_grade(yte, pr[n])
        rows4.append({"cutoff": cut.strftime("%m-%d"), "predictor": n, "n_test": len(s.test), "n_labeled": r["n"],
                      "macro_f1": r["macro_f1"], "qwk": r["qwk"], "accuracy": r["accuracy"]})
    g = {x["predictor"]: x for x in rows4 if x["cutoff"] == cut.strftime("%m-%d")}
    say(line + " ".join(f" {n.split('(')[0][:12]} {g[n]['macro_f1']:.3f}" for n in USE[:7]))
R4 = pd.DataFrame(rows4)
R4.to_csv(OUT / "rolling_table.csv", index=False)
agg = R4.groupby("predictor")[["macro_f1", "qwk"]].agg(["mean", "min", "max"])
for n in USE:
    a = agg.loc[n]
    say(f"  4 fold {n:28s}: macro F1 {a[('macro_f1', 'mean')]:.3f} [{a[('macro_f1', 'min')]:.3f},{a[('macro_f1', 'max')]:.3f}] | "
        f"QWK {a[('qwk', 'mean')]:.3f} [{a[('qwk', 'min')]:.3f},{a[('qwk', 'max')]:.3f}]")
piv = R4.pivot(index="cutoff", columns="predictor", values="macro_f1")
say(f"  fold 별 AFT 가중 argmax > v0 D006: {int((piv['선형 AFT 가중 argmax(1/사전)'] > piv['v0 D006 경계(75/60/45)']).sum())}/4 ; "
    f"AFT 가중 argmax > v0 재조정: {int((piv['선형 AFT 가중 argmax(1/사전)'] > piv['v0 train 재조정']).sum())}/4 ; "
    f"v0 재조정 > v0 D006: {int((piv['v0 train 재조정'] > piv['v0 D006 경계(75/60/45)']).sum())}/4")

# ---------------------------------------------------------------- 그림
fig, ax = plt.subplots(figsize=(8, 4))
L = pd.DataFrame(rows1)
L = L[L.split == "test"].set_index("label")
bottom = np.zeros(len(L))
for gi, g in enumerate(GR + ["None"]):
    v = L[g].to_numpy(float)
    ax.bar(L.index, v, bottom=bottom, color=C[gi] if g != "None" else "#bbbbbb", label=g if g != "None" else "라벨 불가")
    bottom += v
ax.set_ylabel("P1 test 행 수 (H=90)")
ax.set_title("D024 라벨 후보별 등급 분포 — 합성 v2, P1 test")
ax.legend(ncol=5, fontsize=8)
plt.setp(ax.get_xticklabels(), rotation=10, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig1_label_dist.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
R2m = R2[R2.predictor != "다수 클래스"].pivot(index="predictor", columns="label", values="macro_f1").reindex(list(PR))
x = np.arange(len(R2m))
w = 0.2
for i, ln in enumerate(LAB_TE):
    ax.bar(x + (i - 1.5) * w, R2m[ln], w, color=C[i], label=ln)
ax.set_xticks(x)
ax.set_xticklabels([n.split("(")[0] for n in R2m.index], rotation=25, ha="right", fontsize=8)
ax.set_ylabel("macro F1 (P1 test)")
ax.set_title("예측기 → 등급 변환별 macro F1, 라벨 정의 4종 — 합성 v2")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig2_f1_by_predictor.png", dpi=130)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, name in zip(axes, ("v0 D006 경계(75/60/45)", "선형 AFT 확률 argmax", "선형 AFT 가중 argmax(1/사전)")):
    cm = RES[name]["cm"]
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(GR)
    ax.set_yticklabels(GR)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답 (L1)")
    ax.set_title(f"{name}\nmacro F1 {RES[name]['macro_f1']:.3f}", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig3_confusion.png", dpi=130)
plt.close(fig)

say(f"\n(소요 {time.time() - T0:.0f}s)")
(OUT / "grade_labels_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
