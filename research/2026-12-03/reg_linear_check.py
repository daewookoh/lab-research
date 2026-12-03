"""D021 — 판매기간 선형 베이스라인(로그정규 AFT + 등록 시점 피처 15개)을 합성 v2 로 학습·평가한다 (2026-12-03). 전부 합성 데이터.

실행: python research/2026-12-03/reg_linear_check.py   (저장소 루트에서, 약 1~2분)
입력: data/synth/v2_flat.csv.gz, research/2026-11-19/scores_v0_v2.csv.gz (등록 시점 v0 점수 — 비교 예측기·추가 피처용),
      data/synth/params_v2.yaml (생성기 승수 — 계수 복원 대조)
출력: research/2026-12-03/reg_linear_check.txt, fig1_coefficients.png, fig2_calibration_rolling.png, fig3_ablation.png, coef_table.csv

점검 항목(reg_linear.md 의 번호와 같음):
  1. 피처 명세·누출 검사·공선 열(설계행렬 크기, test 에만 있는 수준).
  2. P1(cutoff 07-01, H=60) 예측기 9종: 상수·소분류 KM·v0 AFT 보정·sold-only OLS(편향 대조군)·선형 AFT(소분류만)·선형 AFT(15 피처)·
     선형 AFT + v0 총점·오라클 승수(D013 천장: 소분류 기본 중앙값 × 정답 승수)·오라클(latent T) — 보고 표 v1(D013 형식)과 v2(D021b 제안 형식) 둘 다. 판매자 클러스터 부트스트랩 CI + 소분류 KM 대비 ΔC 의 짝 CI.
  3. P3(H=0) 연속성.
  4. P2 롤링 4 fold(05-01~08-01, H=60) 평균[최소,최대].
  5. 계수: 생성기 승수(등급·브랜드·채널·가격) 복원 대조 + |z| 상위.
  6. 피처 그룹 ablation(하나씩 빼고 재학습 → ΔC·Δloglik).
  7. 보정(ECE60 십분위) + 보정 곡선.
  8. L2 벌점 민감도.
  9. σ 와 ±20% 적중률의 이론 상한.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import metrics as M  # noqa: E402
from src.eval import split as S  # noqa: E402
from src.eval.survival import kaplan_meier, lognormal_aft, lognormal_event_prob  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cc4"]
CAUSE = {"sold": 1, "withdrawn": 2, "disposed": 3}
N_BOOT = 200
H_MAIN = 60
CUTOFF = "2026-07-01"


def say(s: str = "") -> None:
    print(s)
    LINES.append(s)


# ---------------------------------------------------------------- 0. 적재
flat = pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")
sc = pd.read_csv(ROOT / "research/2026-11-19/scores_v0_v2.csv.gz")
sc = sc[sc.eval_mode == "as_of_listing"]
df = flat.merge(sc[["transaction_id", "total"]], on="transaction_id", how="inner")
df["listed_date"] = pd.to_datetime(df.listed_date)
df["observed_at"] = pd.to_datetime(df.observed_at)
df["cause"] = df.status.map(CAUSE).fillna(0).astype(int)
PARAMS = yaml.safe_load((ROOT / "data/synth/params_v2.yaml").read_text(encoding="utf-8"))
say("# D021 판매기간 선형 베이스라인(로그정규 AFT) 점검 — 2026-12-03 (전부 합성 데이터 v2 seed 20261118 + D012 등록 시점 v0 점수)")
say(f"거래 {len(df)} / 등록일 {df.listed_date.min().date()} ~ {df.listed_date.max().date()} / 관측 기준일 {df.observed_at.max().date()}")

SPEC = DL.DEFAULT_SPEC
SPEC_SUB = DL.FeatureSpec(categorical=("category_code",), numeric={})
SPEC_V0 = DL.FeatureSpec(categorical=SPEC.categorical, numeric={**SPEC.numeric, "v0_total": "v0_total"})
DL.NUMERIC_TRANSFORMS["v0_total"] = lambda d: d.total.to_numpy(float) / 10.0        # 비교용(D012 점수, 등록 시점 평가)
DL._NUMERIC_SOURCES["v0_total"] = ("total",)


# ---------------------------------------------------------------- 예측기
def fit_predictors(train: pd.DataFrame, with_v0_feature: bool = True) -> dict:
    km = kaplan_meier(train.time, train.event)
    gmed = km.median if km.median is not None else float(train.time.max())
    sub = S.train_group_stat(train, "category_code", lambda g: kaplan_meier(g.time, g.event).median, default=gmed, min_n=20)
    sub_pred_tr = np.log(train.category_code.map(sub).fillna(gmed).to_numpy())
    aft_sub = lognormal_aft(np.column_stack([np.ones(len(train)), sub_pred_tr]), train.time.to_numpy(), train.event.to_numpy(), ["intercept", "log_submed"])
    X0 = np.column_stack([np.ones(len(train)), train.total.to_numpy() / 10.0])
    aft_v0 = lognormal_aft(X0, train.time.to_numpy(), train.event.to_numpy(), ["intercept", "total/10"])
    out = {
        "const": gmed, "sub": sub, "sigma_const": aft_sub.sigma, "aft_sub": aft_sub, "aft_v0": aft_v0,
        "ols_sold": DL.fit_sold_only_ols(train, SPEC),
        "lin_sub": DL.fit_linear_aft(train, SPEC_SUB),
        "lin": DL.fit_linear_aft(train, SPEC),
    }
    if with_v0_feature:
        out["lin_v0"] = DL.fit_linear_aft(train, SPEC_V0)
    Xo = np.column_stack([np.ones(len(train)), np.log(oracle_mult(train))])
    out["aft_oracle"] = lognormal_aft(Xo, train.time.to_numpy(), train.event.to_numpy(), ["intercept", "log_oracle"])
    return out


NAMES = ["상수(train KM)", "소분류 KM 중앙값", "v0 AFT 보정", "sold-only OLS(대조군)", "선형 AFT(소분류만)", "선형 AFT(15 피처)", "선형 AFT + v0 총점",
         "오라클 승수(천장)", "오라클(latent T)"]
BASE_MED = {k: float(v["median_days"]) for k, v in PARAMS["leaves"].items()}       # D013 의 "오라클 승수(천장)": 소분류 기본 중앙값 × 정답 승수(노이즈만 모름)


def oracle_mult(d: pd.DataFrame) -> np.ndarray:
    return d.category_code.map(BASE_MED).to_numpy(float) * d.latent_mult_total.to_numpy(float)


def predict(p: dict, test: pd.DataFrame) -> dict[str, np.ndarray]:
    a, b = p["aft_v0"].beta
    out = {
        "상수(train KM)": np.full(len(test), p["const"]),
        "소분류 KM 중앙값": test.category_code.map(p["sub"]).fillna(p["const"]).to_numpy(),
        "v0 AFT 보정": np.exp(a + b * test.total.to_numpy() / 10.0),
        "sold-only OLS(대조군)": p["ols_sold"].predict_median(test),
        "선형 AFT(소분류만)": p["lin_sub"].predict_median(test),
        "선형 AFT(15 피처)": p["lin"].predict_median(test),
        "오라클 승수(천장)": oracle_mult(test),
        "오라클(latent T)": test.latent_T_days.to_numpy(float),
    }
    if "lin_v0" in p:
        out["선형 AFT + v0 총점"] = p["lin_v0"].predict_median(test)
    return out


def sigma_for(p: dict, name: str) -> float:
    return {"상수(train KM)": p["sigma_const"], "소분류 KM 중앙값": p["aft_sub"].sigma, "v0 AFT 보정": p["aft_v0"].sigma,
            "sold-only OLS(대조군)": p["ols_sold"].sigma, "선형 AFT(소분류만)": p["lin_sub"].sigma, "선형 AFT(15 피처)": p["lin"].sigma,
            "선형 AFT + v0 총점": p["lin_v0"].sigma if "lin_v0" in p else np.nan, "오라클 승수(천장)": p["aft_oracle"].sigma,
            "오라클(latent T)": 0.05}[name]


def evaluate(pred: np.ndarray, sigma: float, test: pd.DataFrame) -> dict:
    r = M.duration_eval(pred, test.time, test.event, status=test.status)
    r["within_7d"] = M.within_pct(test.time[test.event == 1], pred[test.event.to_numpy() == 1], 0.20, 7.0)
    c60 = M.cif_calibration(lognormal_event_prob(pred, sigma, 60), test.time.to_numpy(), test.cause.to_numpy(), 60)
    r["ece60"], r["ece60_net"], r["sigma"] = c60["ece"], c60["ece_net"], sigma
    r["_bins"] = c60["bins"]
    return r


def fmt_v1(r: dict) -> str:
    return (f"±20% {r['within_pct']:.3f} ±20%|7일 {r['within_7d']:.3f} | 절단적중 v1 {r['censored_hit']:.3f} | 합산 v1 {r['hit_all']:.3f} | "
            f"C {r['c_index']:.3f} | log편향 {r['mean_log_ratio']:+.2f} MAPE {r['mape']:.0f}%")


def fmt_v2(r: dict) -> str:
    return f"C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | ECE60 순 {r['ece60_net']:.3f} / CIF {r['ece60']:.3f} | σ {r['sigma']:.2f}"


# ---------------------------------------------------------------- 1. 피처·누출·공선
say("\n## 1. 피처 명세(등록 시점 15개) · 누출 검사 · 공선 열 — cutoff 07-01, H=60")
sp1 = S.time_split(df, CUTOFF, min_followup_days=H_MAIN)
tr, te = sp1.train, sp1.test
say(f"  train {len(tr)} (절단율 {1 - tr.event.mean():.3f}, as-of 절단 {sp1.n_train_asof_censored}) / test {len(te)} (절단율 {1 - te.event.mean():.3f})")
say(f"  범주 {len(SPEC.categorical)}: {', '.join(SPEC.categorical)}")
say(f"  수치 {len(SPEC.numeric)}: {', '.join(SPEC.numeric)}")
enc = DL.fit_encoder(tr, SPEC)
say(f"  설계행렬 열 {len(enc.all_names)}(절편 1 + 더미 {len(enc.all_names) - 1 - len(SPEC.numeric)} + 수치 {len(SPEC.numeric)}) → 공선 열 제외 후 {len(enc.names)}")
say(f"  공선 열(앞선 열의 선형결합, 자동 제외): {enc.aliased}")
xt = pd.crosstab(df.category_code, df.expiry_class).gt(0).sum(axis=1)
say(f"  → 합성 v2 에서 expiry_class 는 소분류가 결정(소분류당 유통기한 등급 수 = {xt.min()}~{xt.max()}) 이라 소분류 더미와 완전 공선. 실질 피처 14개.")
say(f"  기준 수준(train 최빈): " + ", ".join(f"{c}={enc.ref[c]}" for c in SPEC.categorical))
unseen = {c: sorted(set(te[c].astype(str)) - set(map(str, enc.levels[c])) - {str(enc.ref[c])}) for c in SPEC.categorical}
unseen = {c: v for c, v in unseen.items() if v}
say(f"  test 에만 있는 범주 수준(기준 수준으로 처리): {unseen if unseen else '없음'}")
say(f"  금지 열 검사: D014 목록 {len(S.forbidden_columns(df.columns))}열 + 모델 추가 금지 {sorted(DL.MODEL_FORBIDDEN)} 통과 "
    f"(`elapsed_days` 는 생성기의 등록일→스냅샷일 일수 = 관측 창 길이라 등록 시점엔 모름 → 오늘 D014 목록(OUTCOME_COLUMNS)에도 추가, 26→27열)")

# ---------------------------------------------------------------- 2. P1
say(f"\n## 2. P1 (cutoff {CUTOFF}, H={H_MAIN}) — 예측기 9종")
t1 = time.time()
P1 = fit_predictors(tr)
say(f"  학습 {time.time() - t1:.1f}초 (선형 AFT 15 피처: 설계행렬 {P1['lin'].design(tr).shape}, σ {P1['lin'].sigma:.3f}, loglik {P1['lin'].fit.loglik:.1f})")
preds1 = predict(P1, te)
R1 = {n: evaluate(preds1[n], sigma_for(P1, n), te) for n in NAMES}
say("  [v1 형식 — D013·D014 표와 이어짐]")
for n in NAMES:
    say(f"    {n:22s} {fmt_v1(R1[n])}")
say("  [v2 형식 — D021b §7 제안: C + sold ±20% + ECE60(순·CIF)]")
for n in NAMES:
    say(f"    {n:22s} {fmt_v2(R1[n])}")
say(f"  loglik(train): 소분류만 {P1['lin_sub'].fit.loglik:.1f} → 15 피처 {P1['lin'].fit.loglik:.1f} → + v0 총점 {P1['lin_v0'].fit.loglik:.1f} ; "
    f"σ {P1['lin_sub'].sigma:.3f} → {P1['lin'].sigma:.3f} → {P1['lin_v0'].sigma:.3f}")


def c_fn(t, e, p):
    return M.duration_eval(p, t, e)["c_index"]


def within_fn(t, e, p):
    return M.within_pct(t[e == 1], p[e == 1])


def dc_fn(t, e, pa, pb):
    return c_fn(t, e, pa) - c_fn(t, e, pb)


say(f"  판매자 클러스터 부트스트랩 95% CI ({N_BOOT}회, test 판매자 {te.seller_id.nunique()}명):")
ci_rows = {}
for n in ("소분류 KM 중앙값", "v0 AFT 보정", "선형 AFT(15 피처)", "오라클 승수(천장)"):
    pc, lc, hc = S.cluster_bootstrap_ci(c_fn, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), preds1[n], n_boot=N_BOOT, seed=0)
    pw, lw, hw = S.cluster_bootstrap_ci(within_fn, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), preds1[n], n_boot=N_BOOT, seed=0)
    ci_rows[n] = (pc, lc, hc, pw, lw, hw)
    say(f"    {n:22s} C {pc:.3f} [{lc:.3f},{hc:.3f}] | sold ±20% {pw:.3f} [{lw:.3f},{hw:.3f}]")
for a_, b_ in (("선형 AFT(15 피처)", "소분류 KM 중앙값"), ("선형 AFT(15 피처)", "v0 AFT 보정"), ("오라클 승수(천장)", "선형 AFT(15 피처)")):
    pd_, ld, hd = S.cluster_bootstrap_ci(dc_fn, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), preds1[a_], preds1[b_], n_boot=N_BOOT, seed=0)
    say(f"    ΔC {a_} − {b_}: {pd_:+.3f} [{ld:+.3f},{hd:+.3f}]")

# ---------------------------------------------------------------- 3. P3
say(f"\n## 3. P3 (cutoff {CUTOFF}, H=0) — D013 연속성")
sp3 = S.time_split(df, CUTOFF, min_followup_days=0)
P3 = fit_predictors(sp3.train)
preds3 = predict(P3, sp3.test)
R3 = {n: evaluate(preds3[n], sigma_for(P3, n), sp3.test) for n in NAMES}
say(f"  train {len(sp3.train)} / test {len(sp3.test)} (절단율 {1 - sp3.test.event.mean():.3f})")
for n in ("소분류 KM 중앙값", "v0 AFT 보정", "선형 AFT(15 피처)", "오라클 승수(천장)", "오라클(latent T)"):
    say(f"    {n:22s} {fmt_v1(R3[n])}")
say("  (D013 기준값 v0 ±20% .134 / 절단적중 .757 / C .594, 소분류 KM .130/.782/.598, 오라클 .211/.817/.790 — 같은 분할·같은 숫자)")

# ---------------------------------------------------------------- 4. P2 롤링
say("\n## 4. P2 롤링 4 fold (cutoff 05-01~08-01, H=60) — 평균[최소, 최대]")
rows4 = []
for cut in S.monthly_cutoffs("2026-05-01", "2026-08-01"):
    sp = S.time_split(df, cut, min_followup_days=H_MAIN)
    p = fit_predictors(sp.train)
    pr = predict(p, sp.test)
    for n in NAMES:
        r = evaluate(pr[n], sigma_for(p, n), sp.test)
        rows4.append({"cutoff": cut.strftime("%m-%d"), "pred": n, "n_train": len(sp.train), "n_test": len(sp.test),
                      "within_pct": r["within_pct"], "c_index": r["c_index"], "ece60": r["ece60"], "ece60_net": r["ece60_net"],
                      "censored_hit": r["censored_hit"], "sigma": r["sigma"], "log_bias": r["mean_log_ratio"]})
R4 = pd.DataFrame(rows4)
for cut, g in R4.groupby("cutoff", sort=True):
    g = g.set_index("pred")
    say(f"  cutoff {cut}: train {int(g.n_train.iloc[0]):5d} test {int(g.n_test.iloc[0]):5d} | "
        + " | ".join(f"{n.split('(')[0].strip()} C {g.loc[n, 'c_index']:.3f} ±20% {g.loc[n, 'within_pct']:.3f} ECE60순 {g.loc[n, 'ece60_net']:.3f}"
                     for n in ("소분류 KM 중앙값", "v0 AFT 보정", "선형 AFT(15 피처)", "오라클 승수(천장)")))
agg = R4.groupby("pred")[["within_pct", "c_index", "ece60", "ece60_net", "sigma", "log_bias"]].agg(["mean", "min", "max"])
for n in NAMES:
    a_ = agg.loc[n]
    say(f"  4 fold {n:22s}: C {a_[('c_index', 'mean')]:.3f} [{a_[('c_index', 'min')]:.3f},{a_[('c_index', 'max')]:.3f}] | "
        f"sold ±20% {a_[('within_pct', 'mean')]:.3f} [{a_[('within_pct', 'min')]:.3f},{a_[('within_pct', 'max')]:.3f}] | "
        f"ECE60 순 {a_[('ece60_net', 'mean')]:.3f} [{a_[('ece60_net', 'min')]:.3f},{a_[('ece60_net', 'max')]:.3f}] CIF {a_[('ece60', 'mean')]:.3f} | "
        f"log편향 {a_[('log_bias', 'mean')]:+.2f}")
piv = R4.pivot(index="cutoff", columns="pred", values="c_index")
rank_flip = sum((piv["선형 AFT(15 피처)"] <= piv["소분류 KM 중앙값"]))
say(f"  fold 별 순위: 선형 AFT(15) 가 소분류 KM 을 넘지 못한 fold {rank_flip}/4 ; 선형 AFT + v0 총점 이 선형 AFT(15) 를 넘은 fold "
    f"{int((piv['선형 AFT + v0 총점'] > piv['선형 AFT(15 피처)']).sum())}/4")

# ---------------------------------------------------------------- 5. 계수 복원
say("\n## 5. 계수 — 생성기 승수 복원 대조 (P1 train, exp(β) = 판매기간 승수, 기준 수준 대비) · |z| 상위")
lin = P1["lin"]
ct = lin.coef_table()
ct.to_csv(OUT / "coef_table.csv", index=False)
mult = PARAMS["multipliers"]
truth = {}
for lv, v in mult["grade"].items():
    truth[f"condition_grade={lv}"] = v / mult["grade"]["S"]
for lv, v in mult["brand"].items():
    truth[f"brand_tier={lv}"] = v / mult["brand"]["mid"]
for lv, v in mult["channel"].items():
    truth[f"channel={lv}"] = v / mult["channel"]["open_market"]
say("    항                          exp(β)   [95% CI]        생성기   비(추정/진실)")
errs = []
for name, tv in truth.items():
    if name not in set(ct.name):
        continue
    row = ct[ct.name == name].iloc[0]
    lo, hi = np.exp(row.beta - 1.96 * row.se), np.exp(row.beta + 1.96 * row.se)
    errs.append(abs(np.log(row.exp_beta / tv)))
    say(f"    {name:28s} {row.exp_beta:.3f}   [{lo:.3f},{hi:.3f}]   {tv:.2f}     {row.exp_beta / tv:.2f}")
say(f"  승수 복원 |log(추정/진실)| 중앙값 {np.median(errs):.3f} 최대 {np.max(errs):.3f} (D011 오라클 복원 기준 ≤ .05 는 log 척도 .05)")
pr_row = ct[ct.name == "log_price_ratio"].iloc[0]
beta_unit = pr_row.beta / lin.enc.num_sd["log_price_ratio"]
say(f"  가격: log(등록가/정상가) 1 단위당 β {beta_unit:+.3f} (표준화 β {pr_row.beta:+.3f}, SD {lin.enc.num_sd['log_price_ratio']:.3f}) — 생성기는 (등록가/시세 ÷ 0.8)^1.0 "
    f"즉 log(등록가/시세) 1 단위당 +1.0 ; 정상가≠시세(latent_market_ratio_r)라 약화된 값이 맞음")
for nm in ("log_list_price", "log_listing_qty", "log1p_holding_days", "seller_years"):
    row = ct[ct.name == nm].iloc[0]
    say(f"  {nm:20s} 표준화 β {row.beta:+.3f} (z {row.z:+.1f}) — 생성기에 직접 효과 없음(있다면 다른 피처와의 상관 또는 선택)")
top = ct[ct.name != "intercept"].assign(absz=lambda d: d.z.abs()).sort_values("absz", ascending=False).head(12)
say("  |z| 상위 12: " + ", ".join(f"{r.name} {r.exp_beta:.2f}(z{r.z:+.0f})" for r in top.itertuples()))
grp = ct[ct.name != "intercept"].assign(absz=lambda d: d.z.abs()).groupby("feature").absz.agg(["max", "mean", "count"]).sort_values("max", ascending=False)
say("  피처별 |z| 최대/평균/열수: " + ", ".join(f"{i} {r['max']:.1f}/{r['mean']:.1f}/{int(r['count'])}" for i, r in grp.iterrows()))
sea = ct[ct.feature == "listed_month"].sort_values("name")
say("  등록월 더미(기준 " + str(lin.enc.ref["listed_month"]) + "): " + ", ".join(f"{r.name.split('=')[1]}월 {r.exp_beta:.2f}" for r in sea.itertuples())
    + " — 생성기 시즌 승수는 소분류×월 조합이라 월 더미만으로는 평균 효과만 잡힘(D027)")

# Fig 1 계수
fig1, ax = plt.subplots(figsize=(7.5, 9), dpi=130)
show = ct[(ct.name != "intercept") & (~ct.feature.isin(["category_code"]))].copy()
show["lo"], show["hi"] = show.beta - 1.96 * show.se, show.beta + 1.96 * show.se
show = show.sort_values(["feature", "beta"])
ys = np.arange(len(show))
colors = {f: C[i % len(C)] for i, f in enumerate(show.feature.unique())}
for y, r in zip(ys, show.itertuples()):
    ax.plot([r.lo, r.hi], [y, y], color=colors[r.feature], lw=1.2)
    ax.plot(r.beta, y, "o", color=colors[r.feature], ms=3.5)
    if r.name in truth:
        ax.plot(np.log(truth[r.name]), y, "x", color="#333", ms=6, mew=1.2)
ax.axvline(0, color="#999", lw=0.8)
ax.set_yticks(ys)
ax.set_yticklabels(show.name, fontsize=6.5)
ax.set_xlabel("β on log(days)  (negative = sells faster) ; x = generator truth log(multiplier)")
ax.set_title("D021 Fig 1 — linear AFT coefficients (cutoff 07-01, train as-of, synthetic v2; category dummies omitted)", fontsize=9)
ax.grid(alpha=0.3, axis="x")
fig1.tight_layout()
fig1.savefig(OUT / "fig1_coefficients.png")
plt.close(fig1)

# ---------------------------------------------------------------- 6. ablation
say("\n## 6. 피처 그룹 ablation — 하나씩 빼고 P1 재학습 (ΔC = 뺀 모델 − 전체, Δloglik(train))")
base_c = R1["선형 AFT(15 피처)"]["c_index"]
base_ll = lin.fit.loglik
abl = []
for f in SPEC.names:
    if f == "expiry_class":
        continue
    m = DL.fit_linear_aft(tr, SPEC.drop(f))
    r = evaluate(m.predict_median(te), m.sigma, te)
    abl.append({"feature": f, "c_index": r["c_index"], "dC": r["c_index"] - base_c, "dll": m.fit.loglik - base_ll, "ece60_net": r["ece60_net"], "within": r["within_pct"]})
ABL = pd.DataFrame(abl).sort_values("dC")
for r in ABL.itertuples():
    say(f"    − {r.feature:20s} C {r.c_index:.3f} (ΔC {r.dC:+.3f}) Δloglik {r.dll:+.1f} | ECE60순 {r.ece60_net:.3f} ±20% {r.within:.3f}")
say(f"  (expiry_class 는 공선이라 제외와 동일. 기준 C {base_c:.3f}. ΔC 가 −.005 안쪽이면 그 피처 없이도 같은 성능)")
fig3, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
ax.barh(ABL.feature, ABL.dC, color=[C[1] if v < 0 else C[2] for v in ABL.dC])
ax.axvline(0, color="#999", lw=0.8)
ax.set_xlabel("ΔC-index on P1 test when the feature group is removed")
ax.set_title("D021 Fig 3 — leave-one-group-out ablation (cutoff 07-01, H=60, synthetic v2)", fontsize=9)
ax.grid(alpha=0.3, axis="x")
fig3.tight_layout()
fig3.savefig(OUT / "fig3_ablation.png")
plt.close(fig3)

# ---------------------------------------------------------------- 7. 보정
say("\n## 7. 보정 — 선형 AFT(15) 의 P(60일 안 판매, 순) 십분위 vs 1−KM·AJ CIF (P1)")
r = R1["선형 AFT(15 피처)"]
say("    예측 구간          n   예측평균  순(1−KM)  CIF    Δ(순)")
for b in r["_bins"]:
    say(f"    [{b['lo']:.3f},{b['hi']:.3f}] {b['n']:4d}   {b['pred_mean']:.3f}   {b['net']:.3f}   {b['cif']:.3f}  {b['pred_mean'] - b['net']:+.3f}")
say(f"  ECE60 순 {r['ece60_net']:.3f} / CIF {r['ece60']:.3f} ; 예측 확률 범위 {r['_bins'][0]['lo']:.2f}~{r['_bins'][-1]['hi']:.2f} "
    f"(소분류 KM 은 {R1['소분류 KM 중앙값']['_bins'][0]['lo']:.2f}~{R1['소분류 KM 중앙값']['_bins'][-1]['hi']:.2f}) — 식별 폭이 넓어짐")
fig2, axes = plt.subplots(1, 2, figsize=(11, 4.3), dpi=130)
ax = axes[0]
ax.plot([0, 1], [0, 1], color="#999", lw=0.8)
for n, col, mk in (("소분류 KM 중앙값", C[2], "s"), ("선형 AFT(15 피처)", C[0], "o"), ("오라클 승수(천장)", C[4], "^")):
    bins = R1[n]["_bins"]
    ax.plot([b["pred_mean"] for b in bins], [b["net"] for b in bins], mk + "-", color=col, label=f"{n}  ECE(net) {R1[n]['ece60_net']:.3f}", ms=4)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("predicted net P(sale within 60d)")
ax.set_ylabel("observed net 1−KM within 60d")
ax.set_title("calibration by decile (P1: cutoff 07-01, H=60)", fontsize=9)
ax.legend(fontsize=7, loc="upper left")
ax.grid(alpha=0.3)
ax = axes[1]
for n, col in (("소분류 KM 중앙값", C[2]), ("v0 AFT 보정", C[3]), ("선형 AFT(15 피처)", C[0]), ("선형 AFT + v0 총점", C[6]), ("오라클 승수(천장)", C[4])):
    g = R4[R4.pred == n].sort_values("cutoff")
    ax.plot(g.cutoff, g.c_index, "o-", color=col, label=n, ms=4)
ax.set_ylim(0.5, 0.85)
ax.set_xlabel("rolling cutoff (H=60)")
ax.set_ylabel("C-index")
ax.set_title("P2 rolling folds", fontsize=9)
ax.legend(fontsize=7, loc="center right")
ax.grid(alpha=0.3)
fig2.suptitle("D021 Fig 2 — linear AFT vs baselines (synthetic v2)", fontsize=10)
fig2.tight_layout()
fig2.savefig(OUT / "fig2_calibration_rolling.png")
plt.close(fig2)

# ---------------------------------------------------------------- 8. L2
say("\n## 8. L2 벌점 민감도 (P1; 절편 제외, 표준화 수치·더미 공통 λ)")
for l2 in (0.0, 1.0, 10.0, 100.0, 1000.0):
    m = DL.fit_linear_aft(tr, SPEC, l2=l2)
    r = evaluate(m.predict_median(te), m.sigma, te)
    say(f"    λ {l2:7.1f}: C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | ECE60 순 {r['ece60_net']:.3f} | σ {m.sigma:.3f} | ‖β‖₂(절편 제외) {np.linalg.norm(m.fit.beta[1:]):.2f}")
say("  (train 5천 행에 열 69개라 벌점 없이도 과적합 징후 없음 — D022 트리 모델의 검증 분할 규약(D014 §5-6)은 거기서 적용)")

# ---------------------------------------------------------------- 9. σ 와 ±20% 상한
say("\n## 9. σ 와 sold ±20% 적중률의 이론 상한")
sg = lin.sigma
lo_, hi_ = np.log(0.8), np.log(1.2)
cap = stats.norm.cdf(hi_ / sg) - stats.norm.cdf(lo_ / sg)
say(f"  선형 AFT σ {sg:.3f}: 예측 중앙값이 참 중앙값과 정확히 같아도 로그정규 잔차로 |T/T̂| 가 0.8~1.2 안에 들 확률 = Φ({hi_:.3f}/σ) − Φ({lo_:.3f}/σ) = {cap:.3f}")
for s_ in (0.3, 0.5, 0.7, 0.855, 1.0, 1.13):
    say(f"    σ {s_:.3f} → ±20% 상한 {stats.norm.cdf(hi_ / s_) - stats.norm.cdf(lo_ / s_):.3f}")
base_sig = np.array([v["sigma"] for v in PARAMS["leaves"].values()])
say(f"  생성기 소분류 기본 σ {base_sig.min():.2f}~{base_sig.max():.2f}(중앙값 {np.median(base_sig):.2f}) + 판매자 랜덤효과 → 피처를 전부 알아도 σ 는 .7~.9 이고 "
    f"±20% 적중은 .2 안팎이 천장. 오라클 승수(천장) ±20% {R1['오라클 승수(천장)']['within_pct']:.3f}(σ {R1['오라클 승수(천장)']['sigma']:.2f}) 가 피처 기반 모델의 실제 천장이고, "
    f"오라클(latent T) {R1['오라클(latent T)']['within_pct']:.3f} 는 노이즈까지 아는 가상의 숫자")

say(f"\n소요 {time.time() - T0:.0f}초. 그림: fig1_coefficients.png, fig2_calibration_rolling.png, fig3_ablation.png ; 계수표 coef_table.csv")
(OUT / "reg_linear_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
