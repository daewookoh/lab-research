"""D023 — 피처 중요도 분석 + 규칙 점수(Re-Flow v0) 6개 항목과 모델 피처의 대응 관계 (2026-12-08). 전부 합성 데이터 v2.

실행: python research/2026-12-08/feature_importance_check.py   (저장소 루트에서, 약 3~4분)
입력: data/synth/v2_flat.csv.gz, research/2026-11-19/scores_v0_v2.csv.gz (D012 등록 시점 v0 점수 — 항목 6개·시세 비율·시즌 판정),
      data/synth/params_v2.yaml (생성기 승수 — 대조)
출력: research/2026-12-08/feature_importance_check.txt, fig1_importance_methods.png, fig2_add_one.png, fig3_brand_coef.png,
      importance_table.csv, add_one_table.csv

점검 항목(feature_importance.md 의 번호와 같음):
  1. v0 항목 6개가 무엇을 읽는지(D006 명세) + 합성 v2 에서 각 항목이 생성기의 어느 승수를 얼마나 맞추는지(Spearman, 오라클 대조) + 단변량 C.
  2. 선형 AFT(15) 에 항목을 하나씩 더했을 때 ΔC·Δloglik·ECE60 — 어느 항목이 15 피처에 없는 정보를 주는가(D021 "+ v0 총점 +.012" 의 출처).
  3. item_price 가설: 시세 비율(log r) 을 피처로 넣으면 브랜드 계수가 생성기 값(1.2·1.4)으로 돌아오고 가격 β 가 1.0 에 가까워지는가. + season_v0(D027 미리보기).
  4. 순열 중요도(P1 test) — 선형 AFT vs GBM 같은 정의·같은 test, 그리고 "빼고 재학습" ablation 과의 2×2 비교 → 소분류 중요도가 방법마다 다른 이유.
  5. 항목 ↔ 피처 대응 표.
  6. v0 가중치 재배분: 항목 6개로 AFT 를 적합해 함의 가중치를 구하고 현행 .2/.2/.2/.2/.1/.1 과 비교.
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
from src.eval.survival import lognormal_aft, lognormal_event_prob  # noqa: E402
from src.model import duration_gbm as G  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cc4"]
CAUSE = {"sold": 1, "withdrawn": 2, "disposed": 3}
H_MAIN = 60
CUTOFF = "2026-07-01"
ITEMS = ["demand", "velocity", "price", "residual", "channel", "logistics"]
W0 = {"demand": .2, "velocity": .2, "price": .2, "residual": .2, "channel": .1, "logistics": .1}
BEST = {"learning_rate": 0.03, "max_iter": 300, "max_leaf_nodes": 7, "min_samples_leaf": 200, "l2_regularization": 1.0}   # D022 §2 선택


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


# ---------------------------------------------------------------- 0. 적재
flat = pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")
sc = pd.read_csv(ROOT / "research/2026-11-19/scores_v0_v2.csv.gz")
sc = sc[sc.eval_mode == "as_of_listing"]
keep = ["transaction_id", "total", "season_v0", "price_ratio_r", "recommended_channel", "d_ref", "v0_flags"] + [f"item_{k}" for k in ITEMS]
df = flat.merge(sc[keep], on="transaction_id", how="inner")
df["listed_date"] = pd.to_datetime(df.listed_date)
df["observed_at"] = pd.to_datetime(df.observed_at)
df["cause"] = df.status.map(CAUSE).fillna(0).astype(int)
df["market_missing"] = np.where(df.price_ratio_r.isna(), "yes", "no")
PARAMS = yaml.safe_load((ROOT / "data/synth/params_v2.yaml").read_text(encoding="utf-8"))
MULT = PARAMS["multipliers"]
BASE_MED = {k: float(v["median_days"]) for k, v in PARAMS["leaves"].items()}
say("# D023 피처 중요도 + 규칙 점수 6개 항목 대응 점검 — 2026-12-08 (전부 합성 데이터 v2 seed 20261118 + D012 등록 시점 v0 점수)")
say(f"거래 {len(df)} / 등록일 {df.listed_date.min().date()} ~ {df.listed_date.max().date()} / 관측 기준일 {df.observed_at.max().date()}")

# 외부 열(v0 점수·시세 비율)을 수치 변환으로 등록 — 전부 등록 시점(as_of_listing) 값. 누출 검사는 register_numeric 안에서.
for k in ITEMS:
    DL.register_numeric(f"v0_{k}", (lambda col: (lambda d: d[col].to_numpy(float) / 10.0))(f"item_{k}"), (f"item_{k}",))
DL.register_numeric("v0_total", lambda d: d.total.to_numpy(float) / 10.0, ("total",))
DL.register_numeric("log_market_ratio", lambda d: np.log(d.price_ratio_r.to_numpy(float)), ("price_ratio_r",))      # 시세/정상가(v0 r), 결측 → train 평균 + market_missing 더미
DL.register_numeric("log_listed_over_market", lambda d: np.log(np.maximum(d.listed_price_krw.to_numpy(float), 100) / np.maximum(d.list_price_krw.to_numpy(float), 100))
                    - np.log(d.price_ratio_r.to_numpy(float)), ("listed_price_krw", "list_price_krw", "price_ratio_r"))   # 등록가/시세 — 생성기 가격 승수의 정의
assert "season_v0" not in S.forbidden_columns(df.columns) and "season_state" in S.forbidden_columns(df.columns)

SPEC = DL.DEFAULT_SPEC
sp1 = S.time_split(df, CUTOFF, min_followup_days=H_MAIN)
tr, te = sp1.train, sp1.test
say(f"P1 (cutoff {CUTOFF}, H={H_MAIN}): train {len(tr)} (절단율 {1 - tr.event.mean():.3f}) / test {len(te)} (절단율 {1 - te.event.mean():.3f}) ; "
    f"시세 결측(v0 missing_price) train {tr.market_missing.eq('yes').mean():.3f} / test {te.market_missing.eq('yes').mean():.3f}")


def evaluate(pred: np.ndarray, sigma: float, test: pd.DataFrame) -> dict:
    r = M.duration_eval(pred, test.time, test.event, status=test.status)
    c60 = M.cif_calibration(lognormal_event_prob(pred, sigma, 60), test.time.to_numpy(), test.cause.to_numpy(), 60)
    r["ece60"], r["ece60_net"], r["sigma"] = c60["ece"], c60["ece_net"], sigma
    return r


def fmt(r: dict) -> str:
    return f"C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | ECE60 순 {r['ece60_net']:.3f} / CIF {r['ece60']:.3f} | σ {r['sigma']:.2f}"


def c_of(pred, d) -> float:
    return M.duration_eval(pred, d.time, d.event)["c_index"]


def spec_plus(*nums: str, cats: tuple[str, ...] = ()) -> DL.FeatureSpec:
    return DL.FeatureSpec(categorical=SPEC.categorical + cats, numeric={**SPEC.numeric, **{n: n for n in nums}})


# ---------------------------------------------------------------- 1. 항목 6개 — 무엇을 읽고 무엇을 맞추는가
say("\n## 1. v0 항목 6개 — 읽는 입력(D006) 과 합성 v2 에서 맞추는 생성기 승수 (Spearman ρ, 전체 11,980 거래; 오라클 latent_* 열은 대조에만)")
READS = {
    "demand": "brand.tier(.5) + 시즌 판정(.3) + search_index(.2, 결측→재배분) − n_listings 보정",
    "velocity": "같은 소분류 sold 중앙값 D_ref(≥5건, 없으면 중분류→사전값) + sold_count_30d·unit_count 보정",
    "price": "r = 시세 환산 중앙값 ÷ 정상가 → lin(r, .4, 1.0); 결측 50",
    "residual": "잔여기한(.4) + 상태등급(.3) + 포장(.15) + 보유기간(.15)",
    "channel": "허용 채널 중 적합도 최댓값(등급×채널 표 + 수량·부피·판매자 회피) — 실제 등록 채널이 아님",
    "logistics": "가치밀도(.45: 정상가÷예상 배송비) + 부피 등급(.25) + 수거 권역(.3)",
}
TARGET = {"demand": ("latent_mult_brand × latent_mult_season", df.latent_mult_brand * df.latent_mult_season),
          "velocity": ("소분류 기본 중앙값(생성기 leaves)", df.category_code.map(BASE_MED)),
          "price": ("latent_mult_price(등록가/시세 승수)", df.latent_mult_price),
          "residual": ("latent_mult_grade", df.latent_mult_grade),
          "channel": ("latent_mult_channel(실제 등록 채널 승수)", df.latent_mult_channel),
          "logistics": ("(생성기에 대응 승수 없음) latent_mult_total", df.latent_mult_total)}
rows1 = []
for k in ITEMS:
    x = df[f"item_{k}"].to_numpy(float)
    tname, tval = TARGET[k]
    rho_t = stats.spearmanr(x, tval, nan_policy="omit").correlation
    rho_T = stats.spearmanr(x, df.latent_T_days).correlation
    # 단변량 AFT(train) → test C
    a = lognormal_aft(np.column_stack([np.ones(len(tr)), tr[f"item_{k}"].to_numpy(float) / 10.0]), tr.time.to_numpy(), tr.event.to_numpy(), ["i", k])
    pred = np.exp(a.beta[0] + a.beta[1] * te[f"item_{k}"].to_numpy(float) / 10.0)
    c1 = c_of(pred, te)
    rows1.append({"item": k, "sd": x.std(), "rho_target": rho_t, "rho_T": rho_T, "uni_C": c1, "beta10": a.beta[1]})
    say(f"  {k:9s} sd {x.std():4.1f} | ρ(항목, 의도 승수 = {tname}) {rho_t:+.3f} | ρ(항목, latent T) {rho_T:+.3f} | 단변량 AFT test C {c1:.3f} (β/10점 {a.beta[1]:+.3f})")
    say(f"            읽는 것: {READS[k]}")
say(f"  v0 총점: ρ(총점, latent T) {stats.spearmanr(df.total, df.latent_T_days).correlation:+.3f} (D012 −.243 재현) ; "
    f"시즌 판정 season_v0 = 생성기 season_state 일치율 {(df.season_v0 == df.season_state).mean():.3f} (생성기가 score_v0.season_state 를 재사용 — 합성의 동어반복) ; "
    f"recommended_channel = 실제 채널 일치율 {(df.recommended_channel == df.channel).mean():.3f} (D013 Top-1 .255)")
df["_base_med"] = df.category_code.map(BASE_MED)
say("  소분류 교란 진단 — ρ(항목, 소분류 기본 중앙값) / 소분류 안에서의 ρ(항목, latent T) 평균(30 소분류):")
for k in ITEMS:
    rb = stats.spearmanr(df[f"item_{k}"], df._base_med).correlation
    rw = df.groupby("category_code").apply(lambda g: stats.spearmanr(g[f"item_{k}"], g.latent_T_days).correlation, include_groups=False).mean()
    say(f"    {k:9s} ρ(기본 중앙값) {rb:+.3f} | 소분류 안 ρ(latent T) {rw:+.3f}")
ex = df.groupby("expiry_class").agg(res=("item_residual", "mean"), base=("_base_med", "mean"), n=("_base_med", "size"))
say("  expiry_class 별 residual 평균 / 소분류 기본 중앙값: " + ", ".join(f"{i} {r.res:.0f}점/{r.base:.0f}일(n {int(r.n)})" for i, r in ex.iterrows())
    + " — 기한 없는 소분류(의류·공구)가 잔여기한 100점이면서 기본 판매기간이 가장 길어(58일) residual 점수가 높을수록 느린 쪽으로 교란")
say("  → 등급(residual ρ −.87)·브랜드×시즌(demand ρ −.83) 은 항목이 생성기 승수를 거의 그대로 읽고, price 는 −.31(r 의 정의가 '시세/정상가' 라 '등록가/시세' 승수와 반만 겹침), "
    "channel 은 −.02(추천 채널 적합도이지 실제 채널이 아님), velocity 는 소분류 수준만, logistics 는 생성기에 대응 승수가 없어 정의상 0 근처.")

# ---------------------------------------------------------------- 2. add-one
say("\n## 2. 선형 AFT(15) 에 항목을 하나씩 더함 — P1 test (ΔC = 더한 모델 − 15 피처, Δloglik train)")
base = DL.fit_linear_aft(tr, SPEC)
R_base = evaluate(base.predict_median(te), base.sigma, te)
say(f"  기준 선형 AFT(15): {fmt(R_base)} | loglik {base.fit.loglik:.1f}")
add_rows = []
variants = {f"+ item_{k}": spec_plus(f"v0_{k}") for k in ITEMS}
variants["+ 6 항목 전부"] = spec_plus(*[f"v0_{k}" for k in ITEMS])
variants["+ v0 총점"] = spec_plus("v0_total")
variants["+ log 시세/정상가(r) + 결측더미"] = spec_plus("log_market_ratio", cats=("market_missing",))
variants["+ log 등록가/시세 + 결측더미"] = spec_plus("log_listed_over_market", cats=("market_missing",))
variants["+ season_v0(D027 미리보기)"] = spec_plus(cats=("season_v0",))
variants["+ r + season_v0"] = spec_plus("log_market_ratio", cats=("market_missing", "season_v0"))
variants["+ 6 항목 + r + season_v0"] = spec_plus("log_market_ratio", *[f"v0_{k}" for k in ITEMS], cats=("market_missing", "season_v0"))
models2 = {}
for name, spec in variants.items():
    m = DL.fit_linear_aft(tr, spec)
    models2[name] = m
    r = evaluate(m.predict_median(te), m.sigma, te)
    add_rows.append({"variant": name, "c_index": r["c_index"], "dC": r["c_index"] - R_base["c_index"], "dll": m.fit.loglik - base.fit.loglik,
                     "ece60_net": r["ece60_net"], "within": r["within_pct"], "sigma": m.sigma})
    say(f"    {name:32s} {fmt(r)} | ΔC {r['c_index'] - R_base['c_index']:+.3f} Δloglik {m.fit.loglik - base.fit.loglik:+.1f}")
ADD = pd.DataFrame(add_rows)
ADD.to_csv(OUT / "add_one_table.csv", index=False)
c_ceiling = c_of(te.category_code.map(BASE_MED).to_numpy(float) * te.latent_mult_total.to_numpy(float), te)
say(f"  오라클 승수 천장 C {c_ceiling:.3f} (D021 .775). 천장 − 15 피처 = {c_ceiling - R_base['c_index']:+.3f} 중 "
    f"r 이 {ADD.set_index('variant').loc['+ log 시세/정상가(r) + 결측더미', 'dC']:+.3f}, season_v0 가 {ADD.set_index('variant').loc['+ season_v0(D027 미리보기)', 'dC']:+.3f}, "
    f"둘 다 {ADD.set_index('variant').loc['+ r + season_v0', 'dC']:+.3f}")
# 짝 클러스터 CI (주요 3개)
say("  ΔC 짝 클러스터 부트스트랩 95% CI (200회, 판매자 클러스터):")
pb = base.predict_median(te)
for name in ("+ item_price", "+ 6 항목 전부", "+ log 시세/정상가(r) + 결측더미", "+ season_v0(D027 미리보기)", "+ r + season_v0"):
    pa = models2[name].predict_median(te)
    d_, lo, hi = S.cluster_bootstrap_ci(lambda t, e, a, b: M.duration_eval(a, t, e)["c_index"] - M.duration_eval(b, t, e)["c_index"],
                                        te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), pa, pb, n_boot=200, seed=0)
    say(f"    {name:32s} ΔC {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")

fig2, ax = plt.subplots(figsize=(7.5, 4.6), dpi=130)
ax.barh(ADD.variant[::-1], ADD.dC[::-1], color=[C[2] if v > 0 else C[1] for v in ADD.dC[::-1]])
ax.axvline(0, color="#999", lw=0.8)
ax.axvline(c_ceiling - R_base["c_index"], color="#333", ls="--", lw=0.8, label=f"oracle ceiling gap {c_ceiling - R_base['c_index']:+.3f}")
ax.set_xlabel("ΔC-index on P1 test vs linear AFT(15)")
ax.set_title("D023 Fig 2 — adding v0 items / market ratio / season to linear AFT(15) (synthetic v2)", fontsize=9)
ax.legend(fontsize=7)
ax.grid(alpha=0.3, axis="x")
fig2.tight_layout()
fig2.savefig(OUT / "fig2_add_one.png")
plt.close(fig2)

# ---------------------------------------------------------------- 3. item_price 가설 — 브랜드 계수·가격 β
say("\n## 3. item_price 가설 — 시세 열을 넣으면 브랜드 계수가 생성기 값으로 돌아오는가 (P1 train 계수, exp(β) 기준 수준 mid 대비)")
truth_b = {lv: v / MULT["brand"]["mid"] for lv, v in MULT["brand"].items()}
cmp_models = {"15 피처": base, "+ item_price": models2["+ item_price"], "+ log r": models2["+ log 시세/정상가(r) + 결측더미"],
              "+ log 등록가/시세": models2["+ log 등록가/시세 + 결측더미"], "+ 6 항목+r+season": models2["+ 6 항목 + r + season_v0"]}
say("    브랜드          생성기   " + "   ".join(f"{n:>16s}" for n in cmp_models))
brand_rows = {}
for lv in ("major", "minor", "unbranded", "unknown"):
    vals = []
    for n, m in cmp_models.items():
        ct = m.coef_table().set_index("name")
        vals.append(ct.loc[f"brand_tier={lv}", "exp_beta"])
    brand_rows[lv] = vals
    say(f"    {lv:14s} {truth_b[lv]:.2f}     " + "   ".join(f"{v:16.3f}" for v in vals))
errs = {n: np.median([abs(np.log(brand_rows[lv][i] / truth_b[lv])) for lv in brand_rows]) for i, n in enumerate(cmp_models)}
say("    |log(추정/진실)| 중앙값: " + ", ".join(f"{n} {e:.3f}" for n, e in errs.items()))
for n, m in cmp_models.items():
    ct = m.coef_table().set_index("name")
    parts = []
    for col in ("log_price_ratio", "log_market_ratio", "log_listed_over_market", "v0_price"):
        if col in ct.index:
            parts.append(f"{col} β/단위 {ct.loc[col, 'beta'] / m.enc.num_sd[col]:+.3f}(z {ct.loc[col, 'z']:+.1f})")
    say(f"    {n:18s} σ {m.sigma:.3f} | " + " | ".join(parts))
say("  생성기: log T 에 +1.0·log(등록가/시세) − 1.0·log(.8). 15 피처의 log(등록가/정상가) β .74 는 정상가≠시세 때문에 약화된 값(D021). "
    "r 을 넣으면 log(등록가/시세) = log(등록가/정상가) − log r 이므로 두 β 가 (+1, −1) 에 가까워져야 함. v0 r 은 합성 시세 테이블(노이즈·결측 10%)에서 읽은 값이라 "
    f"latent_market_ratio_r 과 Spearman {stats.spearmanr(df.price_ratio_r, df.latent_market_ratio_r, nan_policy='omit').correlation:.3f} 만 맞는다.")
fig3, ax = plt.subplots(figsize=(7, 4), dpi=130)
xs = np.arange(4)
w = 0.15
for i, (n, _) in enumerate(cmp_models.items()):
    ax.bar(xs + (i - 2) * w, [brand_rows[lv][i] for lv in brand_rows], w, label=n, color=C[i])
ax.plot(xs, [truth_b[lv] for lv in brand_rows], "kx", ms=8, mew=1.5, label="generator truth")
ax.set_xticks(xs)
ax.set_xticklabels(list(brand_rows))
ax.set_ylabel("exp(β) vs mid")
ax.set_title("D023 Fig 3 — brand multipliers recovered with/without market-price features (P1 train, synthetic v2)", fontsize=9)
ax.legend(fontsize=7)
ax.grid(alpha=0.3, axis="y")
fig3.tight_layout()
fig3.savefig(OUT / "fig3_brand_coef.png")
plt.close(fig3)

# ---------------------------------------------------------------- 4. 순열 중요도 vs ablation — 선형·GBM 2×2
say("\n## 4. 중요도 — 같은 P1 test 에서 4가지 방법 (ΔC = 하락량, 클수록 중요; 순열 3회 평균)")
t4 = time.time()
gbm = G.fit_gbm_hazard(tr, params=BEST)
R_gbm = M.duration_eval(gbm.predict_median(te), te.time, te.event)
say(f"  GBM(D022 탐색 파라미터, TE 없음) P1 test C {R_gbm['c_index']:.3f} (D022 .714~.723) ; 선형 AFT(15) C {R_base['c_index']:.3f}")
perm_lin = DL.permutation_importance(base, te, c_of, n_repeats=3).set_index("feature")
perm_gbm = gbm.feature_importance(te, c_of, n_repeats=3).set_index("feature")
abl_lin, abl_gbm = {}, {}
for f in SPEC.names:
    if f == "expiry_class":
        abl_lin[f] = 0.0
        abl_gbm[f] = np.nan
        continue
    m = DL.fit_linear_aft(tr, SPEC.drop(f))
    abl_lin[f] = R_base["c_index"] - c_of(m.predict_median(te), te)
    g = G.fit_gbm_hazard(tr, spec=SPEC.drop(f), params=BEST)
    abl_gbm[f] = R_gbm["c_index"] - c_of(g.predict_median(te), te)
IMP = pd.DataFrame({"perm_linear": perm_lin.delta, "perm_gbm": perm_gbm.reindex(SPEC.names).delta, "ablation_linear": pd.Series(abl_lin), "ablation_gbm": pd.Series(abl_gbm)})
IMP = IMP.loc[list(SPEC.names)].sort_values("perm_linear", ascending=False)
IMP.to_csv(OUT / "importance_table.csv")
say(f"  (소요 {time.time() - t4:.0f}초) 피처             순열·선형   순열·GBM   ablation·선형   ablation·GBM")
for f, r in IMP.iterrows():
    say(f"    {f:20s} {r.perm_linear:+.3f}     {r.perm_gbm:+.3f}     {r.ablation_linear:+.3f}          {r.ablation_gbm:+.3f}")
say("  (GBM 순열은 D022 §6 과 같이 피처 프레임 단위 — interval_start 는 예측 시 구간마다 붙는 기저 위험이라 섞지 않음)")
say("  순위 상관(Spearman, expiry_class 제외): "
    + ", ".join(f"{a}~{b} {stats.spearmanr(IMP.drop('expiry_class')[a], IMP.drop('expiry_class')[b]).correlation:.2f}"
                for a, b in (("perm_linear", "perm_gbm"), ("perm_linear", "ablation_linear"), ("perm_gbm", "ablation_gbm"), ("ablation_linear", "ablation_gbm"))))
cat = IMP.loc["category_code"]
say(f"  category_code: 순열 선형 {cat.perm_linear:+.3f} / 순열 GBM {cat.perm_gbm:+.3f} / ablation 선형 {cat.ablation_linear:+.3f} / ablation GBM {cat.ablation_gbm:+.3f}")
say("  → 소분류가 '방법' 에 따라 다른 것이지 '모델' 에 따라 다른 게 아니다. 순열은 소분류를 다른 행의 값으로 바꾸므로 수준(기본 중앙값 14~75일)이 통째로 틀려 C 가 크게 떨어지고, "
    "ablation 은 소분류 없이 재학습하면 절편·브랜드·채널 더미가 소분류의 평균 수준을 흡수해 순위가 거의 유지된다. 즉 소분류는 '다른 피처로 대체 가능한 수준 정보' "
    "— 보고서에선 순열(모델이 실제로 의존)·ablation(없으면 잃는 것) 을 같이 적고, 규칙 점수와의 대응엔 ablation 을 쓴다.")
fig1, ax = plt.subplots(figsize=(8, 5.2), dpi=130)
feats = [f for f in IMP.index if f != "expiry_class"]
ys = np.arange(len(feats))
for i, (col, lab) in enumerate((("perm_linear", "permutation · linear AFT"), ("perm_gbm", "permutation · GBM"), ("ablation_linear", "ablation · linear AFT"), ("ablation_gbm", "ablation · GBM"))):
    ax.barh(ys + (1.5 - i) * 0.2, IMP.loc[feats, col], 0.2, label=lab, color=C[i])
ax.set_yticks(ys)
ax.set_yticklabels(feats, fontsize=8)
ax.invert_yaxis()
ax.axvline(0, color="#999", lw=0.8)
ax.set_xlabel("drop in P1 test C-index")
ax.set_title("D023 Fig 1 — feature importance by method and model (cutoff 07-01, H=60, synthetic v2)", fontsize=9)
ax.legend(fontsize=7)
ax.grid(alpha=0.3, axis="x")
fig1.tight_layout()
fig1.savefig(OUT / "fig1_importance_methods.png")
plt.close(fig1)

# ---------------------------------------------------------------- 5. 대응 표
say("\n## 5. 항목 ↔ 모델 피처 대응 (측정값은 위 §1·§2·§4)")
MAP = {
    "demand": ("brand_tier, listed_month(→ season_v0), [search_index 없음]", "brand_tier"),
    "velocity": ("category_code(소분류 수준), [sold_count_30d 없음]", "category_code"),
    "price": ("log_price_ratio(등록가/정상가) — 시세 r 은 모델에 없음", "log_price_ratio"),
    "residual": ("condition_grade, packaging_state, log1p_holding_days, expiry_class(공선)", "condition_grade"),
    "channel": ("channel(실제 등록 채널) — 항목은 추천 채널 적합도", "channel"),
    "logistics": ("size_class, seller_region, log_list_price", "seller_region"),
}
add_ix = ADD.set_index("variant")
say("    항목       현행 가중치  대응 피처(15 중)                                          ablation·선형(대표 피처)  단변량 C   15 피처 위 ΔC")
for k in ITEMS:
    feats_, rep = MAP[k]
    r1 = next(r for r in rows1 if r["item"] == k)
    say(f"    {k:9s} {W0[k]:.1f}          {feats_:56s} {IMP.loc[rep, 'ablation_linear']:+.3f}                   {r1['uni_C']:.3f}      {add_ix.loc[f'+ item_{k}', 'dC']:+.3f}")

# ---------------------------------------------------------------- 6. 가중치 재배분
say("\n## 6. v0 가중치 재배분 — 항목 6개(10점 단위)로 AFT 적합(P1 train) → 함의 가중치 vs 현행 .2/.2/.2/.2/.1/.1")
X6 = np.column_stack([np.ones(len(tr))] + [tr[f"item_{k}"].to_numpy(float) / 10.0 for k in ITEMS])
a6 = lognormal_aft(X6, tr.time.to_numpy(), tr.event.to_numpy(), ["i"] + ITEMS)
sds = np.array([tr[f"item_{k}"].std() / 10.0 for k in ITEMS])
contrib = -a6.beta[1:] * sds                     # 표준화 효과(양수 = 점수 높을수록 빨리 팔림)
w_imp = np.clip(contrib, 0, None)
w_imp = w_imp / w_imp.sum()
say("    항목       β/10점   z      sd/10   표준화 효과(−β·sd)   함의 가중치   현행")
for i, k in enumerate(ITEMS):
    say(f"    {k:9s} {a6.beta[i + 1]:+.3f}  {a6.beta[i + 1] / a6.se[i + 1]:+5.1f}   {sds[i]:.2f}    {contrib[i]:+.3f}              {w_imp[i]:.2f}        {W0[k]:.1f}")
Xt6 = np.column_stack([np.ones(len(te))] + [te[f"item_{k}"].to_numpy(float) / 10.0 for k in ITEMS])
pred6 = np.exp(Xt6 @ a6.beta)
r6 = evaluate(pred6, a6.sigma, te)
a_tot = lognormal_aft(np.column_stack([np.ones(len(tr)), tr.total.to_numpy(float) / 10.0]), tr.time.to_numpy(), tr.event.to_numpy(), ["i", "total"])
r_tot = evaluate(np.exp(a_tot.beta[0] + a_tot.beta[1] * te.total.to_numpy(float) / 10.0), a_tot.sigma, te)
new_total = sum(w_imp[i] * te[f"item_{k}"].to_numpy(float) for i, k in enumerate(ITEMS))
r_new = c_of(np.exp(-new_total / 10.0), te)   # 점수 높을수록 빨리 팔림 → 순위용 예측 판매기간은 단조 감소 변환
say(f"  v0 총점(현행 가중치) AFT: {fmt(r_tot)} ; 항목 6개 자유 AFT: {fmt(r6)} ; 함의 가중치로 다시 합한 총점의 C {r_new:.3f} (순위만) ; 선형 AFT(15) {R_base['c_index']:.3f}")
say("  → 함의 가중치는 합성 v2 의 승수 구조(채널 .3~1.3 이 가장 크지만 v0 channel 항목은 그걸 못 읽음) 를 반영한 숫자이지 운영 근거가 아니다. "
    "실데이터에서 같은 절차로 다시 구해 D006 §0 가중치의 교체 후보로 쓴다. 항목 점수의 부호가 음(점수 높을수록 느림)인 항목은 0 으로 자른다.")

say(f"\n소요 {time.time() - T0:.0f}초. 그림: fig1_importance_methods.png, fig2_add_one.png, fig3_brand_coef.png ; 표 importance_table.csv, add_one_table.csv")
(OUT / "feature_importance_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
