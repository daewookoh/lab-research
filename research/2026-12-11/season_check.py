"""D027 — 시즌성 피처 설계 점검 (2026-12-11). 전부 합성 데이터 v2.

실행: python research/2026-12-11/season_check.py   (저장소 루트에서, 약 3~5분)
입력: data/synth/v2_flat.csv.gz, research/2026-11-19/scores_v0_v2.csv.gz (D012 등록 시점 season_v0 — 대조), data/synth/params_v2.yaml
출력: research/2026-12-11/season_check.txt, fig1_month_coverage.png, fig2_add_one.png, fig3_rolling.png, add_one_table.csv, rolling_table.csv, cm_index_table.csv

점검 항목(season_features.md 의 번호와 같음):
  1. 시간 분할에서 등록월의 train/test 겹침 — 현행 DEFAULT_SPEC 의 listed_month 더미가 test 에서 살아 있는가.
  2. A·B 층 피처 분포(월 × 시즌 유형 × 상태, 명절·신학기 창) + 생성기 오라클(season_state, latent_mult_season) 대조.
  3. C 층 train 추정 지수 — 전체 데이터로 적합했을 때 생성기 승수 복원(진단), P1·롤링 train 으로 적합했을 때 test 커버리지.
  4. 선형 AFT(D021) 에 피처를 바꿔 넣은 P1(H=60) 미리보기: ΔC·±20%·ECE60 + 짝 클러스터 CI (D028 본 비교의 사전값).
  5. P2 롤링 4 fold 미리보기.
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
from src.eval.survival import lognormal_event_prob  # noqa: E402
from src.features import season as F  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cc4"]
CAUSE = {"sold": 1, "withdrawn": 2, "disposed": 3}
H_MAIN = 60
CUTOFF = "2026-07-01"
ROLL = S.monthly_cutoffs("2026-05-01", "2026-08-01")


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


# ---------------------------------------------------------------- 0. 적재 + 피처
flat = pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")
sc = pd.read_csv(ROOT / "research/2026-11-19/scores_v0_v2.csv.gz")
sc = sc[sc.eval_mode == "as_of_listing"][["transaction_id", "season_v0"]]
df = flat.merge(sc, on="transaction_id", how="inner")
df["listed_date"] = pd.to_datetime(df.listed_date)
df["observed_at"] = pd.to_datetime(df.observed_at)
df["cause"] = df.status.map(CAUSE).fillna(0).astype(int)
df = F.add_season_features(df)
PARAMS = yaml.safe_load((ROOT / "data/synth/params_v2.yaml").read_text(encoding="utf-8"))
MULT_SEASON = PARAMS["multipliers"]["season"]
say("# D027 시즌성 피처 설계 점검 — 2026-12-11 (전부 합성 데이터 v2 seed 20261118 + D012 등록 시점 season_v0 대조)")
say(f"거래 {len(df)} / 등록일 {df.listed_date.min().date()} ~ {df.listed_date.max().date()} ({(df.listed_date.max() - df.listed_date.min()).days} 일, "
    f"{df.s_month.nunique()} 개 달) / 관측 기준일 {df.observed_at.max().date()}")
assert not (set(F.FEATURE_COLUMNS) & set(S.forbidden_columns(df.columns))), "시즌 피처 열이 금지 목록에 걸림"

# 수치 피처 등록(누출 검사 포함)
# (12-14 D028 부터 "s_months_to_season" 은 duration_linear 에 기본 등록 — 같은 값을 읽으므로 재등록하지 않는다)
if "s_months_to_season" not in DL.NUMERIC_TRANSFORMS:
    DL.register_numeric("s_months_to_season", lambda d: d.s_months_to_season.to_numpy(float), ("s_months_to_season",))
DL.register_numeric("s_month_sin", lambda d: d.s_month_sin.to_numpy(float), ("s_month_sin",))
DL.register_numeric("s_month_cos", lambda d: d.s_month_cos.to_numpy(float), ("s_month_cos",))
DL.register_numeric("s_days_to_chuseok", lambda d: d.s_days_to_chuseok.to_numpy(float) / 100.0, ("s_days_to_chuseok",))
DL.register_numeric("s_cm_index", lambda d: d.s_cm_index.to_numpy(float), ("s_cm_index",))

# ---------------------------------------------------------------- 1. 등록월 겹침
say("\n## 1. 시간 분할에서 등록월 겹침 — 현행 listed_month 더미(DEFAULT_SPEC)가 test 에서 쓰이는가")
sp1 = S.time_split(df, CUTOFF, min_followup_days=H_MAIN)
tr, te = sp1.train, sp1.test
tr_months, te_months = sorted(tr.s_month.unique()), sorted(te.s_month.unique())
seen = te.s_month.isin(tr_months).mean()
say(f"P1 (cutoff {CUTOFF}, H={H_MAIN}): train {len(tr)} 등록월 {tr_months} / test {len(te)} 등록월 {te_months} / "
    f"test 행 중 train 에 있는 달 {seen:.3f}")
cov_rows = []
for c in ROLL:
    s = S.time_split(df, c, min_followup_days=H_MAIN)
    cov_rows.append({"cutoff": str(c.date()), "train_months": ",".join(sorted(s.train.s_month.unique())), "test_months": ",".join(sorted(s.test.s_month.unique())),
                     "test_seen_month_share": float(s.test.s_month.isin(s.train.s_month.unique()).mean())})
COV = pd.DataFrame(cov_rows)
say("롤링 P2 (H=60):")
for r in COV.itertuples():
    say(f"  cutoff {r.cutoff}: train 달 [{r.train_months}] → test 달 [{r.test_months}] ; test 행 중 train 에 있는 달 {r.test_seen_month_share:.3f}")
say("→ 등록일 범위가 1년 미만이고 시간 분할은 미래 달을 test 로 두므로, 달 더미(listed_month·s_month)와 train 추정 (소분류, 달) 지수는 test 에서 전부 기준 수준(0) 이다.")
say("  D021·D022·D023 의 '15 피처' 중 listed_month 는 test 예측에 기여한 적이 없다(train 적합에만 쓰임) → 아래 §4 에서 빼고 비교.")

# ---------------------------------------------------------------- 2. A·B 층 분포 + 오라클 대조
say("\n## 2. A·B 층 피처 분포 + 생성기 오라클 대조 (전체 11,980)")
say(f"s_season_state == 생성기 season_state 일치율 {(df.s_season_state == df.season_state).mean():.3f} ; == D012 season_v0 일치율 {(df.s_season_state == df.season_v0).mean():.3f} "
    "(셋 다 score_v0.season_state 를 재사용 — 합성에선 동어반복, 실데이터에선 '가정 표' 가 된다)")
say("시즌 유형(signature) × 소분류 수 × 거래 수:")
sig = df.groupby("s_season_signature").agg(n_leaf=("category_code", "nunique"), n=("transaction_id", "size")).sort_values("n", ascending=False)
for k, r in sig.iterrows():
    say(f"  {k:28s} 소분류 {int(r.n_leaf):2d} 거래 {int(r.n):5d}")
ct = pd.crosstab(df.s_month, df.s_season_state)
say("등록월 × s_season_state (행 비율):")
for m, r in (ct.div(ct.sum(axis=1), axis=0)).iterrows():
    say(f"  {m}: " + " ".join(f"{c} {r[c]:.2f}" for c in ct.columns) + f"  (n {int(ct.loc[m].sum())})")
say("s_months_to_season 분포(시즌 있는 소분류만): " + ", ".join(f"{k}:{v}" for k, v in df[df.s_season_signature != 'none'].s_months_to_season.value_counts().sort_index().items()))
say(f"s_holiday_window: {df.s_holiday_window.value_counts().to_dict()} ; s_school_window yes {df.s_school_window.eq('yes').mean():.3f} ; s_year_end yes {df.s_year_end.eq('yes').sum()} "
    "(등록일이 2~11월이라 pre_seollal·12월 거의 없음 — 실데이터 1년치 전엔 평가 불가)")
say(f"s_days_to_chuseok 범위 {df.s_days_to_chuseok.min()}~{df.s_days_to_chuseok.max()} ; s_days_to_seollal 범위 {df.s_days_to_seollal.min()}~{df.s_days_to_seollal.max()}")
say("생성기 승수 대조 — s_season_state 별 latent_mult_season 중앙값(params_v2 season 승수와 같아야 함):")
for st, g in df.groupby("s_season_state"):
    say(f"  {st:12s} n {len(g):5d} latent_mult_season 중앙값 {g.latent_mult_season.median():.2f} (params {MULT_SEASON[st]:.2f}) ; latent T 중앙값 {g.latent_T_days.median():.1f}일")
say("s_months_to_season 별 latent_mult_season 평균(시즌 있는 소분류): " + ", ".join(
    f"{k}:{v:.2f}" for k, v in df[df.s_season_signature != 'none'].groupby("s_months_to_season").latent_mult_season.mean().items()))
say("명절·신학기 창은 생성기에 없음 → 합성에서 독립 효과 0 이 정답 (latent_mult_season 평균: " + ", ".join(
    f"{k} {v:.3f}" for k, v in df.groupby("s_holiday_window").latent_mult_season.mean().items()) + ")")

fig1, axes = plt.subplots(1, 2, figsize=(10, 3.8), dpi=130)
ax = axes[0]
share = ct.div(ct.sum(axis=1), axis=0)[["in_season", "near_season", "off_season", "neutral"]]
bottom = np.zeros(len(share))
for i, c in enumerate(share.columns):
    ax.bar(share.index, share[c], bottom=bottom, color=C[i], label=c)
    bottom += share[c].to_numpy()
ax.set_xlabel("listed month"); ax.set_ylabel("share"); ax.set_title("s_season_state by listed month (synthetic v2)", fontsize=9); ax.legend(fontsize=7)
ax = axes[1]
for i, r in enumerate(COV.itertuples()):
    trm = [int(x) for x in r.train_months.split(",")]; tem = [int(x) for x in r.test_months.split(",")]
    ax.scatter(trm, [i] * len(trm), color=C[0], s=30, label="train months" if i == 0 else None)
    ax.scatter(tem, [i] * len(tem), color=C[1], s=30, marker="s", label="test months" if i == 0 else None)
ax.set_yticks(range(len(COV))); ax.set_yticklabels(COV.cutoff); ax.set_xlabel("listed month"); ax.set_title("rolling folds: month coverage (no overlap)", fontsize=9); ax.legend(fontsize=7)
fig1.tight_layout(); fig1.savefig(OUT / "fig1_month_coverage.png"); plt.close(fig1)

# ---------------------------------------------------------------- 3. C 층 train 추정 지수
say("\n## 3. C 층 CategoryMonthIndex — 전체 데이터 적합(진단, 평가 아님) 의 승수 복원 + 분할 train 적합의 test 커버리지")
full = df.copy()
full["time"], full["event"] = full.duration_days.astype(float).clip(lower=0.5), (full.status == "sold").astype(int)
rows = []
for key in ("s_season_signature", "category_code"):
    idx = F.CategoryMonthIndex(horizon=H_MAIN, key=key).fit(full)
    tab = pd.DataFrame([{"key": k, "month": m, "index": v, "n": idx.n[(k, m)]} for (k, m), v in idx.table.items()])
    truth = full.groupby([key, "s_month"]).apply(lambda g: float(np.log(g.latent_mult_season).mean()), include_groups=False)
    truth_base = full.groupby(key).apply(lambda g: float(np.log(g.latent_mult_season).mean()), include_groups=False)
    tab["truth"] = [-(truth[(k, m)] - truth_base[k]) for k, m in zip(tab.key, tab.month)]    # 승수는 T 배수 → 빠름 = 음의 log 승수
    rho = stats.spearmanr(tab["index"], tab["truth"]).statistic
    pr = stats.pearsonr(tab["index"], tab["truth"]).statistic
    slope = np.polyfit(tab["truth"], tab["index"], 1)[0]
    say(f"  key={key:20s} 칸 {len(tab):3d} (n≥{idx.min_n}) ; 지수 vs −(평균 log 승수 − 키 평균) Spearman {rho:.3f} / Pearson {pr:.3f} / 기울기 {slope:.2f} ; "
        f"지수 범위 {tab['index'].min():+.3f}~{tab['index'].max():+.3f}")
    tab["key_col"] = key
    rows.append(tab)
    if key == "s_season_signature":
        top = tab.reindex(tab["index"].abs().sort_values(ascending=False).index).head(6)
        for r in top.itertuples():
            say(f"    {r.key:28s} {r.month} n {r.n:4d} index {r.index:+.3f} truth {r.truth:+.3f}")
CM = pd.concat(rows); CM.to_csv(OUT / "cm_index_table.csv", index=False)
say("  (60일 판매율 로그비는 log T 승수의 선형 함수가 아니라 Spearman 으로만 본다; 전체 적합은 train/test 가 섞여 있어 성능 평가에 쓰지 않음)")
idx_p1 = F.CategoryMonthIndex(horizon=H_MAIN).fit(tr)
say(f"  P1 train 적합: 칸 {len(idx_p1.table)} ; train 커버리지 {idx_p1.coverage(tr):.3f} / **test 커버리지 {idx_p1.coverage(te):.3f}** (§1 과 같은 이유)")
for c in ROLL:
    s = S.time_split(df, c, min_followup_days=H_MAIN)
    ix = F.CategoryMonthIndex(horizon=H_MAIN).fit(s.train)
    say(f"  롤링 cutoff {c.date()}: 칸 {len(ix.table):2d} test 커버리지 {ix.coverage(s.test):.3f}")
say("→ C 층은 등록 이력이 12개월 이상 쌓인 뒤에야(같은 달을 전년도에 본 뒤) test 에 값이 생긴다. 합성 v2 로는 평가 불가 — 실데이터 또는 v2.1(2년치) 필요.")

# ---------------------------------------------------------------- 4. 선형 AFT 미리보기 (P1)
say(f"\n## 4. 선형 AFT P1(cutoff {CUTOFF}, H={H_MAIN}) — 시즌 피처 교체 미리보기 (D028 본 비교의 사전값; GBM 은 D028)")
SPEC15 = DL.DEFAULT_SPEC
SPEC14 = SPEC15.drop("listed_month")


def spec_with(base: DL.FeatureSpec, *nums: str, cats: tuple[str, ...] = ()) -> DL.FeatureSpec:
    return DL.FeatureSpec(categorical=base.categorical + cats, numeric={**base.numeric, **{n: n for n in nums}})


VARIANTS: dict[str, DL.FeatureSpec] = {
    "base 15 (listed_month 포함, D021)": SPEC15,
    "14 (listed_month 제외)": SPEC14,
    "14 + s_month(달 더미, =15)": spec_with(SPEC14, cats=("s_month",)),
    "14 + s_quarter": spec_with(SPEC14, cats=("s_quarter",)),
    "14 + s_month_sin/cos": spec_with(SPEC14, "s_month_sin", "s_month_cos"),
    "14 + s_season_state (B)": spec_with(SPEC14, cats=("s_season_state",)),
    "14 + s_months_to_season (B 수치)": spec_with(SPEC14, "s_months_to_season"),
    "14 + s_season_state + s_months_to_season": spec_with(SPEC14, "s_months_to_season", cats=("s_season_state",)),
    "14 + 명절·신학기 창 (A)": spec_with(SPEC14, "s_days_to_chuseok", cats=("s_holiday_window", "s_school_window")),
    "14 + A + B 전부": spec_with(SPEC14, "s_days_to_chuseok", "s_months_to_season", cats=("s_holiday_window", "s_school_window", "s_season_state")),
    "14 + s_season_state + s_cm_index (B + C)": spec_with(SPEC14, "s_cm_index", cats=("s_season_state",)),
    "15 + s_season_state (D023 미리보기 재현)": spec_with(SPEC15, cats=("s_season_state",)),
}


def evaluate(pred: np.ndarray, sigma: float, test: pd.DataFrame) -> dict:
    r = M.duration_eval(pred, test.time, test.event, status=test.status)
    c60 = M.cif_calibration(lognormal_event_prob(pred, sigma, H_MAIN), test.time.to_numpy(), test.cause.to_numpy(), H_MAIN)
    r["ece60_net"], r["ece60"], r["sigma"] = c60["ece_net"], c60["ece"], sigma
    return r


tr = tr.copy(); te = te.copy()
tr["s_cm_index"] = idx_p1.transform(tr); te["s_cm_index"] = idx_p1.transform(te)
models: dict[str, DL.LinearAFT] = {}
res = []
for name, spec in VARIANTS.items():
    t1 = time.time()
    m = DL.fit_linear_aft(tr, spec)
    models[name] = m
    r = evaluate(m.predict_median(te), m.sigma, te)
    res.append({"variant": name, "n_cols": len(m.enc.names), "c_index": r["c_index"], "within_pct": r["within_pct"], "ece60_net": r["ece60_net"],
                "ece60_cif": r["ece60"], "sigma": m.sigma, "loglik": m.fit.loglik, "sec": time.time() - t1})
    say(f"  {name:44s} 열 {len(m.enc.names):3d} | C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | ECE60 순 {r['ece60_net']:.3f} / CIF {r['ece60']:.3f} | "
        f"σ {m.sigma:.3f} | loglik {m.fit.loglik:.1f} ({time.time() - t1:.0f}s)")
ADD = pd.DataFrame(res)
ADD["dC_vs_15"] = ADD.c_index - ADD.c_index.iloc[0]
ADD["dC_vs_14"] = ADD.c_index - ADD.c_index.iloc[1]
ADD.to_csv(OUT / "add_one_table.csv", index=False)

# 계수: s_season_state (B) 와 생성기 승수
mB = models["14 + s_season_state (B)"]
ct_ = mB.coef_table()
ref = mB.enc.ref["s_season_state"]
say(f"  s_season_state 계수(기준 {ref}; 생성기 log 승수 = log(mult/mult_ref)); 공선으로 제외된 열 {mB.enc.aliased}:")
for lv in mB.enc.levels["s_season_state"]:
    hit = ct_[ct_.name == f"s_season_state={lv}"]
    if hit.empty:
        say(f"    {lv:12s} (제외 — neutral ⇔ 시즌 없는 소분류 = 소분류 더미의 선형결합)")
        continue
    row = hit.iloc[0]
    say(f"    {lv:12s} β {row.beta:+.3f} (SE {row.se:.3f})  생성기 {np.log(MULT_SEASON[lv] / MULT_SEASON[ref]):+.3f}")
mM = models["14 + s_months_to_season (B 수치)"]
row = mM.coef_table(); row = row[row.name == "s_months_to_season"].iloc[0]
say(f"  s_months_to_season β(표준화) {row.beta:+.3f} (SE {row.se:.3f}) — 양수 = 제철이 멀수록 느림")
mA = models["14 + 명절·신학기 창 (A)"]
ct_ = mA.coef_table()
say("  A 층 계수(생성기에 없는 효과 — 0 근처가 정답): " + " ; ".join(
    f"{r.name} {r.beta:+.3f}±{r.se:.3f}" for r in ct_[ct_.name.str.startswith("s_")].itertuples()))

say("  ΔC 짝 클러스터 부트스트랩 95% CI (200회, 판매자 클러스터):")
PAIRS = [("14 (listed_month 제외)", "base 15 (listed_month 포함, D021)"), ("14 + s_season_state (B)", "14 (listed_month 제외)"),
         ("14 + s_months_to_season (B 수치)", "14 (listed_month 제외)"), ("14 + 명절·신학기 창 (A)", "14 (listed_month 제외)"),
         ("14 + A + B 전부", "14 + s_season_state (B)"), ("14 + s_season_state (B)", "base 15 (listed_month 포함, D021)")]
ci_rows = []
for a, b in PAIRS:
    pa, pb = models[a].predict_median(te), models[b].predict_median(te)
    d_, lo, hi = S.cluster_bootstrap_ci(lambda t, e, x, y: M.duration_eval(x, t, e)["c_index"] - M.duration_eval(y, t, e)["c_index"],
                                        te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), pa, pb, n_boot=200, seed=0)
    ci_rows.append({"a": a, "b": b, "dC": d_, "lo": lo, "hi": hi})
    say(f"    [{a}] − [{b}] ΔC {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
pd.DataFrame(ci_rows).to_csv(OUT / "paired_ci_table.csv", index=False)

fig2, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
ax.barh(ADD.variant[::-1], ADD.dC_vs_14[::-1], color=[C[2] if v > 0 else C[1] for v in ADD.dC_vs_14[::-1]])
ax.axvline(0, color="#999", lw=0.8)
ax.set_xlabel("ΔC vs 14 features (listed_month dropped), P1 test H=60")
ax.set_title("D027 Fig 2 — season feature variants in linear AFT (synthetic v2, preview for D028)", fontsize=9)
ax.tick_params(axis="y", labelsize=7)
fig2.tight_layout(); fig2.savefig(OUT / "fig2_add_one.png"); plt.close(fig2)

# ---------------------------------------------------------------- 5. 롤링
say("\n## 5. P2 롤링 4 fold (H=60) 미리보기 — C")
ROLL_V = ["base 15 (listed_month 포함, D021)", "14 (listed_month 제외)", "14 + s_season_state (B)", "14 + s_months_to_season (B 수치)", "14 + A + B 전부"]
rr = []
for c in ROLL:
    s = S.time_split(df, c, min_followup_days=H_MAIN)
    row = {"cutoff": str(c.date()), "n_train": len(s.train), "n_test": len(s.test)}
    for name in ROLL_V:
        m = DL.fit_linear_aft(s.train, VARIANTS[name])
        row[name] = M.duration_eval(m.predict_median(s.test), s.test.time, s.test.event)["c_index"]
    rr.append(row)
    say(f"  cutoff {row['cutoff']} (train {row['n_train']} / test {row['n_test']}): " + " | ".join(f"{n.split(' (')[0]} {row[n]:.3f}" for n in ROLL_V))
RR = pd.DataFrame(rr); RR.to_csv(OUT / "rolling_table.csv", index=False)
say("  평균: " + " | ".join(f"{n.split(' (')[0]} {RR[n].mean():.3f}" for n in ROLL_V))
say("  B(s_season_state) > 15: " + f"{int((RR['14 + s_season_state (B)'] > RR['base 15 (listed_month 포함, D021)']).sum())}/4 ; "
    f"B > 14: {int((RR['14 + s_season_state (B)'] > RR['14 (listed_month 제외)']).sum())}/4 ; A+B > B: {int((RR['14 + A + B 전부'] > RR['14 + s_season_state (B)']).sum())}/4")

fig3, ax = plt.subplots(figsize=(7, 3.8), dpi=130)
for i, name in enumerate(ROLL_V):
    ax.plot(RR.cutoff, RR[name], marker="o", color=C[i], label=name.split(" (")[0], lw=1.2)
ax.set_xlabel("rolling cutoff (H=60)"); ax.set_ylabel("C-index"); ax.legend(fontsize=7); ax.set_title("D027 Fig 3 — rolling folds, linear AFT variants (synthetic v2)", fontsize=9)
fig3.tight_layout(); fig3.savefig(OUT / "fig3_rolling.png"); plt.close(fig3)

say(f"\n소요 {time.time() - T0:.0f}초. 그림: fig1_month_coverage.png, fig2_add_one.png, fig3_rolling.png ; 표: add_one_table.csv, paired_ci_table.csv, rolling_table.csv, cm_index_table.csv")
(OUT / "season_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
