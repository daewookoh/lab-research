"""D034a — 합성 v2.1 점검 (2026-12-22). 전부 합성 데이터(v2 seed 20261118 · v2.1 seed 20261222, 기준일 2026-11-18 공통).

실행: python research/2026-12-22/synth_v2_1_check.py   (저장소 루트에서, 약 3~5분)
입력: data/synth/v2_1/*.jsonl.gz, data/synth/v2_1_flat.csv.gz, data/synth/v2_1_meta.json.gz, data/synth/params_v2_1.yaml,
      data/synth/v2_flat.csv.gz, data/synth/v2/market_price.jsonl.gz (v2 대조)
출력: research/2026-12-22/synth_v2_1_check.txt, fig1_elapsed_tail.png, fig2_search_index.png, fig3_trend_c.png,
      elapsed_table.csv, search_index_table.csv, trend_join_table.csv, spec_table.csv, paired_ci_table.csv

점검 항목(synth_v2_1.md 의 번호와 같음):
  1. 검증기: product·seller·market_price·transaction 4종 + trend_index(D018 validate_trend_records) 오류 0 인지.
  2. 경과일 꼬리: v2 max 281 → v2.1 max ≤ 270, 270 쌓임 크기, 30일 구간 균등성, 클립 건수.
  3. search_index: v2(uniform) vs v2.1 — 관측월 시즌 상태별 평균, 잠재 rel 과의 상관, 등록월 지수 vs 시즌 승수 상관.
  4. trend_index 테이블: 레코드 수·범위, D027 D 층 join_trend_index(lag 1·2) 커버리지.
  5. P1(cutoff 07-01, H=60) 선형 AFT: 15 / 16 SEASON / 16 + s_trend_index(lag1) / 14 + s_trend_index — C 와 짝 ΔC 클러스터 CI.
     v2.1 에서 v2 의 기준값(선형 15 .731 / 16 .743)이 같은 자리에 있는지도 본다(시드만 다른 재생성 → 분포 안정성).
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.collect.pipeline import validate_trend_records  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import split as S  # noqa: E402
from src.features.season import join_trend_index  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402
from src.reflow.score_v0 import season_state  # noqa: E402
from src.schema import market_price as mp_mod, product as p_mod, seller as s_mod, transaction as t_mod  # noqa: E402
from src.schema.categories import load as load_categories  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a5cc4", "#888888"]
H_MAIN, CUTOFF = 60, "2026-07-01"
STATES = ["in_season", "near_season", "neutral", "off_season"]


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def read_jsonl_gz(p: Path) -> list[dict]:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip() and not l.startswith("#")]


# ---------------------------------------------------------------- 0. 적재
params = yaml.safe_load(open(ROOT / "data/synth/params_v2_1.yaml", encoding="utf-8"))
REF = date.fromisoformat(params["reference_date"])
leaves = {l.code: l for l in load_categories()}
tables = {t: read_jsonl_gz(ROOT / f"data/synth/v2_1/{t}.jsonl.gz") for t in ("product", "seller", "market_price", "transaction", "trend_index")}
with gzip.open(ROOT / "data/synth/v2_1_meta.json.gz", "rt", encoding="utf-8") as f:
    meta = json.load(f)
flat = pd.read_csv(ROOT / "data/synth/v2_1_flat.csv.gz")
flat_v2 = pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")
mp_v2 = read_jsonl_gz(ROOT / "data/synth/v2/market_price.jsonl.gz")
say("# D034a 합성 v2.1 점검 — 2026-12-22 (전부 합성 데이터: v2.1 seed 20261222 vs v2 seed 20261118, 기준일 2026-11-18)")
say(f"v2.1 n: {meta['n']} / 승수 {meta['multipliers_enabled']} / generator_stats {meta['generator_stats']} / params sha256 {meta['params_sha256'][:12]}…")
say(f"v2   n: product {flat_v2.product_id.nunique()} transaction {len(flat_v2)} market_price {len(mp_v2)}")

# ---------------------------------------------------------------- 1. 검증기
say("\n## 1. 검증기(D003·D005 4종 + D018 trend_index)")
prods = {p["product_id"]: p for p in tables["product"]}
errs = {
    "product": p_mod.validate_records(tables["product"], leaves=leaves, today=REF),
    "seller": s_mod.validate_records(tables["seller"], products=prods, leaves=leaves, today=REF),
    "market_price": mp_mod.validate_records(tables["market_price"], products=prods, today=REF),
    "transaction": t_mod.validate_records(tables["transaction"], products=prods, leaves=leaves, today=REF),
}
for k, e in errs.items():
    n_err = sum(len(v) for v in e.values())
    say(f"  {k:14s} 레코드 {len(tables[k]):6d} 오류 레코드 {len(e):4d} 오류 {n_err:4d}" + (f"  예: {next(iter(e.values()))[:2]}" if e else ""))
terr = validate_trend_records(tables["trend_index"])
say(f"  {'trend_index':14s} 레코드 {len(tables['trend_index']):6d} 오류 {len(terr):4d}" + (f"  예: {terr[:2]}" if terr else ""))
assert not terr and all(len(e) == 0 for e in errs.values()), "검증기 오류"

# ---------------------------------------------------------------- 2. 경과일 꼬리
say("\n## 2. 경과일(elapsed_days = 기준일 − 등록일) 꼬리 — 상품 단위")
el21 = pd.Series({k: v["elapsed_days"] for k, v in meta["product_latent"].items()})
with gzip.open(ROOT / "data/synth/v2_meta.json.gz", "rt", encoding="utf-8") as f:
    meta_v2 = json.load(f)
el2 = pd.Series({k: v["elapsed_days"] for k, v in meta_v2["product_latent"].items()})
lo_w, hi_w = params["listing_window_days"]
rows2 = []
for name, e in (("v2", el2), ("v2.1", el21)):
    bins = np.arange(0, 301, 30)
    h, _ = np.histogram(e, bins=bins)
    rows2.append({"version": name, "n": len(e), "min": int(e.min()), "max": int(e.max()), "n_gt_270": int((e > hi_w).sum()),
                  "n_eq_270": int((e == hi_w).sum()), "n_eq_1": int((e == lo_w).sum()), "expected_per_day": len(e) / (hi_w - lo_w + 1),
                  "p_gt_240": float((e > 240).mean()), **{f"bin_{b}_{b + 30}": int(c) for b, c in zip(bins[:-1], h)}})
    say(f"  {name:5s} n {len(e)} min {e.min()} max {e.max()} | >270: {(e > hi_w).sum()} | =270: {(e == hi_w).sum()} (하루 기대 {len(e) / 270:.1f}) | =1: {(e == lo_w).sum()} | "
        f"30일 구간 수: {h.tolist()}")
T2 = pd.DataFrame(rows2); T2.to_csv(OUT / "elapsed_table.csv", index=False)
clipped = meta["generator_stats"].get("elapsed_tail_clipped", 0)
say(f"  v2.1 상한 클립 건수 {clipped} ({clipped / len(el21):.2%}) → 270 쌓임 = 클립분 + 자연 발생. 하한(=1) 쌓임은 v2 와 같은 기존 클립.")
chi_bins = np.arange(0, 271, 30); chi_bins[-1] = 271
h21, _ = np.histogram(el21, bins=chi_bins)
exp = len(el21) * np.diff(chi_bins) / 270.0
chi2 = float(((h21 - exp) ** 2 / exp).sum())
say(f"  v2.1 30일 구간 9개 균등성 χ²(df 8) = {chi2:.1f} (기각 경계 5% 15.5) — 시즌 직전 재등록(pre_season_relisted {meta['generator_stats'].get('pre_season_relisted')})이 균등을 깨는 설계 요소")

fig1, ax = plt.subplots(figsize=(7.5, 3.4), dpi=130)
b = np.arange(240, 284, 1)
ax.hist(el2[el2 >= 240], bins=b, alpha=0.6, color=C[6], label="v2 (seed 20261118)")
ax.hist(el21[el21 >= 240], bins=b, alpha=0.7, color=C[0], label="v2.1 (seed 20261222, tail fix)")
ax.axvline(270.5, color=C[1], ls="--", lw=1, label="design upper bound 270")
ax.set_xlabel("elapsed_days (>= 240 only)"); ax.set_ylabel("products"); ax.set_title("D034a Fig 1 — elapsed_days tail, synthetic v2 vs v2.1", fontsize=9)
ax.legend(fontsize=8); fig1.tight_layout(); fig1.savefig(OUT / "fig1_elapsed_tail.png"); plt.close(fig1)

# ---------------------------------------------------------------- 3. search_index
say("\n## 3. market_price.search_index — v2 uniform(0,100) vs v2.1 소분류 × 관측월 지수")


def si_frame(recs: list[dict], prods_: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for r in recs:
        if r["search_index"] is None:
            continue
        code = prods_[r["product_id"]]["category_code"]
        obs = date.fromisoformat(r["observed_at"])
        rows.append({"product_id": r["product_id"], "category_code": code, "ym": obs.strftime("%Y-%m"),
                     "state": season_state(leaves[code].seasonality, obs.month), "search_index": float(r["search_index"])})
    return pd.DataFrame(rows)


prods_v2 = {p["product_id"]: p for p in read_jsonl_gz(ROOT / "data/synth/v2/product.jsonl.gz")}
si2, si21 = si_frame(mp_v2, prods_v2), si_frame(tables["market_price"], prods)
rows3 = []
for name, d, total in (("v2", si2, len(mp_v2)), ("v2.1", si21, len(tables["market_price"]))):
    g = d.groupby("state").search_index.agg(["count", "mean", "std"]).reindex(STATES)
    rows3.append({"version": name, "n_known": len(d), "known_rate": len(d) / total, "mean": d.search_index.mean(), "sd": d.search_index.std(),
                  **{f"{s}_mean": g.loc[s, "mean"] for s in STATES}, **{f"{s}_n": int(g.loc[s, "count"]) for s in STATES}})
    say(f"  {name:5s} 채움 {len(d)}/{total} ({len(d) / total:.3f}) 평균 {d.search_index.mean():.1f} sd {d.search_index.std():.1f} | 관측월 시즌 상태별 평균: "
        + " / ".join(f"{s} {g.loc[s, 'mean']:.1f} (n {int(g.loc[s, 'count'])})" for s in STATES))
# 잠재 rel 과의 상관(v2.1)
rel = meta["trend_latent"]["rel"]
si21["rel"] = [rel[f"{c}|{ym}"] for c, ym in zip(si21.category_code, si21.ym)]
si21["index_from_rel"] = np.clip(100 * si21.rel / params["v2_1"]["search_index"]["cap_multiple"], 0, 100)
rho = float(np.corrcoef(si21.search_index, si21.index_from_rel)[0, 1])
rel_err = (np.log(si21.search_index.clip(lower=0.1)) - np.log(si21.index_from_rel.clip(lower=0.1)))
say(f"  v2.1 관측 지수 vs 잠재 지수(같은 소분류·달) ρ {rho:.3f}, log 오차 sd {rel_err[si21.index_from_rel < 100].std():.3f} (설계 obs_noise_sigma {params['v2_1']['search_index']['obs_noise_sigma']}), "
    f"100 포화 {float((si21.search_index >= 100).mean()):.3f}")
# 등록월 지수(trend 테이블, lag 0) vs 시즌 승수 — 거래 단위
tr = pd.DataFrame(tables["trend_index"])
tr["ym"] = tr.period.str[:7]
idx_map = {(c, ym): v for c, ym, v in zip(tr.category_code, tr.ym, tr.search_index)}
flat["ym"] = pd.to_datetime(flat.listed_date).dt.strftime("%Y-%m")
flat["trend_lag0"] = [idx_map.get((c, ym), np.nan) for c, ym in zip(flat.category_code, flat.ym)]
rho_mult = float(pd.Series(flat.trend_lag0).corr(np.log(flat.latent_mult_season), method="spearman"))
rho_T = float(pd.Series(flat.trend_lag0).corr(np.log(flat.latent_T_days), method="spearman"))
within = flat.groupby("category_code").apply(lambda d: d.trend_lag0.corr(np.log(d.latent_mult_season), method="spearman")).dropna()
say(f"  등록월 지수(lag 0) vs log 시즌 승수 Spearman {rho_mult:+.3f} (전체), 소분류 안 평균 {within.mean():+.3f} (시즌 품목 {len(within)}개 소분류) ; vs log 잠재 T {rho_T:+.3f}")
say("  (해석: 지수는 시즌 승수와 같은 season_state 에서 나오므로 소분류 안에서는 강한 음의 상관(in_season → 지수 ↑·T ↓), 전체에서는 소분류 기본 수준(base)이 섞여 약해진다 — T 에 새 인과 경로는 없음)")
T3 = pd.DataFrame(rows3); T3.to_csv(OUT / "search_index_table.csv", index=False)

fig2, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=130, sharey=True)
for ax, (name, d) in zip(axes, (("v2 (uniform noise)", si2), ("v2.1 (category x month, season-linked)", si21))):
    data = [d[d.state == s].search_index.to_numpy() for s in STATES]
    ax.boxplot(data, tick_labels=[s.replace("_season", "") for s in STATES], showfliers=False)
    ax.set_title(name, fontsize=9); ax.set_xlabel("season state of observation month")
axes[0].set_ylabel("market_price.search_index")
fig2.suptitle("D034a Fig 2 — market_price.search_index by season state (synthetic)", fontsize=9); fig2.tight_layout(); fig2.savefig(OUT / "fig2_search_index.png"); plt.close(fig2)

# ---------------------------------------------------------------- 4. trend_index 테이블 + D 층 조인
say("\n## 4. trend_index 테이블 + D027 D 층 join_trend_index")
say(f"  레코드 {len(tr)} = 소분류 {tr.category_code.nunique()} × 달 {tr.ym.nunique()} ({tr.ym.min()} ~ {tr.ym.max()}), time_unit {set(tr.time_unit)}, platform {set(tr.source.apply(lambda s: s['platform']))}")
say(f"  search_index 분포: min {tr.search_index.min()} p10 {tr.search_index.quantile(.1):.0f} median {tr.search_index.median():.0f} p90 {tr.search_index.quantile(.9):.0f} max {tr.search_index.max()} ; "
    f"ratio 달별 최대=100 인 달 {int((tr.groupby('ym').ratio.max() == 100).sum())}/{tr.ym.nunique()} ; anchor_ratio 범위 {tr.anchor_ratio.min():.1f}~{tr.anchor_ratio.max():.1f}")
base = pd.Series(meta["trend_latent"]["base_rel"])
say(f"  소분류 기본 배수 base_rel: median {base.median():.2f} min {base.min():.2f} max {base.max():.2f} (설계 lognormal(0.6, 0.4) 클립 [0.1, 1.9])")
# 시즌 품목의 달별 지수 진폭
amp = tr.merge(pd.DataFrame({"category_code": list(leaves), "seasonal": [bool(leaves[c].seasonality) for c in leaves]}), on="category_code")
amp_g = amp.groupby(["seasonal", "category_code"]).search_index.agg(lambda s: s.max() / max(s.min(), 1)).groupby("seasonal").median()
say(f"  달별 지수 max/min 중앙값: 시즌 소분류 {amp_g.get(True, np.nan):.2f} vs 비시즌 {amp_g.get(False, np.nan):.2f} (설계 in 1.6 / off 0.7 → 2.29 × 잡음)")
rows4 = []
flat["listed_date"] = pd.to_datetime(flat.listed_date)
for lag in (1, 2, 3):
    j = join_trend_index(flat, tr.rename(columns={"period": "period"}), lag_months=lag)
    cov = float(j.s_trend_index.notna().mean())
    rows4.append({"lag_months": lag, "coverage": cov, "mean": float(j.s_trend_index.mean()), "sd": float(j.s_trend_index.std())})
    say(f"  lag {lag}: 조인 커버리지 {cov:.3f} / s_trend_index 평균 {j.s_trend_index.mean():.1f} sd {j.s_trend_index.std():.1f}")
pd.DataFrame(rows4).to_csv(OUT / "trend_join_table.csv", index=False)

# ---------------------------------------------------------------- 5. P1 선형 AFT — 지수 피처
say(f"\n## 5. P1(cutoff {CUTOFF}, H={H_MAIN}) 선형 AFT — v2.1 에서 D 층(s_trend_index, lag 1) 추가 효과")
t5 = time.time()
CAUSE = {"sold": 1, "withdrawn": 2, "disposed": 3}
df = flat.drop(columns=["ym", "trend_lag0"]).copy()
df["observed_at"] = pd.to_datetime(df.observed_at)
df["cause"] = df.status.map(CAUSE).fillna(0).astype(int)
df = join_trend_index(df, tr, lag_months=1)
df["s_trend_index"] = df.s_trend_index / 100.0
DL.register_numeric("s_trend_index", lambda d: d.s_trend_index.to_numpy(float), ("s_trend_index",))
SPEC15 = DL.SPEC_D021
SPEC16 = DL.SEASON_SPEC
SPEC14 = SPEC15.drop("listed_month")
SPECS = {
    "15 (D021)": SPEC15,
    "16 SEASON": SPEC16,
    "16 + s_trend_index(lag1)": DL.FeatureSpec(categorical=SPEC16.categorical, numeric={**SPEC16.numeric, "s_trend_index": "s_trend_index"}),
    "14 + s_trend_index(lag1)": DL.FeatureSpec(categorical=SPEC14.categorical, numeric={**SPEC14.numeric, "s_trend_index": "s_trend_index"}),
}
sp = S.time_split(df, CUTOFF, min_followup_days=H_MAIN)
tr_, te = sp.train, sp.test
fv2 = flat_v2.copy(); fv2["listed_date"] = pd.to_datetime(fv2.listed_date); fv2["observed_at"] = pd.to_datetime(fv2.observed_at)
sp_v2 = S.time_split(fv2, CUTOFF, min_followup_days=H_MAIN)
say(f"  train {len(tr_)} / test {len(te)} (test sold {int(te.event.sum())}) ; v2 같은 호출 train {len(sp_v2.train)} / test {len(sp_v2.test)}")
PRED, rows5 = {}, []
for name, spec in SPECS.items():
    t1 = time.time()
    m = DL.fit_linear_aft(tr_, spec)
    p = m.predict_median(te)
    PRED[name] = p
    r = M.duration_eval(p, te.time, te.event, status=te.status)
    beta = {row.name: (row.beta, row.se) for row in m.coef_table().itertuples()}
    bt = beta.get("s_trend_index")
    rows5.append({"spec": name, "n_cols": len(m.enc.names), "c_index": r["c_index"], "within_pct": r["within_pct"], "sigma": m.sigma,
                  "beta_trend": bt[0] if bt else np.nan, "se_trend": bt[1] if bt else np.nan, "sec": time.time() - t1})
    say(f"  {name:28s} 열 {len(m.enc.names):3d} | C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | σ {m.sigma:.3f}"
        + (f" | β(s_trend_index/100) {bt[0]:+.3f}±{bt[1]:.3f}" if bt else "") + f" ({time.time() - t1:.0f}s)")
T5 = pd.DataFrame(rows5); T5.to_csv(OUT / "spec_table.csv", index=False)
say("  v2 기준값(D028, 다른 seed): 선형 15 .731 / 16 .743 — v2.1 값이 같은 자리면 재생성(시드 교체)에 안정")


def dc(t, e, x, y):
    return M.duration_eval(x, t, e)["c_index"] - M.duration_eval(y, t, e)["c_index"]


PAIRS = [("16 SEASON", "15 (D021)"), ("16 + s_trend_index(lag1)", "16 SEASON"), ("14 + s_trend_index(lag1)", "15 (D021)"), ("16 SEASON", "14 + s_trend_index(lag1)")]
ci_rows = []
for a, b in PAIRS:
    d_, lo, hi = S.cluster_bootstrap_ci(dc, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), PRED[a], PRED[b], n_boot=200, seed=0)
    ci_rows.append({"a": a, "b": b, "dC": d_, "lo": lo, "hi": hi})
    say(f"    [{a}] − [{b}] ΔC {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
pd.DataFrame(ci_rows).to_csv(OUT / "paired_ci_table.csv", index=False)
say(f"  (소요 {time.time() - t5:.0f}초)")

fig3, ax = plt.subplots(figsize=(7, 3.2), dpi=130)
x = np.arange(len(T5))
ax.bar(x, T5.c_index, color=[C[6], C[0], C[2], C[3]], width=0.6)
for i, v in enumerate(T5.c_index):
    ax.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8)
ax.axhline(0.731, color=C[6], ls=":", lw=1); ax.axhline(0.743, color=C[0], ls=":", lw=1)
ax.text(len(T5) - 0.5, 0.7315, "v2 linear 15 .731", fontsize=7, ha="right", color=C[6]); ax.text(len(T5) - 0.5, 0.7435, "v2 linear 16 .743", fontsize=7, ha="right", color=C[0])
ax.set_xticks(x); ax.set_xticklabels(T5.spec, fontsize=7); ax.set_ylim(0.70, 0.76); ax.set_ylabel("C-index (P1 test)")
ax.set_title("D034a Fig 3 — linear AFT on synthetic v2.1, P1 test H=60: season state vs trend index (lag 1)", fontsize=9)
fig3.tight_layout(); fig3.savefig(OUT / "fig3_trend_c.png"); plt.close(fig3)

say(f"\n총 소요 {time.time() - T0:.0f}초")
(OUT / "synth_v2_1_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
