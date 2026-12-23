"""D034b — 합성 v2.1b 점검 (2026-12-23). 전부 합성 데이터(v2.1 seed 20261222 → v2.1b 같은 seed, 기준일 2026-11-18 공통).

실행: python research/2026-12-23/synth_v2_1b_check.py   (저장소 루트에서, 약 3~4분)
입력: data/synth/params_v2_1.yaml, params_v2_1b.yaml, data/synth/v2_1b/*.jsonl.gz, v2_1b_flat.csv.gz, v2_1b_meta.json.gz,
      data/synth/v2_1/transaction.jsonl.gz, v2_1_flat.csv.gz, v2_1_meta.json.gz (대조)
출력: research/2026-12-23/synth_v2_1b_check.txt, fig1_seller_withdraw.png, fig2_withdraw_c.png, fig3_season_listing.png,
      status_table.csv, seller_withdraw_table.csv, withdraw_model_table.csv, season_table.csv, paired_ci_table.csv

점검 항목(synth_v2_1b.md 의 번호와 같음):
  1. 검증기 4종 + trend 오류 0 ; params_v2_1.yaml 로 다시 생성한 결과가 커밋된 v2.1 과 바이트 단위 동일(코드 변경이 v2.1 을 안 건드림).
  2. 철회 랜덤효과: v2.1 params + withdraw_seller 만 켠 "v2.1+W" 를 메모리에서 생성 → 상품 단계까지 v2.1 과 동일(거래는 분기 의존 난수 소비로 재추첨),
     상태 비율 변화, 판매자별 철회율의 과분산(이항 기대 대비), 판매자 v 와 철회율의 상관, v 삼분위별 철회율.
  3. P1(cutoff 07-01, H=60) 예측 점검 — 판매자 과거 철회율(as-of train, LOO 수축) 피처:
     (a) 판매 T 모델(선형 AFT 16 SEASON ± 피처) ΔC ≈ 0 이어야 함(v 는 T 와 독립 설계),
     (b) 철회 시각 모델(event=withdrawn, 원인별 AFT 16 ± 피처 / + 오라클 v) ΔC > 0 — v2.1(효과 없음) 대조군은 ≈ 0.
  4. 시즌 등록 편향 강화: 등록월 시즌 상태 분포 v2.1 vs v2.1b, test 창의 상태 분포, 16 − 15 ΔC, in/near 계수 vs 생성기.
  5. 기준값 연속성: v2.1b P1 선형 AFT 15 / 16 C 와 v2.1·v2 값 나란히.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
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
from src.data.synth import flatten, generate  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import split as S  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402
from src.schema import market_price as mp_mod, product as p_mod, seller as s_mod, transaction as t_mod  # noqa: E402
from src.schema.categories import load as load_categories  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a5cc4", "#888888"]
H_MAIN, CUTOFF = 60, "2026-07-01"
STATES = ["in_season", "near_season", "neutral", "off_season"]
STATUS = ["sold", "withdrawn", "partially_sold", "listed", "disposed"]
SHRINK_A = 10.0   # 판매자 철회율 수축 강도(가상 표본 수)


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def read_jsonl_gz(p: Path) -> list[dict]:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip() and not l.startswith("#")]


def digest(recs) -> str:
    return hashlib.sha256(json.dumps(recs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- 0. 적재
p21 = yaml.safe_load(open(ROOT / "data/synth/params_v2_1.yaml", encoding="utf-8"))
p21b = yaml.safe_load(open(ROOT / "data/synth/params_v2_1b.yaml", encoding="utf-8"))
REF = date.fromisoformat(p21b["reference_date"])
leaves = {l.code: l for l in load_categories()}
tables = {t: read_jsonl_gz(ROOT / f"data/synth/v2_1b/{t}.jsonl.gz") for t in ("product", "seller", "market_price", "transaction", "trend_index")}
with gzip.open(ROOT / "data/synth/v2_1b_meta.json.gz", "rt", encoding="utf-8") as f:
    meta = json.load(f)
with gzip.open(ROOT / "data/synth/v2_1_meta.json.gz", "rt", encoding="utf-8") as f:
    meta21 = json.load(f)
flat = pd.read_csv(ROOT / "data/synth/v2_1b_flat.csv.gz")
flat21 = pd.read_csv(ROOT / "data/synth/v2_1_flat.csv.gz")
tx21 = read_jsonl_gz(ROOT / "data/synth/v2_1/transaction.jsonl.gz")
WS, LB = p21b["v2_1"]["withdraw_seller"], p21b["v2_1"]["listing_season_bias"]
say("# D034b 합성 v2.1b 점검 — 2026-12-23 (전부 합성 데이터: v2.1b = v2.1 + 판매자 철회 랜덤효과 + 시즌 등록 편향 강화, seed 20261222 공통, 기준일 2026-11-18)")
say(f"v2.1b n: {meta['n']} / 승수 {meta['multipliers_enabled']} / generator_stats {meta['generator_stats']} / params sha256 {meta['params_sha256'][:12]}…")
say(f"v2.1  n: product {flat21.product_id.nunique()} transaction {len(flat21)} / stats {meta21['generator_stats']}")
say(f"설정: withdraw_seller σ {WS['sigma']} ρ(u) {WS['corr_with_u']} ; listing_season_bias near {LB['near_season']} + in {LB['in_season']} (v2.1: near {p21['v2']['pre_season_listing_prob']})")

# ---------------------------------------------------------------- 1. 검증기 + v2.1 불변
say("\n## 1. 검증기(D003·D005 4종 + D018 trend_index) + v2.1 불변")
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
say(f"  {'trend_index':14s} 레코드 {len(tables['trend_index']):6d} 오류 {len(terr):4d}")
assert not terr and all(len(e) == 0 for e in errs.values()), "검증기 오류"
t1 = time.time()
t_re, m_re = generate(p21, n_products=10000)
same = digest(t_re["transaction"]) == digest(tx21)
say(f"  params_v2_1.yaml 재생성(10,000건) transaction 해시 {digest(t_re['transaction'])} vs 커밋 {digest(tx21)} → {'동일' if same else '다름!'} ({time.time() - t1:.0f}s) ; "
    f"meta 에 v_withdraw 없음 {all('v_withdraw' not in v for v in m_re['seller_latent'].values())}")
assert same

# ---------------------------------------------------------------- 2. 철회 랜덤효과 — 짝 비교(v2.1 vs v2.1+W)
say("\n## 2. 판매자 철회 랜덤효과 v — v2.1 vs v2.1+W(withdraw_seller 만 켬, 같은 seed: 상품 단계 동일·거래 재추첨)")
pW = copy.deepcopy(p21)
pW["v2_1"]["withdraw_seller"] = dict(WS)
tW, mW = generate(pW, n_products=10000)
latW, lat21 = mW["transaction_latent"], meta21["transaction_latent"]
same_T = all(latW[k]["T_latent_days"] == lat21[k]["T_latent_days"] and latW[k]["channel"] == lat21[k]["channel"] for k in lat21)
same_P = digest(tW["product"]) == digest(t_re["product"])
common = [k for k in lat21 if k in latW]
first_diff = next((k for k in lat21 if k not in latW or latW[k]["T_latent_days"] != lat21[k]["T_latent_days"]), None)
say(f"  v2.1+W: 상품 테이블(판매자·상품·시세 전 단계) 동일 {same_P} / 거래 {len(tW['transaction'])} 건(v2.1 {len(tx21)}) — 잠재 T·채널까지 전부 동일 {same_T}: "
    f"첫 불일치 {first_diff} 이후 재추첨됨 (W 가 바꾸는 결과 분기(sold / 절단)마다 난수 소비가 달라 거래 스트림이 갈림 → 거래 단위 짝 비교는 안 됨, 상품 단위까지만 짝)")
say(f"  공통 ID {len(common)} 건 중 잠재 T 같은 비율 {np.mean([latW[k]['T_latent_days'] == lat21[k]['T_latent_days'] for k in common]):.3f}")
assert same_P
vs = pd.Series({sid: d["v_withdraw"] for sid, d in mW["seller_latent"].items()})
us = pd.Series({sid: d["u"] for sid, d in mW["seller_latent"].items()})
say(f"  v: n {len(vs)} mean {vs.mean():+.3f} (설계 −σ²/2 = {-0.5 * WS['sigma'] ** 2:+.3f}) sd {vs.std():.3f} (설계 {WS['sigma']}) E[exp v] {np.exp(vs).mean():.3f} ; corr(u, v) {us.corr(vs):+.3f} (설계 {WS['corr_with_u']})")
fW, f21 = flatten(tW, mW), flat21.copy()
rows_s = []
for name, d in (("v2.1", f21), ("v2.1+W", fW), ("v2.1b", flat)):
    sh = d.status.value_counts(normalize=True).reindex(STATUS).fillna(0)
    rows_s.append({"version": name, "n": len(d), **{s: float(sh[s]) for s in STATUS}, "censored": float(d.censored.mean())})
    say(f"  {name:7s} n {len(d):5d} 상태 " + " / ".join(f"{s} {sh[s]:.3f}" for s in STATUS) + f" ; censored {d.censored.mean():.3f}")
pd.DataFrame(rows_s).to_csv(OUT / "status_table.csv", index=False)
say("  (v2.1+W 의 withdrawn 증가는 E[exp v]=1 이어도 생기는 Jensen 효과: P(W<T) 가 W 의 스케일에 오목해 판매자 간 분산이 커지면 평균 철회율이 오른다)")


def seller_overdispersion(d: pd.DataFrame, min_n: int = 10) -> dict:
    """판매자별 철회율(withdrawn / 거래)의 관측 분산 vs 같은 n 의 이항 기대 분산 — 비율 > 1 이면 과분산."""
    g = d.assign(w=(d.status == "withdrawn").astype(float)).groupby("seller_id").w.agg(["mean", "count"])
    g = g[g["count"] >= min_n]
    p0 = float((d.status == "withdrawn").mean())
    exp_var = float((p0 * (1 - p0) / g["count"]).mean())
    obs_var = float(g["mean"].var())
    return {"n_sellers": int(len(g)), "p0": p0, "obs_var": obs_var, "binom_var": exp_var, "ratio": obs_var / exp_var,
            "sd_between": float(np.sqrt(max(obs_var - exp_var, 0.0)))}


rows_o = []
for name, d in (("v2.1", f21), ("v2.1+W", fW), ("v2.1b", flat)):
    o = seller_overdispersion(d)
    rows_o.append({"version": name, **o})
    say(f"  {name:7s} 판매자(거래 ≥10) {o['n_sellers']} 명: 철회율 관측 분산 {o['obs_var']:.5f} / 이항 기대 {o['binom_var']:.5f} = {o['ratio']:.2f} 배 ; 판매자 간 sd(추정) {o['sd_between']:.3f}")
# v 와 판매자 철회율 상관(v2.1+W)
gW = fW.assign(w=(fW.status == "withdrawn").astype(float)).groupby("seller_id").w.agg(["mean", "count"])
gW["v"] = vs.reindex(gW.index)
gW10 = gW[gW["count"] >= 10]
rho_v = float(gW10["v"].corr(gW10["mean"], method="spearman"))
gW10 = gW10.assign(tert=pd.qcut(gW10.v, 3, labels=["v 하위(철회 잦음)", "v 중위", "v 상위(철회 드묾)"]))
tert = gW10.groupby("tert", observed=True).apply(lambda x: np.average(x["mean"], weights=x["count"]))
say(f"  v2.1+W 판매자(거래 ≥10) v vs 철회율 Spearman {rho_v:+.3f} ; v 삼분위별 철회율(거래 가중) " + " / ".join(f"{k} {v:.3f}" for k, v in tert.items()))
# 같은 판매자 집합에서 v2.1 의 대조(정답 v 는 v2.1 에 영향 없음 → 상관 0 근처)
g21 = f21.assign(w=(f21.status == "withdrawn").astype(float)).groupby("seller_id").w.agg(["mean", "count"])
g21["v"] = vs.reindex(g21.index)
g21 = g21[g21["count"] >= 10]
say(f"  대조 v2.1(v 미적용) 같은 v 와 철회율 Spearman {float(g21['v'].corr(g21['mean'], method='spearman')):+.3f}")
pd.DataFrame(rows_o).merge(pd.DataFrame({"version": ["v2.1+W", "v2.1"], "rho_v_withdraw_rate": [rho_v, float(g21['v'].corr(g21['mean'], method='spearman'))]}),
                           on="version", how="left").to_csv(OUT / "seller_withdraw_table.csv", index=False)

fig1, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=130)
for ax, (name, g) in zip(axes, (("v2.1 (no seller effect)", g21), ("v2.1+W (seller effect on W)", gW10))):
    ax.scatter(g.v, g["mean"], s=np.clip(g["count"], 5, 80) / 2, alpha=0.5, color=C[0] if "W" in name else C[6])
    ax.set_xlabel("seller latent v (withdrawal effect)"); ax.set_title(name, fontsize=9)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("seller withdrawn share (>= 10 listings)")
fig1.suptitle("D034b Fig 1 — seller withdrawal random effect (synthetic, same seed)", fontsize=9); fig1.tight_layout(); fig1.savefig(OUT / "fig1_seller_withdraw.png"); plt.close(fig1)

# ---------------------------------------------------------------- 3. P1 예측 점검 — 판매자 과거 철회율 피처
say(f"\n## 3. P1(cutoff {CUTOFF}, H={H_MAIN}) — 판매자 과거 철회율(as-of train, LOO 수축 a={SHRINK_A:.0f}) 피처가 (a) 판매 T 모델 (b) 철회 시각 모델에 주는 ΔC")
t3 = time.time()


def prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["listed_date"] = pd.to_datetime(d.listed_date)
    d["observed_at"] = pd.to_datetime(d.observed_at)
    return d


def add_seller_withdraw_rate(sp_t: S.TimeSplit, sp_w: S.TimeSplit, a: float = SHRINK_A) -> tuple[pd.DataFrame, pd.DataFrame]:
    """train 의 as-of 철회 라벨(sp_w.train.event)로 판매자별 수축 철회율을 만든다. train 행은 자기 행을 뺀 LOO, test 행은 train 전체."""
    trw = sp_w.train[["transaction_id", "seller_id", "event"]].rename(columns={"event": "ev_w"})
    p0 = float(trw.ev_w.mean())
    agg = trw.groupby("seller_id").ev_w.agg(["sum", "count"])
    tr = sp_t.train.merge(trw, on=["transaction_id", "seller_id"], how="left")
    assert tr.ev_w.notna().all() and len(tr) == len(sp_t.train)
    k = agg["sum"].reindex(tr.seller_id).to_numpy(); n = agg["count"].reindex(tr.seller_id).to_numpy()
    tr["seller_withdraw_rate"] = (k - tr.ev_w.to_numpy() + a * p0) / (n - 1 + a)
    te = sp_t.test.copy()
    k = agg["sum"].reindex(te.seller_id).fillna(0).to_numpy(); n = agg["count"].reindex(te.seller_id).fillna(0).to_numpy()
    te["seller_withdraw_rate"] = (k + a * p0) / (n + a)
    return tr.drop(columns=["ev_w"]), te


DL.register_numeric("seller_withdraw_rate", lambda d: d.seller_withdraw_rate.to_numpy(float), ("seller_withdraw_rate",))
DL.register_numeric("oracle_seller_v", lambda d: d.oracle_v_withdraw.to_numpy(float), ("oracle_v_withdraw",))
SPEC15, SPEC16 = DL.SPEC_D021, DL.SEASON_SPEC
SPEC16_SWR = DL.FeatureSpec(categorical=SPEC16.categorical, numeric={**SPEC16.numeric, "seller_withdraw_rate": "seller_withdraw_rate"})
SPEC16_ORACLE = DL.FeatureSpec(categorical=SPEC16.categorical, numeric={**SPEC16.numeric, "oracle_seller_v": "oracle_seller_v"})


def fit_eval(tr: pd.DataFrame, te: pd.DataFrame, spec, label: str) -> tuple[np.ndarray, dict]:
    t1 = time.time()
    m = DL.fit_linear_aft(tr, spec)
    p = m.predict_median(te)
    r = M.duration_eval(p, te.time, te.event)
    beta = {row.name: (row.beta, row.se) for row in m.coef_table().itertuples()}
    extra = {k: beta[k] for k in ("seller_withdraw_rate", "oracle_seller_v") if k in beta}
    say(f"    {label:34s} 열 {len(m.enc.names):3d} | C {r['c_index']:.3f} (쌍 {r['c_pairs']}) | σ {m.sigma:.3f}"
        + "".join(f" | β({k}) {v[0]:+.3f}±{v[1]:.3f}" for k, v in extra.items()) + f" ({time.time() - t1:.0f}s)")
    return p, {"label": label, "n_cols": len(m.enc.names), "c_index": r["c_index"], "sigma": m.sigma,
               **{f"beta_{k}": v[0] for k, v in extra.items()}, **{f"se_{k}": v[1] for k, v in extra.items()}}


def dc(t, e, x, y):
    return M.duration_eval(x, t, e)["c_index"] - M.duration_eval(y, t, e)["c_index"]


rows3, ci_rows = [], []
for dname, d in (("v2.1b", flat), ("v2.1 (대조: 효과 없음)", flat21)):
    d = prep(d)
    if "latent_seller_v_withdraw" not in d.columns:
        d["latent_seller_v_withdraw"] = 0.0
    d["oracle_v_withdraw"] = d.latent_seller_v_withdraw    # 오라클 전용 복사본(정답 v, 천장 측정용 — 금지 패턴 ^latent_ 를 이름만 바꿔 넣는 것임을 명시)
    sp_t = S.time_split(d, CUTOFF, min_followup_days=H_MAIN)
    sp_w = S.time_split(d, CUTOFF, min_followup_days=H_MAIN, event_value="withdrawn")
    tr, te = add_seller_withdraw_rate(sp_t, sp_w)
    trw, tew = add_seller_withdraw_rate(sp_w, sp_w)
    say(f"  [{dname}] train {len(tr)} / test {len(te)} ; test sold {int(te.event.sum())} · withdrawn {int(tew.event.sum())} ; "
        f"train as-of 철회율 {sp_w.train.event.mean():.3f} ; seller_withdraw_rate test 범위 {te.seller_withdraw_rate.min():.3f}~{te.seller_withdraw_rate.max():.3f} "
        f"(train 미등장 판매자 {int((~te.seller_id.isin(tr.seller_id)).sum())} 행)")
    say("   (a) 판매 T 모델(event=sold)")
    P = {}
    for label, spec in (("16 SEASON", SPEC16), ("16 + seller_withdraw_rate", SPEC16_SWR)):
        P[label], row = fit_eval(tr, te, spec, label)
        rows3.append({"data": dname, "target": "sold", **row})
    d_, lo, hi = S.cluster_bootstrap_ci(dc, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), P["16 + seller_withdraw_rate"], P["16 SEASON"], n_boot=200, seed=0)
    ci_rows.append({"data": dname, "target": "sold", "a": "16 + seller_withdraw_rate", "b": "16 SEASON", "dC": d_, "lo": lo, "hi": hi})
    say(f"      ΔC(16+swr − 16) {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    say("   (b) 철회 시각 모델(event=withdrawn, 원인별 AFT — 판매·폐기·관리 절단은 censoring)")
    PW = {}
    specs_w = [("16 SEASON", SPEC16), ("16 + seller_withdraw_rate", SPEC16_SWR)] + ([("16 + 오라클 v", SPEC16_ORACLE)] if dname.startswith("v2.1b") else [])
    for label, spec in specs_w:
        PW[label], row = fit_eval(trw, tew, spec, label)
        rows3.append({"data": dname, "target": "withdrawn", **row})
    d_, lo, hi = S.cluster_bootstrap_ci(dc, tew.seller_id.to_numpy(), tew.time.to_numpy(), tew.event.to_numpy(), PW["16 + seller_withdraw_rate"], PW["16 SEASON"], n_boot=200, seed=0)
    ci_rows.append({"data": dname, "target": "withdrawn", "a": "16 + seller_withdraw_rate", "b": "16 SEASON", "dC": d_, "lo": lo, "hi": hi})
    say(f"      ΔC(16+swr − 16) {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if "16 + 오라클 v" in PW:
        d_, lo, hi = S.cluster_bootstrap_ci(dc, tew.seller_id.to_numpy(), tew.time.to_numpy(), tew.event.to_numpy(), PW["16 + 오라클 v"], PW["16 SEASON"], n_boot=200, seed=0)
        ci_rows.append({"data": dname, "target": "withdrawn", "a": "16 + 오라클 v", "b": "16 SEASON", "dC": d_, "lo": lo, "hi": hi})
        say(f"      ΔC(16+오라클 v − 16) {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]  (천장: 정답 v 직접 투입)")
    if dname.startswith("v2.1b"):
        TR_B, TE_B, TEW_B = tr, te, tew
T3 = pd.DataFrame(rows3); T3.to_csv(OUT / "withdraw_model_table.csv", index=False)
say(f"  (소요 {time.time() - t3:.0f}초)")

fig2, ax = plt.subplots(figsize=(7.5, 3.4), dpi=130)
cid = pd.DataFrame(ci_rows)
lab = [f"{r.data.split(' ')[0]}\n{r.target}\n{r.a.replace('16 + ', '+').replace('오라클', 'oracle')}" for r in cid.itertuples()]
ax.bar(range(len(cid)), cid.dC, yerr=[cid.dC - cid.lo, cid.hi - cid.dC], color=[C[0] if r.target == "withdrawn" else C[6] for r in cid.itertuples()], capsize=3, width=0.6)
ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(cid))); ax.set_xticklabels(lab, fontsize=7)
ax.set_ylabel("dC vs 16 SEASON (P1, cluster 95% CI)", fontsize=8)
ax.set_title("D034b Fig 2 — seller past-withdrawal-rate feature: sale-time vs withdrawal-time models (synthetic)", fontsize=9)
fig2.tight_layout(); fig2.savefig(OUT / "fig2_withdraw_c.png"); plt.close(fig2)

# ---------------------------------------------------------------- 4. 시즌 등록 편향 강화
say("\n## 4. 시즌 등록 편향 강화 — 등록월 시즌 상태 분포와 시즌 피처 효과")
rows4 = []
for name, d, m_ in (("v2.1", flat21, meta21), ("v2.1b", flat, meta)):
    pl = pd.DataFrame(m_["product_latent"]).T
    cat = pd.Series({pid: v for pid, v in zip(pl.index, pl.season_state)})
    sh_all = cat.value_counts(normalize=True).reindex(STATES).fillna(0)
    st = m_["generator_stats"]
    rows4.append({"version": name, "n_products": len(pl), **{f"{s}": float(sh_all[s]) for s in STATES},
                  "pre_season_relisted": st.get("pre_season_relisted", 0), "in_season_relisted": st.get("in_season_relisted", 0)})
    say(f"  {name:6s} 상품 등록월 상태 " + " / ".join(f"{s} {sh_all[s]:.3f}" for s in STATES)
        + f" ; 편향 재등록 near {st.get('pre_season_relisted', 0)} + in {st.get('in_season_relisted', 0)}")
pd.DataFrame(rows4).to_csv(OUT / "season_table.csv", index=False)
# 시즌 소분류만의 상태 분포(비시즌 소분류는 전부 neutral 이라 희석됨)
codes_seasonal = {c for c, l in leaves.items() if l.seasonality}
for name, d in (("v2.1", flat21), ("v2.1b", flat)):
    dd = d[d.category_code.isin(codes_seasonal)].drop_duplicates("product_id")
    sh = dd.season_state.value_counts(normalize=True).reindex(STATES).fillna(0)
    say(f"  {name:6s} 시즌 소분류 상품({len(dd)}) 만: " + " / ".join(f"{s} {sh[s]:.3f}" for s in STATES))
# test 창(07-01 ~ 09-19 등록)의 상태 분포
for name, te_ in (("v2.1b", TE_B),):
    sh = te_.season_state.value_counts(normalize=True).reindex(STATES).fillna(0)
    say(f"  {name} P1 test 거래({len(te_)}) 등록월 상태: " + " / ".join(f"{s} {sh[s]:.3f}" for s in STATES))
say("  P1 선형 AFT 15 (D021) vs 16 SEASON — v2.1b")
P4 = {}
rows5 = []
for label, spec in (("15 (D021)", SPEC15), ("16 SEASON", SPEC16)):
    t1 = time.time()
    m = DL.fit_linear_aft(TR_B, spec)
    P4[label] = m.predict_median(TE_B)
    r = M.duration_eval(P4[label], TE_B.time, TE_B.event)
    coefs = {row.name: row.beta for row in m.coef_table().itertuples()}
    sea = {k: v for k, v in coefs.items() if k.startswith("s_season_state")}
    rows5.append({"spec": label, "c_index": r["c_index"], "within_pct": r["within_pct"], "sigma": m.sigma, **sea})
    say(f"    {label:12s} C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | σ {m.sigma:.3f}" + (f" | 시즌 계수 {', '.join(f'{k.split('=')[-1]} {v:+.3f}' for k, v in sea.items())}" if sea else "") + f" ({time.time() - t1:.0f}s)")
d_, lo, hi = S.cluster_bootstrap_ci(dc, TE_B.seller_id.to_numpy(), TE_B.time.to_numpy(), TE_B.event.to_numpy(), P4["16 SEASON"], P4["15 (D021)"], n_boot=200, seed=0)
ci_rows.append({"data": "v2.1b", "target": "sold", "a": "16 SEASON", "b": "15 (D021)", "dC": d_, "lo": lo, "hi": hi})
say(f"    ΔC(16 − 15) {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]  (v2 D028 +.012 [+.007,+.016] · v2.1 D034a +.010 [+.005,+.014])")
ms = p21b["multipliers"]["season"]
say(f"    생성기 log 승수(off_season 기준): in {np.log(ms['in_season'] / ms['off_season']):+.3f} near {np.log(ms['near_season'] / ms['off_season']):+.3f} neutral {np.log(1 / ms['off_season']):+.3f}")
pd.DataFrame(rows5).to_csv(OUT / "spec_table.csv", index=False)
pd.DataFrame(ci_rows).to_csv(OUT / "paired_ci_table.csv", index=False)

fig3, ax = plt.subplots(figsize=(7, 3.2), dpi=130)
T4 = pd.DataFrame(rows4)
x = np.arange(len(STATES)); w = 0.38
ax.bar(x - w / 2, [T4.loc[0, s] for s in STATES], w, color=C[6], label="v2.1 (near 35%)")
ax.bar(x + w / 2, [T4.loc[1, s] for s in STATES], w, color=C[0], label="v2.1b (near 45% + in 15%)")
ax.set_xticks(x); ax.set_xticklabels([s.replace("_season", "") for s in STATES]); ax.set_ylabel("share of products (listing month)")
ax.set_title("D034b Fig 3 — listing-month season state, all products (synthetic)", fontsize=9); ax.legend(fontsize=8)
fig3.tight_layout(); fig3.savefig(OUT / "fig3_season_listing.png"); plt.close(fig3)

# ---------------------------------------------------------------- 5. 기준값 연속성
say("\n## 5. 기준값 연속성 — P1(07-01, H=60) 선형 AFT C")
c15 = float(T3[(T3.data == "v2.1b") & (T3.target == "sold") & (T3.label == "16 SEASON")].c_index.iloc[0])
say(f"  선형 15 / 16: v2(seed 20261118) .731 / .743 · v2.1(seed 20261222) .725 / .735 · v2.1b(seed 20261222) {rows5[0]['c_index']:.3f} / {rows5[1]['c_index']:.3f}")
say("  (v2.1b 는 v2.1 과 같은 seed 지만 등록월 편향이 바뀌어 상품·배치가 다시 뽑힌다 — 짝 비교 아님. 기본 데이터는 v2 유지.)")

say(f"\n총 소요 {time.time() - T0:.0f}초")
(OUT / "synth_v2_1b_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
