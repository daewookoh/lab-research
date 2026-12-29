"""D034c 1/3 (= Q2 D061) — 합성 생성기 v2.1c `predraw_noise` + 거래 단위 짝 비교 + parquet 점검 (2026-12-29). 전부 합성 데이터.

실행: python research/2026-12-29/synth_predraw_check.py   (저장소 루트에서, 약 4~5분; pyarrow 필요 — 없으면 §4 는 건너뜀)
입력: data/synth/params_v{1,2,2_1,2_1b}.yaml, data/synth/*/transaction.jsonl.gz(해시 대조), *_flat.csv[.gz], *_meta.json[.gz]
출력: research/2026-12-29/synth_predraw_check.txt, fig1_status_transition.png, fig2_pair_by_v.png, fig3_parquet.png,
      invariance_table.csv, status_transition_table.csv, pair_table.csv, seller_table.csv, withdraw_model_table.csv, paired_ci_table.csv,
      parquet_table.csv, data/synth/{v1,v2,v2_1,v2_1b}.parquet (커밋 대상, .gitignore 예외)

점검 항목(synth_predraw.md 의 번호와 같음):
  1. 불변: 옵션을 끈 채 v2·v2.1·v2.1b params 로 다시 생성한 transaction 이 커밋본과 바이트 단위 동일(오늘 코드 변경이 기존 데이터·기준값을 안 건드림).
  2. 거래 단위 짝 비교(predraw 켬, seed 20261222): A = v2.1+P, B = v2.1+withdraw_seller+P(W 만 다름), C = v2.1b+P.
     A↔B 상품·판매자·시세·거래 ID·잠재 T·채널·가격 동일 → 상태 전이 행렬, 순수 Jensen 효과(재추첨 없는 철회율 변화), v 삼분위별 전이율,
     판매자 과분산·v 상관(12-23 재추첨 포함 수치와 나란히).
  3. 기준값 연속성(predraw 데이터는 결과가 재추첨되므로 다시 잼): P1(07-01, H=60) 선형 AFT 15/16 C, seller_withdraw_rate 의 ΔC(판매 T / 철회 시각 모델).
  4. parquet: v1·v2·v2.1·v2.1b 를 params 로 재생성해 `<v>.parquet` 저장 → 커밋된 flat CSV 와 행·열·값 대조, 크기·읽기 시간.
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
from src.data.synth import flatten, generate, load_flat, write_outputs  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import split as S  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402
from src.schema import transaction as t_mod, product as p_mod  # noqa: E402
from src.schema.categories import load as load_categories  # noqa: E402

OUT = Path(__file__).resolve().parent
SYN = ROOT / "data/synth"
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a5cc4", "#888888"]
H_MAIN, CUTOFF = 60, "2026-07-01"
STATUS = ["sold", "withdrawn", "partially_sold", "listed", "disposed"]
SHRINK_A = 10.0


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def read_jsonl(p: Path) -> list[dict]:
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip() and not l.startswith("#")]


def digest(recs) -> str:
    return hashlib.sha256(json.dumps(recs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12]


P = {v: yaml.safe_load(open(SYN / f"params_{v}.yaml", encoding="utf-8")) for v in ("v1", "v2", "v2_1", "v2_1b")}
NPROD = {"v1": 1000, "v2": 10000, "v2_1": 10000, "v2_1b": 10000}
say("# D034c 1/3 (Q2 D061) — predraw_noise · 거래 단위 짝 비교 · parquet 점검 — 2026-12-29 (전부 합성 데이터)")
try:
    import pyarrow as _pa
    PA_VER = _pa.__version__
except ImportError:
    PA_VER = "없음"
say(f"환경: pandas {pd.__version__} numpy {np.__version__} pyarrow {PA_VER}")

# ---------------------------------------------------------------- 1. 불변
say("\n## 1. 옵션 끔(기본) — 코드 변경 뒤 params 재생성 transaction 해시 vs 커밋본")
rows1, GEN = [], {}
for v in ("v2", "v2_1", "v2_1b"):
    t1 = time.time()
    tabs, meta = generate(P[v], n_products=NPROD[v])
    GEN[v] = (tabs, meta)
    committed = read_jsonl(SYN / v / "transaction.jsonl.gz")
    h_re, h_c = digest(tabs["transaction"]), digest(committed)
    rows1.append({"version": v, "n_tx": len(tabs["transaction"]), "hash_regen": h_re, "hash_committed": h_c, "same": h_re == h_c,
                  "predraw_noise_meta": meta["predraw_noise"]})
    say(f"  {v:6s} 거래 {len(tabs['transaction'])} 해시 {h_re} vs 커밋 {h_c} → {'동일' if h_re == h_c else '다름!'} ; meta.predraw_noise {meta['predraw_noise']} ({time.time() - t1:.0f}s)")
    assert h_re == h_c
pd.DataFrame(rows1).to_csv(OUT / "invariance_table.csv", index=False)

# ---------------------------------------------------------------- 2. 거래 단위 짝 비교
say("\n## 2. predraw 켬 — A = v2.1+P / B = v2.1+withdraw_seller+P(W 만 다름) / C = v2.1b+P (seed 20261222 공통, 10,000 상품)")
WS = P["v2_1b"]["v2_1"]["withdraw_seller"]
pA = copy.deepcopy(P["v2_1"]); pA["v2_1"]["predraw_noise"] = True
pB = copy.deepcopy(pA); pB["v2_1"]["withdraw_seller"] = dict(WS)
pC = copy.deepcopy(P["v2_1b"]); pC["v2_1"]["predraw_noise"] = True
t1 = time.time()
tA, mA = generate(pA, n_products=10000)
tB, mB = generate(pB, n_products=10000)
tC, mC = generate(pC, n_products=10000)
say(f"  생성 3개 {time.time() - t1:.0f}s ; 거래 A {len(tA['transaction'])} / B {len(tB['transaction'])} / C {len(tC['transaction'])} (v2.1 커밋 11,940 · v2.1b 11,904)")
leaves = {l.code: l for l in load_categories()}
REF = date.fromisoformat(pA["reference_date"])
for name, tabs in (("A", tA), ("B", tB), ("C", tC)):
    prods = {p["product_id"]: p for p in tabs["product"]}
    e_t = t_mod.validate_records(tabs["transaction"], products=prods, leaves=leaves, today=REF)
    e_p = p_mod.validate_records(tabs["product"], leaves=leaves, today=REF)
    say(f"  {name} 검증기 transaction 오류 {sum(len(x) for x in e_t.values())} product 오류 {sum(len(x) for x in e_p.values())}")
    assert not e_t and not e_p
same_stage = {k: digest(tA[k]) == digest(tB[k]) for k in ("seller", "product", "market_price", "trend_index")}
lA, lB = mA["transaction_latent"], mB["transaction_latent"]
same_ids = list(lA) == list(lB)
same_T = all(lA[k]["T_latent_days"] == lB[k]["T_latent_days"] and lA[k]["channel"] == lB[k]["channel"] for k in lA)
txA = {t["transaction_id"]: t for t in tA["transaction"]}; txB = {t["transaction_id"]: t for t in tB["transaction"]}
same_list = all(txA[k]["listing"] == txB[k]["listing"] and txA[k]["purchase"] == txB[k]["purchase"] for k in txA)
say(f"  A↔B 단계별 동일: {same_stage} ; 거래 ID 열 동일 {same_ids} ; 잠재 T·채널 전부 동일 {same_T} ; 등록·매입 블록 동일 {same_list}"
    f"  (12-23 은 첫 철회 거래 이후 재추첨 → 공통 ID 잠재 T 일치 .002)")
assert all(same_stage.values()) and same_ids and same_T and same_list
# A 와 커밋 v2.1(predraw 끔)의 거래 차이 — 옵션 자체가 바꾸는 양
f21 = load_flat("v2_1"); f21b = load_flat("v2_1b")
fA, fB, fC = flatten(tA, mA), flatten(tB, mB), flatten(tC, mC)
say(f"  옵션 자체의 효과(A vs 커밋 v2.1, 같은 seed·결과 재추첨): 거래 수 {len(fA)} vs {len(f21)} ; 상태 비율 A "
    + " / ".join(f"{s} {fA.status.eq(s).mean():.3f}" for s in STATUS) + " ; v2.1 " + " / ".join(f"{s} {f21.status.eq(s).mean():.3f}" for s in STATUS))

# 상태 전이 행렬 A → B
v = pd.Series({sid: d["v_withdraw"] for sid, d in mB["seller_latent"].items()})
pair = pd.DataFrame({
    "transaction_id": list(lA), "seller_id": [txA[k]["seller_id"] for k in lA],
    "status_A": [lA[k]["status"] for k in lA], "status_B": [lB[k]["status"] for k in lB],
    "W_A": [lA[k]["withdraw_days_W"] for k in lA], "W_B": [lB[k]["withdraw_days_W"] for k in lB],
    "T": [lA[k]["T_latent_days"] for k in lA], "elapsed": [lA[k]["elapsed_days"] for k in lA],
    "dur_A": [txA[k]["duration_days"] for k in lA], "dur_B": [txB[k]["duration_days"] for k in lB],
})
pair["v"] = v.reindex(pair.seller_id).to_numpy()
pair["log_W_ratio"] = np.log(pair.W_B / pair.W_A)
pair["flip"] = pair.status_A != pair.status_B
trans = pd.crosstab(pair.status_A, pair.status_B).reindex(index=STATUS, columns=STATUS).fillna(0).astype(int)
trans.to_csv(OUT / "status_transition_table.csv")
say(f"  상태 전이 A→B (행 A, 열 B):")
say("    " + "".join(f"{s:>15s}" for s in [""] + STATUS))
for s in STATUS:
    say(f"    {s:>15s}" + "".join(f"{int(trans.loc[s, t]):15d}" for t in STATUS))
n = len(pair)
say(f"  상태 바뀐 거래 {int(pair.flip.sum())} / {n} = {pair.flip.mean():.3f} ; sold→withdrawn {int(trans.loc['sold', 'withdrawn'])} · withdrawn→sold {int(trans.loc['withdrawn', 'sold'])}"
    f" · 절단(listed/partial)→withdrawn {int(trans.loc[['listed', 'partially_sold'], 'withdrawn'].sum())} · withdrawn→절단 {int(trans.loc['withdrawn', ['listed', 'partially_sold']].sum())}")
wA, wB, wC = fA.status.eq("withdrawn").mean(), fB.status.eq("withdrawn").mean(), fC.status.eq("withdrawn").mean()
say(f"  철회율 A {wA:.3f} → B {wB:.3f} (**순수 Jensen 효과 {wB - wA:+.3f}, 재추첨 없음**; 12-23 재추첨 포함 .224 → .272 = +.048) ; C(v2.1b+P) {wC:.3f} (커밋 v2.1b .254)")
say(f"  log(W_B/W_A) vs v 상관 {np.corrcoef(pair.log_W_ratio, pair.v)[0, 1]:.4f} (ceil 반올림만 남음) ; |log 비 − v| 중앙값 {np.median(np.abs(pair.log_W_ratio - pair.v)):.4f}")
# v 삼분위별 전이
pair["tert"] = pd.qcut(pair.v, 3, labels=["v low (withdraw often)", "v mid", "v high (withdraw rarely)"])
rows2 = []
for t, g in pair.groupby("tert", observed=True):
    r = {"tert": t, "n": len(g), "v_mean": g.v.mean(), "withdrawn_A": g.status_A.eq("withdrawn").mean(), "withdrawn_B": g.status_B.eq("withdrawn").mean(),
         "sold_A": g.status_A.eq("sold").mean(), "sold_B": g.status_B.eq("sold").mean(), "flip": g.flip.mean(),
         "sold_to_withdrawn": (g.status_A.eq("sold") & g.status_B.eq("withdrawn")).mean(), "withdrawn_to_sold": (g.status_A.eq("withdrawn") & g.status_B.eq("sold")).mean()}
    rows2.append(r)
    say(f"  {t:26s} n {len(g):5d} v̄ {r['v_mean']:+.3f} 철회 A {r['withdrawn_A']:.3f} → B {r['withdrawn_B']:.3f} ({r['withdrawn_B'] - r['withdrawn_A']:+.3f}) ; 판매 A {r['sold_A']:.3f} → B {r['sold_B']:.3f} ; "
        f"전이 {r['flip']:.3f} (sold→w {r['sold_to_withdrawn']:.3f} · w→sold {r['withdrawn_to_sold']:.3f})")
pd.DataFrame(rows2).to_csv(OUT / "pair_table.csv", index=False)
# 판매자 과분산 + v 상관(재추첨 없는 짝에서)


def seller_overdispersion(d: pd.DataFrame, min_n: int = 10) -> dict:
    g = d.assign(w=(d.status == "withdrawn").astype(float)).groupby("seller_id").w.agg(["mean", "count"])
    g = g[g["count"] >= min_n]
    p0 = float((d.status == "withdrawn").mean())
    exp_var = float((p0 * (1 - p0) / g["count"]).mean())
    obs_var = float(g["mean"].var())
    return {"n_sellers": int(len(g)), "p0": p0, "obs_var": obs_var, "binom_var": exp_var, "ratio": obs_var / exp_var, "sd_between": float(np.sqrt(max(obs_var - exp_var, 0.0)))}


rows_s = []
for name, d in (("A v2.1+P", fA), ("B v2.1+W+P", fB), ("C v2.1b+P", fC), ("v2.1 (커밋)", f21), ("v2.1b (커밋)", f21b)):
    o = seller_overdispersion(d)
    g = d.assign(w=(d.status == "withdrawn").astype(float)).groupby("seller_id").w.agg(["mean", "count"])
    g = g[g["count"] >= 10]; g["v"] = v.reindex(g.index)
    rho = float(g.v.corr(g["mean"], method="spearman"))
    rows_s.append({"version": name, **o, "rho_v": rho})
    say(f"  {name:12s} 판매자(≥10) {o['n_sellers']} 과분산 {o['ratio']:.2f}배 sd {o['sd_between']:.3f} ; Spearman(v, 철회율) {rho:+.3f}")
# 판매자 수준 짝: 같은 판매자의 철회율 변화 vs v
gs = pair.groupby("seller_id").agg(n=("flip", "size"), wA=("status_A", lambda s: s.eq("withdrawn").mean()), wB=("status_B", lambda s: s.eq("withdrawn").mean()), v=("v", "first"))
gs = gs[gs.n >= 10]
rho_d = float(gs.v.corr(gs.wB - gs.wA, method="spearman"))
say(f"  판매자 짝(≥10, {len(gs)}명): Δ철회율(B−A) vs v Spearman {rho_d:+.3f} (12-23 은 재추첨 때문에 이 숫자를 못 냈음) ; Δ 분위 p10/p50/p90 {np.percentile(gs.wB - gs.wA, [10, 50, 90]).round(3).tolist()}")
pd.DataFrame(rows_s).to_csv(OUT / "seller_table.csv", index=False)

fig1, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=130, gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
mat = trans.to_numpy().astype(float); rowsum = mat.sum(1, keepdims=True)
im = ax.imshow(mat / np.maximum(rowsum, 1), cmap="Blues", vmin=0, vmax=1)
for i in range(len(STATUS)):
    for j in range(len(STATUS)):
        ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=7, color="white" if mat[i, j] / max(rowsum[i, 0], 1) > 0.5 else "black")
ax.set_xticks(range(5)); ax.set_xticklabels([s.replace("partially_", "part.") for s in STATUS], fontsize=7, rotation=20)
ax.set_yticks(range(5)); ax.set_yticklabels([s.replace("partially_", "part.") for s in STATUS], fontsize=7)
ax.set_xlabel("B status (v2.1 + seller withdrawal effect)", fontsize=8); ax.set_ylabel("A status (v2.1)", fontsize=8)
ax.set_title("A → B status transition (same seed, predraw on)", fontsize=9)
ax = axes[1]
T2 = pd.DataFrame(rows2)
x = np.arange(3); w = 0.35
ax.bar(x - w / 2, T2.withdrawn_A, w, color=C[6], label="A withdrawn share")
ax.bar(x + w / 2, T2.withdrawn_B, w, color=C[0], label="B withdrawn share")
ax.plot(x, T2.flip, "o-", color=C[1], label="share of listings whose status flips")
ax.set_xticks(x); ax.set_xticklabels(["v low", "v mid", "v high"], fontsize=8); ax.set_ylim(0, 0.6); ax.legend(fontsize=7)
ax.set_title("by seller v tertile (paired listings)", fontsize=9)
fig1.suptitle("D034c Fig 1 — transaction-level pairing with predraw_noise (synthetic)", fontsize=9); fig1.tight_layout(); fig1.savefig(OUT / "fig1_status_transition.png"); plt.close(fig1)

fig2, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=130)
ax = axes[0]
ax.scatter(pair.v, pair.log_W_ratio, s=2, alpha=0.2, color=C[0])
ax.plot([-1.8, 1.6], [-1.8, 1.6], color="k", lw=0.8); ax.set_xlabel("seller v (true)"); ax.set_ylabel("log(W_B / W_A)")
ax.set_title("withdrawal time ratio = exp(v) (ceil rounding only)", fontsize=9)
ax = axes[1]
ax.scatter(gs.v, gs.wB - gs.wA, s=np.clip(gs.n, 5, 80) / 2, alpha=0.5, color=C[1])
ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("seller v (true)"); ax.set_ylabel("Δ withdrawn share (B − A), same seller")
ax.set_title(f"seller-level paired change (≥10 listings, Spearman {rho_d:+.2f})", fontsize=9)
fig2.suptitle("D034c Fig 2 — what the seller effect changes, net of resampling (synthetic)", fontsize=9); fig2.tight_layout(); fig2.savefig(OUT / "fig2_pair_by_v.png"); plt.close(fig2)

# ---------------------------------------------------------------- 3. 기준값 연속성
say(f"\n## 3. P1(cutoff {CUTOFF}, H={H_MAIN}) 기준값 — predraw 데이터(결과 재추첨)에서 다시 잼")
t3 = time.time()


def prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy(); d["listed_date"] = pd.to_datetime(d.listed_date); d["observed_at"] = pd.to_datetime(d.observed_at)
    return d


def add_swr(sp_t: S.TimeSplit, sp_w: S.TimeSplit, a: float = SHRINK_A):
    trw = sp_w.train[["transaction_id", "seller_id", "event"]].rename(columns={"event": "ev_w"})
    p0 = float(trw.ev_w.mean()); agg = trw.groupby("seller_id").ev_w.agg(["sum", "count"])
    tr = sp_t.train.merge(trw, on=["transaction_id", "seller_id"], how="left")
    k = agg["sum"].reindex(tr.seller_id).to_numpy(); nn = agg["count"].reindex(tr.seller_id).to_numpy()
    tr["seller_withdraw_rate"] = (k - tr.ev_w.to_numpy() + a * p0) / (nn - 1 + a)
    te = sp_t.test.copy()
    k = agg["sum"].reindex(te.seller_id).fillna(0).to_numpy(); nn = agg["count"].reindex(te.seller_id).fillna(0).to_numpy()
    te["seller_withdraw_rate"] = (k + a * p0) / (nn + a)
    return tr.drop(columns=["ev_w"]), te


DL.register_numeric("seller_withdraw_rate", lambda d: d.seller_withdraw_rate.to_numpy(float), ("seller_withdraw_rate",))
SPEC15, SPEC16 = DL.SPEC_D021, DL.SEASON_SPEC
SPEC16_SWR = DL.FeatureSpec(categorical=SPEC16.categorical, numeric={**SPEC16.numeric, "seller_withdraw_rate": "seller_withdraw_rate"})


def dc(t, e, x, y):
    return M.duration_eval(x, t, e)["c_index"] - M.duration_eval(y, t, e)["c_index"]


rows3, ci_rows = [], []
for dname, d in (("A v2.1+P", fA), ("B v2.1+W+P", fB), ("C v2.1b+P", fC)):
    d = prep(d)
    sp_t = S.time_split(d, CUTOFF, min_followup_days=H_MAIN)
    sp_w = S.time_split(d, CUTOFF, min_followup_days=H_MAIN, event_value="withdrawn")
    tr, te = add_swr(sp_t, sp_w); trw, tew = add_swr(sp_w, sp_w)
    say(f"  [{dname}] train {len(tr)} / test {len(te)} ; test sold {int(te.event.sum())} · withdrawn {int(tew.event.sum())}")
    PS = {}
    for label, spec in (("15 (D021)", SPEC15), ("16 SEASON", SPEC16), ("16 + swr", SPEC16_SWR)):
        m = DL.fit_linear_aft(tr, spec); PS[label] = m.predict_median(te)
        r = M.duration_eval(PS[label], te.time, te.event)
        rows3.append({"data": dname, "target": "sold", "spec": label, "c_index": r["c_index"], "within_pct": r["within_pct"], "sigma": m.sigma})
        say(f"    판매 T  {label:10s} C {r['c_index']:.3f} | sold ±20% {r['within_pct']:.3f} | σ {m.sigma:.3f}")
    for a_, b_ in (("16 SEASON", "15 (D021)"), ("16 + swr", "16 SEASON")):
        d_, lo, hi = S.cluster_bootstrap_ci(dc, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), PS[a_], PS[b_], n_boot=200, seed=0)
        ci_rows.append({"data": dname, "target": "sold", "a": a_, "b": b_, "dC": d_, "lo": lo, "hi": hi})
        say(f"      ΔC({a_} − {b_}) {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    PW = {}
    for label, spec in (("16 SEASON", SPEC16), ("16 + swr", SPEC16_SWR)):
        m = DL.fit_linear_aft(trw, spec); PW[label] = m.predict_median(tew)
        r = M.duration_eval(PW[label], tew.time, tew.event)
        beta = {row.name: (row.beta, row.se) for row in m.coef_table().itertuples()}
        b = beta.get("seller_withdraw_rate", (np.nan, np.nan))
        rows3.append({"data": dname, "target": "withdrawn", "spec": label, "c_index": r["c_index"], "sigma": m.sigma, "beta_swr": b[0], "se_swr": b[1]})
        say(f"    철회 W  {label:10s} C {r['c_index']:.3f} | σ {m.sigma:.3f}" + (f" | β(swr) {b[0]:+.3f}±{b[1]:.3f}" if not np.isnan(b[0]) else ""))
    d_, lo, hi = S.cluster_bootstrap_ci(dc, tew.seller_id.to_numpy(), tew.time.to_numpy(), tew.event.to_numpy(), PW["16 + swr"], PW["16 SEASON"], n_boot=200, seed=0)
    ci_rows.append({"data": dname, "target": "withdrawn", "a": "16 + swr", "b": "16 SEASON", "dC": d_, "lo": lo, "hi": hi})
    say(f"      ΔC(16+swr − 16) {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
pd.DataFrame(rows3).to_csv(OUT / "withdraw_model_table.csv", index=False)
pd.DataFrame(ci_rows).to_csv(OUT / "paired_ci_table.csv", index=False)
say(f"  나란히(선형 15 / 16 C): v2 .731/.743 · v2.1 .725/.735 · v2.1b .735/.745 (predraw 끔, 커밋) vs 위 A/B/C (predraw 켬) ; 12-23 철회 모델 ΔC(swr) v2.1 −.000 · v2.1b +.032 [+.019,+.047]")
say(f"  (소요 {time.time() - t3:.0f}초)")

# ---------------------------------------------------------------- 4. parquet
say("\n## 4. parquet — params 재생성 → data/synth/<v>.parquet 저장, 커밋 flat CSV 와 대조, 크기·읽기 시간")
rows4 = []
try:
    import pyarrow  # noqa: F401
    have_pq = True
except ImportError:
    have_pq = False
    say("  pyarrow 없음 → 건너뜀")
if have_pq:
    GEN["v1"] = generate(P["v1"], n_products=NPROD["v1"])
    for vname in ("v1", "v2", "v2_1", "v2_1b"):
        tabs, meta = GEN[vname]
        paths = write_outputs(tabs, meta, SYN / vname, SYN / f"params_{vname}.yaml", only_flat=True)
        pq = paths["parquet"]
        csv = SYN / (f"{vname}_flat.csv.gz" if (SYN / f"{vname}_flat.csv.gz").exists() else f"{vname}_flat.csv")
        t1 = time.time(); dpq = pd.read_parquet(pq); t_pq = time.time() - t1
        t1 = time.time(); dcsv = pd.read_csv(csv); t_csv = time.time() - t1
        extra = [c for c in dpq.columns if c not in dcsv.columns]          # 커밋 CSV 가 오래된 열 집합일 때(v1: v2·v2.1b 열 부재) 새 열은 기본값
        same_shape = len(dpq) == len(dcsv) and [c for c in dpq.columns if c in dcsv.columns] == list(dcsv.columns)
        # 값 대조(공통 열): 숫자열은 허용 오차, 문자열/불리언은 그대로(NaN 동치)
        mism = {}
        for c in dcsv.columns:
            a, b = dpq[c], dcsv[c]
            if pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
                aa = pd.to_numeric(a, errors="coerce"); bad = ~(np.isclose(aa.fillna(-9e9), b.fillna(-9e9), rtol=1e-9, atol=1e-9))
            else:
                bad = ~((a.astype(str) == b.astype(str)) | (a.isna() & b.isna()))
            if bad.any():
                mism[c] = int(bad.sum())
        ld = load_flat(vname)
        rows4.append({"version": vname, "rows": len(dpq), "cols": dpq.shape[1], "csv_cols": dcsv.shape[1], "extra_cols": ";".join(extra), "same_shape": same_shape, "mismatch_cols": len(mism),
                      "parquet_bytes": pq.stat().st_size, "csv_bytes": csv.stat().st_size, "read_parquet_s": t_pq, "read_csv_s": t_csv,
                      "load_flat_is_parquet": len(ld) == len(dpq) and str(ld.dtypes.get("latent_T_days")) == str(dpq.dtypes["latent_T_days"])})
        say(f"  {vname:6s} parquet {pq.stat().st_size / 1e6:.2f}MB vs {csv.name} {csv.stat().st_size / 1e6:.2f}MB ; 행 {len(dpq)} 열 {dpq.shape[1]}(CSV {dcsv.shape[1]}{', 새 열 ' + ','.join(extra) if extra else ''}) 행·공통 열 동일 {same_shape} 값 불일치 열 {len(mism)} {mism if mism else ''} ; "
            f"읽기 parquet {t_pq * 1000:.0f}ms / csv {t_csv * 1000:.0f}ms ; load_flat → parquet {rows4[-1]['load_flat_is_parquet']}")
        assert same_shape and not mism
    T4 = pd.DataFrame(rows4); T4.to_csv(OUT / "parquet_table.csv", index=False)
    fig3, axes = plt.subplots(1, 2, figsize=(8, 3), dpi=130)
    x = np.arange(len(T4)); w = 0.36
    axes[0].bar(x - w / 2, T4.csv_bytes / 1e6, w, color=C[6], label="flat csv(.gz)"); axes[0].bar(x + w / 2, T4.parquet_bytes / 1e6, w, color=C[0], label="parquet")
    axes[0].set_xticks(x); axes[0].set_xticklabels(T4.version); axes[0].set_ylabel("MB"); axes[0].legend(fontsize=7); axes[0].set_title("file size", fontsize=9)
    axes[1].bar(x - w / 2, T4.read_csv_s * 1000, w, color=C[6]); axes[1].bar(x + w / 2, T4.read_parquet_s * 1000, w, color=C[0])
    axes[1].set_xticks(x); axes[1].set_xticklabels(T4.version); axes[1].set_ylabel("ms"); axes[1].set_title("read time (pandas)", fontsize=9)
    fig3.suptitle("D034c Fig 3 — parquet vs flat CSV (same rows/columns, synthetic)", fontsize=9); fig3.tight_layout(); fig3.savefig(OUT / "fig3_parquet.png"); plt.close(fig3)

say(f"\n총 소요 {time.time() - T0:.0f}초")
(OUT / "synth_predraw_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
