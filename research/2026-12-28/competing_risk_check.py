"""D023b (1/2) — 경쟁위험 원인별 AFT → 판매 CIF 예측 점검 (2026-12-28). 전부 합성 데이터(v2 seed 20261118 기본 · v2.1b seed 20261222).

실행: python research/2026-12-28/competing_risk_check.py   (저장소 루트에서, 약 3~5분)
입력: data/synth/v2_flat.csv.gz, data/synth/v2_1b_flat.csv.gz
출력: research/2026-12-28/competing_risk_check.txt, fig1_calibration.png, fig2_delta.png, fig3_rolling.png,
      cif_vs_net_table.csv, model_table.csv, paired_ci_table.csv, rolling_table.csv, swr_table.csv

점검 항목(competing_risk.md 의 번호와 같음):
  1. P1(cutoff 07-01, H=60) test 의 원인 구성과 Aalen–Johansen 판매 CIF vs 순(1−KM) — 30/60/90일(D021b 재현).
  2. 철회 시각 모델의 분포: 로그정규 vs Weibull(σ≈1 이면 exponential) — 로그우도·σ·철회 C.
  3. 판매 확률 예측기 비교(v2, 16 SEASON): 순 Φ(기존) / 순 × 전역 보정(train AJ 비율) / CIF(로그정규 W) / CIF(Weibull W)
     → h=30·60 의 ECE(AJ CIF 기준)·ECE_net·Brier·로그손실(y_h 는 H=60 test 에서 완전 관측), 클러스터 부트스트랩 CI.
  4. v2.1b: 철회 모델에 as-of 판매자 철회율(`seller_withdraw_rate`)·오라클 v 를 더했을 때 CIF 의 Brier·ECE 변화.
  5. 롤링 4 fold(05~08-01, H=60): ECE60·Brier60 순 vs CIF.
  6. CIF 중앙값("실제로 팔릴 확률이 반을 넘는 날") vs 순 중앙값 — 보고용 보조 지표의 분포.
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
from src.eval import metrics as M  # noqa: E402
from src.eval import split as S  # noqa: E402
from src.eval.survival import aalen_johansen, kaplan_meier  # noqa: E402
from src.model import competing_aft as CA  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a5cc4", "#888888"]
H_MAIN, CUTOFF = 60, "2026-07-01"
HORIZONS = (30, 60)              # Brier·로그손실은 H=60 test 에서 h ≤ 60 만 완전 관측
ECE_HORIZONS = (30, 60, 90)
N_BOOT = 200
SHRINK_A = 10.0
ROLL = S.monthly_cutoffs("2026-05-01", "2026-08-01")


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def prep(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["listed_date"] = pd.to_datetime(d.listed_date)
    d["observed_at"] = pd.to_datetime(d.observed_at)
    return d


def add_seller_withdraw_rate(sp: S.TimeSplit, a: float = SHRINK_A) -> tuple[pd.DataFrame, pd.DataFrame]:
    """D034b 와 같은 정의: train 의 as-of 철회 사건으로 판매자별 수축 철회율(train 행은 LOO, test 행은 train 전체)."""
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


def y_at(te: pd.DataFrame, h: float) -> np.ndarray:
    """h 일 안 실제 판매 여부 — H=60 test 에선 h ≤ 60 에 대해 모든 행에서 알 수 있다(관측 ≥ 60일 또는 그 전에 사건)."""
    return ((te.event.to_numpy() == 1) & (te.time.to_numpy() <= h)).astype(float)


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece_cif(p, t, c, h):
    return M.cif_calibration(p, t, c, h)["ece"]


def eval_probs(p: np.ndarray, te: pd.DataFrame, h: float) -> dict:
    cal = M.cif_calibration(p, te.time.to_numpy(), te.cause.to_numpy(), h)
    out = {"h": h, "ece": cal["ece"], "ece_net": cal["ece_net"], "pred_mean": cal["overall_pred"], "aj_cif": cal["overall_cif"], "net_1km": cal["overall_net"]}
    if h <= H_MAIN:
        y = y_at(te, h)
        out.update({"brier": brier(p, y), "logloss": logloss(p, y), "y_rate": float(y.mean())})
    return out


DL.register_numeric("seller_withdraw_rate", lambda d: d.seller_withdraw_rate.to_numpy(float), ("seller_withdraw_rate",))
DL.register_numeric("oracle_seller_v", lambda d: d.oracle_v_withdraw.to_numpy(float), ("oracle_v_withdraw",))
SPEC16 = DL.SEASON_SPEC
SPEC16_SWR = DL.FeatureSpec(categorical=SPEC16.categorical, numeric={**SPEC16.numeric, "seller_withdraw_rate": "seller_withdraw_rate"})
SPEC16_ORACLE = DL.FeatureSpec(categorical=SPEC16.categorical, numeric={**SPEC16.numeric, "oracle_seller_v": "oracle_seller_v"})

say("# D023b (1/2) 경쟁위험 원인별 AFT → 판매 CIF 예측 점검 — 2026-12-28 (전부 합성 데이터: v2 seed 20261118 · v2.1b seed 20261222, 기준일 2026-11-18)")
flat = {"v2": prep(pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")), "v2.1b": prep(pd.read_csv(ROOT / "data/synth/v2_1b_flat.csv.gz"))}
for k, d in flat.items():
    d["cause"] = CA.cause_codes(d.status)
    say(f"{k:6s} n {len(d)} 상태 " + " / ".join(f"{s} {v:.3f}" for s, v in d.status.value_counts(normalize=True).items()))

# ---------------------------------------------------------------- 1. P1 test 원인 구성 + AJ CIF vs 순
say(f"\n## 1. P1(cutoff {CUTOFF}, H={H_MAIN}) test — 원인 구성과 Aalen–Johansen 판매 CIF vs 순(1−KM)")
SP = {k: S.time_split(d, CUTOFF, min_followup_days=H_MAIN) for k, d in flat.items()}
rows1 = []
for k, sp in SP.items():
    te = sp.test
    aj = aalen_johansen(te.time.to_numpy(), te.cause.to_numpy(), causes=(1, 2, 3))
    km = kaplan_meier(te.time.to_numpy(), te.event.to_numpy())
    say(f"  [{k}] train {len(sp.train)} (as-of 절단 {sp.n_train_asof_censored}, 철회 사건 {int(CA.cause_event(sp.train, 2).sum())}) / test {len(te)}: "
        f"판매 {aj.n_by_cause[1]} 철회 {aj.n_by_cause[2]} 폐기 {aj.n_by_cause[3]} 관리 절단 {int((te.cause == 0).sum())}")
    for h in (30, 60, 90, 180):
        cif, net = aj.cif_at(1, h), 1 - km.survival_at(h)
        rows1.append({"data": k, "h": h, "aj_cif_sale": cif, "net_1km": net, "aj_cif_withdraw": aj.cif_at(2, h), "gap": net - cif,
                      "y_rate_observed": float(y_at(te, h).mean()) if h <= H_MAIN else np.nan})
    say("    " + " | ".join(f"h={r['h']}: CIF {r['aj_cif_sale']:.3f} 순 {r['net_1km']:.3f} (차 {r['gap']:.3f}, 철회 CIF {r['aj_cif_withdraw']:.3f})" for r in rows1 if r["data"] == k))
    say(f"    h ≤ 60 의 '실제 판매' 비율(완전 관측) 30일 {rows1[-4]['y_rate_observed']:.3f} 60일 {rows1[-3]['y_rate_observed']:.3f} = AJ CIF 와 일치해야 함")
pd.DataFrame(rows1).to_csv(OUT / "cif_vs_net_table.csv", index=False)

# ---------------------------------------------------------------- 2·3. v2 — 철회 분포 + 판매 확률 예측기 비교
say("\n## 2. 철회 시각 모델의 분포(v2, 16 SEASON): 로그정규 vs Weibull")
t2 = time.time()
tr, te = SP["v2"].train, SP["v2"].test
MODELS: dict[str, CA.CompetingAFT] = {}
rows2 = []
for dist in ("lognormal", "weibull"):
    t1 = time.time()
    m = CA.fit_competing_aft(tr, SPEC16, dist_withdraw=dist)
    MODELS[dist] = m
    w = m.competing[2]
    tew = te.assign(event_w=(te.cause == 2).astype(int))
    cw = M.duration_eval(w.predict_median(te), te.time, tew.event_w)["c_index"]
    rows2.append({"data": "v2", "withdraw_dist": dist, "n_event_w": w.n_event, "sigma_w": w.sigma, "loglik_w": w.fit.loglik, "c_withdraw": cw,
                  "sigma_sale": m.sale.sigma, "loglik_sale": m.sale.fit.loglik, "n_cols": len(w.enc.names), "sec": time.time() - t1})
    say(f"  철회 {dist:9s} 사건 {w.n_event} | σ_w {w.sigma:.3f} | loglik {w.fit.loglik:.1f} | 철회 C(test, 중앙값 역순) {cw:.3f} | 판매 σ {m.sale.sigma:.3f} ({time.time() - t1:.0f}s)")
say(f"  (생성기의 W 는 exponential — Weibull σ_w ≈ 1 이면 명세 일치; 로그정규는 비명세. 판매 모델은 둘 다 같은 로그정규 AFT 16 SEASON)")
say(f"  철회 모델 채널 계수(Weibull, exp β = 철회 시각 승수): " + ", ".join(f"{r.name.split('=')[1]} {r.exp_beta:.2f}" for r in MODELS["weibull"].competing[2].coef_table().itertuples() if r.name.startswith("channel=")))
pd.DataFrame(rows2).to_csv(OUT / "model_table.csv", index=False)

say("\n## 3. v2 P1 판매 확률 예측기 비교 — 순 Φ(기존) / 순 × 전역 보정 / CIF(로그정규 W) / CIF(Weibull W)")
# 전역 보정 비율: train 의 as-of 라벨로 AJ CIF(h)/순(h) (train 안에서 잴 수 있는 가장 단순한 경쟁 보정)
ratio = {}
for h in ECE_HORIZONS:
    aj_tr = aalen_johansen(tr.time.to_numpy(), np.where(tr.asof_censored, 0, tr.cause).astype(int), causes=(1, 2, 3))
    km_tr = kaplan_meier(tr.time.to_numpy(), tr.event.to_numpy())
    ratio[h] = aj_tr.cif_at(1, h) / max(1 - km_tr.survival_at(h), 1e-9)
say("  train 전역 보정 비율 CIF/순: " + " / ".join(f"h={h} {r:.3f}" for h, r in ratio.items()))
PRED: dict[str, dict[int, np.ndarray]] = {}
m_ln, m_wb = MODELS["lognormal"], MODELS["weibull"]
for h in ECE_HORIZONS:
    net = m_wb.predict_net(te, h)
    PRED.setdefault("net Φ (기존)", {})[h] = net
    PRED.setdefault("net × 전역 보정", {})[h] = np.clip(net * ratio[h], 0, 1)
    PRED.setdefault("CIF (lognormal W)", {})[h] = m_ln.predict_cif(te, h)
    PRED.setdefault("CIF (Weibull W)", {})[h] = m_wb.predict_cif(te, h)
rows3 = []
for name, ph in PRED.items():
    for h, p in ph.items():
        r = eval_probs(p, te, h)
        rows3.append({"data": "v2", "model": name, **r})
    say(f"  {name:20s} " + " | ".join(
        f"h={r['h']}: ECE {r['ece']:.3f} ECE_net {r['ece_net']:.3f} 평균 {r['pred_mean']:.3f} (AJ {r['aj_cif']:.3f})" + (f" Brier {r['brier']:.4f} LL {r['logloss']:.4f}" if "brier" in r else "")
        for r in rows3 if r["model"] == name))
T3 = pd.DataFrame(rows3)
# 짝 CI(클러스터 = 판매자): ΔECE60·ΔBrier60·ΔLL60, 각 CIF 예측기 − 순 Φ
ci_rows = []
tt, cc, gg = te.time.to_numpy(), te.cause.to_numpy(), te.seller_id.to_numpy()
y60 = y_at(te, 60)


def d_brier(y, a, b):
    return brier(a, y) - brier(b, y)


def d_ll(y, a, b):
    return logloss(a, y) - logloss(b, y)


def d_ece(t, c, a, b, h=60):
    return ece_cif(a, t, c, h) - ece_cif(b, t, c, h)


def paired(label_a: str, label_b: str, pa: np.ndarray, pb: np.ndarray, data: str, tt=tt, cc=cc, gg=gg, y60=y60, h: int = 60) -> dict:
    e = S.cluster_bootstrap_ci(d_ece, gg, tt, cc, pa, pb, n_boot=N_BOOT, seed=0, h=h)
    b = S.cluster_bootstrap_ci(d_brier, gg, y60, pa, pb, n_boot=N_BOOT, seed=0)
    l = S.cluster_bootstrap_ci(d_ll, gg, y60, pa, pb, n_boot=N_BOOT, seed=0)
    row = {"data": data, "a": label_a, "b": label_b, "h": h, "dECE": e[0], "dECE_lo": e[1], "dECE_hi": e[2], "dBrier": b[0], "dBrier_lo": b[1], "dBrier_hi": b[2],
           "dLL": l[0], "dLL_lo": l[1], "dLL_hi": l[2]}
    say(f"    Δ({label_a} − {label_b}) h={h}: ECE {e[0]:+.3f} [{e[1]:+.3f},{e[2]:+.3f}] | Brier {b[0]:+.4f} [{b[1]:+.4f},{b[2]:+.4f}] | LL {l[0]:+.4f} [{l[1]:+.4f},{l[2]:+.4f}]")
    return row


say(f"  짝 차이(클러스터 부트스트랩 {N_BOOT}, 판매자 단위):")
for name in ("net × 전역 보정", "CIF (lognormal W)", "CIF (Weibull W)"):
    ci_rows.append(paired(name, "net Φ (기존)", PRED[name][60], PRED["net Φ (기존)"][60], "v2"))
ci_rows.append(paired("CIF (Weibull W)", "CIF (lognormal W)", PRED["CIF (Weibull W)"][60], PRED["CIF (lognormal W)"][60], "v2"))
ci_rows.append(paired("CIF (Weibull W)", "net × 전역 보정", PRED["CIF (Weibull W)"][60], PRED["net × 전역 보정"][60], "v2"))
# 판매 C: CIF60 을 위험 점수로 vs 중앙값 역순 — 순위는 거의 같아야 함(판매 모델이 같고 철회는 순위를 조금만 흔듦)
c_med = M.duration_eval(m_wb.predict_median(te), te.time, te.event)["c_index"]
c_cif = M.concordance_index(te.time.to_numpy(), te.event.to_numpy(), PRED["CIF (Weibull W)"][60])[0]
c_net = M.concordance_index(te.time.to_numpy(), te.event.to_numpy(), PRED["net Φ (기존)"][60])[0]
say(f"  판매 C(test): 중앙값 역순 {c_med:.3f} | 순 Φ60 {c_net:.3f} | CIF60(Weibull) {c_cif:.3f}  (D028 v2 16 SEASON .743)")
say(f"  (§2·3 소요 {time.time() - t2:.0f}초)")

# Fig 1: 60일 보정 곡선 — 순 Φ vs CIF(Weibull), 십분위 예측 평균 vs AJ CIF·순 1−KM
fig1, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=130)
for ax, h in zip(axes, (30, 60)):
    for name, col in (("net Φ (기존)", C[6]), ("net × 전역 보정", C[3]), ("CIF (Weibull W)", C[0])):
        cal = M.cif_calibration(PRED[name][h], tt, cc, h)
        b = pd.DataFrame(cal["bins"])
        ax.plot(b.pred_mean, b.cif, "o-", ms=3, color=col, label=f"{name} (ECE {cal['ece']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="k", lw=0.7)
    ax.set_xlabel(f"predicted P(sold within {h}d)"); ax.set_ylabel("Aalen-Johansen sale CIF in decile"); ax.set_title(f"h = {h}", fontsize=9)
    ax.legend(fontsize=6.5)
fig1.suptitle("D023b Fig 1 — calibration vs AJ sale CIF: net vs competing-risk CIF (synthetic v2, P1)", fontsize=9)
fig1.tight_layout(); fig1.savefig(OUT / "fig1_calibration.png"); plt.close(fig1)

# ---------------------------------------------------------------- 4. v2.1b — 판매자 철회율 피처
say("\n## 4. v2.1b — 철회 모델(Weibull)에 as-of 판매자 철회율·오라클 v 를 더했을 때 판매 CIF 의 변화")
t4 = time.time()
d21 = flat["v2.1b"].copy()
d21["oracle_v_withdraw"] = d21.latent_seller_v_withdraw        # 오라클 전용 복사본(정답 v, 천장 측정용 — 금지 패턴 ^latent_ 를 이름만 바꿔 넣음을 명시)
sp21 = S.time_split(d21, CUTOFF, min_followup_days=H_MAIN)
tr21, te21 = add_seller_withdraw_rate(sp21)
say(f"  train {len(tr21)} / test {len(te21)} ; test 판매 {int(te21.event.sum())} 철회 {int((te21.cause == 2).sum())} ; seller_withdraw_rate test 범위 {te21.seller_withdraw_rate.min():.3f}~{te21.seller_withdraw_rate.max():.3f}")
rows4, PRED21 = [], {}
tew21 = (te21.cause == 2).astype(int)
for label, spec_w in (("16", SPEC16), ("16 + seller_withdraw_rate", SPEC16_SWR), ("16 + 오라클 v", SPEC16_ORACLE)):
    t1 = time.time()
    m = CA.fit_competing_aft(tr21, SPEC16, spec_withdraw=spec_w, dist_withdraw="weibull")
    w = m.competing[2]
    cw = M.duration_eval(w.predict_median(te21), te21.time, tew21)["c_index"]
    beta = {r.name: (r.beta, r.se) for r in w.coef_table().itertuples()}
    extra = {k: beta[k] for k in ("seller_withdraw_rate", "oracle_seller_v") if k in beta}
    PRED21[label] = {h: m.predict_cif(te21, h) for h in (30, 60)}
    if label == "16":
        PRED21["net Φ (기존)"] = {h: m.predict_net(te21, h) for h in (30, 60)}
    for h in (30, 60):
        r = eval_probs(PRED21[label][h], te21, h)
        rows4.append({"data": "v2.1b", "withdraw_spec": label, "sigma_w": w.sigma, "c_withdraw": cw, **{f"beta_{k}": v[0] for k, v in extra.items()}, **r})
    r60 = rows4[-1]
    say(f"  철회 {label:26s} σ_w {w.sigma:.3f} | 철회 C {cw:.3f}" + "".join(f" | β({k}) {v[0]:+.3f}±{v[1]:.3f}" for k, v in extra.items())
        + f" | CIF60 ECE {r60['ece']:.3f} Brier {r60['brier']:.4f} LL {r60['logloss']:.4f} 평균 {r60['pred_mean']:.3f}(AJ {r60['aj_cif']:.3f}) ({time.time() - t1:.0f}s)")
r60n = eval_probs(PRED21["net Φ (기존)"][60], te21, 60)
rows4.append({"data": "v2.1b", "withdraw_spec": "net Φ (기존, 철회 모델 없음)", **r60n})
say(f"  순 Φ(기존, 비교)                 CIF60 ECE {r60n['ece']:.3f} Brier {r60n['brier']:.4f} LL {r60n['logloss']:.4f} 평균 {r60n['pred_mean']:.3f}")
pd.DataFrame(rows4).to_csv(OUT / "swr_table.csv", index=False)
say(f"  짝 차이(클러스터 부트스트랩 {N_BOOT}):")
kw = dict(tt=te21.time.to_numpy(), cc=te21.cause.to_numpy(), gg=te21.seller_id.to_numpy(), y60=y_at(te21, 60))
ci_rows.append(paired("CIF 16", "net Φ (기존)", PRED21["16"][60], PRED21["net Φ (기존)"][60], "v2.1b", **kw))
ci_rows.append(paired("CIF 16 + swr", "CIF 16", PRED21["16 + seller_withdraw_rate"][60], PRED21["16"][60], "v2.1b", **kw))
ci_rows.append(paired("CIF 16 + 오라클 v", "CIF 16", PRED21["16 + 오라클 v"][60], PRED21["16"][60], "v2.1b", **kw))
# 판매자 철회율 삼분위별 평균 예측 CIF60 vs 실제 판매율(y60) — 피처가 CIF 를 판매자별로 갈라 놓는지
te21["swr_tert"] = pd.qcut(te21.seller_withdraw_rate, 3, labels=["swr 하위", "swr 중위", "swr 상위"])
g = te21.assign(y60=kw["y60"], cif16=PRED21["16"][60], cif_swr=PRED21["16 + seller_withdraw_rate"][60], net=PRED21["net Φ (기존)"][60]).groupby("swr_tert", observed=True)[["y60", "net", "cif16", "cif_swr"]].mean()
say("  판매자 철회율 삼분위별 60일 실제 판매율 vs 예측 평균(순 / CIF 16 / CIF 16+swr):")
for k, r in g.iterrows():
    say(f"    {k}: 실제 {r.y60:.3f} | 순 {r.net:.3f} | CIF16 {r.cif16:.3f} | CIF16+swr {r.cif_swr:.3f}")
say(f"  (§4 소요 {time.time() - t4:.0f}초)")
CI = pd.DataFrame(ci_rows); CI.to_csv(OUT / "paired_ci_table.csv", index=False)

fig2, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), dpi=130)
for ax, (col, lo, hi, ttl) in zip(axes, (("dECE", "dECE_lo", "dECE_hi", "ΔECE60 (vs AJ CIF)"), ("dBrier", "dBrier_lo", "dBrier_hi", "ΔBrier60 (observed y60)"))):
    short = {"net Φ (기존)": "net", "net × 전역 보정": "net×g", "CIF (lognormal W)": "CIF-LN", "CIF (Weibull W)": "CIF-WB", "CIF 16": "CIF16",
             "CIF 16 + swr": "CIF16+swr", "CIF 16 + 오라클 v": "CIF16+oracle"}
    lab = [f"{r.data}\n{short[r.a]}\n− {short[r.b]}" for r in CI.itertuples()]
    ax.bar(range(len(CI)), CI[col], yerr=[CI[col] - CI[lo], CI[hi] - CI[col]], color=[C[0] if r.data == "v2" else C[2] for r in CI.itertuples()], capsize=3, width=0.6)
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(CI))); ax.set_xticklabels(lab, fontsize=6.5); ax.set_title(ttl, fontsize=9)
fig2.suptitle("D023b Fig 2 — paired differences, cluster 95% CI (synthetic, P1 H=60)", fontsize=9)
fig2.tight_layout(); fig2.savefig(OUT / "fig2_delta.png"); plt.close(fig2)

# ---------------------------------------------------------------- 5. 롤링 4 fold (v2)
say(f"\n## 5. 롤링 4 fold(v2, cutoff {', '.join(str(c.date()) for c in ROLL)}, H={H_MAIN}) — ECE60·Brier60 순 Φ vs CIF(Weibull W)")
t5 = time.time()
rr = []
for cut in ROLL:
    sp = S.time_split(flat["v2"], cut, min_followup_days=H_MAIN)
    m = CA.fit_competing_aft(sp.train, SPEC16, dist_withdraw="weibull")
    pn, pc = m.predict_net(sp.test, 60), m.predict_cif(sp.test, 60)
    y = y_at(sp.test, 60)
    en, ec = eval_probs(pn, sp.test, 60), eval_probs(pc, sp.test, 60)
    rr.append({"cutoff": str(cut.date()), "n_test": len(sp.test), "sigma_w": m.competing[2].sigma, "aj_cif60": en["aj_cif"],
               "ece_net": en["ece"], "ece_cif": ec["ece"], "brier_net": en["brier"], "brier_cif": ec["brier"], "ll_net": en["logloss"], "ll_cif": ec["logloss"],
               "mean_net": en["pred_mean"], "mean_cif": ec["pred_mean"]})
    say(f"  {cut.date()} test {len(sp.test):5d} | σ_w {m.competing[2].sigma:.3f} | AJ CIF60 {en['aj_cif']:.3f} 예측 평균 순 {en['pred_mean']:.3f} CIF {ec['pred_mean']:.3f} | "
        f"ECE 순 {en['ece']:.3f} → CIF {ec['ece']:.3f} | Brier 순 {en['brier']:.4f} → CIF {ec['brier']:.4f} | LL {en['logloss']:.4f} → {ec['logloss']:.4f}")
RR = pd.DataFrame(rr); RR.to_csv(OUT / "rolling_table.csv", index=False)
say(f"  평균: ECE 순 {RR.ece_net.mean():.3f} → CIF {RR.ece_cif.mean():.3f} (CIF 우세 {int((RR.ece_cif < RR.ece_net).sum())}/4) | Brier 순 {RR.brier_net.mean():.4f} → CIF {RR.brier_cif.mean():.4f} ({int((RR.brier_cif < RR.brier_net).sum())}/4) ({time.time() - t5:.0f}s)")

fig3, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), dpi=130)
x = np.arange(len(RR)); w_ = 0.38
for ax, (a, b, ttl) in zip(axes, (("ece_net", "ece_cif", "ECE60 vs AJ CIF"), ("brier_net", "brier_cif", "Brier60 (observed y60)"))):
    ax.bar(x - w_ / 2, RR[a], w_, color=C[6], label="net Φ (existing)"); ax.bar(x + w_ / 2, RR[b], w_, color=C[0], label="CIF (Weibull W)")
    ax.set_xticks(x); ax.set_xticklabels(RR.cutoff, fontsize=7); ax.set_title(ttl, fontsize=9); ax.legend(fontsize=7)
fig3.suptitle("D023b Fig 3 — rolling folds, net vs competing-risk CIF (synthetic v2, H=60)", fontsize=9)
fig3.tight_layout(); fig3.savefig(OUT / "fig3_rolling.png"); plt.close(fig3)

# ---------------------------------------------------------------- 6. CIF 중앙값 vs 순 중앙값
say("\n## 6. '실제로 팔릴 확률이 반을 넘는 날'(CIF 중앙값, 지평 격자) vs 순 중앙값 — v2 P1 test, Weibull W")
cm = m_wb.predict_cif_median(te)
med = m_wb.predict_median(te)
cif_inf = m_wb.predict_cif(te, 3650)
say(f"  순 중앙값: 중위 {np.median(med):.0f}일, ≤60일 비율 {np.mean(med <= 60):.3f} | CIF 중앙값: 도달 못함(NaN, 끝내 판매 확률 < .5) {np.isnan(cm).mean():.3f}, 도달 행 중위 {np.nanmedian(cm):.0f}일, ≤60일 비율 {np.mean(cm <= 60):.3f}")
say(f"  '언젠가 팔릴' 확률 CIF(10년) 평균 {cif_inf.mean():.3f} (≤ .5 인 행 {np.mean(cif_inf <= .5):.3f}) — D021b 의 '오라클조차 .67 에서 멈춤' 과 같은 현상을 모델이 재현")
say(f"  CIF60 ≥ .5 인 행 {np.mean(PRED['CIF (Weibull W)'][60] >= .5):.3f} vs 순 Φ60 ≥ .5 {np.mean(PRED['net Φ (기존)'][60] >= .5):.3f} vs 실제 60일 판매율 {y60.mean():.3f}")

say(f"\n총 소요 {time.time() - T0:.0f}초")
(OUT / "competing_risk_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
