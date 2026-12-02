"""D021b — 절단 적중률 분모 재정의 + 판매 CIF(경쟁위험) 평가를 합성 v2 + D012 v0 점수로 점검한다 (2026-12-02). 전부 합성 데이터.

실행: python research/2026-12-02/metrics_censor_check.py   (저장소 루트에서, 약 1~2분)
입력: data/synth/v2_flat.csv.gz, research/2026-11-19/scores_v0_v2.csv.gz (등록 시점 v0 점수)
출력: research/2026-12-02/metrics_censor_check.txt, fig1_cif_vs_net.png, fig2_cif_calibration.png

점검 항목(metrics_censor_v2.md 의 번호와 같음):
  1. test 절단 행의 상태 구성과 "관측일 = 스냅샷일" 여부 — listed·partially_sold 가 관리적 절단인지 데이터로 확인.
  2. 절단 적중률 v1(전체 절단) vs v2(관리적 절단만) vs 철회 전 예측 적중 — P3(H=0)·P1(H=60) 예측기 4종.
  3. 판매 CIF(Aalen–Johansen) vs 1−KM(철회·폐기를 절단으로 본 순 확률): 30/60/90/180일 — 경쟁 사건의 몫.
  4. CIF 보정: v0 AFT·소분류 KM 의 P(60일 안 판매) 십분위 vs AJ CIF·1−KM, ECE.
  5. P2 롤링 4 fold(H=60) 의 v2 지표 평균[범위].
  6. 민감도: partially_sold 를 관리적 절단에서 빼면.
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
from src.eval.survival import aalen_johansen, kaplan_meier, lognormal_aft, lognormal_event_prob  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
CAUSE = {"sold": 1, "withdrawn": 2, "disposed": 3}     # listed·partially_sold → 0 (관리적 절단)
HORIZONS = (30, 60, 90, 180)
N_BOOT = 200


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
OBS_MAX = df.observed_at.max()
say("# D021b 절단 분모 재정의·판매 CIF 평가 점검 — 2026-12-02 (전부 합성 데이터 v2 seed 20261118 + D012 등록 시점 v0 점수)")
say(f"거래 {len(df)} / 등록일 {df.listed_date.min().date()} ~ {df.listed_date.max().date()} / 관측 기준일 {OBS_MAX.date()}")


# ---------------------------------------------------------------- 예측기 (D014 split_check 와 동일 + 오라클)
def fit_predictors(train: pd.DataFrame) -> dict:
    km = kaplan_meier(train.time, train.event)
    gmed = km.median if km.median is not None else float(train.time.max())
    sub = S.train_group_stat(train, "category_code", lambda g: kaplan_meier(g.time, g.event).median, default=gmed, min_n=20)
    X = np.column_stack([np.ones(len(train)), train.total.to_numpy() / 10.0])
    aft = lognormal_aft(X, train.time.to_numpy(), train.event.to_numpy(), ["intercept", "total/10"])
    # 소분류 KM 중앙값용 σ: log(소분류 중앙값) 을 유일한 피처로 한 AFT 의 σ (스케일은 1 로 두고 절편만 추정)
    sub_pred_tr = np.log(train.category_code.map(sub).fillna(gmed).to_numpy())
    X2 = np.column_stack([np.ones(len(train)), sub_pred_tr])
    aft_sub = lognormal_aft(X2, train.time.to_numpy(), train.event.to_numpy(), ["intercept", "log_submed"])
    return {"const": gmed, "sub": sub, "aft": aft, "aft_sub": aft_sub, "sigma_const": aft_sub.sigma}


def predict(p: dict, test: pd.DataFrame) -> dict[str, np.ndarray]:
    a, b = p["aft"].beta
    return {
        "상수(train KM)": np.full(len(test), p["const"]),
        "소분류 KM 중앙값": test.category_code.map(p["sub"]).fillna(p["const"]).to_numpy(),
        "v0 AFT 보정": np.exp(a + b * test.total.to_numpy() / 10.0),
        "오라클(latent T)": test.latent_T_days.to_numpy().astype(float),
    }


def sigma_for(p: dict, name: str) -> float:
    return {"상수(train KM)": p["sigma_const"], "소분류 KM 중앙값": p["aft_sub"].sigma, "v0 AFT 보정": p["aft"].sigma,
            "오라클(latent T)": 0.05}[name]


def fmt_v2(r: dict) -> str:
    return (f"±20% {r['within_pct']:.3f} | 절단적중 v1 {r['censored_hit']:.3f} (n {r['n_censored']:5d}) → "
            f"v2 관리적 {r['hit_admin']:.3f} (n {r['n_admin']:4d}) listed만 {r['hit_listed']:.3f} (n {r['n_listed']:3d}) | "
            f"철회전적중 {r['hit_withdrawn']:.3f} (n {r['n_withdrawn']:4d}) | 합산 v1 {r['hit_all']:.3f} → v2 {r['hit_all_v2']:.3f} | C {r['c_index']:.3f}")


# ---------------------------------------------------------------- 1. 절단 행 구성
say("\n## 1. test 절단 행의 상태 구성 — 관측일이 스냅샷일(관측 기준일)인 행 비율")
for H in (0, 60):
    sp = S.time_split(df, "2026-07-01", min_followup_days=H)
    te = sp.test
    say(f"  cutoff 07-01 H={H}: test n {len(te)} 절단율 {1 - te.event.mean():.3f}")
    for st, g in te[te.event == 0].groupby("status"):
        at_snap = (g.observed_at == OBS_MAX).mean()
        say(f"    {st:15s} n {len(g):5d} ({len(g) / len(te):.3f}) 관측일=스냅샷일 {at_snap:.3f} 관측일 중앙값 {g.time.median():4.0f}일 "
            f"잠재 T 중앙값 {g.latent_T_days.median():4.0f}일 | T>관측일 참 비율 {(g.latent_T_days > g.time).mean():.3f}")
    s_ = te[te.event == 1]
    say(f"    {'sold':15s} n {len(s_):5d} ({len(s_) / len(te):.3f}) 판매기간 중앙값 {s_.time.median():4.0f}일")
say("  (해석: listed·partially_sold 는 관측일이 전부 스냅샷일 = 관리적 절단이고 잠재 T > 관측일이 항상 참. "
    "withdrawn·disposed 는 관측일이 철회·폐기일이고 잠재 T > 철회일도 참이지만, 이는 '팔리기 전에 철회됐다' 는 정의상 사실이라 예측 품질과 무관)")

# ---------------------------------------------------------------- 2. v1 vs v2 절단 적중률
say("\n## 2. 절단 적중률 v1(전체 절단 행) vs v2(관리적 절단만) vs 철회 전 예측 적중 — cutoff 07-01")
res2: dict[tuple[int, str], dict] = {}
splits: dict[int, S.TimeSplit] = {}
preds_by_H: dict[int, dict] = {}
fits_by_H: dict[int, dict] = {}
for H in (0, 60):
    sp = S.time_split(df, "2026-07-01", min_followup_days=H)
    splits[H] = sp
    p = fit_predictors(sp.train)
    fits_by_H[H] = p
    preds = predict(p, sp.test)
    preds_by_H[H] = preds
    say(f"  H={H} (P{'3' if H == 0 else '1'}): train {len(sp.train)} / test {len(sp.test)}")
    for name, pr in preds.items():
        r = M.duration_eval(pr, sp.test.time, sp.test.event, status=sp.test.status)
        res2[(H, name)] = r
        say(f"    {name:14s} {fmt_v2(r)}")
r0, r60 = res2[(0, "v0 AFT 보정")], res2[(60, "v0 AFT 보정")]
say(f"  v0 AFT: 절단적중 v1 은 H 0→60 에서 {r0['censored_hit']:.3f}→{r60['censored_hit']:.3f} 로 떨어졌지만(D014 §4-B), "
    f"v2 관리적 절단만은 {r0['hit_admin']:.3f}→{r60['hit_admin']:.3f}, 철회 전 적중은 {r0['hit_withdrawn']:.3f}→{r60['hit_withdrawn']:.3f}")
say(f"  오라클: v1 {res2[(60, '오라클(latent T)')]['censored_hit']:.3f} / v2 {res2[(60, '오라클(latent T)')]['hit_admin']:.3f} / "
    f"철회전 {res2[(60, '오라클(latent T)')]['hit_withdrawn']:.3f} — 정답을 아는 예측기도 v1 은 1 이 아님(철회 행은 T̂=T>철회일이라 1, 폐기도 1 … 아래 확인)")
# 클러스터 CI (H=60, 관리적 절단 n 이 작음)
sp = splits[60]
te = sp.test
say(f"  H=60 관리적 절단 행 n={int(res2[(60, 'v0 AFT 보정')]['n_admin'])} 의 판매자 클러스터 부트스트랩 95% CI ({N_BOOT}회):")


def hit_admin_fn(pr, t, st):
    return M.censored_hit_by_status(pr, t, st)["hit_admin"]


def hit_listed_fn(pr, t, st):
    return M.censored_hit_by_status(pr, t, st)["hit_listed"]


for name in ("소분류 KM 중앙값", "v0 AFT 보정"):
    pr = preds_by_H[60][name]
    pt, lo, hi = S.cluster_bootstrap_ci(hit_admin_fn, te.seller_id.to_numpy(), pr, te.time.to_numpy(), te.status.to_numpy(), n_boot=N_BOOT, seed=0)
    pt2, lo2, hi2 = S.cluster_bootstrap_ci(hit_listed_fn, te.seller_id.to_numpy(), pr, te.time.to_numpy(), te.status.to_numpy(), n_boot=N_BOOT, seed=0)
    say(f"    {name:14s} 관리적(listed+partially) {pt:.3f} [{lo:.3f},{hi:.3f}] 폭 {hi - lo:.3f} | listed 만 {pt2:.3f} [{lo2:.3f},{hi2:.3f}] 폭 {hi2 - lo2:.3f}")

# ---------------------------------------------------------------- 3. CIF vs 1−KM
say("\n## 3. 판매 CIF(Aalen–Johansen, 철회·폐기 = 경쟁 사건) vs 1−KM(철회·폐기 = 절단, 순 확률) — test 전체")
fig1, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=130)
for ax, H in zip(axes, (0, 60)):
    te = splits[H].test
    aj = aalen_johansen(te.time, te.cause, causes=(1, 2, 3))
    km = kaplan_meier(te.time, te.event)
    say(f"  H={H}: n {len(te)} | 원인별 n 판매 {aj.n_by_cause[1]} 철회 {aj.n_by_cause[2]} 폐기 {aj.n_by_cause[3]} 관리적 절단 {int((te.cause == 0).sum())}")
    for h in HORIZONS:
        cs, cw, cd = aj.cif_at(1, h), aj.cif_at(2, h), aj.cif_at(3, h)
        net = 1 - km.survival_at(h)
        say(f"    {h:3d}일: 판매 CIF {cs:.3f} | 철회 CIF {cw:.3f} | 폐기 CIF {cd:.3f} | 미결 S {aj.survival_at(h):.3f} | 순(1−KM) {net:.3f} | 순−CIF {net - cs:+.3f}")
    grid = np.arange(0, 181)
    ax.plot(grid, [aj.cif_at(1, g) for g in grid], color=C[0], label="sale CIF (Aalen–Johansen)")
    ax.plot(grid, [1 - km.survival_at(g) for g in grid], color=C[0], ls="--", label="1 − KM (withdraw/dispose as censored)")
    ax.plot(grid, [aj.cif_at(2, g) for g in grid], color=C[1], label="withdraw CIF")
    ax.plot(grid, [aj.cif_at(3, g) for g in grid], color=C[3], label="dispose CIF")
    ax.set_title(f"cutoff 2026-07-01, H={H}, test n={len(te)}", fontsize=10)
    ax.set_xlabel("days since listing")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("probability")
axes[0].legend(fontsize=8, loc="upper left")
fig1.suptitle("D021b Fig 1 — sale CIF vs net 1−KM (synthetic v2)", fontsize=10)
fig1.tight_layout()
fig1.savefig(OUT / "fig1_cif_vs_net.png")
plt.close(fig1)
say("  (해석: 합성 v2 의 철회는 판매와 독립인 지수분포(채널별 평균)라 1−KM 은 '철회가 없었다면 팔렸을' 순 확률의 불편추정이고, "
    "CIF 는 '실제로 팔릴' 확률. 둘의 차이가 운영이 잃는 몫. 실데이터에서 철회가 판매 전망과 상관되면 1−KM 자체가 편향된다)")

# ---------------------------------------------------------------- 4. CIF 보정
say("\n## 4. CIF 보정 — 예측 P(h일 안 판매) 십분위 vs AJ 판매 CIF·1−KM (cutoff 07-01)")
cal_rows = []
for H in (0, 60):
    te = splits[H].test
    p = fits_by_H[H]
    for name in ("상수(train KM)", "소분류 KM 중앙값", "v0 AFT 보정", "오라클(latent T)"):
        pr = preds_by_H[H][name]
        sg = sigma_for(p, name)
        for h in HORIZONS:
            prob = lognormal_event_prob(pr, sg, h)
            r = M.cif_calibration(prob, te.time.to_numpy(), te.cause.to_numpy(), h)
            cal_rows.append({"H": H, "pred": name, "h": h, "sigma": sg, **{k: v for k, v in r.items() if k != "bins"}, "bins": r["bins"]})
cal = pd.DataFrame(cal_rows)
for H in (0, 60):
    say(f"  H={H}:")
    say("    예측기            σ     h   예측평균  CIF    순(1−KM)  ECE(CIF)  ECE(순)")
    for _, r in cal[cal.H == H].iterrows():
        say(f"    {r.pred:14s} {r.sigma:.2f} {r.h:4d}   {r.overall_pred:.3f}   {r.overall_cif:.3f}  {r.overall_net:.3f}     {r.ece:.3f}     {r.ece_net:.3f}")
say("  v0 AFT, H=60, h=60 십분위 (예측 구간 → n, 예측평균, CIF, 순):")
r60 = cal[(cal.H == 60) & (cal.pred == "v0 AFT 보정") & (cal.h == 60)].iloc[0]
for b in r60.bins:
    say(f"    [{b['lo']:.3f},{b['hi']:.3f}] n {b['n']:4d}  pred {b['pred_mean']:.3f}  CIF {b['cif']:.3f}  net {b['net']:.3f}  Δ(CIF) {b['pred_mean'] - b['cif']:+.3f}")
v0_60 = cal[(cal.pred == "v0 AFT 보정") & (cal.H == 60)].set_index("h")
sub_60 = cal[(cal.pred == "소분류 KM 중앙값") & (cal.H == 60)].set_index("h")
say(f"  v0 AFT H=60: ECE(CIF) 30/60/90/180일 = " + " / ".join(f"{v0_60.loc[h, 'ece']:.3f}" for h in HORIZONS)
    + " ; ECE(순) = " + " / ".join(f"{v0_60.loc[h, 'ece_net']:.3f}" for h in HORIZONS))
say(f"  소분류 KM H=60: ECE(CIF) = " + " / ".join(f"{sub_60.loc[h, 'ece']:.3f}" for h in HORIZONS)
    + " ; ECE(순) = " + " / ".join(f"{sub_60.loc[h, 'ece_net']:.3f}" for h in HORIZONS))

fig2, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=130)
for ax, name, col in zip(axes, ("소분류 KM 중앙값", "v0 AFT 보정", "오라클(latent T)"), (C[2], C[0], C[4])):
    r = cal[(cal.H == 60) & (cal.pred == name) & (cal.h == 60)].iloc[0]
    xs = [b["pred_mean"] for b in r.bins]
    ax.plot([0, 1], [0, 1], color="#999", lw=0.8)
    ax.plot(xs, [b["net"] for b in r.bins], "s--", color="#888", label="observed net (1−KM)")
    ax.plot(xs, [b["cif"] for b in r.bins], "o-", color=col, label="observed sale CIF (AJ)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted P(sale within 60d)")
    ax.set_title(f"{name}  ECE(CIF) {r.ece:.3f} / net {r.ece_net:.3f}", fontsize=9)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("observed P(sale within 60d)")
axes[0].legend(fontsize=8, loc="upper left")
fig2.suptitle("D021b Fig 2 — CIF calibration by predicted-probability decile (cutoff 07-01, H=60, synthetic v2)", fontsize=10)
fig2.tight_layout()
fig2.savefig(OUT / "fig2_cif_calibration.png")
plt.close(fig2)

# ---------------------------------------------------------------- 5. P2 롤링
say("\n## 5. P2 롤링 4 fold (cutoff 05-01~08-01, H=60) — v2 지표 평균[최소, 최대]")
rows5 = []
for cut in S.monthly_cutoffs("2026-05-01", "2026-08-01"):
    sp = S.time_split(df, cut, min_followup_days=60)
    p = fit_predictors(sp.train)
    preds = predict(p, sp.test)
    for name, pr in preds.items():
        r = M.duration_eval(pr, sp.test.time, sp.test.event, status=sp.test.status)
        c60 = M.cif_calibration(lognormal_event_prob(pr, sigma_for(p, name), 60), sp.test.time.to_numpy(), sp.test.cause.to_numpy(), 60)
        rows5.append({"cutoff": cut.strftime("%m-%d"), "pred": name, "n_test": len(sp.test), "n_admin": r["n_admin"], "hit_admin": r["hit_admin"],
                      "hit_listed": r["hit_listed"], "hit_withdrawn": r["hit_withdrawn"], "hit_all_v2": r["hit_all_v2"],
                      "censored_hit": r["censored_hit"], "within_pct": r["within_pct"], "c_index": r["c_index"], "ece60": c60["ece"], "ece60_net": c60["ece_net"]})
R5 = pd.DataFrame(rows5)
for cut, g in R5.groupby("cutoff", sort=True):
    g = g.set_index("pred")
    say(f"  cutoff {cut}: test {int(g.n_test.iloc[0]):5d} 관리적 절단 {int(g.n_admin.iloc[0]):4d} | "
        + " | ".join(f"{n}: v1 {g.loc[n, 'censored_hit']:.3f} v2 {g.loc[n, 'hit_admin']:.3f} 철회전 {g.loc[n, 'hit_withdrawn']:.3f} ECE60 {g.loc[n, 'ece60']:.3f}"
                     for n in ("소분류 KM 중앙값", "v0 AFT 보정")))
agg = R5.groupby("pred")[["within_pct", "censored_hit", "hit_admin", "hit_listed", "hit_withdrawn", "hit_all_v2", "c_index", "ece60", "ece60_net"]].agg(["mean", "min", "max"])
for name in ("상수(train KM)", "소분류 KM 중앙값", "v0 AFT 보정", "오라클(latent T)"):
    a_ = agg.loc[name]
    say(f"  4 fold {name:14s}: ±20% {a_[('within_pct', 'mean')]:.3f} | 절단적중 v1 {a_[('censored_hit', 'mean')]:.3f} → "
        f"v2 {a_[('hit_admin', 'mean')]:.3f} [{a_[('hit_admin', 'min')]:.3f},{a_[('hit_admin', 'max')]:.3f}] "
        f"listed만 {a_[('hit_listed', 'mean')]:.3f} | 철회전 {a_[('hit_withdrawn', 'mean')]:.3f} | 합산 v2 {a_[('hit_all_v2', 'mean')]:.3f} | "
        f"C {a_[('c_index', 'mean')]:.3f} | ECE60 CIF {a_[('ece60', 'mean')]:.3f} [{a_[('ece60', 'min')]:.3f},{a_[('ece60', 'max')]:.3f}] 순 {a_[('ece60_net', 'mean')]:.3f}")

# ---------------------------------------------------------------- 6. 민감도: partially_sold 제외
say("\n## 6. 민감도 — partially_sold 를 관리적 절단에서 빼면 (H=60, cutoff 07-01)")
te = splits[60].test
for name in ("소분류 KM 중앙값", "v0 AFT 보정"):
    pr = preds_by_H[60][name]
    a = M.censored_hit_by_status(pr, te.time, te.status)
    b = M.censored_hit_by_status(pr, te.time, te.status, admin=("listed",))
    ha = M.hit_all_v2(pr, te.time, te.event, te.status)
    hb = M.hit_all_v2(pr, te.time, te.event, te.status, admin=("listed",))
    say(f"  {name:14s} 관리적 적중 {a['hit_admin']:.3f} (n {a['n_admin']}) → listed 만 {b['hit_admin']:.3f} (n {b['n_admin']}) ; "
        f"합산 v2 {ha:.3f} → {hb:.3f}")
ps = te[te.status == "partially_sold"]
say(f"  partially_sold 행 {len(ps)}: 판매 수량 비율 중앙값 {(ps.quantity_sold / ps.listing_quantity).median():.2f}, "
    f"관측일 중앙값 {ps.time.median():.0f}일, 잠재 T 중앙값 {ps.latent_T_days.median():.0f}일 (listed 행 {int((te.status == 'listed').sum())}: 잠재 T 중앙값 {te[te.status == 'listed'].latent_T_days.median():.0f}일)")
say("  (해석: 합성에선 partially_sold 도 스냅샷일 절단이라 둘을 합쳐도 되지만, 운영에서 '부분판매' 가 거래 종료(잔량 폐기·반품)를 뜻하면 경쟁 사건으로 옮겨야 함 — Q-D D1)")

say(f"\n소요 {time.time() - T0:.0f}초. 그림: fig1_cif_vs_net.png, fig2_cif_calibration.png")
(OUT / "metrics_censor_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
