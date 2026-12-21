"""D032 — Q1 성과 보고서 기준값 재현 점검 (2026-12-21). 전부 합성 데이터 v2 + 합성 골드 v0.

실행: python research/2026-12-21/q1_report_check.py   (저장소 루트에서, 약 3~6분)
입력: data/synth/v2_flat.csv.gz, data/synth/params_v2.yaml, research/2026-11-19/scores_v0_v2.csv.gz (D012 등록 시점 v0 점수·추천 채널),
      D029 합성 샘플 → D031 합성 골드 v0 (코드로 재생성), research/2026-12-18/automation_table.csv (자동화율 상한, 기록값 인용)
출력: research/2026-12-21/q1_report_check.txt, fig1_q1_baselines.png, fig2_grade_channel_task2.png,
      task1_baseline_table.csv, paired_ci_table.csv, grade_table.csv, channel_table.csv, task2_table.csv, reproduction_table.csv, repo_stats.csv

점검 항목(Q1_report.md 의 절 번호와 같음):
  0. 저장소 통계(커밋·백로그·코드 줄 수) — git 이력에서 셈.
  1. 과제 1 판매기간 기준값 표를 P1(cutoff 07-01, H=60) 한 분할에서 한 번에 재현: 상수 KM · 소분류 KM · 규칙 v0 AFT 보정 · 선형 AFT 15/16 · GBM 15/16 · 로그 평균 16 · 오라클 승수 천장.
     지표 C-index · sold ±20% · 절단 적중 · ECE60(순·CIF). 핵심 짝 ΔC 판매자 클러스터 CI 3쌍.
  2. 등급 F1(D024 L1, H=90): v0 D006 경계 · 선형 AFT 경계 재조정 15/16 · 서열 로지스틱 median 16 · 오라클 잠재 T.
  3. 채널 Top-1(P1 test): v0 추천 vs 우연 vs 다수 고정.
  4. 과제 2 지표(합성 골드 v0): 오라클 · 규칙 프로브의 추출/추론/숫자 묶음/환각 없음/품목 매칭 — D031b 재현.
  5. 재현 대조: 오늘 값 vs 각 일자 문서 기록값(허용 |Δ| ≤ .005, 부트스트랩 CI 는 ≤ .01).
"""
from __future__ import annotations

import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval import extract_metrics as XM  # noqa: E402
from src.eval import grade as G  # noqa: E402
from src.eval import metrics as M  # noqa: E402
from src.eval import split as S  # noqa: E402
from src.eval.survival import kaplan_meier, lognormal_aft, lognormal_event_prob  # noqa: E402
from src.extract import gold as GD  # noqa: E402
from src.extract import output_schema as O  # noqa: E402
from src.extract import samples as X  # noqa: E402
from src.model import duration_gbm as DG  # noqa: E402
from src.model import duration_linear as DL  # noqa: E402
from src.model import grade_clf as GC  # noqa: E402
from src.schema import categories as CAT  # noqa: E402

OUT = Path(__file__).resolve().parent
LINES: list[str] = []
T0 = time.time()
plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a5cc4", "#888888"]
CAUSE = {"sold": 1, "withdrawn": 2, "disposed": 3}
H_MAIN, H_GRADE = 60, 90
CUTOFF = "2026-07-01"
GBM_PARAMS = {"learning_rate": 0.03, "max_iter": 300, "max_leaf_nodes": 7, "min_samples_leaf": 200, "l2_regularization": 1.0}   # D022 선택
GR = list(G.GRADES)
V0_CUTS = (75.0, 60.0, 45.0)
SPEC15, SPEC16 = DL.SPEC_D021, DL.SEASON_SPEC


def say(s: str = "") -> None:
    print(s, flush=True)
    LINES.append(s)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------- 0. 저장소 통계
say("# D032 Q1 성과 보고서 — 기준값 재현 점검 — 2026-12-21 (전부 합성 데이터 v2 seed 20261118 + D012 v0 점수 + 합성 골드 v0)")
say("\n## 0. 저장소 통계 (Git 이력, 2026-10-29 ~ 2026-12-18)")
log = git("log", "--format=%h|%an|%ad|%s", "--date=short", "--", ".").splitlines()
n_commits = len(log)
work = sum(1 for l in log if l.split("|")[3].startswith("D0") and "연구노트" not in l.split("|")[3])
notes = sum(1 for l in log if "연구노트" in l.split("|")[3])
human = sum(1 for l in log if "Claude" not in l.split("|")[1])
bl = (ROOT / "backlog/Q1.md").read_text(encoding="utf-8").splitlines()
status = defaultdict(int)
for l in bl:
    if l.startswith("- ["):
        status[l[3:l.index("]")]] += 1
src_py = sorted((ROOT / "src").rglob("*.py")); test_py = sorted((ROOT / "tests").rglob("*.py")); res_py = sorted((ROOT / "research").rglob("*.py"))
res_md = sorted((ROOT / "research").rglob("*.md")); res_png = sorted((ROOT / "research").rglob("*.png"))
nl = lambda fs: sum(len(f.read_text(encoding="utf-8").splitlines()) for f in fs)   # noqa: E731
n_tests = sum(l.strip().startswith("def test_") for f in test_py for l in f.read_text(encoding="utf-8").splitlines())
note_days = sorted(p.stem for p in (ROOT / "notes").glob("2026-*.md"))
stats = {"commits_total": n_commits, "commits_work": work, "commits_notes": notes, "commits_human": human,
         "backlog_done": status["done"], "backlog_todo": status["todo"], "backlog_blocked": status["blocked"], "backlog_doing": status["doing"],
         "src_files": len(src_py), "src_lines": nl(src_py), "test_files": len(test_py), "test_lines": nl(test_py), "test_functions": n_tests,
         "research_scripts": len(res_py), "research_script_lines": nl(res_py), "research_docs": len(res_md), "research_figs": len(res_png),
         "note_days": len(note_days), "first_note": note_days[0], "last_note": note_days[-1]}
pd.Series(stats).to_csv(OUT / "repo_stats.csv", header=False)
say(f"  커밋 {n_commits} = 작업 {work} + 노트·검토 {notes} + 연구책임자(사람) {human} + 기타 {n_commits - work - notes - human}")
say(f"  백로그 Q1: done {status['done']} / todo {status['todo']} / blocked {status['blocked']} / doing {status['doing']}")
say(f"  코드 src {len(src_py)}파일 {stats['src_lines']:,}줄 · tests {len(test_py)}파일 {stats['test_lines']:,}줄(테스트 함수 {n_tests}) · "
    f"research 스크립트 {len(res_py)}파일 {stats['research_script_lines']:,}줄 · 문서 {len(res_md)}편 · 그림 {len(res_png)}장 · 노트 {len(note_days)}일({note_days[0]}~{note_days[-1]})")

# ---------------------------------------------------------------- 적재
flat = pd.read_csv(ROOT / "data/synth/v2_flat.csv.gz")
sc = pd.read_csv(ROOT / "research/2026-11-19/scores_v0_v2.csv.gz")
sc = sc[sc.eval_mode == "as_of_listing"][["transaction_id", "total", "recommended_channel"]]
df = flat.merge(sc, on="transaction_id", how="inner")
df["listed_date"] = pd.to_datetime(df.listed_date)
df["observed_at"] = pd.to_datetime(df.observed_at)
df["cause"] = df.status.map(CAUSE).fillna(0).astype(int)
PARAMS = yaml.safe_load((ROOT / "data/synth/params_v2.yaml").read_text(encoding="utf-8"))
BASE_MED = {k: float(v["median_days"]) for k, v in PARAMS["leaves"].items()}
say(f"\n거래 {len(df)} / 등록일 {df.listed_date.min().date()} ~ {df.listed_date.max().date()} / 판매자 {df.seller_id.nunique()} / 결과 " +
    " ".join(f"{k} {v:.2f}" for k, v in df.status.value_counts(normalize=True).items()))


def evaluate(pred: np.ndarray, prob60: np.ndarray | None, test: pd.DataFrame) -> dict:
    r = M.duration_eval(pred, test.time, test.event, status=test.status)
    out = {"c_index": r["c_index"], "within_pct": r["within_pct"], "censored_hit": r["censored_hit"]}
    if prob60 is not None:
        c60 = M.cif_calibration(prob60, test.time.to_numpy(), test.cause.to_numpy(), H_MAIN)
        out["ece60_net"], out["ece60_cif"] = c60["ece_net"], c60["ece"]
    else:
        out["ece60_net"] = out["ece60_cif"] = np.nan
    return out


def c_of(pred, d):
    return M.duration_eval(pred, d.time, d.event)["c_index"]


def dc(t, e, x, y):
    return M.duration_eval(x, t, e)["c_index"] - M.duration_eval(y, t, e)["c_index"]


# ---------------------------------------------------------------- 1. 과제 1 기준값 표
say(f"\n## 1. 과제 1 판매기간 기준값 — P1 (cutoff {CUTOFF}, H={H_MAIN}) 한 분할에서 재현")
t1 = time.time()
sp = S.time_split(df, CUTOFF, min_followup_days=H_MAIN)
tr, te = sp.train, sp.test
say(f"train {len(tr)} (절단율 {1 - tr.event.mean():.3f}) / test {len(te)} (sold {int(te.event.sum())}, 절단율 {1 - te.event.mean():.3f})")
PRED: dict[str, np.ndarray] = {}
PROB: dict[str, np.ndarray | None] = {}
# 상수·소분류 KM
km = kaplan_meier(tr.time, tr.event)
gmed = km.median if km.median is not None else float(tr.time.max())
sub = S.train_group_stat(tr, "category_code", lambda g: kaplan_meier(g.time, g.event).median, default=gmed, min_n=20)
PRED["상수(train KM 중앙값)"] = np.full(len(te), gmed); PROB["상수(train KM 중앙값)"] = None
PRED["소분류 KM 중앙값"] = te.category_code.map(sub).fillna(gmed).to_numpy(float); PROB["소분류 KM 중앙값"] = None
# 규칙 v0 → AFT 보정 (D012/D014)
Xv = np.column_stack([np.ones(len(tr)), tr.total.to_numpy() / 10.0])
aft_v0 = lognormal_aft(Xv, tr.time.to_numpy(), tr.event.to_numpy(), ["intercept", "total/10"])
a0, b0 = aft_v0.beta
PRED["규칙 v0 총점 AFT 보정"] = np.exp(a0 + b0 * te.total.to_numpy() / 10.0)
PROB["규칙 v0 총점 AFT 보정"] = lognormal_event_prob(PRED["규칙 v0 총점 AFT 보정"], aft_v0.sigma, H_MAIN)
say(f"  v0 AFT 보정: log T̂ = {a0:.3f} {b0:+.3f}·(총점/10), σ {aft_v0.sigma:.3f} (β/10점 {b0:+.3f})")
# 선형 AFT · GBM × 15/16
LIN, GBM = {}, {}
for tag, spec in (("15", SPEC15), ("16", SPEC16)):
    m = DL.fit_linear_aft(tr, spec); LIN[tag] = m
    p = m.predict_median(te)
    PRED[f"선형 AFT {tag}"] = p; PROB[f"선형 AFT {tag}"] = lognormal_event_prob(p, m.sigma, H_MAIN)
    g = DG.fit_gbm_hazard(tr, spec, params=GBM_PARAMS, seed=0); GBM[tag] = g
    PRED[f"GBM 위험 {tag}"] = g.predict_median(te); PROB[f"GBM 위험 {tag}"] = g.predict_prob(te, H_MAIN)
p = np.exp(0.5 * (np.log(PRED["선형 AFT 16"]) + np.log(PRED["GBM 위험 16"])))
PRED["선형+GBM 로그 평균 16"] = p; PROB["선형+GBM 로그 평균 16"] = None
# 오라클 승수 천장 (노이즈만 모름) — σ 는 train 오라클 AFT 로
orc = lambda d: d.category_code.map(BASE_MED).to_numpy(float) * d.latent_mult_total.to_numpy(float)   # noqa: E731
Xo = np.column_stack([np.ones(len(tr)), np.log(orc(tr))])
aft_or = lognormal_aft(Xo, tr.time.to_numpy(), tr.event.to_numpy(), ["intercept", "log_oracle"])
PRED["오라클 승수(천장)"] = orc(te); PROB["오라클 승수(천장)"] = lognormal_event_prob(orc(te), aft_or.sigma, H_MAIN)
rows1 = []
say("  예측기                    C-index  sold±20%  절단적중  ECE60 순 / CIF")
for name in PRED:
    r = evaluate(PRED[name], PROB[name], te)
    rows1.append({"predictor": name, **r})
    say(f"  {name:24s}  {r['c_index']:.3f}    {r['within_pct']:.3f}     {r['censored_hit']:.3f}     {r['ece60_net']:.3f} / {r['ece60_cif']:.3f}")
T1 = pd.DataFrame(rows1); T1.to_csv(OUT / "task1_baseline_table.csv", index=False)
say(f"  (학습·평가 {time.time() - t1:.0f}초)")
say("  짝 ΔC 판매자 클러스터 부트스트랩 95% CI (200회):")
PAIRS = [("선형 AFT 16", "규칙 v0 총점 AFT 보정"), ("선형 AFT 15", "규칙 v0 총점 AFT 보정"), ("선형 AFT 16", "소분류 KM 중앙값"),
         ("선형 AFT 16", "선형 AFT 15"), ("GBM 위험 16", "선형 AFT 16"), ("오라클 승수(천장)", "선형 AFT 16")]
ci_rows = []
for a, b in PAIRS:
    d_, lo, hi = S.cluster_bootstrap_ci(dc, te.seller_id.to_numpy(), te.time.to_numpy(), te.event.to_numpy(), PRED[a], PRED[b], n_boot=200, seed=0)
    ci_rows.append({"a": a, "b": b, "dC": d_, "lo": lo, "hi": hi})
    say(f"    [{a}] − [{b}]: ΔC {d_:+.3f} [{lo:+.3f}, {hi:+.3f}]")
CI = pd.DataFrame(ci_rows); CI.to_csv(OUT / "paired_ci_table.csv", index=False)

# ---------------------------------------------------------------- 2. 등급 F1
say(f"\n## 2. 재유통 등급 F1 (D024 L1 30/60/90, 철회=D, P1 cutoff {CUTOFF} H={H_GRADE})")
t2 = time.time()
spg = S.time_split(df, CUTOFF, min_followup_days=H_GRADE)
trg, teg = spg.train, spg.test
y_tr = G.outcome_grade(trg.time, trg.event, trg.status, G.DEFAULT_BOUNDS, withdrawn_as="D")
y_te = G.outcome_grade(teg.time, teg.event, teg.status, G.DEFAULT_BOUNDS, withdrawn_as="D")
keep = GC.labeled_mask(y_te)
yt, sid = y_te[keep], teg.seller_id.to_numpy()[keep]
say(f"train {len(trg)} (라벨 {GC.labeled_mask(y_tr).sum()}) / test {len(teg)} (라벨 {keep.sum()}) ; test 분포 " +
    " ".join(f"{g} {v}" for g, v in G.label_counts(yt).items() if g != "None"))
GPRED: dict[str, np.ndarray] = {"규칙 v0 D006 경계(75/60/45)": G.grade_from_cuts(teg.total, V0_CUTS)}
for tag, spec in (("15", SPEC15), ("16", SPEC16)):
    lin = DL.fit_linear_aft(trg, spec)
    cuts, _ = G.tune_cuts(lin.predict_log_median(trg), y_tr, descending=False, n_grid=25)
    GPRED[f"선형 AFT 경계 재조정 {tag}"] = G.grade_from_cuts(lin.predict_log_median(teg), cuts, descending=False)
    if tag == "16":
        say(f"  재조정 경계(일, 16): {tuple(round(float(np.exp(c)), 1) for c in cuts)}")
ol = GC.fit_ordinal_logit(trg, y_tr, SPEC16)
GPRED["서열 로지스틱 median 16"] = GC.decide(ol.predict_proba(teg), "median")
GPRED["오라클 잠재 T"] = G.grade_from_cuts(teg.latent_T_days, G.DEFAULT_BOUNDS, descending=False)


def mf1(y, p):
    return M.classification_report(y, p, GR)["macro_f1"]


def dmf1(y, p1, p2):
    return mf1(y, p2) - mf1(y, p1)


rows2 = []
for name, yp in GPRED.items():
    rep = M.classification_report(yt, yp[keep], GR); od = G.ordinal_report(yt, yp[keep])
    rows2.append({"model": name, "macro_f1": rep["macro_f1"], "qwk": od["qwk"], "accuracy": rep["accuracy"], **{f"f1_{g}": rep["per_class"][g]["f1"] for g in GR}})
    say(f"  {name:28s}: macro F1 {rep['macro_f1']:.3f} | QWK {od['qwk']:.3f} | 정확도 {rep['accuracy']:.3f} | F1 A/B/C/D " +
        "/".join(f"{rep['per_class'][g]['f1']:.2f}" for g in GR) + " | 예측 " + " ".join(f"{g} {v}" for g, v in G.label_counts(yp[keep]).items() if g != "None"))
T2 = pd.DataFrame(rows2); T2.to_csv(OUT / "grade_table.csv", index=False)
d_, lo, hi = S.cluster_bootstrap_ci(dmf1, sid, yt, GPRED["규칙 v0 D006 경계(75/60/45)"][keep], GPRED["선형 AFT 경계 재조정 16"][keep], n_boot=300)
say(f"  짝 ΔF1 선형 AFT 재조정 16 − v0 D006: {d_:+.3f} [{lo:+.3f}, {hi:+.3f}] (판매자 클러스터 300회)")
GCI = {"dF1": d_, "lo": lo, "hi": hi}
say(f"  (소요 {time.time() - t2:.0f}초)")

# ---------------------------------------------------------------- 3. 채널 Top-1
say("\n## 3. 판매채널 Top-1 적중률 — v0 추천 vs 실제 등록 채널 (P1 test; 합성기는 추천 채널을 쓰지 않아 우연 수준이 정상)")
rows3 = []
for name, d in (("P1 test", te), ("전체", df)):
    hit = M.top1_hit_rate(d.channel, d.recommended_channel)
    ci = M.bootstrap_ci(M.top1_hit_rate, d.channel.to_numpy(), d.recommended_channel.to_numpy(), n_boot=300, seed=2)
    pa = d.channel.value_counts(normalize=True); pr = d.recommended_channel.value_counts(normalize=True)
    chance = float(sum(pa.get(k, 0) * pr.get(k, 0) for k in set(pa.index) | set(pr.index)))
    maj = d.channel.value_counts().index[0]
    rows3.append({"set": name, "n": len(d), "top1_v0": hit, "lo": ci[1], "hi": ci[2], "chance": chance, "majority": maj, "majority_rate": float(pa[maj])})
    say(f"  [{name} n {len(d)}] v0 Top-1 {hit:.3f} [{ci[1]:.3f},{ci[2]:.3f}] ; 우연(주변분포 곱) {chance:.3f} ; 다수 채널('{maj}') 고정 {pa[maj]:.3f}")
T3 = pd.DataFrame(rows3); T3.to_csv(OUT / "channel_table.csv", index=False)

# ---------------------------------------------------------------- 4. 과제 2 지표 (합성 골드 v0)
say("\n## 4. 과제 2 지표 — 합성 골드 v0 (D031 재생성) 위에서 오라클·규칙 프로브 재현 (실 샘플·실 LLM 출력 0건)")
t4 = time.time()
leaves = {l.code: l for l in CAT.load()}
prods = X.load_v2_products()
samples = X.SampleRenderer(prods, leaves, seed=20261215).generate(420)
by_id = {s.sample_id: s for s in samples}
_, g_rows, _ = GD.build(samples, leaves, seed=20261217, label_date="2026-12-17")
rows_by_sid = defaultdict(list)
for row in g_rows:
    if row["label_status"] != "pending":
        rows_by_sid[row["sample_id"]].append(row)
gold_recs = {}
for sid_, rows in rows_by_sid.items():
    s = by_id[sid_]
    rec, errs = GD.record_from_rows(rows, text=s.text, sheet=s.rows, leaves=leaves)
    assert not errs, errs
    gold_recs[sid_] = rec
SIDS = sorted(gold_recs)
n_items = sum(len(gold_recs[s]["items"]) for s in SIDS)
say(f"  골드 v0: 입력 {len(SIDS)} · 품목 {n_items}")
FIELDS5 = ["quantity_on_hand", "list_price_krw", "expiry_date", "unit_count", "net_content"]
SYS = {"오라클(D030 합성 정답)": lambda s: O.from_gold(s, leaves)[0], "규칙 프로브(D029)": lambda s: O.from_regex_probe(s)}
rows4 = []
for name, fn in SYS.items():
    a = XM.evaluate([(gold_recs[sid_], fn(by_id[sid_])) for sid_ in SIDS], n_boot=300)
    c = a["composite"]
    r = {"system": name, "extracted": c["extracted"]["acc"], "extracted_lo": c["extracted"]["ci"][0], "extracted_hi": c["extracted"]["ci"][1],
         "inferred": c["inferred"]["acc"], "all": c["all"]["acc"], "numeric_group": c["numeric_group"]["acc"],
         "abstain_extracted": c["abstain_extracted"]["acc"], "abstain_inferred": c["abstain_inferred"]["acc"],
         "item_lenient": c["item_all_valued"]["acc"], "item_strict": c["item_strict"]["acc"], "match_rate": a["match"]["match_rate"],
         "n_V_extracted": c["extracted"]["n"], "n_V_inferred": c["inferred"]["n"], "n_A": c["abstain_extracted"]["n"] + c["abstain_inferred"]["n"]}
    for f in FIELDS5:
        r[f"f_{f}"] = a["fields"][f]["acc"]; r[f"n_{f}"] = a["fields"][f]["n_valued"]
    rows4.append(r)
    say(f"  {name:20s}: 추출(a) {r['extracted']:.3f} [{r['extracted_lo']:.3f},{r['extracted_hi']:.3f}] (n {r['n_V_extracted']}) · 추론 {r['inferred']:.3f} (n {r['n_V_inferred']}) · "
        f"전체(b) {r['all']:.3f} · 숫자묶음 {r['numeric_group']:.3f} · 환각없음 추출 {r['abstain_extracted']:.3f}/추론 {r['abstain_inferred']:.3f} · "
        f"품목 lenient {r['item_lenient']:.3f}/strict {r['item_strict']:.3f} · 매칭 {r['match_rate']:.3f}")
    say("      필드: " + " · ".join(f"{f} {r[f'f_{f}']:.3f}(n {r[f'n_{f}']})" for f in FIELDS5))
T4 = pd.DataFrame(rows4); T4.to_csv(OUT / "task2_table.csv", index=False)
AUTO = pd.read_csv(ROOT / "research/2026-12-18/automation_table.csv")
AUTO_G = AUTO[AUTO.system.str.startswith("골드")]
say("  자동화율 골드 상한(12-18 기록값 인용, 재계산 안 함): " + " ; ".join(f"{r.scenario} S3 {r.S3_all:.3f}(가격 확보 분모 {r.S3_priced:.3f})" for r in AUTO_G.itertuples()))
say(f"  (소요 {time.time() - t4:.0f}초)")

# ---------------------------------------------------------------- 5. 재현 대조
say("\n## 5. 재현 대조 — 오늘 값 vs 문서 기록값 (허용 |Δ| ≤ .005 ; CI 경계·부트스트랩 값은 ≤ .010)")
g1 = T1.set_index("predictor"); g2 = T2.set_index("model"); g4 = T4.set_index("system"); g3 = T3.set_index("set")
REC = [  # (항목, 기록값, 출처, 오늘 값, 허용)
    ("v0 AFT C-index (P1)", .595, "D014 split_strategy §", g1.loc["규칙 v0 총점 AFT 보정", "c_index"], .005),
    ("v0 AFT sold ±20%", .162, "D014", g1.loc["규칙 v0 총점 AFT 보정", "within_pct"], .005),
    ("소분류 KM C-index", .598, "D014", g1.loc["소분류 KM 중앙값", "c_index"], .005),
    ("소분류 KM sold ±20%", .154, "D014", g1.loc["소분류 KM 중앙값", "within_pct"], .005),
    ("선형 AFT 15 C", .731, "D021·D028 spec_table", g1.loc["선형 AFT 15", "c_index"], .005),
    ("선형 AFT 15 sold ±20%", .176, "D028 spec_table", g1.loc["선형 AFT 15", "within_pct"], .005),
    ("선형 AFT 15 ECE60 순", .048, "D028 spec_table", g1.loc["선형 AFT 15", "ece60_net"], .005),
    ("선형 AFT 16 C", .743, "D028", g1.loc["선형 AFT 16", "c_index"], .005),
    ("선형 AFT 16 sold ±20%", .215, "D028", g1.loc["선형 AFT 16", "within_pct"], .005),
    ("선형 AFT 16 ECE60 순", .023, "D028", g1.loc["선형 AFT 16", "ece60_net"], .005),
    ("GBM 15 C", .723, "D022·D028", g1.loc["GBM 위험 15", "c_index"], .005),
    ("GBM 15 sold ±20%", .163, "D022·D028", g1.loc["GBM 위험 15", "within_pct"], .005),
    ("GBM 16 C", .733, "D028", g1.loc["GBM 위험 16", "c_index"], .005),
    ("GBM 16 sold ±20%", .189, "D028", g1.loc["GBM 위험 16", "within_pct"], .005),
    ("GBM 16 ECE60 순", .018, "D028", g1.loc["GBM 위험 16", "ece60_net"], .005),
    ("ΔC 선형 16−15", .012, "D028 paired_ci", float(CI.set_index(["a", "b"]).loc[("선형 AFT 16", "선형 AFT 15"), "dC"]), .010),
    ("ΔC GBM 16 − 선형 16", -.010, "D028 paired_ci", float(CI.set_index(["a", "b"]).loc[("GBM 위험 16", "선형 AFT 16"), "dC"]), .010),
    ("등급 v0 D006 macro F1", .213, "D024·D028 grade_table", g2.loc["규칙 v0 D006 경계(75/60/45)", "macro_f1"], .005),
    ("등급 AFT 재조정 15 F1", .365, "D024·D028", g2.loc["선형 AFT 경계 재조정 15", "macro_f1"], .005),
    ("등급 AFT 재조정 16 F1", .377, "D028", g2.loc["선형 AFT 경계 재조정 16", "macro_f1"], .005),
    ("등급 서열 median 16 F1", .385, "D028", g2.loc["서열 로지스틱 median 16", "macro_f1"], .005),
    ("등급 서열 median 16 QWK", .462, "D028", g2.loc["서열 로지스틱 median 16", "qwk"], .005),
    ("등급 오라클 T F1", .835, "D024", g2.loc["오라클 잠재 T", "macro_f1"], .005),
    ("채널 Top-1 v0 (전체)", .247, "D013 metrics_check §4 [전체]", g3.loc["전체", "top1_v0"], .005),
    ("채널 우연 (전체)", .242, "D013 [전체]", g3.loc["전체", "chance"], .005),
    ("채널 다수 고정 (전체)", .348, "D013 [전체]", g3.loc["전체", "majority_rate"], .005),
    ("과제2 오라클 추출(a)", .969, "D031b system_table", g4.loc["오라클(D030 합성 정답)", "extracted"], .005),
    ("과제2 오라클 품목 strict", .603, "D031b", g4.loc["오라클(D030 합성 정답)", "item_strict"], .005),
    ("과제2 프로브 추출(a)", .367, "D031b", g4.loc["규칙 프로브(D029)", "extracted"], .005),
    ("과제2 프로브 전체(b)", .206, "D031b", g4.loc["규칙 프로브(D029)", "all"], .005),
    ("과제2 프로브 숫자묶음", .881, "D031b", g4.loc["규칙 프로브(D029)", "numeric_group"], .005),
    ("과제2 프로브 환각없음 추출", .993, "D031b", g4.loc["규칙 프로브(D029)", "abstain_extracted"], .005),
]
rows5 = []
for item, rec, src, now, tol in REC:
    ok = abs(now - rec) <= tol + 1e-9
    rows5.append({"item": item, "recorded": rec, "today": round(float(now), 4), "delta": round(float(now - rec), 4), "tol": tol, "source": src, "ok": ok})
    say(f"  {'OK ' if ok else 'NG '} {item:26s} 기록 {rec:+.3f} / 오늘 {now:+.3f} (Δ {now - rec:+.4f}) — {src}")
T5 = pd.DataFrame(rows5); T5.to_csv(OUT / "reproduction_table.csv", index=False)
say(f"  재현 일치 {int(T5.ok.sum())}/{len(T5)}")

# ---------------------------------------------------------------- 그림
fig1, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), dpi=130)
order = ["상수(train KM 중앙값)", "소분류 KM 중앙값", "규칙 v0 총점 AFT 보정", "선형 AFT 15", "GBM 위험 15", "선형 AFT 16", "GBM 위험 16", "선형+GBM 로그 평균 16", "오라클 승수(천장)"]
lab = ["const KM", "subcat KM", "rule v0 AFT", "linear 15", "GBM 15", "linear 16", "GBM 16", "avg 16", "oracle"]
col = [C[6], C[6], C[1], C[0], C[2], C[0], C[2], C[5], C[3]]
for ax, metric, title, ylo in ((axes[0], "c_index", "C-index (P1 test, H=60)", 0.45), (axes[1], "within_pct", "sold ±20% hit", 0.0)):
    v = g1.loc[order, metric].to_numpy()
    ax.bar(range(len(order)), v, color=col)
    for i, x in enumerate(v):
        ax.text(i, x + 0.004, f"{x:.3f}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(lab, fontsize=7, rotation=25, ha="right")
    ax.set_title(title, fontsize=9); ax.set_ylim(ylo, v.max() + 0.05)
fig1.suptitle("D032 Fig 1 — Q1 duration baselines, rule v0 → ML → oracle ceiling (synthetic v2)", fontsize=9)
fig1.tight_layout(); fig1.savefig(OUT / "fig1_q1_baselines.png"); plt.close(fig1)

fig2, axes = plt.subplots(1, 3, figsize=(12, 3.8), dpi=130)
ax = axes[0]
names2 = list(GPRED); v = g2.loc[names2, "macro_f1"].to_numpy()
ax.bar(range(len(names2)), v, color=[C[1], C[0], C[0], C[5], C[3]])
for i, x in enumerate(v):
    ax.text(i, x + 0.01, f"{x:.3f}", ha="center", fontsize=6.5)
ax.set_xticks(range(len(names2))); ax.set_xticklabels(["rule v0", "AFT recal 15", "AFT recal 16", "ordinal 16", "oracle T"], fontsize=7, rotation=20, ha="right")
ax.set_title("grade macro F1 (L1, H=90)", fontsize=9); ax.set_ylim(0, 0.95)
ax = axes[1]
r3 = g3.loc["전체"]
ax.bar([0, 1, 2], [r3.chance, r3.top1_v0, r3.majority_rate], color=[C[6], C[1], C[6]])
for i, x in enumerate([r3.chance, r3.top1_v0, r3.majority_rate]):
    ax.text(i, x + 0.005, f"{x:.3f}", ha="center", fontsize=6.5)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["chance", "rule v0 Top-1", "majority fixed"], fontsize=7)
ax.set_title("channel Top-1 (synthetic: no signal by design)", fontsize=9); ax.set_ylim(0, 0.45)
ax = axes[2]
fields = FIELDS5
x = np.arange(len(fields)); w = 0.38
ax.bar(x - w / 2, [g4.loc["오라클(D030 합성 정답)", f"f_{f}"] for f in fields], w, color=C[3], label="oracle")
ax.bar(x + w / 2, [g4.loc["규칙 프로브(D029)", f"f_{f}"] for f in fields], w, color=C[1], label="rule probe")
ax.set_xticks(x); ax.set_xticklabels(["qty", "price", "expiry", "unit_count", "net_content"], fontsize=7)
ax.set_title("task 2 field accuracy (synthetic gold v0)", fontsize=9); ax.set_ylim(0, 1.08); ax.legend(fontsize=7)
fig2.suptitle("D032 Fig 2 — grade F1, channel Top-1, task-2 extraction (all synthetic)", fontsize=9)
fig2.tight_layout(); fig2.savefig(OUT / "fig2_grade_channel_task2.png"); plt.close(fig2)

say(f"\n소요 {time.time() - T0:.0f}초. 그림: fig1_q1_baselines.png, fig2_grade_channel_task2.png ; 표: task1_baseline_table.csv, paired_ci_table.csv, grade_table.csv, channel_table.csv, task2_table.csv, reproduction_table.csv, repo_stats.csv")
(OUT / "q1_report_check.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
