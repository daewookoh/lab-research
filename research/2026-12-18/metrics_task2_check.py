"""D031b 점검 스크립트 (2026-12-18) — 과제 2 지표(구조화 정확도·품목 매칭률·매입가 자동화율) 정의를 합성 골드 v0 에 적용.

실행: python research/2026-12-18/metrics_task2_check.py > research/2026-12-18/metrics_task2_check.txt
전부 합성: D031 합성 골드 v0(44 입력·141 품목, D029 샘플 seed 20261215 → 추첨 seed 20261217). 실 샘플·실 LLM 출력 0건.
'시스템' 은 self(골드 자신, 1.0 확인) / oracle(D030 from_gold — 합성 정답 전부) / probe(D029 규칙 프로브, 하한선) /
그 변형(품목 분리 실패·정밀도·허용 오차 경계) 이며 LLM 추출기는 아직 없다.
"""
from __future__ import annotations

import copy
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.collect import sources as SRC  # noqa: E402
from src.eval import extract_metrics as M  # noqa: E402
from src.extract import gold as G  # noqa: E402
from src.extract import output_schema as O  # noqa: E402
from src.extract import samples as X  # noqa: E402
from src.schema import categories as C  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N, SEED_SAMPLES, SEED_PICK, TODAY = 420, 20261215, 20261217, date(2026, 12, 18)
leaves = {l.code: l for l in C.load()}
prods = X.load_v2_products()
by_pid = {p["product_id"]: p for p in prods}
r = X.SampleRenderer(prods, leaves, seed=SEED_SAMPLES)
samples = r.generate(N)
by_id = {s.sample_id: s for s in samples}

t_rows, g_rows, plan = G.build(samples, leaves, seed=SEED_PICK, label_date="2026-12-17")
gold_rows = [row for row in g_rows if row["label_status"] != "pending"]
rows_by_sid: dict[str, list[dict]] = defaultdict(list)
for row in gold_rows:
    rows_by_sid[row["sample_id"]].append(row)
gold_recs: dict[str, dict] = {}
for sid, rows in rows_by_sid.items():
    s = by_id[sid]
    rec, errs = G.record_from_rows(rows, text=s.text, sheet=s.rows, leaves=leaves)
    assert not errs, errs
    gold_recs[sid] = rec
SIDS = sorted(gold_recs)
n_items = sum(len(gold_recs[s]["items"]) for s in SIDS)
print(f"합성 골드 v0: 입력 {len(SIDS)} · 품목 {n_items} · 기준일 {TODAY} · 전부 합성(실 샘플·실 LLM 출력 0건)")


# ---------------------------------------------------------------------------
# 시스템(예측기) 정의
# ---------------------------------------------------------------------------
def sys_self(s):
    return gold_recs[s.sample_id]


def sys_oracle(s):
    return O.from_gold(s, leaves)[0]


def sys_probe(s):
    return O.from_regex_probe(s)


def sys_probe_merged(s):
    """품목 분리 실패 모사: 텍스트 입력은 품목을 하나로 합침(T2 미분리), 표는 헤더 행 미탐지로 행이 하나 밀림."""
    rec = copy.deepcopy(sys_probe(s))
    if s.text is not None:
        if len(rec["items"]) > 1:
            first = rec["items"][0]
            first["boundary"] = {"evidence": [O.ev_text(s.text, 0, len(s.text))]}
            rec["items"] = [first]
    else:
        for it in rec["items"]:
            for e in it["boundary"]["evidence"]:
                e["row"] = e["row"] + 1 if e["row"] + 1 < len(s.rows) else e["row"]
    return rec


def sys_oracle_month(s):
    """오라클인데 기한을 전부 월 정밀도로 낸 경우(골드가 일 정밀도이면 오답이어야 함 — 비대칭 규칙 확인)."""
    rec = copy.deepcopy(sys_oracle(s))
    for it in rec["items"]:
        f = it["extracted"]["expiry_date"]
        if f.get("value") and f.get("precision") == "day":
            f["value"], f["precision"] = f["value"][:7], "month"
    return rec


def _oracle_price_scaled(k: float):
    def fn(s):
        rec = copy.deepcopy(sys_oracle(s))
        for it in rec["items"]:
            f = it["extracted"]["list_price_krw"]
            if f.get("value"):
                f["value"] = int(round(f["value"] * k))
        return rec
    return fn


def sys_oracle_no_abstain(s):
    """오라클인데 골드가 absent 인 칸에도 합성 정답을 냄(환각 모사) — 등급·포장은 from_gold 가 이미 그렇게 함, 가격·수량도 채운다."""
    rec = copy.deepcopy(sys_oracle(s))
    for it, g in zip(rec["items"], s.golds):
        for f, key in (("list_price_krw", "list_price_krw"), ("quantity_on_hand", "quantity_on_hand")):
            fld = it["extracted"][f]
            if fld.get("value") is None and g.get(key) is not None:
                fld["value"], fld["status"] = g[key], "inferred"
    return rec


SYSTEMS = {
    "self(골드 자신)": sys_self,
    "oracle(D030 합성 정답 전부)": sys_oracle,
    "oracle+기한 월 정밀도": sys_oracle_month,
    "oracle+가격 ×1.04": _oracle_price_scaled(1.04),
    "oracle+가격 ×1.06": _oracle_price_scaled(1.06),
    "oracle+absent 칸 채움": sys_oracle_no_abstain,
    "probe(D029 규칙)": sys_probe,
    "probe+품목 분리 실패": sys_probe_merged,
}


def pairs_for(fn):
    return [(gold_recs[sid], fn(by_id[sid])) for sid in SIDS]


# ---------------------------------------------------------------------------
print("\n§1 허용 오차 규칙 (필드별) — 문서 표 `rules_table.csv`")
rules = pd.DataFrame([{"field": f, "area": "extracted" if f in M.EXTRACTED else "inferred",
                       "group": "numeric" if f in M.NUMERIC_GROUP else ("text" if f in M.TEXT_FIELDS else ("pair" if f == "net_unit" else "inferred")),
                       "rule": M.RULES[f]} for f in M.EXTRACTED + M.INFERRED])
rules.to_csv(OUT / "rules_table.csv", index=False)
for _, x in rules.iterrows():
    print(f"  {x.field:18s} {x.area:9s} {x.group:8s} {x.rule}")

# ---------------------------------------------------------------------------
print("\n§2 골드 칸 부류 — V(값 있음, 정확도 분모) / A(값 없음, 환각 억제 분모) / X(제외)")
cls_rows = []
for sid in SIDS:
    for it in gold_recs[sid]["items"]:
        for f in M.COMPOSITE_EXTRACTED + M.INFERRED:
            area = "extracted" if f in M.EXTRACTED else "inferred"
            cls_rows.append({"field": f, "area": area, "cls": M.cell_class(f, it[area][f]), "status": it[area][f]["status"]})
df_cls = pd.DataFrame(cls_rows)
tab = df_cls.pivot_table(index=["area", "field"], columns="cls", values="status", aggfunc="count", fill_value=0).reset_index()
for c in ("V", "A", "X"):
    if c not in tab:
        tab[c] = 0
tab["halfwidth_90"] = tab.V.apply(lambda n: round(M.halfwidth(int(n)), 3) if n else None)
tab.to_csv(OUT / "cell_table.csv", index=False)
print(tab.to_string(index=False))
nV, nA = int(tab.V.sum()), int(tab.A.sum())
print(f"  합계 V {nV} (추출 {int(tab[tab.area == 'extracted'].V.sum())} · 추론 {int(tab[tab.area == 'inferred'].V.sum())}) · A {nA} · X {int(tab.X.sum())} ; 품목 {n_items} × 필드 15 = {n_items * 15}")
print("  → 구조화 정확도 분모 (a) 추출 V 칸 / (b) 추출+추론 V 칸 ; A 칸은 '환각 없음' 비율로 따로 보고")

# ---------------------------------------------------------------------------
print("\n§3 시스템별 점수 — 구조화 정확도(micro)·묶음·품목 단위·매칭, 입력 단위 클러스터 부트스트랩 95% CI (300회)")
results: dict[str, dict] = {}
sys_rows, field_rows = [], []
for name, fn in SYSTEMS.items():
    a = M.evaluate(pairs_for(fn), n_boot=300)
    results[name] = a
    c = a["composite"]

    def fmt(k):
        v = c[k]
        if v["acc"] is None:
            return "  -  "
        ci = v.get("ci")
        return f"{v['acc']:.3f}" + (f" [{ci[0]:.3f},{ci[1]:.3f}]" if ci else "")

    print(f"  {name:28s} 추출(a) {fmt('extracted'):22s} 추론 {fmt('inferred'):22s} 전체(b) {fmt('all'):22s} 숫자묶음 {fmt('numeric_group'):22s} 텍스트묶음 {c['text_group']['acc']:.3f}"
          f" | 환각없음 추출 {c['abstain_extracted']['acc']:.3f} 추론 {c['abstain_inferred']['acc']:.3f} | 품목 전부정답 {c['item_all_valued']['acc']:.3f} 엄격 {c['item_strict']['acc']:.3f}"
          f" | 매칭 {a['match']['match_rate']:.3f} 허위 {a['match']['spurious_rate']:.3f}")
    sys_rows.append({"system": name, **{k: c[k]["acc"] for k in c}, **{f"{k}_lo": c[k].get("ci", (None, None))[0] for k in ("extracted", "inferred", "all", "numeric_group")},
                     **{f"{k}_hi": c[k].get("ci", (None, None))[1] for k in ("extracted", "inferred", "all", "numeric_group")},
                     "match_rate": a["match"]["match_rate"], "spurious_rate": a["match"]["spurious_rate"]})
    for f, d in a["fields"].items():
        field_rows.append({"system": name, "field": f, **d})
pd.DataFrame(sys_rows).to_csv(OUT / "system_table.csv", index=False)
df_field = pd.DataFrame(field_rows)
df_field.to_csv(OUT / "field_table.csv", index=False)

print("\n  필드별 V 정확도 (n_V) — oracle / probe / oracle+월 / oracle+×1.06 / probe+분리실패")
show = ["oracle(D030 합성 정답 전부)", "probe(D029 규칙)", "oracle+기한 월 정밀도", "oracle+가격 ×1.06", "probe+품목 분리 실패"]
for f in M.COMPOSITE_EXTRACTED + M.INFERRED:
    cells = []
    for sname in show:
        d = results[sname]["fields"][f]
        cells.append(f"{d['acc']:.3f}" if d["acc"] is not None else "  -  ")
    d0 = results[show[0]]["fields"][f]
    extra = ""
    if f == "condition_grade":
        extra = f" ±1등급 oracle {d0.get('within1'):.3f}" if d0.get("within1") is not None else ""
    if f == "category_code":
        extra = f" Top-3 oracle {d0.get('top3'):.3f}" if d0.get("top3") is not None else ""
    print(f"    {f:18s} n_V {d0['n_valued']:3d} n_A {d0['n_abstain']:3d} | " + " / ".join(cells) + f" | 환각없음 oracle {d0['abstain_acc'] if d0['abstain_acc'] is None else round(d0['abstain_acc'], 3)} probe {results[show[1]]['fields'][f]['abstain_acc'] if results[show[1]]['fields'][f]['abstain_acc'] is None else round(results[show[1]]['fields'][f]['abstain_acc'], 3)}{extra}")

print("\n  읽는 법:")
o, om, p6, p4, ona = (results[k] for k in ("oracle(D030 합성 정답 전부)", "oracle+기한 월 정밀도", "oracle+가격 ×1.06", "oracle+가격 ×1.04", "oracle+absent 칸 채움"))
print(f"    - oracle 이 1.0 이 아닌 이유: 골드가 표의 상태/포장 열을 갈랐는데(D031 원칙 3) 오라클은 한 구절을 둘에 복사 → condition_text {o['fields']['condition_text']['acc']:.3f}·packaging_text {o['fields']['packaging_text']['acc']:.3f} ;"
      f" 묘사 없는 품목에도 등급을 냄 → 추론 환각없음 {o['composite']['abstain_inferred']['acc']:.3f} (A 칸 {o['composite']['abstain_inferred']['n']})")
print(f"    - 기한 비대칭 규칙: 골드 day 인데 월만 내면 오답 → expiry {o['fields']['expiry_date']['acc']:.3f} → {om['fields']['expiry_date']['acc']:.3f}")
print(f"    - 가격 ±5% 경계: ×1.04 {p4['fields']['list_price_krw']['acc']:.3f} / ×1.06 {p6['fields']['list_price_krw']['acc']:.3f}")
print(f"    - absent 칸 채움(환각): V 정확도는 그대로({ona['composite']['extracted']['acc']:.3f}) 지만 환각없음 추출 {o['composite']['abstain_extracted']['acc']:.3f} → {ona['composite']['abstain_extracted']['acc']:.3f}, 품목 엄격 {o['composite']['item_strict']['acc']:.3f} → {ona['composite']['item_strict']['acc']:.3f}")

# 클러스터 CI vs 품목 CI
cells_probe = []
for g, p in pairs_for(sys_probe):
    cells_probe += M.score_pair(g, p)
ci_item = M.item_bootstrap_ci(cells_probe, M.NUMERIC_GROUP)
ci_clu = results["probe(D029 규칙)"]["composite"]["numeric_group"]["ci"]
print(f"\n  CI 폭 비교(probe 숫자묶음): 칸 단위 부트스트랩 [{ci_item[0]:.3f},{ci_item[1]:.3f}] 폭 {ci_item[1] - ci_item[0]:.3f} vs 입력 클러스터 [{ci_clu[0]:.3f},{ci_clu[1]:.3f}] 폭 {ci_clu[1] - ci_clu[0]:.3f} (배율 {(ci_clu[1] - ci_clu[0]) / (ci_item[1] - ci_item[0]):.2f})")

# fig1
fig, ax = plt.subplots(figsize=(10, 4))
fields = M.COMPOSITE_EXTRACTED + M.INFERRED
xs = np.arange(len(fields))
for i, (sname, col) in enumerate(zip(["oracle(D030 합성 정답 전부)", "probe(D029 규칙)", "probe+품목 분리 실패"], ["#4c72b0", "#dd8452", "#c44e52"])):
    ys = [results[sname]["fields"][f]["acc"] or 0 for f in fields]
    ax.bar(xs + (i - 1) * 0.27, ys, 0.27, label=sname, color=col)
ax.set_xticks(xs); ax.set_xticklabels(fields, rotation=40, ha="right", fontsize=8)
ax.axhline(0.9, ls="--", c="gray", lw=0.8); ax.text(len(fields) - 0.5, 0.91, "목표 .90", fontsize=8, ha="right", color="gray")
ax.set_ylabel("V 칸 정확도"); ax.set_title("D031b 필드별 구조화 정확도 — 합성 골드 v0 (141 품목), LLM 없음")
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(OUT / "fig1_field_accuracy.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------------------
print("\n§4 분모 선택이 점수를 어떻게 바꾸나 — 12-15 질문 5 (a) 추출만 / (b) 추출+추론, 그리고 '묘사 없는 등급도 정답으로 치면'")
alt_gold = {sid: sys_oracle(by_id[sid]) for sid in SIDS}      # 합성 정답을 전부 골드로 쓰는 대안(묘사 없어도 등급 정답)
den_rows = []
for name in ("oracle(D030 합성 정답 전부)", "probe(D029 규칙)"):
    fn = SYSTEMS[name]
    a = results[name]["composite"]
    b = M.evaluate([(alt_gold[sid], fn(by_id[sid])) for sid in SIDS], n_boot=0)["composite"]
    den_rows.append({"system": name, "a_extracted": a["extracted"]["acc"], "b_all": a["all"]["acc"], "inferred": a["inferred"]["acc"],
                     "alt_gold_all": b["all"]["acc"], "alt_gold_inferred": b["inferred"]["acc"], "n_V_all": a["all"]["n"], "n_V_alt": b["all"]["n"]})
    print(f"  {name:28s} (a) 추출 {a['extracted']['acc']:.3f} (n {a['extracted']['n']}) · (b) 전체 {a['all']['acc']:.3f} (n {a['all']['n']}) · 추론만 {a['inferred']['acc']:.3f}"
          f" | 묘사 없는 등급을 정답으로 치면 전체 {b['all']['acc']:.3f} (n {b['all']['n']}) 추론 {b['inferred']['acc']:.3f}")
pd.DataFrame(den_rows).to_csv(OUT / "denominator_table.csv", index=False)
print("  → (b) 는 추론 5 필드가 품목마다 거의 다 V 라(소분류·브랜드 등급·정상가 근거는 항상) 전체의 .44 를 차지해 규칙 추출기의 점수를 반으로 깎고, 반대로 묘사 없는 등급을 정답으로 넣으면 오라클 점수가 오른다 — 분모 정의가 점수 자체를 바꾼다")

# ---------------------------------------------------------------------------
print("\n§5 품목 매칭 — boundary IoU ≥ 0.5(텍스트) / 같은 행(표), 매칭 실패 품목의 V 칸은 오답")
for name in ("probe(D029 규칙)", "probe+품목 분리 실패"):
    a = results[name]
    by_type = defaultdict(lambda: [0, 0])
    for sid in SIDS:
        s = by_id[sid]
        m = M.match_items(gold_recs[sid], SYSTEMS[name](s))
        by_type[s.input_type][0] += len(m["pairs"]); by_type[s.input_type][1] += len(gold_recs[sid]["items"])
    print(f"  {name:22s} 매칭 {a['match']['match_rate']:.3f} 허위 {a['match']['spurious_rate']:.3f} · 유형별 " + " ".join(f"{t} {v[0]}/{v[1]}" for t, v in sorted(by_type.items()))
          + f" · 숫자묶음 {a['composite']['numeric_group']['acc']:.3f} (매칭 실패를 제외하면 {M.evaluate(pairs_for(SYSTEMS[name]), unmatched='drop', n_boot=0)['composite']['numeric_group']['acc']:.3f})")
print("  → 품목 분리 실패는 '제외' 가 아니라 오답으로 흘러야 파이프라인 정확도가 된다(unmatched='wrong' 기본). 합성 골드에선 프로브와 골드가 같은 분리 규칙을 써서 매칭 1.0 — 실 LLM 출력에서 처음 의미를 가진다")

# ---------------------------------------------------------------------------
print("\n§6 매입가 산정 자동화율 — 단계 S1 품목 매칭 → S2 product.json 등록(D003 검증) → S3 Re-Flow v0 매입가(manual_review=False)")
doc = SRC.load_sources()
per_cat = SRC.coverage(doc, SRC.load_categories())
auto_plat = {s["platform"] for s in doc["sources"] if s["access"] in ("api", "file") and s["tos_status"] == "clear"}
covered_new = {code for code, rr in per_cat.items() if set(rr["new"]["platforms"].get("clear", [])) & auto_plat}
print(f"  시세 대체(12-16 질문 8 (a)) 가정: D016 clear 자동 소스가 덮는 소분류 {len(covered_new)}/30 (신품 기준) ; '네이버 허용' 은 30/30")
scen = {"시세 없음": lambda g: None,
        "D016 clear 자동 소스": lambda g: by_pid[g["product_id"]]["list_price_krw"] if by_pid[g["product_id"]]["category_code"] in covered_new else None,
        "전 소분류 시세(네이버 허용)": lambda g: by_pid[g["product_id"]]["list_price_krw"]}
auto_rows = []
for sname in ("self(골드 자신)", "probe(D029 규칙)"):
    for scn, fb in scen.items():
        st_rows = []
        for sid in SIDS:
            s = by_id[sid]
            prec = SYSTEMS[sname](s)
            m = M.match_items(gold_recs[sid], prec)
            pof = dict(m["pairs"])
            for gi, g in enumerate(s.golds):
                it = prec["items"][pof[gi]] if gi in pof else None
                src = by_pid[g["product_id"]]
                st_rows.append(M.automation_stages(it, product_id=g["product_id"], acquired_date=src["acquired_date"], leaves=leaves, today=TODAY, price_fallback_krw=fb(g)))
        a_all, a_pr = M.automation_rate(st_rows, "all"), M.automation_rate(st_rows, "priced")
        label = "골드(입력 정보 상한)" if sname.startswith("self") else "probe(규칙 하한)"
        print(f"  {label:18s} {scn:16s} 분모(a) 전체 {a_all['n']:3d}: S1 {a_all['S1_matched']:.3f} S2 {a_all['S2_product_ok']:.3f} S3 {a_all['S3_buy_price']:.3f} | 분모(b) 가격 확보 {a_pr['n']:3d}: S3 {a_pr['S3_buy_price'] if a_pr['S3_buy_price'] is None else round(a_pr['S3_buy_price'], 3)}"
              f" | 탈락 사유 " + "; ".join(f"{k} {v}" for k, v in a_all["reasons"].most_common(4)))
        auto_rows.append({"system": label, "scenario": scn, "n_all": a_all["n"], "S1": a_all["S1_matched"], "S2": a_all["S2_product_ok"], "S3_all": a_all["S3_buy_price"],
                          "n_priced": a_pr["n"], "S3_priced": a_pr["S3_buy_price"], "reasons": dict(a_all["reasons"].most_common(6))})
df_auto = pd.DataFrame(auto_rows)
df_auto.to_csv(OUT / "automation_table.csv", index=False)
print("  → 골드 상한에서도 S3 가 .5 안팎인 이유: 묘사 없는 품목(.25)은 condition_grade 가 없어 D003 등록이 안 되고, 기한 필수 소분류에서 기한 없음, 수량 없음 .08. 즉 자동화율 80% 는 추출 정확도보다 '입력에 없는 정보를 어떻게 채우나'(시세 조회·기본 등급·확인 질문) 가 좌우한다")

fig, ax = plt.subplots(figsize=(8, 3.8))
d = df_auto[df_auto.system.str.startswith("골드")]
w = 0.25
for i, (_, x) in enumerate(d.iterrows()):
    ax.bar(np.arange(3) + (i - 1) * w, [x.S1, x.S2, x.S3_all], w, label=x.scenario)
ax.set_xticks(range(3)); ax.set_xticklabels(["S1 품목 매칭", "S2 등록 가능(D003)", "S3 v0 매입가"])
ax.axhline(0.8, ls="--", c="gray", lw=0.8); ax.text(2.4, 0.81, "목표 .80", fontsize=8, ha="right", color="gray")
ax.set_ylim(0, 1.05); ax.set_ylabel("통과 비율(분모 전체 141)"); ax.set_title("D031b 매입가 자동화 단계 — 골드(입력 정보 상한), 시세 대체 시나리오 3")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig2_automation_funnel.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------------------
print("\n§7 표본 수 보정 — 12-17 질문 10 의 (a) 100 입력 / (b) 50 입력 과대 표집 / (c) 숫자 필드 묶음")


def v_counts(chosen: list[X.Sample]) -> Counter:
    cnt = Counter()
    for s in chosen:
        rec = O.from_gold(s, leaves)[0]
        for it, pres in zip(rec["items"], s.presence):
            for f in M.COMPOSITE_EXTRACTED + M.INFERRED:
                area = "extracted" if f in M.EXTRACTED else "inferred"
                fld = it[area][f]
                if f in ("condition_grade", "packaging_state") and it["extracted"]["condition_text"]["status"] == "absent":
                    continue              # D031 원칙 1: 묘사 없으면 등급 absent
                if M.cell_class(f, fld) == "V":
                    cnt[f] += 1
        cnt["_items"] += len(rec["items"])
    return cnt


def oversample(samples, allocation, seed, key_fields=("expiry_date", "net_content", "unit_count")):
    """(b) 유형×잡음 할당은 D031 과 같게 두고, 각 칸에서 key_fields 가 적힌 품목이 많은 입력부터 고른다(동점은 seed 로)."""
    rng = np.random.default_rng(seed)
    pool = defaultdict(list)
    for s in samples:
        pool[(s.input_type, s.noise)].append(s)
    chosen = []
    for t, n in allocation.items():
        if t not in X.RENDERED_TYPES:
            continue
        counts = [int(round(n * q)) for q in G.NOISE_RATIO]
        counts[0] += n - sum(counts)
        for lv, k in enumerate(counts):
            cand = list(pool[(t, lv)])
            score = [sum(p[f] in ("explicit", "vague") for p in s.presence for f in key_fields) + rng.random() * 0.01 for s in cand]
            order = np.argsort(score)[::-1]
            chosen += [cand[i] for i in order[:k]]
    return chosen


base_chosen, _ = G.select_samples(samples, seed=SEED_PICK)
alloc2 = {k: 2 * v for k, v in G.ALLOCATION.items()}
double_chosen, _ = G.select_samples(samples, allocation=alloc2, seed=SEED_PICK)
over_chosen = oversample(samples, G.ALLOCATION, SEED_PICK)
plans = {"D031 50 입력(44 합성)": base_chosen, "(a) 100 입력(88 합성)": double_chosen, "(b) 50 입력 과대 표집": over_chosen}
counts = {k: v_counts(v) for k, v in plans.items()}
ss_rows = []
print(f"  {'필드':18s} " + " | ".join(f"{k:>26s}" for k in plans) + "   (n_V · ±반폭 @.90)")
for f in M.COMPOSITE_EXTRACTED + M.INFERRED:
    cells = []
    row = {"field": f}
    for k, c in counts.items():
        n = c[f]
        h = M.halfwidth(n)
        cells.append(f"{n:4d} · ±{h:.3f}" if h else f"{n:4d} ·    -  ")
        row[f"{k}_n"] = n; row[f"{k}_hw"] = h
    ss_rows.append(row)
    print(f"  {f:18s} " + " | ".join(f"{x:>26s}" for x in cells))
for k, c in counts.items():
    n = sum(c[f] for f in M.NUMERIC_GROUP)
    ss_rows.append({"field": f"(c) 숫자 묶음 5", f"{k}_n": n, f"{k}_hw": M.halfwidth(n)})
print(f"  {'(c) 숫자 묶음 5':18s} " + " | ".join(f"{sum(c[f] for f in M.NUMERIC_GROUP):4d} · ±{M.halfwidth(sum(c[f] for f in M.NUMERIC_GROUP)):.3f}".rjust(26) for c in counts.values()))
print(f"  품목 수: " + " · ".join(f"{k} {c['_items']}" for k, c in counts.items()) + f" ; ±.05 에 필요한 n_V = {M.n_for_halfwidth(0.05)}")
pd.DataFrame(ss_rows).to_csv(OUT / "sample_size_table.csv", index=False)
ok = {k: [f for f in M.COMPOSITE_EXTRACTED + M.INFERRED if c[f] >= M.n_for_halfwidth(0.05)] for k, c in counts.items()}
print("  ±.05 충족 필드 수: " + " · ".join(f"{k} {len(v)}/15" for k, v in ok.items()))
print("  → (b) 과대 표집은 기한·내용량·묶음 수를 올리지만 할당을 유형×잡음으로 묶어 둔 채라 한계가 있고 입력 분포도 왜곡한다(기한 있는 입력이 과대) ; (a) 100 입력이 가장 단순하고, (c) 묶음은 분모만 키울 뿐 필드별 판정은 못 한다")

fig, ax = plt.subplots(figsize=(9, 3.8))
fields_num = M.NUMERIC_GROUP + ["brand_name", "condition_text"]
xs = np.arange(len(fields_num))
for i, (k, c) in enumerate(counts.items()):
    ax.bar(xs + (i - 1) * 0.27, [M.halfwidth(c[f]) or 0 for f in fields_num], 0.27, label=k)
ax.axhline(0.05, ls="--", c="gray", lw=0.8); ax.text(len(fields_num) - 0.5, 0.052, "±.05", fontsize=8, ha="right", color="gray")
ax.set_xticks(xs); ax.set_xticklabels(fields_num, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("95% 반폭 @ 정확도 .90"); ax.set_title("D031b 표본 수 — 필드별 신뢰구간 반폭, 세 배분안")
ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig3_sample_size.png", dpi=130); plt.close(fig)

print("\n끝 — 전부 합성. LLM 추출기 출력은 아직 없고, 위 수치는 지표 정의가 기대대로 움직이는지(오라클 1.0 근처·규칙 하한·변형에 반응) 확인한 것이다.")
