"""D031 점검 스크립트 (2026-12-17) — 추출 평가용 골드셋 템플릿·합성 골드 v0·왕복 변환기·점검기·선채움·일치도·표본 수.

실행: python research/2026-12-17/gold_check.py > research/2026-12-17/gold_check.txt
전부 합성: D029 샘플(seed 20261215, 합성 v2 상품 역렌더링)에서 추첨(seed 20261217). 실제 소상공인 입력·실제 사람 라벨 아님.
§5 의 '두 번째 라벨러' 는 오라클 행을 규칙으로 흐트러뜨린 시뮬레이션이다.
"""
from __future__ import annotations

import copy
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.extract import gold as G  # noqa: E402
from src.extract import output_schema as O  # noqa: E402
from src.extract import samples as X  # noqa: E402
from src.schema import categories as C  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N, SEED_SAMPLES, SEED_PICK = 420, 20261215, 20261217
leaves = {l.code: l for l in C.load()}
r = X.SampleRenderer(X.load_v2_products(), leaves, seed=SEED_SAMPLES)
samples = r.generate(N)
by_id = {s.sample_id: s for s in samples}
V = O._validator(O.load_schema())

t_rows, g_rows, plan = G.build(samples, leaves, seed=SEED_PICK, label_date="2026-12-17")
gold = [row for row in g_rows if row["label_status"] != "pending"]
pending = [row for row in g_rows if row["label_status"] == "pending"]
print(f"D029 샘플 풀 {N} · 추첨 seed {SEED_PICK} · 골드 v0 행 {len(g_rows)} = 합성 품목 {len(gold)} + 실 샘플 자리 {len(pending)} · 템플릿 열 {len(G.COLUMNS)} · 전부 합성")

# ---------------------------------------------------------------------------
print("\n§0 배분 계획 (D029 §6 50건 = 입력 수, 잡음 4:4:2, 혼동 케이스 ≥5)")
alloc = []
chosen_ids = sorted({row["sample_id"] for row in gold})
chosen = [by_id[i] for i in chosen_ids]
for t, n in G.ALLOCATION.items():
    ss = [s for s in chosen if s.input_type == t]
    items = sum(len(s.golds) for s in ss)
    noise = Counter(s.noise for s in ss)
    conf = sum(G.is_confusion(s) for s in ss)
    alloc.append({"input_type": t, "name": X.INPUT_TYPES[t]["name"], "n_inputs": n, "rendered": t in X.RENDERED_TYPES,
                  "noise0": noise[0], "noise1": noise[1], "noise2": noise[2], "n_items": items, "confusion_inputs": conf,
                  "pool": sum(s.input_type == t for s in samples)})
    print(f"  {t:3s} {X.INPUT_TYPES[t]['name']:14s} 입력 {n:2d} (잡음 {noise[0]}/{noise[1]}/{noise[2]}) 품목 {items:3d} 혼동 {conf} 풀 {alloc[-1]['pool']}")
df_alloc = pd.DataFrame(alloc)
df_alloc.to_csv(OUT / "allocation_table.csv", index=False)
n_conf_all = sum(G.is_confusion(s) for s in samples)
print(f"  합계 입력 {df_alloc.n_inputs.sum()} (렌더 {df_alloc[df_alloc.rendered].n_inputs.sum()} + 실 샘플 자리 {df_alloc[~df_alloc.rendered].n_inputs.sum()}) · 합성 품목 {df_alloc.n_items.sum()} · 혼동 입력 {plan['confusion']} (풀 전체 {n_conf_all}/{N} = {n_conf_all / N:.2f})")
print(f"  품목 수가 표(S*)에 몰림: S1~S3 {df_alloc[df_alloc.input_type.str.startswith('S')].n_items.sum()} / {df_alloc.n_items.sum()} = {df_alloc[df_alloc.input_type.str.startswith('S')].n_items.sum() / df_alloc.n_items.sum():.2f} (입력 수로는 14/44)")

fig, ax = plt.subplots(figsize=(8, 3.6))
d = df_alloc[df_alloc.rendered]
ax.bar(d.input_type, d.noise0, label="잡음 0", color="#4c72b0")
ax.bar(d.input_type, d.noise1, bottom=d.noise0, label="잡음 1", color="#dd8452")
ax.bar(d.input_type, d.noise2, bottom=d.noise0 + d.noise1, label="잡음 2", color="#55a868")
ax2 = ax.twinx()
ax2.plot(d.input_type, d.n_items, "k.--", label="품목 수")
ax.set_ylabel("입력 수"); ax2.set_ylabel("품목 수(행)")
ax.set_title("D031 골드 v0 배분 — 입력 44 (합성) + 사진·혼합 6 (실 샘플 자리)")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig1_allocation.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------------------
print("\n§1 템플릿 — 열 구성과 라벨 부담")
meta, ext, inf = len(G.META_COLS), sum(3 + (f in G.PRECISION_FIELDS) for f in G.EXTRACTED), 2 * len(G.INFERRED)
print(f"  열 {len(G.COLUMNS)} = 메타 {meta} + 추출 11 × (value·status·evidence [+precision 5]) {ext} + 추론 5 × (value·status) {inf} ; D030 평면 추정 ≈92 열 → {len(G.COLUMNS)}")
label_cols = [c for c in G.COLUMNS if c not in G.META_COLS]
fill = Counter(); per_type = defaultdict(list)
for row in gold:
    k = sum(bool(row[c]) for c in label_cols)
    per_type[row["input_type"]].append(k)
    for c in label_cols:
        fill[c] += bool(row[c])
tot_cells = len(gold) * len(label_cols)
filled = sum(fill.values())
print(f"  합성 골드 품목 {len(gold)} × 라벨 열 {len(label_cols)} = {tot_cells} 칸 중 채워진 칸 {filled} ({filled / tot_cells:.2f}) — 품목당 중앙값 {int(np.median([k for v in per_type.values() for k in v]))} 칸")
for t in X.RENDERED_TYPES:
    v = per_type[t]
    print(f"    {t}: 품목당 채운 칸 평균 {np.mean(v):.1f} (min {min(v)} max {max(v)})")
status_only = sum(fill[f"{f}_status"] for f in G.EXTRACTED + G.INFERRED)
print(f"  status 칸은 항상 채움 {status_only} ({status_only / len(gold):.0f}/품목) → 기본값 absent 로 두면 사람 입력은 {filled - status_only} 칸 ≈ 품목당 {(filled - status_only) / len(gold):.1f}")
st_dist = {f: Counter(row[f"{f}_status"] for row in gold) for f in G.EXTRACTED + G.INFERRED}
df_st = pd.DataFrame(st_dist).T.fillna(0).astype(int)
df_st.to_csv(OUT / "status_table.csv")
print("  status 분포(합성 골드):")
for f in G.EXTRACTED + G.INFERRED:
    print(f"    {f:18s} " + " ".join(f"{k} {v}" for k, v in st_dist[f].most_common()))
n_cond_absent = sum(row["condition_text_status"] == "absent" for row in gold)
print(f"  상태·포장 묘사 없는 품목 {n_cond_absent}/{len(gold)} = {n_cond_absent / len(gold):.2f} → condition_grade·packaging_state absent(평가 제외; 합성 정답은 있으나 입력에서 알 수 없으므로 버림)")

# ---------------------------------------------------------------------------
print("\n§2 라벨 점검기 — 합성 골드 통과 + 음성 시험")
n_err = 0
for row in gold:
    text, sheet = G.source_for(row, by_id)
    n_err += len(G.check_row(row, text=text, sheet=sheet, leaves=leaves))
print(f"  합성 골드 {len(gold)} 행 점검 오류 {n_err} · 실 샘플 자리 {len(pending)} 행(pending) 오류 {sum(len(G.check_row(p)) for p in pending)}")
base = next(row for row in gold if row["input_type"] == "T1" and row["expiry_date_precision"] == "day" and row["list_price_krw_status"] == "extracted" and row["net_unit_status"] == "extracted")
btext, bsheet = G.source_for(base, by_id)
neg = {
    "status 오타": {"name_status": "extraced"},
    "extracted 인데 evidence 비움": {"quantity_on_hand_evidence": ""},
    "absent 인데 value 있음": {"brand_name_status": "absent"},
    "evidence 가 원문에 없음": {"name_evidence": "없는문자열"},
    "precision 오타": {"expiry_date_precision": "days"},
    "월 정밀도인데 일 단위 값": {"expiry_date_precision": "month"},
    "enum 밖(net_unit)": {"net_unit_value": "개"},
    "net_content 만 있고 unit 없음": {"net_content_value": "3", "net_content_status": "extracted", "net_content_evidence": base["quantity_on_hand_evidence"], "net_unit_value": "", "net_unit_status": "absent"},
    "추론 영역에 extracted": {"category_code_status": "extracted"},
    "없는 소분류 코드": {"category_code_value": "ZZ-ZZ-ZZZ"},
    "묘사 없이 등급 추론(note 없음)": {"condition_text_status": "absent", "condition_text_value": "", "condition_text_evidence": "", "note": ""},
    "label_status 오타": {"label_status": "done"},
    "숫자 칸에 문자": {"list_price_krw_value": "구만원"},
}
caught = 0
for name, patch in neg.items():
    row = dict(base); row.update(patch)
    errs = G.check_row(row, text=btext, sheet=bsheet, leaves=leaves)
    caught += bool(errs)
    print(f"  {'잡힘' if errs else '통과(문제)'} — {name}: {errs[0] if errs else ''}")
print(f"  음성 시험 {caught}/{len(neg)}")

# ---------------------------------------------------------------------------
print("\n§3 왕복 변환 — 평면 행 → D030 레코드(검증) → 평면 행, 근거 위치 복원")
grp = defaultdict(list)
for row in gold:
    grp[row["sample_id"]].append(row)


def roundtrip(widen: bool):
    conv_err = Counter(); val_fail = 0; exact = Counter(); total = Counter(); col_diff = Counter()
    for sid, rs in grp.items():
        s = by_id[sid]
        if not widen:
            orc, _ = O.from_gold(s, leaves)
            rs = G.rows_from_record(orc, origin="synth", labeler="oracle", label_date="2026-12-17")
            G._split_sheet_condition_cols(rs, s)
            for row in rs:
                if row["condition_text_status"] == "absent":
                    for f in ("condition_grade", "packaging_state"):
                        row[f"{f}_value"], row[f"{f}_status"] = "", "absent"
        rec, errs = G.record_from_rows(rs, text=s.text, sheet=s.rows, leaves=leaves)
        for e in errs:
            conv_err[e.split(": ", 1)[1].split(" ")[0]] += 1
        ve, _ = O.validate(rec, V, leaves)
        val_fail += bool(ve)
        back = G.rows_from_record(rec, origin="synth", labeler="oracle", label_date="2026-12-17", widen=None)
        for a, b in zip(sorted(rs, key=lambda x: int(x["item_index"])), back):
            for c in label_cols:
                if c.endswith("_evidence"):
                    continue
                col_diff[c] += a[c] != b[c]
        orc, _ = O.from_gold(s, leaves)
        if widen:
            orc = G._widen_record_evidence(orc, s.text, s.rows)
        mod = "text" if s.text is not None else "sheet"
        for a, b in zip(rec["items"], orc["items"]):
            for f in G.EXTRACTED:
                if f in ("condition_text", "packaging_text") and mod == "sheet":
                    continue           # S1 은 상태·포장 열 분리로 오라클과 일부러 다르다
                key = (lambda e: (e.get("start"), e.get("end"))) if mod == "text" else (lambda e: (e.get("row"), e.get("col"), e["text"]))
                ea = [key(e) for e in a["extracted"][f]["evidence"]]; eb = [key(e) for e in b["extracted"][f]["evidence"]]
                if eb:
                    total[(mod, f)] += 1; exact[(mod, f)] += ea == eb
    return conv_err, val_fail, exact, total, col_diff


for widen in (False, True):
    conv_err, val_fail, exact, total, col_diff = roundtrip(widen)
    tag = "단위 토큰까지 넓힌 근거('3개','73,100원')" if widen else "숫자만 근거('3','73100')"
    print(f"  [{tag}] 변환 오류 {sum(conv_err.values())} {dict(conv_err) if conv_err else ''} · 스키마 검증 실패 레코드 {val_fail}/{len(grp)} · value/status/precision 열 불일치 {sum(col_diff.values())}")
    rows_tab = []
    for mod in ("text", "sheet"):
        for f in G.EXTRACTED:
            if total[(mod, f)]:
                rows_tab.append({"widen": widen, "modality": mod, "field": f, "n": total[(mod, f)], "exact": exact[(mod, f)] / total[(mod, f)]})
    dft = pd.DataFrame(rows_tab)
    for mod in ("text", "sheet"):
        d = dft[dft.modality == mod]
        worst = d.sort_values("exact").head(4)
        print(f"    {mod}: 근거 위치 정확 복원 {(d.n * d.exact).sum():.0f}/{d.n.sum()} = {(d.n * d.exact).sum() / d.n.sum():.3f} ; 최저 " + ", ".join(f"{x.field} {x.exact:.2f}({x.n})" for x in worst.itertuples()))
    if widen:
        dft.to_csv(OUT / "roundtrip_table.csv", index=False)
        df_w = dft
    else:
        df_nw = dft
fig, ax = plt.subplots(figsize=(8, 3.6))
d1 = df_nw[df_nw.modality == "text"].set_index("field"); d2 = df_w[df_w.modality == "text"].set_index("field")
idx = [f for f in G.EXTRACTED if f in d1.index]
xx = np.arange(len(idx))
ax.bar(xx - 0.2, d1.loc[idx, "exact"], 0.4, label="숫자만 근거", color="#c44e52")
ax.bar(xx + 0.2, d2.loc[idx, "exact"], 0.4, label="단위 토큰까지", color="#4c72b0")
ax.set_xticks(xx); ax.set_xticklabels(idx, rotation=30, ha="right", fontsize=8); ax.set_ylim(0, 1.05)
ax.set_ylabel("근거 위치 정확 복원율"); ax.set_title("텍스트 입력 — 평면 근거 문자열 → 원문 위치 복원 (합성 골드 v0)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig2_roundtrip.png", dpi=130); plt.close(fig)

# ---------------------------------------------------------------------------
print("\n§4 선채움 — 규칙 프로브(D029)로 미리 채우면 사람은 확인만 하면 되는 칸")
pre = []
for sid, rs in grp.items():
    s = by_id[sid]
    prec = O.from_regex_probe(s)
    prow = G.rows_from_record(prec, origin="synth", labeler="regex_probe", widen=(s.text, s.rows))
    for a, b in zip(sorted(rs, key=lambda x: int(x["item_index"])), prow):
        for f in ("unit_count", "net_content", "net_unit", "quantity_on_hand", "list_price_krw", "expiry_date"):
            g_has = a[f"{f}_status"] in ("extracted", "vague")
            p_has = b[f"{f}_status"] == "extracted"
            same = False
            if g_has and p_has and a[f"{f}_value"]:
                try:
                    same = bool(O.field_match(f, {"value": G._parse_value(f, b[f"{f}_value"]), "precision": b.get(f"{f}_precision") or "day"}, G._parse_value(f, a[f"{f}_value"])))
                except ValueError:
                    same = False
            ev_same = g_has and p_has and a[f"{f}_evidence"].replace(" ", "") == b[f"{f}_evidence"].replace(" ", "")
            pre.append({"type": a["input_type"], "field": f, "gold_has": g_has, "probe_has": p_has, "value_ok": same, "evidence_ok": ev_same,
                        "status_ok": (a[f"{f}_status"] == "extracted") == p_has})
dfp = pd.DataFrame(pre)
tab = []
for f, d in dfp.groupby("field", sort=False):
    g = d[d.gold_has]
    tab.append({"field": f, "n_gold": len(g), "probe_recall": g.probe_has.mean(), "value_ok": g.value_ok.mean(), "evidence_ok": g.evidence_ok.mean(),
                "status_ok_all": d.status_ok.mean(), "false_fill": d[~d.gold_has].probe_has.mean() if (~d.gold_has).any() else 0.0})
    print(f"  {f:18s} 골드 {len(g):3d}: 프로브 채움 {g.probe_has.mean():.2f} · 값 일치 {g.value_ok.mean():.2f} · 근거 일치 {g.evidence_ok.mean():.2f} · status 일치(전 품목) {d.status_ok.mean():.2f} · 골드 없는데 채움 {tab[-1]['false_fill']:.2f}")
dft = pd.DataFrame(tab); dft.to_csv(OUT / "prefill_table.csv", index=False)
num_cells = dfp[dfp.gold_has]
print(f"  숫자·날짜 6 필드 합계: 골드 값 {len(num_cells)} 칸 중 선채움 값 정확 {num_cells.value_ok.sum()} ({num_cells.value_ok.mean():.2f}) → 사람은 {len(num_cells) - num_cells.value_ok.sum()} 칸 고침 + 전부 확인 ; 텍스트 필드(name·brand·variant·묘사)와 추론 5 는 선채움 없음")
by_t = dfp[dfp.gold_has].groupby("type").value_ok.mean()
print("  유형별 선채움 정확: " + " ".join(f"{t} {v:.2f}" for t, v in by_t.items()))

# ---------------------------------------------------------------------------
print("\n§5 라벨러 일치도 — 시뮬레이션(두 번째 라벨러 = 오라클 행을 규칙으로 흐트러뜨림, 실제 사람 아님)")
rng = np.random.default_rng(7)
sim = copy.deepcopy(gold)
n_pert = Counter()
for row in sim:
    row["labeler"] = "sim-B"
    for f in G.EXTRACTED:
        if row[f"{f}_status"] == "extracted" and rng.random() < 0.05:        # status 를 inferred 로 (근거 그대로)
            row[f"{f}_status"] = "inferred"; n_pert["status→inferred"] += 1
        if row[f"{f}_evidence"] and rng.random() < 0.10:                     # 근거 띄어쓰기 바꿔 적음
            row[f"{f}_evidence"] = row[f"{f}_evidence"].replace(" ", ""); n_pert["근거 공백 제거"] += 1
    if row["list_price_krw_value"] and rng.random() < 0.10:                  # 가격을 만원 반올림으로 적음(±5% 안)
        row["list_price_krw_value"] = str(int(round(int(row["list_price_krw_value"]) / 1000) * 1000)); n_pert["가격 천원 반올림"] += 1
    if row["expiry_date_value"] and len(row["expiry_date_value"]) == 10 and rng.random() < 0.10:   # 일 → 월 정밀도
        row["expiry_date_value"], row["expiry_date_precision"] = row["expiry_date_value"][:7], "month"; n_pert["기한 월 정밀도"] += 1
    if row["condition_grade_value"] and rng.random() < 0.15:                 # 등급 한 단계 다르게
        order = "SABC"; i = order.index(row["condition_grade_value"]); row["condition_grade_value"] = order[min(3, i + 1)] if i < 3 else "B"; n_pert["등급 1단계"] += 1
    if row["category_code_value"] and rng.random() < 0.10:                   # 같은 중분류 안 다른 소분류
        sib = [c for c in leaves if c[:5] == row["category_code_value"][:5] and c != row["category_code_value"]]
        if sib:
            row["category_code_value"] = sib[int(rng.integers(len(sib)))]; n_pert["소분류 형제"] += 1
print("  흐트러뜨린 칸: " + ", ".join(f"{k} {v}" for k, v in n_pert.items()))
agr = G.agreement(gold, sim)
tab = []
for f in G.EXTRACTED + G.INFERRED:
    a = agr[f]
    tab.append({"field": f, **a})
    print(f"  {f:18s} value 일치 {a['value_match'] if a['value_match'] is None else round(a['value_match'], 3)} (n {a['n_value']}) · status κ {None if a['status_kappa'] is None else round(a['status_kappa'], 3)} 일치 {round(a['status_match'], 3)} · evidence 일치(공백 무시) {a['evidence_match'] if a['evidence_match'] is None else round(a['evidence_match'], 3)} (n {a['n_evidence']})")
pd.DataFrame(tab).to_csv(OUT / "agreement_table.csv", index=False)
print("  → 가격 천원 반올림은 ±5% 허용 오차 안이라 value 일치에 안 잡히고, 기한 월 정밀도는 precision 에 맞춰 비교해 안 잡힘(설계 의도) ; 등급·소분류 흔들림은 그대로 잡힘 ; 근거 공백 차이는 무시")

# ---------------------------------------------------------------------------
print("\n§6 표본 수 함의 — 필드별 평가 가능 품목 수와 정확도 .90 에서의 95% CI 반폭(Wilson)")


def wilson_half(n: int, p: float = 0.9, z: float = 1.96) -> float:
    if n == 0:
        return float("nan")
    den = 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return half


tab = []
for f in G.EXTRACTED + G.INFERRED:
    n_eval = sum(bool(row[f"{f}_value"]) for row in gold)
    n_ext = sum(row[f"{f}_status"] in ("extracted", "vague") for row in gold)
    tab.append({"field": f, "n_eval(값 있음)": n_eval, "n_extracted": n_ext, "ci_half_at_.90": wilson_half(n_eval),
                "n_for_±.05": math.ceil(1.96 ** 2 * 0.9 * 0.1 / 0.05 ** 2)})
    print(f"  {f:18s} 평가 가능 {n_eval:3d} (extracted {n_ext:3d}) → ±{wilson_half(n_eval):.3f}")
dfn = pd.DataFrame(tab); dfn.to_csv(OUT / "sample_size_table.csv", index=False)
print(f"  정확도 .90 을 ±.05 로 말하려면 필드당 n ≈ {tab[0]['n_for_±.05']} ; 50 입력(합성 품목 {len(gold)})에서 그 기준을 넘는 필드: " +
      ", ".join(x['field'] for x in tab if x['n_eval(값 있음)'] >= tab[0]['n_for_±.05']) + " ; 기한·묶음·내용량은 ±.08~.20")
print(f"  품목 기준 50건 이 아니라 입력 기준 50건이므로 T1·T3·T4(입력당 1품목) 22건은 그 유형 안에서 ±.12 이상 — 유형별 비교는 방향만")

# ---------------------------------------------------------------------------
print("\n§7 파일")
G.write_rows(t_rows, G.TEMPLATE_PATH)
G.write_rows(g_rows, G.SYNTH_GOLD_PATH)
print(f"  {G.TEMPLATE_PATH.relative_to(ROOT)} 행 {len(t_rows)} (설명 1 + 실 샘플 자리 {len(t_rows) - 1}) · {G.SYNTH_GOLD_PATH.relative_to(ROOT)} 행 {len(g_rows)}")
print("  allocation_table.csv · status_table.csv · roundtrip_table.csv · prefill_table.csv · agreement_table.csv · sample_size_table.csv · fig1_allocation.png · fig2_roundtrip.png")
