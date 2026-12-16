"""D030 점검 스크립트 (2026-12-16) — 추출 출력 스키마 v0.1 을 D029 합성 샘플(오라클·규칙 프로브)로 검증.

실행: python research/2026-12-16/extract_schema_check.py > research/2026-12-16/extract_schema_check.txt
전부 합성 v2 상품(seed 20261118)에서 역렌더링한 D029 샘플(seed 20261215). 실제 소상공인 입력 아님.
"""
from __future__ import annotations

import copy
import json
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
from src.extract import output_schema as O  # noqa: E402
from src.extract import samples as X  # noqa: E402
from src.schema import categories as C  # noqa: E402
from src.schema import product as P  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N, SEED = 420, 20261215
REF = date(2026, 12, 16)          # 기한 임박 판정 기준일(정책 비교용)

leaves = {l.code: l for l in C.load()}
prods = X.load_v2_products()
by_pid = {p["product_id"]: p for p in prods}
r = X.SampleRenderer(prods, leaves, seed=SEED)
samples = r.generate(N)
n_items = sum(s.meta["n_items"] for s in samples)
print(f"D029 샘플 {N} (텍스트 {sum(s.text is not None for s in samples)} / 표 {sum(s.rows is not None for s in samples)}) · 품목 정답 {n_items} · 전부 합성")

# ---------------------------------------------------------------------------
print("\n§0 스키마 요약")
schema = O.load_schema()
raw = json.dumps(schema, ensure_ascii=False)
V = O._validator(schema)


def walk(node, counts: Counter, depth=0, maxd=[0]):
    maxd[0] = max(maxd[0], depth)
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("format", "pattern", "minimum", "maximum", "allOf", "default", "const", "enum", "$ref", "additionalProperties", "uniqueItems", "minItems", "maxItems", "maxLength", "minLength"):
                counts[k] += 1
            walk(v, counts, depth + 1, maxd)
    elif isinstance(node, list):
        for v in node:
            walk(v, counts, depth + 1, maxd)
    return maxd[0]


kw = Counter()
depth = walk(schema, kw)
print(f"  파일 {len(raw):,} 자 · $defs {len(schema['$defs'])} ({', '.join(schema['$defs'])}) · 최대 깊이 {depth}")
print(f"  추출 필드 {len(O.EXTRACTED_FIELDS)} (필수 {len(O.EXTRACTED_REQUIRED)}): {', '.join(O.EXTRACTED_FIELDS)}")
print(f"  추론 필드 {len(O.INFERRED_FIELDS)} (필수 {len(O.INFERRED_REQUIRED)}): {', '.join(O.INFERRED_FIELDS)}")
print(f"  필드 공통 키: value·status({'/'.join(schema['$defs']['FieldBase']['properties']['status']['enum'])})·evidence[]·confidence·rationale ; 형별 추가 키 precision·value_min/max·per·basis_text·candidates")
print(f"  키워드 사용 횟수(LLM 구조화 출력 모드 호환성 점검용 — 공급자별 미지원 키워드는 D031b 때 확인): "
      + ", ".join(f"{k} {v}" for k, v in sorted(kw.items(), key=lambda kv: -kv[1])))
print(f"  evidence 좌표: text(start,end) / sheet(row,col[,start,end]) / image(image_ref,bbox) ; status 와 D029 presence 대응 {O.PRESENCE_TO_STATUS}")

# ---------------------------------------------------------------------------
print("\n§1 오라클 출력(정답 + 표기 상태 → 스키마) 검증 + 근거 span 자동 부여율")
gold_recs: dict[str, dict] = {}
loc = Counter()
loc_by = defaultdict(Counter)       # (field, input_type, noise) → need/located
n_err = n_warn = 0
err_kinds = Counter()
status_dist = defaultdict(Counter)
for s in samples:
    rec, st = O.from_gold(s, leaves)
    gold_recs[s.sample_id] = rec
    loc.update(st)
    for k, v in st.items():
        f, kind = k.split(":")
        loc_by[(f, s.input_type, s.noise)][kind] += v
    errs, warns = O.validate(rec, V, leaves, text=s.text, rows=s.rows)
    n_err += bool(errs)
    n_warn += len(warns)
    for e in errs:
        err_kinds[e.split(":")[0]] += 1
    for it in rec["items"]:
        for f in O.EXTRACTED_FIELDS:
            if f in it["extracted"]:
                status_dist[f][it["extracted"][f]["status"]] += 1
print(f"  레코드 {len(gold_recs)} · 품목 {sum(len(x['items']) for x in gold_recs.values())} · 스키마+교차 오류 레코드 {n_err} · 경고 {n_warn}" + (f" · 오류 종류 {dict(err_kinds)}" if err_kinds else ""))
print("  필드별 status 분포(오라클, 품목 단위):")
rows_ = []
for f in O.EXTRACTED_FIELDS:
    if f in status_dist:
        d = status_dist[f]
        tot = sum(d.values())
        rows_.append({"field": f, **{k: d.get(k, 0) for k in O.STATUS_EXTRACT_OK}, "n": tot})
        print(f"    {f:18s} " + " ".join(f"{k} {d.get(k, 0):4d}" for k in ("extracted", "vague", "inferred", "absent", "not_applicable")))
pd.DataFrame(rows_).to_csv(OUT / "status_table.csv", index=False)
print("  근거 span 자동 부여율(정답이 explicit/vague/implicit 이라 근거가 있어야 하는 칸 기준; 못 찾으면 오라클도 inferred 로 강등):")
rows_ = []
for f in sorted({k.split(":")[0] for k in loc}):
    need, got = loc[f"{f}:need"], loc[f"{f}:located"]
    by_noise = []
    for nz in (0, 1, 2):
        nn = sum(v["need"] for (ff, t, z), v in loc_by.items() if ff == f and z == nz)
        gg = sum(v["located"] for (ff, t, z), v in loc_by.items() if ff == f and z == nz)
        by_noise.append(gg / nn if nn else float("nan"))
        rows_.append({"field": f, "noise": nz, "need": nn, "located": gg, "rate": gg / nn if nn else np.nan})
    print(f"    {f:18s} {got:4d}/{need:4d} = {got / need:.3f}   잡음 0/1/2: " + " / ".join(f"{x:.3f}" for x in by_noise))
loc_df = pd.DataFrame(rows_)
loc_df.to_csv(OUT / "evidence_locate_table.csv", index=False)
tot_need, tot_loc = sum(loc[k] for k in loc if k.endswith(":need")), sum(loc[k] for k in loc if k.endswith(":located"))
print(f"    전체 {tot_loc}/{tot_need} = {tot_loc / tot_need:.3f} — 미부여 {tot_need - tot_loc} 건은 잡음(숫자 안 공백·구절 오타)·이름 토큰 불일치")

fig, ax = plt.subplots(figsize=(9, 4.2))
piv = loc_df.pivot(index="field", columns="noise", values="rate").loc[sorted({k.split(':')[0] for k in loc})]
x = np.arange(len(piv))
for i, nz in enumerate((0, 1, 2)):
    ax.bar(x + (i - 1) * 0.27, piv[nz], 0.27, label=f"잡음 {nz}")
ax.set_xticks(x)
ax.set_xticklabels(piv.index, rotation=30, ha="right")
ax.set_ylim(0.5, 1.02)
ax.set_ylabel("근거 span 자동 부여율")
ax.set_title("fig1 오라클 근거 span 자동 부여율 — 필드 × 잡음 (합성 D029 샘플)")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "fig1_evidence_locate.png", dpi=130)

# ---------------------------------------------------------------------------
print("\n§2 정밀도(precision) — 기한·가격이 어떤 정밀도로 적혔고, product.json 변환 정책이 무엇을 바꾸나")
exp_prec = defaultdict(Counter)
price_prec = Counter()
man_err = []
pol_err = {"end": [], "first": []}
flip = {"end": 0, "first": 0, "n": 0}
for s in samples:
    rec = gold_recs[s.sample_id]
    for it, g in zip(rec["items"], s.golds):
        e = it["extracted"]["expiry_date"]
        if e["status"] in ("extracted", "vague"):
            exp_prec[s.input_type][e.get("precision", "day")] += 1
        if e.get("precision") in ("month", "relative") and e["value"]:
            true = date.fromisoformat(g["expiry_date"])
            flip["n"] += 1
            for pol in ("end", "first"):
                d = date.fromisoformat(O.date_from_field(e, pol))
                pol_err[pol].append((d - true).days)
                if ((true - REF).days <= P.NEAR_EXPIRY_DAYS) != ((d - REF).days <= P.NEAR_EXPIRY_DAYS):
                    flip[pol] += 1
        p = it["extracted"]["list_price_krw"]
        if p["status"] == "extracted":
            price_prec[p.get("precision", "exact")] += 1
            if p.get("precision") == "man_won":
                man_err.append(abs(p["value"] - g["list_price_krw"]) / g["list_price_krw"])
tot_e = sum(sum(c.values()) for c in exp_prec.values())
agg = Counter()
for c in exp_prec.values():
    agg.update(c)
print(f"  기한이 적힌 품목 {tot_e}: " + " · ".join(f"{k} {v} ({v / tot_e:.2f})" for k, v in agg.most_common()))
for t in X.RENDERED_TYPES:
    c = exp_prec[t]
    n = sum(c.values())
    if n:
        print(f"    {t}: " + " ".join(f"{k} {c.get(k, 0):3d}" for k in ("day", "month", "relative", "vague")) + f"   (n {n})")
me = np.array(man_err)
print(f"  가격이 적힌 품목 {sum(price_prec.values())}: exact {price_prec['exact']} · man_won {price_prec['man_won']} ({price_prec['man_won'] / sum(price_prec.values()):.2f})")
print(f"    만원 표기 반올림 오차 |적힌값−정답|/정답: 중앙값 {np.median(me):.3f} · p90 {np.quantile(me, .9):.3f} · 최대 {me.max():.3f} · >5% {np.mean(me > .05):.3f} · >10% {np.mean(me > .10):.3f}  (가격 ±5% 허용 오차 안에 드는 비율 {np.mean(me <= .05):.3f})")
pe = {k: np.array(v) for k, v in pol_err.items()}
print(f"  월 단위·상대 표기 기한 {flip['n']} 건 → product.json date 로 바꿀 때 정책별 (변환일 − 진짜 일) 오차(일):")
for pol in ("end", "first"):
    a = pe[pol]
    print(f"    {pol:5s}: 중앙값 {np.median(a):+.0f} · 평균 {a.mean():+.1f} · |오차| 중앙값 {np.median(np.abs(a)):.0f} · 최대 {np.abs(a).max():.0f} · 기한 임박(≤{P.NEAR_EXPIRY_DAYS}일, 기준일 {REF}) 판정 뒤집힘 {flip[pol]} ({flip[pol] / flip['n']:.3f})")
print(f"    drop : 기한 {flip['n']} 건 전부 null → expiry_class 필수 소분류에선 product 검증 실패(아래 §4)")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axes[0]
types = [t for t in X.RENDERED_TYPES if sum(exp_prec[t].values())]
bottom = np.zeros(len(types))
for k in ("day", "month", "relative", "vague"):
    vals = np.array([exp_prec[t].get(k, 0) / sum(exp_prec[t].values()) for t in types])
    ax.bar(types, vals, bottom=bottom, label=k)
    bottom += vals
ax.set_title("기한 표기 정밀도 비율 — 입력 유형별")
ax.legend(fontsize=8)
ax = axes[1]
ax.hist(pe["end"], bins=30, alpha=.6, label="end(말일)")
ax.hist(pe["first"], bins=30, alpha=.6, label="first(1일)")
ax.set_xlabel("변환일 − 진짜 기한 (일)")
ax.set_title(f"월 단위 기한 {flip['n']}건의 변환 정책 오차")
ax.legend()
fig.suptitle("fig2 정밀도 — 기한 표기와 product.json 변환 정책 (합성)")
fig.tight_layout()
fig.savefig(OUT / "fig2_precision.png", dpi=130)

# ---------------------------------------------------------------------------
print("\n§3 규칙 프로브(D029)를 스키마로 감싼 출력 — 검증 + 정답 대조(허용 오차는 임시, D031b 확정)")
probe_recs = {}
n_err = 0
hit = defaultdict(lambda: [0, 0])          # field → [hit, n(explicit·정답 있음)]
hit_noise = defaultdict(lambda: [0, 0])
false_ = Counter()
ev_ok = [0, 0]
for s in samples:
    rec = O.from_regex_probe(s)
    probe_recs[s.sample_id] = rec
    errs, _ = O.validate(rec, V, leaves, text=s.text, rows=s.rows)
    n_err += bool(errs)
    for it, g, pres in zip(rec["items"], s.golds, s.presence):
        for f in ("quantity_on_hand", "unit_count", "net_content", "list_price_krw", "expiry_date"):
            fl = it["extracted"][f]
            if fl["status"] == "extracted":
                ev_ok[1] += 1
                ev_ok[0] += bool(fl["evidence"])
            m = O.field_match(f, fl, g[f])
            if pres[f] == "explicit" and g[f] is not None:
                hit[f][1] += 1
                hit[f][0] += bool(m)
                hit_noise[(f, s.noise)][1] += 1
                hit_noise[(f, s.noise)][0] += bool(m)
            if fl["value"] is not None and m is False:
                false_[f] += 1
print(f"  레코드 {len(probe_recs)} · 스키마+교차 오류 레코드 {n_err} · extracted 필드의 evidence 포함 {ev_ok[0]}/{ev_ok[1]}")
print("  explicit 정답 기준 적중(field_match: 수량·묶음·내용량 정확, 가격 ±5%, 기한은 예측 precision 에 맞춰 월/일 비교):")
rows_ = []
for f in ("quantity_on_hand", "unit_count", "net_content", "list_price_krw", "expiry_date"):
    h, n = hit[f]
    bn = " / ".join(f"{hit_noise[(f, z)][0] / hit_noise[(f, z)][1]:.3f}" if hit_noise[(f, z)][1] else "nan" for z in (0, 1, 2))
    print(f"    {f:18s} {h:4d}/{n:4d} = {h / n:.3f}   잡음 0/1/2: {bn}   오추출(값 있는데 틀림) {false_[f]}")
    rows_.append({"field": f, "hit": h, "n": n, "recall": h / n, "false": false_[f]})
pd.DataFrame(rows_).to_csv(OUT / "probe_match_table.csv", index=False)
print("    (D029 §2 의 수량 .958·묶음 .968·가격 .954·기한 월 .884 와 같은 프로브 — 기한은 precision 을 스키마가 들고 있어 '월 단위로 맞음' 을 거짓 일 적중 없이 셈)")

# ---------------------------------------------------------------------------
print("\n§4 product.json 왕복 — 오라클 출력 → to_product() → D003 검증기(스키마 + 교차)")
for pol in ("end", "first", "drop"):
    bucket = Counter()
    other = Counter()
    for s in samples:
        rec = gold_recs[s.sample_id]
        for it, g in zip(rec["items"], s.golds):
            src = by_pid[g["product_id"]]
            p = O.to_product(it, product_id=g["product_id"], acquired_date=src["acquired_date"], leaves=leaves, date_policy=pol)
            if p["list_price_krw"] is None or p["quantity_on_hand"] is None:
                bucket["A 가격·수량 absent(필수 null)"] += 1
                continue
            errs = P.schema_errors(p, P._validator(P.load_schema()))
            if not errs:
                errs = P.cross_errors(p, leaves, REF)
            if not errs:
                bucket["통과"] += 1
            elif any("expiry_date 필수" in e for e in errs):
                ex = it["extracted"]["expiry_date"]
                bucket["B 기한 필수인데 입력에 없음(absent·vague)" if ex["value"] is None else "C 기한 필수인데 정책이 null 로(drop)"] += 1
            else:
                bucket["D 기타"] += 1
                for e in errs:
                    other[e.split(":")[-1].strip()[:70]] += 1
    tot = sum(bucket.values())
    print(f"  정책 {pol:5s}: " + " · ".join(f"{k} {v} ({v / tot:.3f})" for k, v in sorted(bucket.items())) + (f" — 기타: " + "; ".join(f"{k} ×{v}" for k, v in other.most_common(3)) if other else ""))
# 어떤 필드가 비어 있어 실패하는지(정책 end)
miss = Counter()
for s in samples:
    for it, g in zip(gold_recs[s.sample_id]["items"], s.golds):
        p = O.to_product(it, product_id=g["product_id"], acquired_date=by_pid[g["product_id"]]["acquired_date"], leaves=leaves)
        for k in ("name", "category_code", "list_price_krw", "condition_grade", "packaging_state", "quantity_on_hand"):
            if p.get(k) is None:
                miss[k] += 1
        if p["spec"]["unit_count"] is None:
            miss["unit_count"] += 1
print(f"  정책 end 에서 null 인 필수 필드(품목 수): {dict(miss) if miss else '없음'} — 가격 absent 가 그대로 product 필수 위반이 되므로 운영에선 시세 조회(list_price_basis=market_estimate) 또는 보류 큐 필요")

# ---------------------------------------------------------------------------
print("\n§5 검증기 음성 시험 — 오라클 레코드를 일부러 깨뜨렸을 때 잡히는가")
base_s = next(s for s in samples if s.text is not None and s.input_type != "T2" and s.noise == 0 and gold_recs[s.sample_id]["items"][0]["extracted"]["expiry_date"]["status"] == "extracted"
              and gold_recs[s.sample_id]["items"][0]["extracted"]["expiry_date"].get("precision") == "day"
              and gold_recs[s.sample_id]["items"][0]["extracted"]["list_price_krw"]["status"] == "extracted")
base = gold_recs[base_s.sample_id]
it0 = base["items"][0]


def mut(fn, label):
    rec = copy.deepcopy(base)
    fn(rec)
    errs, _ = O.validate(rec, V, leaves, text=base_s.text, rows=None)
    print(f"    {'잡힘' if errs else '통과(!)':8s} {label}: {errs[0][:110] if errs else '-'}")
    return bool(errs)


tests = [
    (lambda r: r["items"][0]["extracted"]["quantity_on_hand"].update(evidence=[]), "extracted 인데 evidence 비움"),
    (lambda r: r["items"][0]["extracted"]["quantity_on_hand"]["evidence"][0].update(start=0, end=2), "span 이 evidence.text 와 불일치"),
    (lambda r: r["items"][0]["extracted"]["expiry_date"].update(precision="month"), "날짜 'YYYY-MM-DD' 인데 precision=month"),
    (lambda r: (r["items"][0]["extracted"]["net_content"].update(value=500, status="extracted", evidence=[r["items"][0]["extracted"]["quantity_on_hand"]["evidence"][0]]),
                r["items"][0]["extracted"]["net_unit"].update(value=None, status="absent", evidence=[])), "net_content 있는데 net_unit null"),
    (lambda r: r["items"][0]["inferred"]["condition_grade"].update(value="E"), "등급 enum 밖 값"),
    (lambda r: r["items"][0]["inferred"]["category_code"].update(value="ZZ-ZZ-ZZZ", candidates=[{"value": "ZZ-ZZ-ZZZ", "score": 1}]), "소분류 코드가 categories.yaml 에 없음"),
    (lambda r: r["items"][0]["inferred"]["brand_tier"].update(status="extracted"), "inferred 영역에 status=extracted"),
    (lambda r: r["items"][0]["extracted"]["list_price_krw"].update(precision="range", value_min=None, value_max=None), "precision=range 인데 value_min/max 없음"),
    (lambda r: r["items"][0]["extracted"].update(foo={"value": 1, "status": "absent"}), "스키마에 없는 필드 추가(LLM 환각 키)"),
    (lambda r: r["items"][0]["extracted"]["brand_name"].update(status="absent", value="브랜드X"), "absent 인데 value 있음"),
    (lambda r: r["items"][0].update(item_index=5), "item_index 가 배열 순서와 다름"),
    (lambda r: r["input"].update(text_length=3), "text_length 가 원문 길이와 다름"),
]
caught = sum(mut(fn, lb) for fn, lb in tests)
print(f"  {caught}/{len(tests)} 잡힘")

# ---------------------------------------------------------------------------
print("\n§6 예시 파일·골드셋 템플릿 함의")
ex_path = ROOT / "data" / "schema" / "examples" / "extract_output_examples.jsonl"
pick = [next(s for s in samples if s.input_type == t and s.noise == z) for t, z in (("T1", 0), ("T2", 1), ("S1", 0), ("S3", 2))]
img_example = O.new_record("EX-I2-0001", "I2", ["image"], {"name": "llm", "version": "example", "model": None})
img_example["input"]["image_refs"] = ["inbox/task2/img_0001.jpg"]
it = O.empty_item(0, [{"modality": "image", "text": "라벨 사진 전체", "image_ref": "inbox/task2/img_0001.jpg", "bbox": [0, 0, 1, 1]}])
it["extracted"]["name"] = O.field("오리지널 캔커피", "extracted", [{"modality": "image", "text": "오리지널 캔커피", "image_ref": "inbox/task2/img_0001.jpg", "bbox": [0.1, 0.2, 0.7, 0.3]}], confidence=0.8)
it["extracted"]["expiry_date"] = O.field("2027-10", "extracted", [{"modality": "image", "text": "2027.10", "image_ref": "inbox/task2/img_0001.jpg", "bbox": [0.5, 0.8, 0.8, 0.9]}], precision="month", confidence=0.6)
it["extracted"]["expiry_date"]["rationale"] = None
it["inferred"]["category_code"] = O.field("FD-PR-BEV", "inferred", rationale="상품명 '캔커피'", candidates=[{"value": "FD-PR-BEV", "score": .9}, {"value": "FD-PR-SNK", "score": .05}])
img_example["items"].append(it)
errs, _ = O.validate(img_example, V, leaves)
assert not errs, errs
ex_path.parent.mkdir(parents=True, exist_ok=True)
with open(ex_path, "w", encoding="utf-8") as f:
    f.write("# D030 ExtractOutput v0.1 예시. 1~4 = D029 합성 샘플의 오라클 출력(gold), 5 = 같은 샘플의 규칙 프로브 출력, 6 = 손으로 쓴 사진(I2) 예시. 전부 합성.\n")
    for s in pick:
        f.write(json.dumps(gold_recs[s.sample_id], ensure_ascii=False) + "\n")
    f.write(json.dumps(probe_recs[pick[0].sample_id], ensure_ascii=False) + "\n")
    f.write(json.dumps(img_example, ensure_ascii=False) + "\n")
print(f"  예시 {ex_path.relative_to(ROOT)}: 6 레코드 (오라클 T1/T2/S1/S3 + 규칙 프로브 T1 + 사진 I2 손예시) — `python -m src.extract.output_schema` 로 재검증")
sizes = [len(json.dumps(gold_recs[s.sample_id], ensure_ascii=False)) for s in samples]
per_item = [len(json.dumps(gold_recs[s.sample_id], ensure_ascii=False)) / len(s.golds) for s in samples]
print(f"  오라클 레코드 크기: 중앙값 {np.median(sizes):,.0f} 자 · 최대 {max(sizes):,} 자 · 품목당 중앙값 {np.median(per_item):,.0f} 자 (LLM 출력 토큰 예산의 대략치 — 한글 1자 ≈ 1~2 토큰)")


def compact(o):
    """null·빈 배열·기본값 키를 뺀 사본(크기 비교용 — 스키마상 value·status 는 필수라 남김)."""
    if isinstance(o, dict):
        return {k: compact(v) for k, v in o.items() if not (v is None or v == [] or (k == "precision" and v in ("exact", "day"))) or k in ("value", "status")}
    if isinstance(o, list):
        return [compact(x) for x in o]
    return o


csizes = [len(json.dumps(compact(gold_recs[s.sample_id]), ensure_ascii=False)) / len(s.golds) for s in samples]
print(f"  null·빈 배열·기본 precision 키를 뺀 compact 직렬화면 품목당 중앙값 {np.median(csizes):,.0f} 자 ({np.median(csizes) / np.median(per_item):.2f} 배) — LLM 프롬프트엔 compact 를, 저장·평가엔 전체 키를")
flat_cols = len(O.EXTRACTED_FIELDS) * 5 + len(O.INFERRED_FIELDS) * 3
print(f"  D031 골드셋 템플릿(평면 CSV) 함의: 품목 1행 = 식별 4 + 추출 {len(O.EXTRACTED_FIELDS)}×5(value·status·precision·evidence_text·evidence_loc) + 추론 {len(O.INFERRED_FIELDS)}×3(value·status·rationale) + 혼동 라벨 2 ≈ {flat_cols + 6} 열 — 사람이 채우기엔 넓으니 D031 에서 필수 11+5 필드만 1차 템플릿으로")

# 스키마 ↔ product.json 필드 대응표
rows_ = [
    ("extracted.name", "name (정규화 전 원문; inferred.name_normalized 가 product.name)", "추출"),
    ("extracted.brand_name", "brand.name", "추출"),
    ("extracted.unit_count", "spec.unit_count", "추출(단품은 inferred 1)"),
    ("extracted.net_content / net_unit", "spec.net_content / spec.net_unit", "추출(ea 역할 모호성 → ambiguities)"),
    ("extracted.variant", "spec.variant", "추출"),
    ("extracted.quantity_on_hand", "quantity_on_hand", "추출(묶음 단위 환산)"),
    ("extracted.list_price_krw (+per, basis_text)", "list_price_krw (per=unit 로 환산)", "추출"),
    ("extracted.expiry_date (+precision)", "expiry_date (정책 end/first/drop)", "추출"),
    ("extracted.manufacture_date", "manufacture_date", "추출"),
    ("extracted.condition_text / packaging_text", "— (묘사 원문, product 에 없음)", "추출(span)"),
    ("inferred.condition_grade", "condition_grade", "추론(묘사 → 등급)"),
    ("inferred.packaging_state", "packaging_state", "추론(묘사 → 포장)"),
    ("inferred.category_code (+candidates)", "category_code", "추론(분류)"),
    ("inferred.brand_tier", "brand.tier", "추론(조회)"),
    ("inferred.list_price_basis", "list_price_basis", "추론(basis_text)"),
    ("inferred.size_class", "spec.size_class (없으면 카테고리 기본값)", "추론"),
    ("input.input_id / source_ref", "source_text·images", "메타"),
]
pd.DataFrame(rows_, columns=["extract_output", "product.json", "구분"]).to_csv(OUT / "field_map_table.csv", index=False)
print(f"  필드 대응표 field_map_table.csv ({len(rows_)} 행)")
print("\n끝.")
