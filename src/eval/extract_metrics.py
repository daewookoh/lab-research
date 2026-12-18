"""D031b 과제 2 지표 — 상품정보 구조화 정확도 · 품목 매칭률 · 매입가 산정 자동화율.

입력은 D030 `ExtractOutput` 레코드 쌍(골드 레코드, 예측 레코드). 골드는 `src.extract.gold.record_from_rows` 로
평면 CSV 에서 올리고, 예측은 LLM/규칙 추출기 출력 그대로 넣는다.

정의 요약 (문서 `research/2026-12-18/metrics_task2.md`):
- 칸(cell) = 품목 × 필드. 골드 status 로 칸을 세 부류로 나눈다.
    V(valued)  : extracted / inferred 이고 값이 있음 → 값 정확도(허용 오차 규칙)
    A(abstain) : absent / not_applicable / vague(값 없음) → 예측도 값을 내지 않아야 정답(환각 억제)
    X(excluded): conflict, 또는 골드가 extracted 인데 값이 없는 이상 칸 → 제외
- 구조화 정확도 = V 칸의 정확도. 추출(extracted) 영역과 추론(inferred) 영역을 **따로** 보고하고,
  분모 후보 (a) 추출 영역만 / (b) 추출+추론 두 숫자를 모두 낸다(12-15 질문 5 답변 전).
- 품목 매칭: 골드 품목 ↔ 예측 품목을 boundary 로 1:1 대응(텍스트는 span IoU ≥ 0.5, 표는 같은 행).
  매칭 안 된 골드 품목의 V 칸은 전부 오답(기본) — 품목 분리 실패가 정확도에 그대로 반영되게.
- 신뢰구간: **입력(sample_id) 단위 클러스터 부트스트랩**(같은 입력의 품목은 독립이 아님).
- 매입가 자동화율: 품목이 (S1 매칭 → S2 product.json 등록 가능 → S3 v0 매입가 산정, manual_review=False) 를
  전부 통과한 비율. 분모 (a) 전체 품목 / (b) 입력에 정가가 있거나 시세 조회가 되는 품목.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date
from math import sqrt

import numpy as np

from src.extract import output_schema as O

# ---------------------------------------------------------------------------
# 1. 필드 분류와 허용 오차 규칙
# ---------------------------------------------------------------------------
EXTRACTED = list(O.EXTRACTED_REQUIRED)          # 11
INFERRED = list(O.INFERRED_REQUIRED)            # 5
TEXT_FIELDS = ["name", "brand_name", "variant", "condition_text", "packaging_text"]
NUMERIC_GROUP = ["unit_count", "net_content", "quantity_on_hand", "list_price_krw", "expiry_date"]   # net_content 는 (값, 단위) 짝
PAIR_UNIT = {"net_content": "net_unit"}         # 짝으로 평가하는 필드 → 단위 필드. net_unit 은 합계에서 따로 세지 않는다
COMPOSITE_EXTRACTED = [f for f in EXTRACTED if f != "net_unit"]      # 10 (net_unit 은 net_content 짝에 포함)
PRICE_TOL = 0.05
GRADE_ORDER = ["S", "A", "B", "C", "reject"]
DATE_RANK = {"day": 3, "month": 2, "year": 1}
UNIT_CANON = {"g": ("g", 1.0), "kg": ("g", 1000.0), "ml": ("ml", 1.0), "L": ("ml", 1000.0), "l": ("ml", 1000.0),
              "ea": ("ea", 1.0), "m": ("m", 1.0)}

RULES = {  # 문서 표용
    "name": "공백·대소문자 무시 완전 일치", "brand_name": "공백·대소문자 무시 완전 일치", "variant": "공백·대소문자 무시 완전 일치",
    "condition_text": "공백 무시 완전 일치(근거 구절)", "packaging_text": "공백 무시 완전 일치(근거 구절)",
    "unit_count": "정수 완전 일치", "quantity_on_hand": "정수 완전 일치",
    "net_content": "(값, 단위) 짝 — kg→g·L→ml 환산 뒤 상대 오차 1e-6", "net_unit": "net_content 짝에 포함(따로 세지 않음)",
    "list_price_krw": "±5% (골드 기준)", "expiry_date": "골드 정밀도와 같은 정밀도 + 그 정밀도까지 값 일치(relative=month)",
    "condition_grade": "완전 일치 (보조: ±1 등급)", "packaging_state": "완전 일치",
    "category_code": "Top-1 완전 일치 (보조: Top-3 candidates)", "brand_tier": "완전 일치", "list_price_basis": "완전 일치",
}


def norm_text(s) -> str:
    return "".join(str(s).split()).lower() if s is not None else ""


def canon_content(value, unit) -> tuple[float, str] | None:
    if value is None or unit is None or unit not in UNIT_CANON:
        return None
    cu, k = UNIT_CANON[unit]
    return float(value) * k, cu


def _date_prec(fld: dict) -> str | None:
    p = fld.get("precision")
    return "month" if p == "relative" else p


def cell_class(f: str, gold_fld: dict) -> str:
    """골드 칸의 부류 V / A / X."""
    st, v = gold_fld.get("status"), gold_fld.get("value")
    if st == "conflict":
        return "X"
    if st in ("extracted", "inferred"):
        return "V" if v is not None else "X"
    return "A"            # absent / not_applicable / vague(값 없음 — 값이 있으면 아래 value_correct 가 V 로 다룸)


def value_correct(f: str, gold_item: dict, pred_item: dict) -> bool:
    """V 칸: 예측 값이 골드 값과 허용 오차 안에서 같은가. 예측 값이 없으면 False."""
    area = "extracted" if f in EXTRACTED else "inferred"
    g, p = gold_item[area][f], pred_item[area][f]
    gv, pv = g.get("value"), p.get("value")
    if pv is None:
        return False
    if f in O.DATE_FIELDS:
        gp, pp = _date_prec(g) or "day", _date_prec(p) or "day"
        if gp not in O.DATE_LEN or pp != gp:
            return False
        n = O.DATE_LEN[gp]
        return str(pv)[:n] == str(gv)[:n]
    if f in O.PRICE_FIELDS:
        return abs(float(pv) - float(gv)) <= PRICE_TOL * float(gv)
    if f in PAIR_UNIT:
        gc = canon_content(gv, gold_item[area][PAIR_UNIT[f]].get("value"))
        pc = canon_content(pv, pred_item[area][PAIR_UNIT[f]].get("value"))
        return gc is not None and pc is not None and gc[1] == pc[1] and abs(gc[0] - pc[0]) <= 1e-6 * max(1.0, abs(gc[0]))
    if f in O.INT_FIELDS:
        return int(pv) == int(gv)
    if f in TEXT_FIELDS:
        return norm_text(pv) == norm_text(gv)
    return pv == gv


def abstain_correct(f: str, pred_item: dict) -> bool:
    """A 칸: 예측이 값을 내지 않았는가(환각 없음)."""
    area = "extracted" if f in EXTRACTED else "inferred"
    return pred_item[area][f].get("value") is None


def grade_within_one(gold_item: dict, pred_item: dict) -> bool | None:
    gv, pv = gold_item["inferred"]["condition_grade"].get("value"), pred_item["inferred"]["condition_grade"].get("value")
    if gv not in GRADE_ORDER or pv not in GRADE_ORDER:
        return None if gv not in GRADE_ORDER else False
    return abs(GRADE_ORDER.index(gv) - GRADE_ORDER.index(pv)) <= 1


def category_topk(gold_item: dict, pred_item: dict, k: int = 3) -> bool | None:
    gv = gold_item["inferred"]["category_code"].get("value")
    if gv is None:
        return None
    p = pred_item["inferred"]["category_code"]
    cands = [c["value"] for c in p.get("candidates", [])][:k] or ([p["value"]] if p.get("value") else [])
    return gv in cands


# ---------------------------------------------------------------------------
# 2. 품목 매칭 (boundary 기준)
# ---------------------------------------------------------------------------
def _span(item: dict) -> tuple[str, int, int] | None:
    evs = item.get("boundary", {}).get("evidence", [])
    if not evs:
        return None
    if evs[0].get("modality") == "sheet":
        rows = [e["row"] for e in evs if e.get("row") is not None]
        return ("row", min(rows), max(rows)) if rows else None
    ss = [e["start"] for e in evs if e.get("start") is not None]
    ee = [e["end"] for e in evs if e.get("end") is not None]
    return ("text", min(ss), max(ee)) if ss and ee else None


def _iou(a: tuple, b: tuple) -> float:
    if a[0] != b[0]:
        return 0.0
    if a[0] == "row":
        return 1.0 if a[1] == b[1] else 0.0
    inter = max(0, min(a[2], b[2]) - max(a[1], b[1]))
    union = max(a[2], b[2]) - min(a[1], b[1])
    return inter / union if union > 0 else 0.0


def match_items(gold_rec: dict, pred_rec: dict, iou_min: float = 0.5) -> dict:
    """골드 품목 ↔ 예측 품목 1:1 대응(탐욕, IoU 내림차순). boundary 가 없는 쪽은 item_index 로 대응.
    반환 {'pairs': [(gi, pi)], 'unmatched_gold': [gi], 'spurious_pred': [pi], 'iou': [..]}"""
    G, P = gold_rec["items"], pred_rec["items"]
    gs, ps = [_span(it) for it in G], [_span(it) for it in P]
    cands = []
    for gi, g in enumerate(gs):
        for pi, p in enumerate(ps):
            if g is None or p is None:
                score = 1.0 if G[gi]["item_index"] == P[pi]["item_index"] else 0.0
            else:
                score = _iou(g, p)
            if score >= iou_min:
                cands.append((score, gi, pi))
    cands.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_g, used_p, pairs, ious = set(), set(), [], []
    for sc, gi, pi in cands:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi); used_p.add(pi); pairs.append((gi, pi)); ious.append(sc)
    return {"pairs": pairs, "unmatched_gold": [i for i in range(len(G)) if i not in used_g],
            "spurious_pred": [i for i in range(len(P)) if i not in used_p], "iou": ious}


# ---------------------------------------------------------------------------
# 3. 칸 단위 채점 → 집계
# ---------------------------------------------------------------------------
def score_pair(gold_rec: dict, pred_rec: dict, *, unmatched: str = "wrong") -> list[dict]:
    """레코드 쌍 → 칸 레코드 목록 [{input_id, item, field, area, cls, correct, matched, extra}].
    unmatched='wrong': 매칭 안 된 골드 품목의 V 칸은 오답·A 칸은 정답(값을 안 냈으므로) / 'drop': 제외."""
    m = match_items(gold_rec, pred_rec)
    pred_of = dict(m["pairs"])
    out = []
    iid = gold_rec["input"]["input_id"]
    for gi, git in enumerate(gold_rec["items"]):
        pit = pred_rec["items"][pred_of[gi]] if gi in pred_of else None
        if pit is None and unmatched == "drop":
            continue
        for f in EXTRACTED + INFERRED:
            if f == "net_unit":
                continue
            area = "extracted" if f in EXTRACTED else "inferred"
            cls = cell_class(f, git[area][f])
            if cls == "X":
                continue
            if pit is None:
                correct = cls == "A"
            else:
                correct = value_correct(f, git, pit) if cls == "V" else abstain_correct(f, pit)
            rec = {"input_id": iid, "item": gi, "field": f, "area": area, "cls": cls, "correct": bool(correct), "matched": pit is not None}
            if cls == "V" and pit is not None and f == "condition_grade":
                rec["within1"] = grade_within_one(git, pit)
            if cls == "V" and pit is not None and f == "category_code":
                rec["top3"] = category_topk(git, pit, 3)
            out.append(rec)
    return out


def _rate(xs) -> float | None:
    xs = list(xs)
    return (sum(xs) / len(xs)) if xs else None


def aggregate(cells: list[dict]) -> dict:
    """칸 목록 → 필드별·영역별·묶음별 정확도. 합계는 micro(칸 단위)."""
    by_f: dict[str, dict] = {}
    for f in COMPOSITE_EXTRACTED + INFERRED:
        v = [c["correct"] for c in cells if c["field"] == f and c["cls"] == "V"]
        a = [c["correct"] for c in cells if c["field"] == f and c["cls"] == "A"]
        d = {"n_valued": len(v), "acc": _rate(v), "n_abstain": len(a), "abstain_acc": _rate(a)}
        if f == "condition_grade":
            w = [c["within1"] for c in cells if c["field"] == f and c["cls"] == "V" and c.get("within1") is not None]
            d["within1"] = _rate(w)
        if f == "category_code":
            t = [c["top3"] for c in cells if c["field"] == f and c["cls"] == "V" and c.get("top3") is not None]
            d["top3"] = _rate(t)
        by_f[f] = d

    def micro(fields, cls="V"):
        xs = [c["correct"] for c in cells if c["field"] in fields and c["cls"] == cls]
        return {"n": len(xs), "acc": _rate(xs)}

    comp = {
        "extracted": micro(COMPOSITE_EXTRACTED), "inferred": micro(INFERRED), "all": micro(COMPOSITE_EXTRACTED + INFERRED),
        "numeric_group": micro(NUMERIC_GROUP), "text_group": micro(TEXT_FIELDS),
        "abstain_extracted": micro(COMPOSITE_EXTRACTED, "A"), "abstain_inferred": micro(INFERRED, "A"),
    }
    # 품목 단위: V 칸 전부 정답(lenient) / V·A 전부 정답(strict)
    items: dict[tuple, dict] = defaultdict(lambda: {"v": [], "a": [], "matched": True})
    for c in cells:
        k = (c["input_id"], c["item"])
        items[k]["matched"] = c["matched"]
        items[k]["v" if c["cls"] == "V" else "a"].append(c["correct"])
    item_lenient = [all(d["v"]) for d in items.values()]
    item_strict = [all(d["v"]) and all(d["a"]) for d in items.values()]
    item_ext_lenient = []
    for k, d in items.items():
        vs = [c["correct"] for c in cells if (c["input_id"], c["item"]) == k and c["cls"] == "V" and c["area"] == "extracted"]
        item_ext_lenient.append(all(vs))
    comp["item_all_valued"] = {"n": len(item_lenient), "acc": _rate(item_lenient)}
    comp["item_strict"] = {"n": len(item_strict), "acc": _rate(item_strict)}
    comp["item_extracted_valued"] = {"n": len(item_ext_lenient), "acc": _rate(item_ext_lenient)}
    comp["item_match"] = {"n": len(items), "acc": _rate(d["matched"] for d in items.values())}
    return {"fields": by_f, "composite": comp}


def evaluate(pairs: list[tuple[dict, dict]], *, unmatched: str = "wrong", n_boot: int = 300, seed: int = 20261218,
             ci_keys: tuple[str, ...] = ("extracted", "inferred", "all", "numeric_group", "text_group", "item_all_valued", "item_match")) -> dict:
    """레코드 쌍 목록 → 집계 + 입력 단위 클러스터 부트스트랩 95% CI(ci_keys 의 composite 에). 품목 매칭 통계 포함."""
    cells, match = [], Counter()
    for g, p in pairs:
        cells += score_pair(g, p, unmatched=unmatched)
        m = match_items(g, p)
        match["gold_items"] += len(g["items"]); match["pred_items"] += len(p["items"])
        match["matched"] += len(m["pairs"]); match["spurious"] += len(m["spurious_pred"])
    agg = aggregate(cells)
    agg["match"] = {"gold_items": match["gold_items"], "pred_items": match["pred_items"], "matched": match["matched"],
                    "match_rate": match["matched"] / match["gold_items"] if match["gold_items"] else None,
                    "spurious_rate": match["spurious"] / match["pred_items"] if match["pred_items"] else None}
    if n_boot and pairs:
        rng = np.random.default_rng(seed)
        by_input: dict[str, list[dict]] = defaultdict(list)
        for c in cells:
            by_input[c["input_id"]].append(c)
        ids = list(by_input)
        draws: dict[str, list[float]] = defaultdict(list)
        for _ in range(n_boot):
            pick = rng.choice(len(ids), size=len(ids), replace=True)
            boot = [c for i in pick for c in by_input[ids[i]]]
            comp = aggregate(boot)["composite"]
            for k in ci_keys:
                if comp[k]["acc"] is not None:
                    draws[k].append(comp[k]["acc"])
        for k in ci_keys:
            if draws[k]:
                lo, hi = np.percentile(draws[k], [2.5, 97.5])
                agg["composite"][k]["ci"] = (float(lo), float(hi))
    agg["n_cells"] = len(cells)
    return agg


def item_bootstrap_ci(cells: list[dict], key_fields: list[str], n_boot: int = 300, seed: int = 20261218) -> tuple[float, float]:
    """(대조용) 품목 단위 부트스트랩 — 클러스터 무시. 클러스터 CI 와 폭을 비교하기 위한 함수."""
    xs = np.array([c["correct"] for c in cells if c["field"] in key_fields and c["cls"] == "V"], dtype=float)
    rng = np.random.default_rng(seed)
    b = [xs[rng.integers(0, len(xs), len(xs))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# 4. 매입가 산정 자동화율 — 단계 게이트
# ---------------------------------------------------------------------------
STAGES = ["S1_matched", "S2_product_ok", "S3_buy_price"]


def automation_stages(item: dict | None, *, product_id: str, acquired_date: str, leaves: dict, today: date,
                      price_fallback_krw: int | None = None, date_policy: str = "end") -> dict:
    """품목 하나의 자동화 단계 통과 여부. item=None 이면 S1 실패.
    price_fallback_krw: 입력에 정가가 없을 때 시세 조회(D019)로 채웠다고 가정한 값(None 이면 조회 없음 → 그대로 실패).
    S2 = to_product → D003 스키마+교차 검증 통과, S3 = Re-Flow v0 score_product 가 manual_review=False 로 매입가를 냄."""
    from src.reflow import score_v0 as R
    from src.schema import product as P

    out = {s: False for s in STAGES}
    out["reason"] = None
    out["has_price"] = False
    if item is None:
        out["reason"] = "품목 매칭 실패"
        return out
    out["S1_matched"] = True
    p = O.to_product(item, product_id=product_id, acquired_date=acquired_date, leaves=leaves, date_policy=date_policy)
    if p["list_price_krw"] is None and price_fallback_krw is not None:
        p["list_price_krw"], p["list_price_basis"] = int(price_fallback_krw), "market_estimate"
        out["price_from_fallback"] = True
    if p["list_price_krw"] is None:
        out["reason"] = "가격 없음(입력에 없고 시세도 없음)"
        return out
    out["has_price"] = True
    if p["quantity_on_hand"] is None:
        out["reason"] = "수량 없음"
        return out
    errs = P.schema_errors(p, P._validator(P.load_schema()))
    if not errs:
        errs = P.cross_errors(p, leaves, today)
    if errs:
        e = errs[0]
        if e.startswith("[schema]"):
            loc = e.split("]", 1)[1].split(":", 1)[0].strip()
            out["reason"] = f"product 필수 결측: {loc}" if "None is not of type" in e else f"product 스키마: {loc}"
        else:
            out["reason"] = "product 교차 규칙: " + e.split(":")[-1].strip()[:50]
        return out
    out["S2_product_ok"] = True
    leaf = leaves.get(p["category_code"])
    if leaf is None:
        out["reason"] = "소분류 없음"
        return out
    r = R.score_product(p, leaf, [], None, {}, today)
    if r["manual_review"]:
        out["reason"] = "v0 manual_review: " + (r["gate"] or ",".join(f for f in r["flags"] if f in ("no_price_basis",)) or f"confidence {r['confidence']}")
        return out
    out["S3_buy_price"] = True
    out["buy_price_krw"] = r["suggested_buy_price_krw"]
    out["buy_ratio"] = r["suggested_buy_ratio"]
    return out


def automation_rate(stage_rows: list[dict], denominator: str = "all") -> dict:
    """denominator: 'all' 전체 품목 / 'priced' 가격을 어떤 식으로든 구한 품목(입력 정가 또는 시세 대체)."""
    rows = stage_rows if denominator == "all" else [r for r in stage_rows if r.get("has_price")]
    n = len(rows)
    out = {"n": n, "denominator": denominator}
    for s in STAGES:
        out[s] = (sum(bool(r.get(s)) for r in rows) / n) if n else None
    out["reasons"] = Counter(r.get("reason") for r in rows if r.get("reason"))
    return out


# ---------------------------------------------------------------------------
# 5. 표본 수
# ---------------------------------------------------------------------------
def halfwidth(n: int, p: float = 0.9, z: float = 1.96) -> float | None:
    return z * sqrt(p * (1 - p) / n) if n else None


def n_for_halfwidth(h: float, p: float = 0.9, z: float = 1.96) -> int:
    return int(np.ceil(z * z * p * (1 - p) / (h * h)))
