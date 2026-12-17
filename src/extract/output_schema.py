"""과제 2 LLM 구조화 추출 출력 스키마 로더·검증기·변환기 (D030, 2026-12-16).

사용법:
    python -m src.extract.output_schema                      # 스키마 자체 점검 + 예시 레코드 검증
    python -m src.extract.output_schema --records out.jsonl  # JSONL 추출 결과 파일 검증

검증 3단계:
  1) JSON Schema(data/schema/extract_output.json, draft 2020-12) — 타입·enum·필수 키·additionalProperties
  2) 교차 규칙(이 모듈 cross_errors) —
       status ↔ value 일관성(extracted 는 value 필수·evidence ≥1, absent/not_applicable 은 value null,
       vague 는 evidence ≥1, inferred 영역은 inferred/absent 만), 근거 span 이 입력 범위 안이고
       text[start:end] == evidence.text, sheet cell 이 sheet_shape 안, image_ref 가 input.image_refs 안,
       날짜 문자열 길이 ↔ precision, net_content ↔ net_unit 짝, range 면 value_min ≤ value ≤ value_max,
       candidates[0].value == value, item_index 가 배열 순서, net_unit·등급·포장·소분류·basis 의 enum 값.
  3) 경고(검증 실패 아님) — inferred 필드가 rationale 없이 채워짐, confidence 없음.

변환:
  to_product(item, …) — ExtractOutput 의 품목 1개 → product.json 레코드(부분). 날짜 정밀도 정책
      (month → 'end'(말일)/'first'(1일)/'drop'(null)), 만원 단위 가격은 그대로(원 단위 정수).
  from_gold(sample, …) — D029 합성 샘플의 정답·표기 상태로 '오라클' 출력을 만든다(골드셋 템플릿·검증기 테스트용).
      evidence span 은 원문에서 값의 표기를 찾아 자동 부여하고, 못 찾으면 evidence 없이 두고 located=False 로 센다.
  from_regex_probe(sample) — D029 규칙 프로브를 이 스키마로 감싼 출력(= 최소 추출기).
"""
from __future__ import annotations

import argparse
import calendar
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from jsonschema import Draft202012Validator, FormatChecker

from src.extract import samples as X
from src.schema import categories as C

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "data" / "schema" / "extract_output.json"
EXAMPLES_PATH = REPO_ROOT / "data" / "schema" / "examples" / "extract_output_examples.jsonl"

EXTRACTED_FIELDS = ["name", "brand_name", "unit_count", "net_content", "net_unit", "variant",
                    "quantity_on_hand", "list_price_krw", "expiry_date", "manufacture_date",
                    "condition_text", "packaging_text", "lot_price_krw"]
EXTRACTED_REQUIRED = EXTRACTED_FIELDS[:9] + ["condition_text", "packaging_text"]
INFERRED_FIELDS = ["condition_grade", "packaging_state", "category_code", "brand_tier", "list_price_basis",
                   "size_class", "name_normalized"]
INFERRED_REQUIRED = INFERRED_FIELDS[:5]
DATE_FIELDS = {"expiry_date", "manufacture_date"}
PRICE_FIELDS = {"list_price_krw", "lot_price_krw"}
INT_FIELDS = {"unit_count", "quantity_on_hand"}
NUM_FIELDS = {"net_content"}
ENUM_VALUES = {
    "net_unit": {"g", "kg", "ml", "L", "ea", "m"},
    "condition_grade": {"S", "A", "B", "C", "reject"},
    "packaging_state": {"sealed", "box_opened", "box_damaged", "no_box", "repackaged"},
    "brand_tier": {"major", "mid", "minor", "unbranded", "unknown"},
    "list_price_basis": {"msrp", "seller_last_price", "market_estimate", "unknown"},
    "size_class": {"small", "medium", "large"},
}
STATUS_EXTRACT_OK = {"extracted", "vague", "inferred", "absent", "not_applicable", "conflict"}
STATUS_INFER_OK = {"inferred", "absent", "not_applicable"}
# D029 presence → status
PRESENCE_TO_STATUS = {"explicit": "extracted", "vague": "vague", "implicit": "inferred", "absent": "absent", "na": "not_applicable"}
DATE_LEN = {"day": 10, "month": 7, "year": 4}


# ---------------------------------------------------------------------------
# 1. 스키마·검증
# ---------------------------------------------------------------------------
def load_schema(path: Path = SCHEMA_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        schema = json.load(f)
    Draft202012Validator.check_schema(schema)
    return schema


def _validator(schema: dict) -> Draft202012Validator:
    return Draft202012Validator(schema, format_checker=FormatChecker())


def schema_errors(record: dict, validator: Draft202012Validator) -> list[str]:
    errs = []
    for e in sorted(validator.iter_errors(record), key=lambda e: [str(p) for p in e.path]):
        loc = "/".join(str(p) for p in e.path) or "<root>"
        errs.append(f"[schema] {loc}: {e.message[:160]}")
    return errs


def _ev_errors(ev: dict, loc: str, inp: dict, text: str | None, rows: list[list[str]] | None) -> list[str]:
    errs = []
    mod = ev["modality"]
    if mod not in inp.get("modalities", []):
        errs.append(f"[cross] {loc}: evidence modality {mod} 가 input.modalities 에 없음")
    if mod == "text":
        s, e = ev.get("start"), ev.get("end")
        if s is not None and e is not None:
            if e <= s:
                errs.append(f"[cross] {loc}: end({e}) ≤ start({s})")
            L = inp.get("text_length")
            if L is not None and e > L:
                errs.append(f"[cross] {loc}: span [{s},{e}) 가 text_length {L} 를 벗어남")
            if text is not None and text[s:e] != ev["text"]:
                errs.append(f"[cross] {loc}: text[{s}:{e}]={text[s:e]!r} ≠ evidence.text {ev['text']!r}")
    elif mod == "sheet":
        r, c = ev.get("row"), ev.get("col")
        if r is None or c is None:
            errs.append(f"[cross] {loc}: sheet evidence 에 row/col 없음")
        else:
            shp = inp.get("sheet_shape")
            if shp and (r >= shp["rows"] or c >= shp["cols"]):
                errs.append(f"[cross] {loc}: cell ({r},{c}) 가 sheet_shape {shp} 를 벗어남")
            if rows is not None and r < len(rows) and c < len(rows[r]):
                cell = rows[r][c]
                s, e = ev.get("start"), ev.get("end")
                if s is not None and e is not None and cell[s:e] != ev["text"]:
                    errs.append(f"[cross] {loc}: cell({r},{c})[{s}:{e}]={cell[s:e]!r} ≠ {ev['text']!r}")
                elif (s is None or e is None) and ev["text"] not in cell:
                    errs.append(f"[cross] {loc}: evidence.text {ev['text']!r} 가 cell({r},{c}) 안에 없음")
    elif mod == "image":
        if ev.get("image_ref") and ev["image_ref"] not in inp.get("image_refs", []):
            errs.append(f"[cross] {loc}: image_ref {ev['image_ref']} 가 input.image_refs 에 없음")
    return errs


def _field_errors(name: str, fld: dict, loc: str, area: str) -> list[str]:
    errs = []
    st, v = fld["status"], fld.get("value")
    ok = STATUS_EXTRACT_OK if area == "extracted" else STATUS_INFER_OK
    if st not in ok:
        errs.append(f"[cross] {loc}: {area} 필드 status={st} 불허")
    if st in ("absent", "not_applicable") and v is not None:
        errs.append(f"[cross] {loc}: status={st} 인데 value={v!r}")
    if st in ("extracted", "conflict") and v is None:
        errs.append(f"[cross] {loc}: status={st} 인데 value null")
    if st in ("extracted", "vague", "conflict") and not fld.get("evidence"):
        errs.append(f"[cross] {loc}: status={st} 인데 evidence 없음")
    if st == "conflict" and len(fld.get("evidence", [])) < 2:
        errs.append(f"[cross] {loc}: status=conflict 는 evidence ≥ 2")
    if name in ENUM_VALUES and v is not None and v not in ENUM_VALUES[name]:
        errs.append(f"[cross] {loc}: value {v!r} ∉ {sorted(ENUM_VALUES[name])}")
    if name in DATE_FIELDS and v is not None:
        p = fld.get("precision", "day")
        if p in DATE_LEN and len(v) != DATE_LEN[p]:
            errs.append(f"[cross] {loc}: value {v!r} 길이가 precision={p} 와 안 맞음")
        if p == "vague":
            errs.append(f"[cross] {loc}: precision=vague 면 value null")
        try:
            parts = [int(x) for x in v.split("-")]
            if len(parts) >= 2 and not 1 <= parts[1] <= 12:
                errs.append(f"[cross] {loc}: 월 {parts[1]} 범위 밖")
            if len(parts) == 3:
                date(*parts)
        except ValueError:
            errs.append(f"[cross] {loc}: 날짜 {v!r} 해석 불가")
    if name in DATE_FIELDS and fld.get("precision") == "vague" and st != "vague":
        errs.append(f"[cross] {loc}: precision=vague 면 status=vague")
    if (name in INT_FIELDS | NUM_FIELDS | PRICE_FIELDS) and fld.get("precision") == "range":
        lo, hi = fld.get("value_min"), fld.get("value_max")
        if lo is None or hi is None or v is None or not (lo <= v <= hi):
            errs.append(f"[cross] {loc}: precision=range 는 value_min ≤ value ≤ value_max 필요 ({lo},{v},{hi})")
    if fld.get("candidates"):
        if v is not None and fld["candidates"][0]["value"] != v:
            errs.append(f"[cross] {loc}: candidates[0].value {fld['candidates'][0]['value']!r} ≠ value {v!r}")
        sc = [c["score"] for c in fld["candidates"]]
        if sc != sorted(sc, reverse=True):
            errs.append(f"[cross] {loc}: candidates score 내림차순 아님")
    return errs


def cross_checks(record: dict, leaves: dict[str, C.Leaf] | None = None, text: str | None = None,
                 rows: list[list[str]] | None = None) -> tuple[list[str], list[str]]:
    """스키마 오류가 없는 레코드에 대한 교차 규칙. (errors, warnings). text/rows 를 주면 span 내용까지 대조."""
    errs: list[str] = []
    warns: list[str] = []
    inp = record["input"]
    if inp["input_type"] == "M1" and len(inp["modalities"]) < 2:
        errs.append("[cross] input: M1 은 modalities ≥ 2")
    if inp["input_type"].startswith("S") and "sheet" not in inp["modalities"]:
        errs.append("[cross] input: S* 유형인데 sheet 모달리티 없음")
    if inp["input_type"].startswith("T") and "text" not in inp["modalities"]:
        errs.append("[cross] input: T* 유형인데 text 모달리티 없음")
    if inp["input_type"].startswith("I") and "image" not in inp["modalities"]:
        errs.append("[cross] input: I* 유형인데 image 모달리티 없음")
    if text is not None and inp.get("text_length") is not None and inp["text_length"] != len(text):
        errs.append(f"[cross] input: text_length {inp['text_length']} ≠ len(text) {len(text)}")
    if rows is not None and inp.get("sheet_shape") is not None and inp["sheet_shape"]["rows"] != len(rows):
        errs.append(f"[cross] input: sheet_shape.rows {inp['sheet_shape']['rows']} ≠ len(rows) {len(rows)}")
    for i, it in enumerate(record["items"]):
        loc0 = f"items/{i}"
        if it["item_index"] != i:
            errs.append(f"[cross] {loc0}: item_index {it['item_index']} ≠ 배열 순서 {i}")
        for j, ev in enumerate(it["boundary"]["evidence"]):
            errs += _ev_errors(ev, f"{loc0}/boundary/evidence/{j}", inp, text, rows)
        for area, names in (("extracted", EXTRACTED_FIELDS), ("inferred", INFERRED_FIELDS)):
            for name in names:
                fld = it[area].get(name)
                if fld is None:
                    continue
                loc = f"{loc0}/{area}/{name}"
                errs += _field_errors(name, fld, loc, area)
                for j, ev in enumerate(fld.get("evidence", [])):
                    errs += _ev_errors(ev, f"{loc}/evidence/{j}", inp, text, rows)
                if area == "inferred" and fld["status"] == "inferred" and not fld.get("rationale") and not fld.get("evidence"):
                    warns.append(f"[warn] {loc}: inferred 인데 rationale·evidence 없음")
        ex = it["extracted"]
        nc, nu = ex["net_content"], ex["net_unit"]
        if (nc.get("value") is None) != (nu.get("value") is None):
            errs.append(f"[cross] {loc0}: net_content {nc.get('value')!r} 와 net_unit {nu.get('value')!r} 는 짝")
        cc = it["inferred"]["category_code"].get("value")
        if cc is not None and leaves is not None and cc not in leaves:
            errs.append(f"[cross] {loc0}/inferred/category_code: {cc} 가 categories.yaml 에 없음")
        for a in it.get("ambiguities", []):
            if a["chosen"] >= len(a["options"]):
                errs.append(f"[cross] {loc0}/ambiguities: chosen {a['chosen']} ≥ options {len(a['options'])}")
            for j, ev in enumerate(a["evidence"]):
                errs += _ev_errors(ev, f"{loc0}/ambiguities/evidence/{j}", inp, text, rows)
    for k, u in enumerate(record.get("unparsed", [])):
        for j, ev in enumerate(u["evidence"]):
            errs += _ev_errors(ev, f"unparsed/{k}/evidence/{j}", inp, text, rows)
    return errs, warns


def validate(record: dict, validator: Draft202012Validator | None = None, leaves: dict[str, C.Leaf] | None = None,
             text: str | None = None, rows: list[list[str]] | None = None) -> tuple[list[str], list[str]]:
    v = validator or _validator(load_schema())
    errs = schema_errors(record, v)
    if errs:
        return errs, []
    return cross_checks(record, leaves, text, rows)


# ---------------------------------------------------------------------------
# 2. 필드 생성 헬퍼
# ---------------------------------------------------------------------------
def field(value=None, status: str = "absent", evidence: list[dict] | None = None, precision: str | None = None,
          confidence: float | None = None, rationale: str | None = None, **extra) -> dict:
    d: dict = {"value": value, "status": status, "evidence": evidence or [], "confidence": confidence}
    if precision is not None:
        d["precision"] = precision
    if rationale is not None:
        d["rationale"] = rationale
    d.update(extra)
    return d


def ev_text(text: str, start: int, end: int) -> dict:
    return {"modality": "text", "text": text[start:end], "start": start, "end": end}


def ev_cell(rows: list[list[str]], r: int, c: int, start: int | None = None, end: int | None = None) -> dict:
    cell = rows[r][c]
    t = cell if start is None else cell[start:end]
    return {"modality": "sheet", "text": t, "row": r, "col": c, "start": start, "end": end}


def empty_item(idx: int, boundary: list[dict]) -> dict:
    return {
        "item_index": idx,
        "boundary": {"evidence": boundary},
        "extracted": {k: field() for k in EXTRACTED_REQUIRED},
        "inferred": {k: field() for k in INFERRED_REQUIRED},
        "ambiguities": [],
    }


def new_record(input_id: str, input_type: str, modalities: list[str], extractor: dict, *, noise: int | None = None,
               text: str | None = None, rows: list[list[str]] | None = None, header_row: int | None = None) -> dict:
    return {
        "schema_version": "0.1",
        "input": {
            "input_id": input_id, "input_type": input_type, "noise": noise, "modalities": modalities,
            "text_length": len(text) if text is not None else None,
            "sheet_shape": {"rows": len(rows), "cols": max(len(r) for r in rows) if rows else 0} if rows is not None else None,
            "header_row": header_row, "image_refs": [], "source_ref": None,
        },
        "items": [],
        "unparsed": [],
        "extractor": extractor,
    }


# ---------------------------------------------------------------------------
# 3. product.json 변환
# ---------------------------------------------------------------------------
def date_from_field(fld: dict, policy: str = "end") -> str | None:
    """DateField → 'YYYY-MM-DD' 또는 null. policy: month/year 정밀도를 'end'(말일·12-31)/'first'(1일)/'drop'(null)."""
    v = fld.get("value")
    if v is None:
        return None
    p = fld.get("precision", "day")
    if p == "relative":                      # 연도 없는 '12월까지' 를 기준일로 환산한 'YYYY-MM' → month 와 같게
        p = {10: "day", 7: "month", 4: "year"}.get(len(v), "vague")
    if p == "day":
        return v
    if policy == "drop" or p not in ("month", "year"):
        return None
    y = int(v[:4])
    m = int(v[5:7]) if p == "month" else (12 if policy == "end" else 1)
    d = calendar.monthrange(y, m)[1] if policy == "end" else 1
    return f"{y:04d}-{m:02d}-{d:02d}"


def to_product(item: dict, *, product_id: str, acquired_date: str, leaves: dict[str, C.Leaf] | None = None,
               date_policy: str = "end") -> dict:
    """ExtractOutput 품목 1개 → product.json 레코드. 못 채우는 필드는 None 으로 두어 product 검증기가 잡게 한다."""
    ex, inf = item["extracted"], item["inferred"]
    g = lambda area, k: area.get(k, {}).get("value")  # noqa: E731
    cc = g(inf, "category_code")
    size = g(inf, "size_class") or (leaves[cc].size_class if leaves and cc in leaves else None)
    price = g(ex, "list_price_krw")
    per = ex["list_price_krw"].get("per", "unknown")
    uc = g(ex, "unit_count") or 1
    if price is not None and per == "each":
        price = int(round(price * uc))
    elif price is not None and per == "lot":
        q = g(ex, "quantity_on_hand")
        price = int(round(price / q)) if q else None
    rec = {
        "schema_version": "0.1",
        "product_id": product_id,
        "name": g(inf, "name_normalized") or g(ex, "name"),
        "category_code": cc,
        "brand": {"name": g(ex, "brand_name"), "tier": g(inf, "brand_tier") or "unknown"},
        "list_price_krw": price,
        "list_price_basis": g(inf, "list_price_basis") or "unknown",
        "condition_grade": g(inf, "condition_grade"),
        "packaging_state": g(inf, "packaging_state"),
        "spec": {"unit_count": uc, "net_content": g(ex, "net_content"), "net_unit": g(ex, "net_unit"),
                 "size_class": size, "weight_g": None, "dimensions_cm": None, "variant": g(ex, "variant")},
        "quantity_on_hand": g(ex, "quantity_on_hand"),
        "acquired_date": acquired_date,
        "manufacture_date": date_from_field(ex.get("manufacture_date", {}), date_policy),
        "expiry_date": date_from_field(ex["expiry_date"], date_policy),
        "attributes": {},
        "source_text": None,
        "images": [],
    }
    return rec


# ---------------------------------------------------------------------------
# 4. D029 샘플 → 오라클 출력 (골드셋 템플릿·검증기 점검용)
# ---------------------------------------------------------------------------
_RE_NUM = r"(?<![\d.])({v})(?![\d])"


def _ws_search(phrase: str, text: str):
    """구절을 공백 무시(띄어쓰기 삭제·추가 잡음 허용)로 찾는다."""
    pat = r"\s*".join(re.escape(ch) for ch in phrase.replace(" ", ""))
    return re.search(pat, text)


def _find_number(text: str, v, start: int = 0) -> tuple[int, int] | None:
    """값 v 의 표기(정수·소수·천 단위 쉼표·만원)를 text 에서 찾는다. 없으면 None."""
    cands = []
    if isinstance(v, (int, float)):
        iv = int(v) if float(v).is_integer() else None
        if iv is not None:
            cands += [str(iv), f"{iv:,}"]
            if iv >= 10000:
                man = iv / 10000
                cands.append(str(int(man)) if man.is_integer() else f"{man:.1f}")
        else:
            cands.append(f"{v:g}")
    for c in cands:
        m = re.search(_RE_NUM.format(v=re.escape(c)), text[start:])
        if m:
            return start + m.start(1), start + m.end(1)
    return None


def _units_from_sample(s: X.Sample) -> list[tuple[str, dict]]:
    """품목별 (근거 텍스트, 위치 정보). T2 는 줄, S* 는 본문 행, 그 외는 원문 전체. probe_sample 과 같은 가정."""
    if s.text is not None:
        if s.input_type == "T2":
            units, pos = [], 0
            for ln in s.text.split("\n"):
                if ln.strip() and re.search(r"\d", ln):
                    units.append((ln, {"start": pos}))
                pos += len(ln) + 1
            units = units[:len(s.golds)]
            units += [("", {"start": 0})] * (len(s.golds) - len(units))
            return units
        return [(s.text, {"start": 0})] * len(s.golds)
    h_idx = next((i for i, r in enumerate(s.rows) if sum(any(c in al for al in X.HEADER_ALIASES.values()) for c in r) >= 2), 0)
    body = [(i, r) for i, r in enumerate(s.rows) if i > h_idx and r and r[0] not in ("합계", "")]
    units = [(" ".join(r), {"row": i, "header": s.rows[h_idx]}) for i, r in body][:len(s.golds)]
    units += [("", {"row": -1, "header": s.rows[h_idx]})] * (len(s.golds) - len(units))
    return units


def _ev_in_unit(s: X.Sample, unit: str, pos: dict, lo: int, hi: int) -> dict | None:
    """unit 안의 [lo,hi) 를 원문 좌표(text) 또는 (row,col,start,end)(sheet) 로 옮긴다."""
    if s.text is not None:
        st = pos["start"] + lo
        return ev_text(s.text, st, pos["start"] + hi)
    r = pos["row"]
    if r < 0:
        return None
    off = 0
    for c, cell in enumerate(s.rows[r]):
        if off <= lo < off + len(cell) and hi <= off + len(cell):
            return ev_cell(s.rows, r, c, lo - off, hi - off)
        off += len(cell) + 1
    return None


def from_gold(s: X.Sample, leaves: dict[str, C.Leaf] | None = None) -> tuple[dict, Counter]:
    """합성 샘플의 정답·표기 상태로 오라클 ExtractOutput 을 만든다. 반환 (record, 근거 자동 부여 집계)."""
    mod = ["text"] if s.text is not None else ["sheet"]
    rec = new_record(s.sample_id, s.input_type, mod, {"name": "gold", "version": "D029-synth", "model": None},
                     noise=s.noise, text=s.text, rows=s.rows)
    if s.rows is not None:
        rec["input"]["header_row"] = next((i for i, r in enumerate(s.rows) if sum(any(c in al for al in X.HEADER_ALIASES.values()) for c in r) >= 2), 0)
    stats: Counter = Counter()
    units = _units_from_sample(s)
    for i, (g, pres, (unit, pos)) in enumerate(zip(s.golds, s.presence, units)):
        if s.text is not None:
            bnd = [ev_text(s.text, pos["start"], pos["start"] + len(unit))] if unit else [ev_text(s.text, 0, len(s.text))]
        else:
            bnd = [ev_cell(s.rows, pos["row"], 0)] if pos["row"] >= 0 else [ev_cell(s.rows, 0, 0)]
        it = empty_item(i, bnd)
        ex, inf = it["extracted"], it["inferred"]

        def put(name: str, value, pres_key: str, precision: str | None = None, span: tuple[int, int] | None = None, **extra):
            st = PRESENCE_TO_STATUS[pres[pres_key]]
            if st == "vague" and span is None and unit:
                vag = [p for p in X.EXPIRY_VAGUE] if name in DATE_FIELDS else (["박스 단위"] if name == "unit_count" else [])
                for ph in vag:
                    m_ = _ws_search(ph, unit)
                    if m_:
                        span = (m_.start(), m_.end())
                        break
            evs = []
            if span is not None:
                e = _ev_in_unit(s, unit, pos, *span)
                if e is not None:
                    evs.append(e)
            if st in ("extracted", "vague"):
                stats[f"{name}:need"] += 1
                if evs:
                    stats[f"{name}:located"] += 1
                else:
                    st = "inferred"                 # 근거를 못 찾으면 오라클이라도 '추출' 이라 주장할 수 없다
                    stats[f"{name}:fallback_inferred"] += 1
            v = value if st in ("extracted", "inferred", "conflict") else None
            if st == "vague" and name in DATE_FIELDS:
                precision = "vague"
            ex[name] = field(v, st, evs, precision, **extra)

        # --- 추출 필드 ---
        m = re.search(re.escape(g["name"].split(" ")[0]), unit) if unit else None
        put("name", g["name"], "name", span=(m.start(), m.end()) if m else None)
        if g["brand_name"] and unit:
            m = re.search(re.escape(g["brand_name"]), unit)
            put("brand_name", g["brand_name"], "brand_name", span=(m.start(), m.end()) if m else None)
        else:
            put("brand_name", g["brand_name"], "brand_name")
        sp = _find_number(unit, g["unit_count"]) if (g["unit_count"] and g["unit_count"] > 1 and unit) else None
        put("unit_count", g["unit_count"], "unit_count", precision="exact", span=sp)
        sp = _find_number(unit, g["net_content"]) if (g["net_content"] is not None and unit) else None
        put("net_content", g["net_content"], "net_content", precision="exact", span=sp)
        if g["net_unit"] is not None and sp is not None:
            m = re.match(r"\s*([a-zA-Z가-힣]+)", unit[sp[1]:])
            usp = (sp[1] + m.start(1), sp[1] + m.end(1)) if m else None
        else:
            usp = None
        put("net_unit", g["net_unit"], "net_unit", span=usp)
        if g["variant"] and unit:
            m = re.search(re.escape(g["variant"]), unit)
            put("variant", g["variant"], "variant", span=(m.start(), m.end()) if m else None)
        else:
            put("variant", g["variant"], "variant")
        # 수량: 묶음 수와 같은 숫자면 두 번째 등장을 찾는다
        sp = _find_number(unit, g["quantity_on_hand"]) if unit else None
        if sp is not None and g["unit_count"] and g["unit_count"] == g["quantity_on_hand"]:
            sp2 = _find_number(unit, g["quantity_on_hand"], start=sp[1])
            sp = sp2 or sp
        put("quantity_on_hand", g["quantity_on_hand"], "quantity_on_hand", precision="exact", span=sp)
        sp = _find_number(unit, g["list_price_krw"]) if unit else None
        prec, pval = "exact", g["list_price_krw"]
        if sp is not None and re.match(r"\s*만", unit[sp[1]:]):
            prec = "man_won"
            pval = int(round(float(unit[sp[0]:sp[1]]) * 10000))      # 적힌 대로(반올림 손실 포함)
            if pres["list_price_krw"] == "vague":
                pres = dict(pres, list_price_krw="explicit")           # 값이 적혀 있으므로 extracted/man_won 으로 둔다
        put("list_price_krw", pval, "list_price_krw", precision=prec, span=sp, per="unit", basis_text=None)
        # 기한: 원문에서 날짜 표기를 찾아 정밀도를 읽는다
        sp, prec, val = None, "day", g["expiry_date"]
        if g["expiry_date"] and unit:
            for m in X.RE_DATE.finditer(unit):
                gg = m.groups()
                if gg[0]:
                    y, mo, d = int(gg[0]), int(gg[1]), (int(gg[2]) if gg[2] else None)
                elif gg[3]:
                    y, mo, d = 2000 + int(gg[3]), int(gg[4]), None
                elif gg[5]:
                    y, mo, d = 2000 + int(gg[5]), int(gg[6]), None
                else:
                    y, mo, d = 2000 + int(gg[7]), int(gg[8]), int(gg[9])
                if f"{y:04d}-{mo:02d}" == g["expiry_date"][:7]:
                    sp = (m.start(), m.end())
                    if d is None:
                        prec, val = "month", g["expiry_date"][:7]
                    break
            if sp is None:
                m = re.search(r"(?<!\d)(\d{1,2})월\s*까지", unit)
                if m and int(m.group(1)) == int(g["expiry_date"][5:7]):
                    sp, prec, val = (m.start(), m.end()), "relative", g["expiry_date"][:7]   # 연도 없음 → 기준일 기준 환산
        put("expiry_date", val, "expiry_date", precision=prec, span=sp)
        ex["manufacture_date"] = field(None, "absent", precision="day")
        # 상태·포장 묘사 원문: COND_PHRASES / COND_FALLBACK 구절을 찾는다
        phr, mm = None, None
        own = X.COND_PHRASES.get((g["condition_grade"], g["packaging_state"]), []) + X.COND_FALLBACK.get(g["condition_grade"], [])
        allp = sorted({p for v in X.COND_PHRASES.values() for p in v} | {p for v in X.COND_FALLBACK.values() for p in v}, key=lambda p: (-len(p), p))   # 동률은 사전순(프로세스 간 결정적)
        for ph in own + allp:
            mm = _ws_search(ph, unit) if (ph and unit) else None
            if mm:
                phr = mm.group(0)                     # 잡음(띄어쓰기 삭제)이 섞인 원문 그대로
                break
        if pres["condition_grade"] == "implicit":
            stats["condition_text:need"] += 1
        if phr:
            e = _ev_in_unit(s, unit, pos, mm.start(), mm.end())
            evs = [e] if e else []
            stats["condition_text:located"] += bool(evs)
            ex["condition_text"] = field(phr, "extracted" if evs else "inferred", evs)
            ex["packaging_text"] = field(phr, "extracted" if evs else "inferred", list(evs))
        else:
            if pres["condition_grade"] == "implicit":
                stats["condition_text:fallback_inferred"] += 1
            ex["condition_text"] = field(None, "absent")
            ex["packaging_text"] = field(None, "absent")
        # --- 추론 필드 (정답을 그대로, rationale 로 '묘사 → 등급' 명시) ---
        rat = f"묘사 {phr!r} → {g['condition_grade']}/{g['packaging_state']}" if phr else "합성 정답(묘사 없음)"
        inf["condition_grade"] = field(g["condition_grade"], "inferred", list(ex["condition_text"]["evidence"]), rationale=rat,
                                       candidates=[{"value": g["condition_grade"], "score": 1.0}])
        inf["packaging_state"] = field(g["packaging_state"], "inferred", list(ex["packaging_text"]["evidence"]), rationale=rat,
                                       candidates=[{"value": g["packaging_state"], "score": 1.0}])
        inf["category_code"] = field(g["category_code"], "inferred", rationale="합성 정답(입력에 없음)",
                                     candidates=[{"value": g["category_code"], "score": 1.0}])
        inf["brand_tier"] = field(g["brand_tier"], "inferred", rationale="합성 정답(입력에 없음)")
        inf["list_price_basis"] = field(g["list_price_basis"], "inferred", rationale="합성 정답(입력에 없음)")
        inf["size_class"] = field(leaves[g["category_code"]].size_class if leaves and g["category_code"] in leaves else None,
                                  "inferred" if leaves else "absent", rationale="카테고리 기본값")
        inf["name_normalized"] = field(g["name"], "inferred", rationale="합성 정답 상품명")
        # 혼동 케이스 라벨: ea 내용량·묶음+수량
        if g["net_unit"] == "ea" and ex["net_content"]["evidence"]:
            it["ambiguities"].append({"evidence": list(ex["net_content"]["evidence"]), "fields": ["net_content", "quantity_on_hand"],
                                      "options": ["내용량(낱개 수)", "보유 수량"], "chosen": 0, "reason": "ea 계열 단위 — 수량 표기와 표면 동형"})
        if g["unit_count"] and g["unit_count"] > 1 and ex["unit_count"]["evidence"] and ex["quantity_on_hand"]["evidence"]:
            it["ambiguities"].append({"evidence": ex["unit_count"]["evidence"] + ex["quantity_on_hand"]["evidence"],
                                      "fields": ["unit_count", "quantity_on_hand"], "options": ["묶음 수·수량", "수량·묶음 수"], "chosen": 0,
                                      "reason": "묶음 수와 수량 동시 명시"})
        rec["items"].append(it)
    return rec, stats


# ---------------------------------------------------------------------------
# 5. D029 규칙 프로브 → 스키마 (최소 추출기)
# ---------------------------------------------------------------------------
def _probe_with_spans(text: str) -> dict:
    out: dict = {}
    m = X.RE_QTY.search(text)
    if m:
        k = 1 if m.group(1) else 2
        out["quantity_on_hand"] = (int(m.group(k)), (m.start(k), m.end(k)))
    m = X.RE_UNIT_COUNT.search(text)
    if m:
        k = 1 if m.group(1) else 2
        out["unit_count"] = (int(m.group(k)), (m.start(k), m.end(k)))
    m = X.RE_CONTENT.search(text)
    if m:
        unit = m.group(2)
        std = {"그램": "g", "키로": "kg", "미리": "ml", "리터": "L", "미터": "m"}.get(unit, unit)
        std = {"G": "g", "KG": "kg", "ML": "ml", "l": "L", "M": "m", "Kg": "kg", "mL": "ml"}.get(std, std)
        out["net_content"] = (float(m.group(1)), (m.start(1), m.end(1)))
        out["net_unit"] = (std if std in ENUM_VALUES["net_unit"] else None, (m.start(2), m.end(2)))
    for m in X.RE_PRICE.finditer(text):
        if m.group(2):
            out["list_price_krw"] = (int(round(float(m.group(2)) * 10000)), (m.start(2), m.end(2)), "man_won")
            break
        v = int(m.group(1).replace(",", ""))
        before = text[max(0, m.start() - 6):m.start()]
        if re.search(r"(유통|기한|까지)\s*$", before) or re.fullmatch(r"20\d{6}|\d{6}", m.group(1)):
            continue
        if v >= 1000:
            out["list_price_krw"] = (v, (m.start(1), m.end(1)), "exact")
            break
    m = X.RE_DATE.search(text)
    if m:
        g = m.groups()
        if g[0]:
            y, mo, d = int(g[0]), int(g[1]), int(g[2]) if g[2] else None
        elif g[3]:
            y, mo, d = 2000 + int(g[3]), int(g[4]), None
        elif g[5]:
            y, mo, d = 2000 + int(g[5]), int(g[6]), None
        else:
            y, mo, d = 2000 + int(g[7]), int(g[8]), int(g[9])
        if 1 <= mo <= 12:
            ok_day = d is not None and 1 <= d <= calendar.monthrange(y, mo)[1]
            out["expiry_date"] = ((f"{y:04d}-{mo:02d}-{d:02d}", "day") if ok_day else (f"{y:04d}-{mo:02d}", "month"), (m.start(), m.end()))
    return out


def from_regex_probe(s: X.Sample) -> dict:
    """D029 규칙 프로브(숫자 필드 4 + 날짜)를 ExtractOutput 으로 감싼다. 상태·포장·추론 필드는 전부 absent."""
    mod = ["text"] if s.text is not None else ["sheet"]
    rec = new_record(s.sample_id, s.input_type, mod, {"name": "regex_probe", "version": "D029", "model": None},
                     noise=s.noise, text=s.text, rows=s.rows)
    units = _units_from_sample(s)
    for i, (unit, pos) in enumerate(units):
        if s.text is not None:
            bnd = [ev_text(s.text, pos["start"], pos["start"] + len(unit))] if unit else [ev_text(s.text, 0, len(s.text))]
            probe_text = unit
        else:
            bnd = [ev_cell(s.rows, pos["row"], 0)] if pos["row"] >= 0 else [ev_cell(s.rows, 0, 0)]
            # D029 probe_sample 과 같은 셀 → 텍스트 변환
            probe_text = _sheet_unit_text(s, pos)
        it = empty_item(i, bnd)
        got = _probe_with_spans(probe_text)
        for name, val in got.items():
            if name == "expiry_date":
                (v, prec), sp = val
                it["extracted"][name] = field(v, "extracted", _probe_ev(s, pos, probe_text, sp), precision=prec)
            elif name == "list_price_krw":
                v, sp, prec = val
                it["extracted"][name] = field(v, "extracted", _probe_ev(s, pos, probe_text, sp), precision=prec, per="unknown", basis_text=None)
            elif name == "net_unit":
                v, sp = val
                it["extracted"][name] = field(v, "extracted" if v else "absent", _probe_ev(s, pos, probe_text, sp) if v else [])
            else:
                v, sp = val
                it["extracted"][name] = field(v, "extracted", _probe_ev(s, pos, probe_text, sp), precision="exact")
        if ("net_content" in got) != (it["extracted"]["net_unit"]["value"] is not None):
            it["extracted"]["net_content"] = field()
            it["extracted"]["net_unit"] = field()
        if "expiry_date" not in got:
            it["extracted"]["expiry_date"] = field(precision="day")
        rec["items"].append(it)
    return rec


def _sheet_unit_text(s: X.Sample, pos: dict) -> str:
    if pos["row"] < 0:
        return ""
    header = pos["header"]
    mapped = {j: next((k for k, al in X.HEADER_ALIASES.items() if h in al), None) for j, h in enumerate(header)}
    parts = []
    for j, v in enumerate(s.rows[pos["row"]]):
        if not v:
            continue
        k = mapped.get(j)
        parts.append(f"수량 {v}" if k == "qty" else (f"정가 {v}원" if k == "price" and v.isdigit() else (f"유통기한 {v}" if k == "expiry" else v)))
    return " / ".join(parts)


def _probe_ev(s: X.Sample, pos: dict, probe_text: str, sp: tuple[int, int]) -> list[dict]:
    """프로브 텍스트 좌표를 원문 근거로. 표는 변환 텍스트라 셀 좌표를 못 되돌리므로 셀 전체를 근거로 둔다."""
    if s.text is not None:
        return [ev_text(s.text, pos["start"] + sp[0], pos["start"] + sp[1])]
    frag = probe_text[sp[0]:sp[1]]
    r = pos["row"]
    for c, cell in enumerate(s.rows[r]):
        if frag and frag in cell:
            k = cell.index(frag)
            return [ev_cell(s.rows, r, c, k, k + len(frag))]
    return [ev_cell(s.rows, r, 0)]


# ---------------------------------------------------------------------------
# 6. 품목 단위 비교 (임시 — 허용 오차는 D031b 에서 확정)
# ---------------------------------------------------------------------------
TOL = {"list_price_krw": 0.05}


def field_match(name: str, pred: dict, gold_value) -> bool | None:
    """예측 필드 vs 정답 값. 정답이 null 이면 None(평가 제외). 가격 ±5%, 기한은 예측 precision 에 맞춰 비교."""
    if gold_value is None:
        return None
    v = pred.get("value")
    if v is None:
        return False
    if name in DATE_FIELDS:
        p = pred.get("precision", "day")
        return str(gold_value)[:DATE_LEN.get(p, 10)] == v if p in DATE_LEN else False
    if name in PRICE_FIELDS:
        return abs(v - gold_value) <= TOL["list_price_krw"] * gold_value
    if name in INT_FIELDS | NUM_FIELDS:
        return float(v) == float(gold_value)
    return v == gold_value


# ---------------------------------------------------------------------------
# 7. CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=None)
    a = ap.parse_args(argv)
    schema = load_schema()
    v = _validator(schema)
    leaves = {l.code: l for l in C.load()}
    print(f"schema OK: {SCHEMA_PATH.relative_to(REPO_ROOT)} — $defs {len(schema['$defs'])}, 추출 필드 {len(EXTRACTED_FIELDS)}(필수 {len(EXTRACTED_REQUIRED)}), 추론 필드 {len(INFERRED_FIELDS)}(필수 {len(INFERRED_REQUIRED)})")
    path = a.records or EXAMPLES_PATH
    if not path.exists():
        print(f"records 없음: {path}")
        return 0
    n = n_err = n_warn = 0
    with open(path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip() or ln.startswith("#"):
                continue
            rec = json.loads(ln)
            errs, warns = validate(rec, v, leaves)
            n += 1
            n_err += bool(errs)
            n_warn += len(warns)
            for e in errs[:5]:
                print(f"  {rec['input']['input_id']}: {e}")
    print(f"{path.relative_to(REPO_ROOT)}: 레코드 {n}, 오류 레코드 {n_err}, 경고 {n_warn}")
    return 1 if n_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
