"""D031 추출 평가용 골드셋 — 평면(CSV) 라벨 템플릿 ↔ D030 ExtractOutput 왕복 변환기 + 라벨 점검기 + 표본 추첨 + 라벨러 일치도.

평면 템플릿(`data/gold/template.csv`) 한 행 = 품목 하나. 열 = 메타 14 + 추출 필수 11 × (value·status·[precision]·evidence)
+ 추론 필수 5 × (value·status). 사람이 엑셀에서 채우는 것을 전제로 좌표(start/end·row/col)는 쓰지 않고
근거 **원문 문자열**(공백·오타 포함 그대로)만 적게 하며, 변환기가 원문에서 위치를 찾아 D030 evidence 로 올린다.

전부 합성(D029 샘플)으로 설계·검증. 실 샘플이 오면 같은 칸에 교체한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from src.extract import output_schema as O
from src.extract import samples as X
from src.schema import categories as C

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLD_DIR = REPO_ROOT / "data" / "gold"
TEMPLATE_PATH = GOLD_DIR / "template.csv"
SYNTH_GOLD_PATH = GOLD_DIR / "gold_v0_synth.csv"
GOLD_VERSION = "0.1"
EV_SEP = " || "                       # 근거가 둘 이상일 때 구분자(원문에 나올 가능성이 낮은 문자열)

META_COLS = ["gold_id", "sample_id", "input_type", "noise", "modality", "origin", "source_ref", "item_index",
             "boundary_text", "labeler", "label_date", "label_status", "ambiguity", "note"]
EXTRACTED = list(O.EXTRACTED_REQUIRED)            # 11
INFERRED = list(O.INFERRED_REQUIRED)              # 5
PRECISION_FIELDS = ["unit_count", "net_content", "quantity_on_hand", "list_price_krw", "expiry_date"]
PRECISION_OK = {
    "unit_count": {"exact", "approx", "range"}, "net_content": {"exact", "approx", "range"},
    "quantity_on_hand": {"exact", "approx", "range"}, "list_price_krw": {"exact", "man_won", "approx", "range"},
    "expiry_date": {"day", "month", "year", "relative", "vague"},
}
STATUS_EXTRACTED_OK = O.STATUS_EXTRACT_OK
STATUS_INFERRED_OK = O.STATUS_INFER_OK
LABEL_STATUS_OK = {"draft", "final", "pending", "skip"}
ORIGIN_OK = {"synth", "real"}
# D029 §6 배분: 50건 = 입력(샘플) 수. I·M1 은 렌더러가 없어 실 샘플 자리(placeholder).
ALLOCATION = {"T1": 10, "T2": 8, "T3": 6, "T4": 6, "S1": 4, "S2": 5, "S3": 5, "I2": 2, "I3": 2, "M1": 2}
NOISE_RATIO = (0.4, 0.4, 0.2)
MIN_CONFUSION = 5


def template_columns() -> list[str]:
    cols = list(META_COLS)
    for f in EXTRACTED:
        cols += [f"{f}_value", f"{f}_status"]
        if f in PRECISION_FIELDS:
            cols.append(f"{f}_precision")
        cols.append(f"{f}_evidence")
    for f in INFERRED:
        cols += [f"{f}_value", f"{f}_status"]
    return cols


COLUMNS = template_columns()


def empty_row() -> dict[str, str]:
    return {c: "" for c in COLUMNS}


# ---------------------------------------------------------------------------
# 1. ExtractOutput → 평면 행
# ---------------------------------------------------------------------------
def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


_UNIT_SUFFIX = re.compile(r"(?:개입|개\s?묶음|개|박스|상자|box|bx|ea|매|정|포|만\s?원|원|kg|KG|g|G|그램|키로|mL|ml|ML|미리|리터|L|l|P|팩|봉|미터|m)(?![a-zA-Z가-힣])")
_UNIT_PREFIX = re.compile(r"[x*×]$")


def widen_numeric_evidence(text: str, start: int, end: int) -> tuple[int, int]:
    """숫자만인 근거 '3' 을 '3개'·'x3'·'73,100원' 처럼 단위 토큰까지 넓힌다(사람 라벨 지침과 같게 — 숫자만 적으면 원문에서 자리가 여러 곳)."""
    m = _UNIT_SUFFIX.match(text, end)
    if m:
        end = m.end()
    m = _UNIT_PREFIX.search(text[max(0, start - 1):start])
    if m:
        start -= 1
    return start, end


def _widen_record_evidence(rec: dict, text: str | None, rows: list[list[str]] | None) -> dict:
    rec = json.loads(json.dumps(rec, ensure_ascii=False))
    for it in rec["items"]:
        for f in O.INT_FIELDS | O.NUM_FIELDS | O.PRICE_FIELDS:
            fld = it["extracted"].get(f)
            if not fld:
                continue
            for e in fld["evidence"]:
                if e["modality"] == "text" and text is not None and e.get("start") is not None:
                    s, t = widen_numeric_evidence(text, e["start"], e["end"])
                    e.update(start=s, end=t, text=text[s:t])
                elif e["modality"] == "sheet" and rows is not None and e.get("start") is not None:
                    cell = rows[e["row"]][e["col"]]
                    s, t = widen_numeric_evidence(cell, e["start"], e["end"])
                    e.update(start=s, end=t, text=cell[s:t])
    return rec


def _boundary_text(evs: list[dict], widen) -> str:
    """표 품목은 행 전체(' ' 로 이음)를 적어 사람이 행을 알아보게 한다. 텍스트는 근거 문자열 그대로."""
    rows = widen[1] if widen else None
    if rows is not None and evs and evs[0]["modality"] == "sheet" and evs[0].get("row") is not None:
        return " ".join(rows[evs[0]["row"]]).strip()
    return EV_SEP.join(e["text"] for e in evs)


def rows_from_record(rec: dict, *, origin: str = "synth", source_ref: str = "", labeler: str = "oracle",
                     label_date: str | None = None, label_status: str = "draft",
                     widen: tuple[str | None, list[list[str]] | None] | None = None) -> list[dict[str, str]]:
    """D030 레코드(오라클·LLM 출력 모두)를 템플릿 행(품목당 1행)으로 편다. evidence 는 text 만 남긴다.
    widen=(text, rows) 를 주면 숫자 필드 근거를 단위 토큰까지 넓힌다."""
    if widen is not None:
        rec = _widen_record_evidence(rec, *widen)
    inp = rec["input"]
    out = []
    for it in rec["items"]:
        row = empty_row()
        row.update({
            "gold_id": f"{inp['input_id']}#{it['item_index']}", "sample_id": inp["input_id"], "input_type": inp["input_type"],
            "noise": _fmt(inp.get("noise")), "modality": "+".join(inp["modalities"]), "origin": origin, "source_ref": source_ref,
            "item_index": str(it["item_index"]), "boundary_text": _boundary_text(it["boundary"]["evidence"], widen),
            "labeler": labeler, "label_date": label_date or date.today().isoformat(), "label_status": label_status,
            "ambiguity": ";".join("+".join(a["fields"]) for a in it.get("ambiguities", [])), "note": "",
        })
        for f in EXTRACTED:
            fld = it["extracted"][f]
            row[f"{f}_value"] = _fmt(fld.get("value"))
            row[f"{f}_status"] = fld["status"]
            if f in PRECISION_FIELDS:
                row[f"{f}_precision"] = fld.get("precision") or ""
            row[f"{f}_evidence"] = EV_SEP.join(e["text"] for e in fld.get("evidence", []))
        for f in INFERRED:
            fld = it["inferred"][f]
            row[f"{f}_value"] = _fmt(fld.get("value"))
            row[f"{f}_status"] = fld["status"]
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 2. 평면 행 → ExtractOutput (근거 문자열을 원문에서 찾아 좌표를 붙인다)
# ---------------------------------------------------------------------------
def _parse_value(f: str, s: str):
    if s == "":
        return None
    if f in O.INT_FIELDS:
        return int(float(s))
    if f in O.NUM_FIELDS:
        return float(s)
    if f in O.PRICE_FIELDS:
        return int(float(s))
    return s


def _locate_text(text: str, needle: str, lo: int = 0, hi: int | None = None, used: set | None = None) -> tuple[int, int] | None:
    """원문 [lo,hi) 안에서 needle 의 첫 등장(이미 쓴 자리는 건너뜀). 없으면 공백 무시 탐색."""
    hi = len(text) if hi is None else hi
    seg = text[lo:hi]
    start = 0
    while True:
        i = seg.find(needle, start)
        if i < 0:
            break
        sp = (lo + i, lo + i + len(needle))
        if not used or sp not in used:
            return sp
        start = i + 1
    m = O._ws_search(needle, seg)
    return (lo + m.start(), lo + m.end()) if m else None


def _locate_sheet(rows: list[list[str]], needle: str, row: int | None) -> dict | None:
    cand = [row] if row is not None else range(len(rows))
    for r in cand:
        for c, cell in enumerate(rows[r]):
            if cell == needle:
                return O.ev_cell(rows, r, c)
            i = cell.find(needle)
            if i >= 0:
                return O.ev_cell(rows, r, c, i, i + len(needle))
    return None


def _boundary(row: dict, text: str | None, rows: list[list[str]] | None) -> tuple[list[dict], tuple[int, int] | int | None, list[str]]:
    """boundary_text → (boundary evidence, 품목 범위(text: (lo,hi) / sheet: 행 번호), 오류)"""
    bt = row["boundary_text"]
    if text is not None:
        if bt:
            sp = _locate_text(text, bt)
            if sp is None:
                return [O.ev_text(text, 0, len(text))], (0, len(text)), [f"boundary_text 를 원문에서 못 찾음: {bt[:30]!r}"]
            return [O.ev_text(text, *sp)], sp, []
        return [O.ev_text(text, 0, len(text))], (0, len(text)), []
    # sheet: 행 전체를 ' ' 로 이은 것 또는 첫 셀
    for r, cells in enumerate(rows):
        if bt and (" ".join(cells).strip() == bt or (cells and cells[0] == bt)):
            return [O.ev_cell(rows, r, 0)], r, []
    return [O.ev_cell(rows, 0, 0)], None, ([f"boundary_text 를 표에서 못 찾음: {bt[:30]!r}"] if bt else ["boundary_text 비어 있음(표는 행 지정 필수)"])


def record_from_rows(rows: list[dict], *, text: str | None = None, sheet: list[list[str]] | None = None,
                     extractor: dict | None = None, leaves: dict | None = None) -> tuple[dict, list[str]]:
    """같은 sample_id 의 템플릿 행들 → D030 레코드. 반환 (record, 변환 오류 목록). 오류가 있어도 레코드는 돌려준다(검증은 호출자가)."""
    assert rows, "빈 행"
    r0 = rows[0]
    mod = ["text"] if text is not None else (["sheet"] if sheet is not None else ["image"])
    rec = O.new_record(r0["sample_id"], r0["input_type"], mod, extractor or {"name": "gold", "version": f"D031-{GOLD_VERSION}", "model": None},
                       noise=int(r0["noise"]) if r0["noise"] != "" else None, text=text, rows=sheet)
    if sheet is not None:
        rec["input"]["header_row"] = next((i for i, r in enumerate(sheet) if sum(any(c in al for al in X.HEADER_ALIASES.values()) for c in r) >= 2), 0)
    errs: list[str] = []
    for row in sorted(rows, key=lambda r: int(r["item_index"])):
        gid = row["gold_id"]
        bnd, scope, e = _boundary(row, text, sheet)
        errs += [f"{gid}: {x}" for x in e]
        it = O.empty_item(int(row["item_index"]), bnd)
        used: set = set()

        def evidence_for(f: str) -> list[dict]:
            evs = []
            for needle in filter(None, row[f"{f}_evidence"].split(EV_SEP)):
                if text is not None:
                    lo, hi = scope
                    sp = _locate_text(text, needle, lo, hi, used) or _locate_text(text, needle, 0, None, used)
                    if sp is None:
                        errs.append(f"{gid}: {f} 근거 {needle[:30]!r} 를 원문에서 못 찾음")
                        continue
                    used.add(sp)
                    evs.append(O.ev_text(text, *sp))
                elif sheet is not None:
                    ev = _locate_sheet(sheet, needle, scope if isinstance(scope, int) else None)
                    if ev is None:
                        errs.append(f"{gid}: {f} 근거 {needle[:30]!r} 를 표에서 못 찾음")
                        continue
                    evs.append(ev)
                else:
                    evs.append({"modality": "image", "text": needle, "image_ref": row["source_ref"] or None, "bbox": None})
            return evs

        for f in EXTRACTED:
            st = row[f"{f}_status"] or "absent"
            val = _parse_value(f, row[f"{f}_value"])
            prec = row.get(f"{f}_precision", "") or None
            extra = {"per": "unit", "basis_text": None} if f in O.PRICE_FIELDS else {}
            if f in O.PRICE_FIELDS and prec is None:
                prec = "exact"
            if f in O.DATE_FIELDS and prec is None:
                prec = "day" if val else ("vague" if st == "vague" else "day")
            if f in (O.INT_FIELDS | O.NUM_FIELDS) and prec is None:
                prec = "exact"
            it["extracted"][f] = O.field(val, st, evidence_for(f), prec, **extra)
        it["extracted"]["manufacture_date"] = O.field(None, "absent", precision="day")
        for f in INFERRED:
            st = row[f"{f}_status"] or "absent"
            val = _parse_value(f, row[f"{f}_value"])
            extra = {}
            if f in ("condition_grade", "packaging_state"):
                src = "condition_text" if f == "condition_grade" else "packaging_text"
                extra["evidence"] = list(it["extracted"][src]["evidence"])
            if f in ("condition_grade", "packaging_state", "category_code") and val is not None:
                extra["candidates"] = [{"value": val, "score": 1.0}]
            it["inferred"][f] = O.field(val, st, extra.pop("evidence", None), rationale="사람 라벨(골드셋)" if st == "inferred" else None, **extra)
        if leaves is not None:
            cc = it["inferred"]["category_code"]["value"]
            it["inferred"]["size_class"] = O.field(leaves[cc].size_class if cc in leaves else None, "inferred" if cc in leaves else "absent", rationale="카테고리 기본값")
        if row["ambiguity"]:
            for amb in row["ambiguity"].split(";"):
                fs = [x for x in amb.split("+") if x]
                evs = [e for f in fs for e in it["extracted"].get(f, {}).get("evidence", [])]
                if evs and len(fs) >= 2:
                    it["ambiguities"].append({"evidence": evs[:10], "fields": fs, "options": fs, "chosen": 0, "reason": "골드셋 혼동 표시"})
        rec["items"].append(it)
    return rec, errs


# ---------------------------------------------------------------------------
# 3. 평면 행 점검 (원문 없이 가능한 것 + 원문 있으면 근거 탐색)
# ---------------------------------------------------------------------------
_DATE_RE = {"day": r"\d{4}-\d{2}-\d{2}", "month": r"\d{4}-\d{2}", "year": r"\d{4}", "relative": r"\d{4}-\d{2}", "vague": r""}


def check_row(row: dict, *, text: str | None = None, sheet: list[list[str]] | None = None, leaves: dict | None = None) -> list[str]:
    """한 행의 라벨 일관성 오류 목록(빈 목록 = 통과). label_status 가 pending/skip 이면 메타만 본다."""
    errs = []
    gid = row.get("gold_id", "?")
    missing = [c for c in COLUMNS if c not in row]
    if missing:
        return [f"{gid}: 열 누락 {missing[:5]}"]
    if row["origin"] not in ORIGIN_OK:
        errs.append(f"{gid}: origin {row['origin']!r}")
    if row["label_status"] not in LABEL_STATUS_OK:
        errs.append(f"{gid}: label_status {row['label_status']!r}")
    if row["input_type"] not in X.INPUT_TYPES:
        errs.append(f"{gid}: input_type {row['input_type']!r}")
    if row["label_status"] in ("pending", "skip"):
        return errs
    if sheet is not None and not row["boundary_text"]:
        errs.append(f"{gid}: 표 입력은 boundary_text(행) 필수")
    for f in EXTRACTED:
        st, val, ev = row[f"{f}_status"], row[f"{f}_value"], row[f"{f}_evidence"]
        if st not in STATUS_EXTRACTED_OK:
            errs.append(f"{gid}: {f}_status {st!r}")
            continue
        if st in ("extracted", "vague") and not ev:
            errs.append(f"{gid}: {f} status {st} 인데 evidence 비어 있음")
        if st in ("absent", "not_applicable") and val:
            errs.append(f"{gid}: {f} status {st} 인데 value {val!r}")
        if st in ("extracted", "inferred", "conflict") and not val and f != "expiry_date":
            errs.append(f"{gid}: {f} status {st} 인데 value 비어 있음")
        if val:
            try:
                v = _parse_value(f, val)
            except ValueError:
                errs.append(f"{gid}: {f}_value {val!r} 숫자 아님")
                continue
            if f in O.ENUM_VALUES and v not in O.ENUM_VALUES[f]:
                errs.append(f"{gid}: {f}_value {val!r} enum 밖")
        if f in PRECISION_FIELDS:
            p = row[f"{f}_precision"]
            if p and p not in PRECISION_OK[f]:
                errs.append(f"{gid}: {f}_precision {p!r}")
            if f == "expiry_date" and val and p in _DATE_RE and p != "vague" and not re.fullmatch(_DATE_RE[p], val):
                errs.append(f"{gid}: expiry_date {val!r} 가 precision {p} 와 안 맞음")
            if f == "expiry_date" and val and not p:
                errs.append(f"{gid}: expiry_date 값이 있으면 precision 필수")
        if ev and (text is not None or sheet is not None):
            for needle in filter(None, ev.split(EV_SEP)):
                found = (_locate_text(text, needle) is not None) if text is not None else (_locate_sheet(sheet, needle, None) is not None)
                if not found:
                    errs.append(f"{gid}: {f} 근거 {needle[:30]!r} 가 원문에 없음")
    nc, nu = row["net_content_value"], row["net_unit_value"]
    if bool(nc) != bool(nu):
        errs.append(f"{gid}: net_content/net_unit 짝이 안 맞음")
    for f in INFERRED:
        st, val = row[f"{f}_status"], row[f"{f}_value"]
        if st not in STATUS_INFERRED_OK:
            errs.append(f"{gid}: {f}_status {st!r} (추론 영역은 inferred/absent/not_applicable)")
            continue
        if st == "inferred" and not val:
            errs.append(f"{gid}: {f} inferred 인데 value 비어 있음")
        if st != "inferred" and val:
            errs.append(f"{gid}: {f} status {st} 인데 value {val!r}")
        if val and f in O.ENUM_VALUES and val not in O.ENUM_VALUES[f]:
            errs.append(f"{gid}: {f}_value {val!r} enum 밖")
        if val and f == "category_code" and leaves is not None and val not in leaves:
            errs.append(f"{gid}: category_code {val!r} 없음")
    if row["condition_grade_status"] == "inferred" and row["condition_text_status"] == "absent" and not row["note"]:
        errs.append(f"{gid}: condition_grade 를 추론했는데 condition_text 가 absent — note 에 근거 필요")
    return errs


# ---------------------------------------------------------------------------
# 4. 표본 추첨 (D029 §6 배분 + 잡음 4:4:2 + 혼동 케이스 과대 표집)
# ---------------------------------------------------------------------------
def is_confusion(s: X.Sample) -> bool:
    """ea 계열 내용량이 적혀 있거나, 묶음 수·수량이 동시에 명시된 품목을 하나라도 가진 샘플."""
    for g, p in zip(s.golds, s.presence):
        if g["net_unit"] == "ea" and p["net_content"] == "explicit":
            return True
        if g["unit_count"] and g["unit_count"] > 1 and p["unit_count"] == "explicit" and p["quantity_on_hand"] == "explicit":
            return True
    return False


def select_samples(samples: list[X.Sample], allocation: dict[str, int] = ALLOCATION, noise_ratio=NOISE_RATIO,
                   seed: int = 20261217, min_confusion: int = MIN_CONFUSION) -> tuple[list[X.Sample], dict]:
    """유형별 n 을 잡음 0/1/2 에 noise_ratio 로 나눠 추첨. 혼동 샘플이 min_confusion 미만이면 혼동 샘플을 우선 뽑아 채운다."""
    rng = np.random.default_rng(seed)
    pool: dict[tuple[str, int], list[X.Sample]] = defaultdict(list)
    for s in samples:
        pool[(s.input_type, s.noise)].append(s)
    chosen: list[X.Sample] = []
    plan: dict = {}
    for t, n in allocation.items():
        if t not in X.RENDERED_TYPES:
            plan[t] = {"n": n, "rendered": False}
            continue
        counts = [int(round(n * r)) for r in noise_ratio]
        counts[0] += n - sum(counts)
        plan[t] = {"n": n, "rendered": True, "noise": counts}
        for lv, k in enumerate(counts):
            cand = list(pool[(t, lv)])
            if len(cand) < k:
                raise ValueError(f"{t} 잡음 {lv}: 후보 {len(cand)} < 필요 {k}")
            conf = [s for s in cand if is_confusion(s)]
            plain = [s for s in cand if not is_confusion(s)]
            need_conf = max(0, min_confusion - sum(is_confusion(s) for s in chosen))
            k_conf = min(k, len(conf), need_conf)
            pick = [conf[i] for i in rng.choice(len(conf), k_conf, replace=False)] if k_conf else []
            rest = [s for s in cand if s not in pick]
            pick += [rest[i] for i in rng.choice(len(rest), k - k_conf, replace=False)]
            chosen += sorted(pick, key=lambda s: s.sample_id)
    plan["confusion"] = sum(is_confusion(s) for s in chosen)
    return chosen, plan


def placeholder_rows(allocation: dict[str, int] = ALLOCATION) -> list[dict[str, str]]:
    """렌더러가 없는 유형(사진·혼합)의 실 샘플 자리. label_status=pending."""
    out = []
    for t, n in allocation.items():
        if t in X.RENDERED_TYPES:
            continue
        mod = X.INPUT_TYPES[t]["modality"]
        for i in range(n):
            row = empty_row()
            row.update({"gold_id": f"REAL-{t}-{i:02d}#0", "sample_id": f"REAL-{t}-{i:02d}", "input_type": t, "noise": "", "modality": mod,
                        "origin": "real", "source_ref": f"data/collect/inbox/task2/<{t} 파일명>", "item_index": "0", "labeler": "",
                        "label_date": "", "label_status": "pending", "note": f"실 샘플 대기 — {X.INPUT_TYPES[t]['name']}"})
            out.append(row)
    return out


# ---------------------------------------------------------------------------
# 5. 라벨러 일치도 (같은 gold_id 를 두 사람이 채웠을 때)
# ---------------------------------------------------------------------------
def _kappa(a: list, b: list) -> float | None:
    if not a:
        return None
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)


def agreement(rows_a: list[dict], rows_b: list[dict]) -> dict[str, dict]:
    """필드별 value 일치율(field_match 허용 오차)·status Cohen κ·evidence 문자열 일치율. 양쪽 모두 있는 gold_id 만."""
    b = {r["gold_id"]: r for r in rows_b}
    pairs = [(r, b[r["gold_id"]]) for r in rows_a if r["gold_id"] in b]
    out: dict[str, dict] = {"_n": {"items": len(pairs)}}
    for f in EXTRACTED + INFERRED:
        va, vb, sa, sb, ea, eb = [], [], [], [], [], []
        for ra, rb in pairs:
            sa.append(ra[f"{f}_status"]); sb.append(rb[f"{f}_status"])
            xa, xb = ra[f"{f}_value"], rb[f"{f}_value"]
            if xa or xb:
                try:
                    pa = {"value": _parse_value(f, xa), "precision": ra.get(f"{f}_precision") or "day"}
                    m = O.field_match(f, pa, _parse_value(f, xb)) if xb else False
                except ValueError:
                    m = xa == xb
                va.append(bool(m) if xa else False); vb.append(True)
            if f in EXTRACTED and (ra[f"{f}_evidence"] or rb[f"{f}_evidence"]):
                ea.append(ra[f"{f}_evidence"].replace(" ", "") == rb[f"{f}_evidence"].replace(" ", ""))
        out[f] = {"n_value": len(va), "value_match": (sum(va) / len(va)) if va else None,
                  "status_kappa": _kappa(sa, sb), "status_match": sum(x == y for x, y in zip(sa, sb)) / len(sa) if sa else None,
                  "n_evidence": len(ea), "evidence_match": (sum(ea) / len(ea)) if ea else None}
    return out


# ---------------------------------------------------------------------------
# 6. 입출력
# ---------------------------------------------------------------------------
def write_rows(rows: list[dict], path: Path, header_comment: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:           # 엑셀이 한글을 바로 읽도록 BOM
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    return path


def read_rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def source_for(row: dict, samples_by_id: dict[str, X.Sample]) -> tuple[str | None, list[list[str]] | None]:
    s = samples_by_id.get(row["sample_id"])
    if s is None:
        return None, None
    return s.text, s.rows


def _split_sheet_condition_cols(rows: list[dict], s: X.Sample) -> int:
    """표에 '상태'·'포장' 열이 따로 있으면 condition_text ← 상태 셀, packaging_text ← 포장 셀 (오라클은 한 구절을 둘에 복사한다). 반환: 고친 행 수."""
    if s.rows is None:
        return 0
    h_idx = next((i for i, r in enumerate(s.rows) if sum(any(c in al for al in X.HEADER_ALIASES.values()) for c in r) >= 2), 0)
    hdr = s.rows[h_idx]
    ci = next((i for i, h in enumerate(hdr) if h in X.HEADER_ALIASES["cond"]), None)
    pi = next((i for i, h in enumerate(hdr) if h in X.HEADER_ALIASES["pack"]), None)
    if ci is None or pi is None:
        return 0
    n = 0
    for row in rows:
        r = next((i for i, cells in enumerate(s.rows) if i > h_idx and (" ".join(cells).strip() == row["boundary_text"] or (cells and cells[0] == row["boundary_text"]))), None)
        if r is None:
            continue
        cond, pack = s.rows[r][ci].strip(), s.rows[r][pi].strip()
        if cond:
            row["condition_text_value"], row["condition_text_status"], row["condition_text_evidence"] = cond, "extracted", cond
        if pack:
            row["packaging_text_value"], row["packaging_text_status"], row["packaging_text_evidence"] = pack, "extracted", pack
        n += bool(cond or pack)
    return n


def build(samples: list[X.Sample], leaves: dict, *, seed: int = 20261217, label_date: str | None = None,
          sample_dir: str = "research/2026-12-15/samples") -> tuple[list[dict], list[dict], dict]:
    """(템플릿 행 = 빈 예시 1행 + 사진·혼합 자리, 합성 골드 행, 추첨 계획)"""
    chosen, plan = select_samples(samples, seed=seed)
    gold_rows: list[dict] = []
    for s in chosen:
        rec, _ = O.from_gold(s, leaves)
        ref = f"{sample_dir}/samples_text.jsonl#{s.sample_id}" if s.text is not None else f"{sample_dir}/sheets/{s.sample_id}.csv"
        new = rows_from_record(rec, origin="synth", source_ref=ref, labeler="oracle(D029 정답)", label_date=label_date,
                               label_status="draft", widen=(s.text, s.rows))
        _split_sheet_condition_cols(new, s)
        gold_rows += new
    for row in gold_rows:
        # 골드셋 원칙: 입력에서 알 수 없는 것은 정답이 아니다. 묘사가 없으면 등급·포장 라벨은 absent(평가 제외).
        if row["condition_text_status"] == "absent":
            for f in ("condition_grade", "packaging_state"):
                row[f"{f}_value"], row[f"{f}_status"] = "", "absent"
            row["note"] = "상태·포장 묘사 없음 → 등급 라벨 불가(합성 정답은 있으나 버림)"
    gold_rows += placeholder_rows()
    example = empty_row()
    example.update({"gold_id": "<sample_id>#<item_index>", "sample_id": "<입력 ID>", "input_type": "T1~T4/S1~S3/I1~I6/M1", "noise": "0/1/2 또는 빈칸",
                    "modality": "text/sheet/image/text+image", "origin": "synth/real", "source_ref": "원문 파일 경로(#id 또는 행)", "item_index": "0부터",
                    "boundary_text": "품목 경계 원문(T2 줄·표 행 전체·사진은 빈칸)", "labeler": "이름", "label_date": "YYYY-MM-DD",
                    "label_status": "draft/final/pending/skip", "ambiguity": "필드+필드;… (혼동 케이스)", "note": "자유"})
    for f in EXTRACTED:
        example[f"{f}_value"] = {"expiry_date": "YYYY-MM[-DD]", "net_unit": "g/kg/ml/L/ea/m"}.get(f, "적힌 값 그대로(숫자는 숫자만)")
        example[f"{f}_status"] = "extracted/vague/inferred/absent/not_applicable/conflict"
        if f in PRECISION_FIELDS:
            example[f"{f}_precision"] = "/".join(sorted(PRECISION_OK[f]))
        example[f"{f}_evidence"] = "원문 그대로(공백·오타 포함) — 둘 이상이면 ' || ' 로"
    for f in INFERRED:
        example[f"{f}_value"] = "/".join(sorted(O.ENUM_VALUES[f])) if f in O.ENUM_VALUES else "소분류 코드(categories.yaml)"
        example[f"{f}_status"] = "inferred/absent/not_applicable"
    template_rows = [example] + placeholder_rows()
    return template_rows, gold_rows, plan


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="template.csv 와 gold_v0_synth.csv 를 생성")
    ap.add_argument("--check", type=Path, default=None, help="채운 골드 CSV 점검(합성 샘플 원문으로 근거 탐색)")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--n", type=int, default=420)
    a = ap.parse_args(argv)
    leaves = {l.code: l for l in C.load()}
    r = X.SampleRenderer(X.load_v2_products(), leaves, seed=20261215)
    samples = r.generate(a.n)
    by_id = {s.sample_id: s for s in samples}
    if a.build:
        t_rows, g_rows, plan = build(samples, leaves, seed=a.seed)
        write_rows(t_rows, TEMPLATE_PATH)
        write_rows(g_rows, SYNTH_GOLD_PATH)
        print(f"template {TEMPLATE_PATH.relative_to(REPO_ROOT)}: 열 {len(COLUMNS)}, 행 {len(t_rows)} ; gold {SYNTH_GOLD_PATH.relative_to(REPO_ROOT)}: 행 {len(g_rows)} ; 계획 {json.dumps(plan, ensure_ascii=False)}")
    if a.check:
        rows = read_rows(a.check)
        n_err = 0
        for row in rows:
            text, sheet = source_for(row, by_id)
            for e in check_row(row, text=text, sheet=sheet, leaves=leaves):
                print("  ", e); n_err += 1
        print(f"{a.check}: 행 {len(rows)}, 오류 {n_err}")
        return 1 if n_err else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
