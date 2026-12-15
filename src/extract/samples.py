"""D029 과제 2 사전조사 — 소상공인 재고 입력 샘플 유형 체계 + 합성 샘플 렌더러 (2026-12-15).

실제 입력 샘플이 없으므로(Q-A), 합성 v2 상품 레코드(정답)를 입력 유형별 표면 형태로 **역렌더링**해
(입력 텍스트/표, 정답 필드, 필드별 표기 상태) 쌍을 만든다. 이 쌍은
  - D030 추출 필드·JSON 스키마의 설계 입력(어느 필드가 어느 유형에서 어떻게 나타나는지),
  - D031 골드셋 템플릿의 층화 기준(유형 × 잡음),
  - 규칙(정규식) 추출의 하한선 측정(LLM 이 필요한 필드 판별)
에 쓴다. 전부 합성이며, 렌더링 규칙은 연구보조의 가정이다(실 샘플 수령 후 교체).

유형 체계(§INPUT_TYPES): 텍스트 T1~T4 · 표 S1~S3 는 렌더링한다. 사진 I1~I6 · 혼합 M1 은 체계만 두고
렌더링하지 않는다(사진 합성은 의미가 없고, 실 샘플 전에는 골드셋 템플릿만 설계).

사용법:
    python -m src.extract.samples --n 300 --out research/2026-12-15/samples   # 샘플 생성 + 요약
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from src.schema import categories as C

REPO_ROOT = Path(__file__).resolve().parents[2]
V2_PRODUCTS = REPO_ROOT / "data" / "synth" / "v2" / "product.jsonl.gz"

# ---------------------------------------------------------------------------
# 1. 유형 체계
# ---------------------------------------------------------------------------
INPUT_TYPES: dict[str, dict] = {
    # --- 텍스트(자유텍스트) ---
    "T1": {"modality": "text", "name": "한 줄 채팅", "render": True,
           "desc": "카카오톡·문자 한 줄. 품목 1개, 띄어쓰기·단위 표기 제각각, 문장 끝에 수량·기한이 붙음."},
    "T2": {"modality": "text", "name": "여러 품목 목록", "render": True,
           "desc": "한 메시지에 2~5 품목을 줄바꿈·번호·불릿으로 나열. 품목 경계 분리가 선행 과제."},
    "T3": {"modality": "text", "name": "서술형", "render": True,
           "desc": "처분 사정·상태·위치 설명이 섞인 2~4문장. 상태등급·포장상태는 묘사로만 나타남."},
    "T4": {"modality": "text", "name": "반구조(키:값·슬래시)", "render": True,
           "desc": "'품명: … / 수량: …' 처럼 판매자가 스스로 구조화한 입력. 키 이름이 표준이 아님."},
    # --- 표(엑셀·CSV) ---
    "S1": {"modality": "sheet", "name": "표준형 표", "render": True,
           "desc": "열당 값 하나, 헤더가 우리 스키마와 1:1 대응 가능(품명·브랜드·규격·수량·정상가·유통기한·상태)."},
    "S2": {"modality": "sheet", "name": "셀 혼합형 표", "render": True,
           "desc": "상품 셀에 브랜드·규격·옵션이 합쳐지고, 수량·가격 셀에 단위·쉼표·원 표기가 섞임. 열은 적음."},
    "S3": {"modality": "sheet", "name": "비정형 표", "render": True,
           "desc": "헤더 이름 변형(제품명/품목/재고/소비자가), 열 누락, 상태·기한이 '비고' 자유텍스트에 묻힘."},
    # --- 사진(이미지) — 체계만 ---
    "I1": {"modality": "image", "name": "상품 정면 사진", "render": False,
           "desc": "브랜드·상품명·용량 판독 가능. 수량·가격·기한은 없음."},
    "I2": {"modality": "image", "name": "라벨·유통기한 클로즈업", "render": False,
           "desc": "유통기한·제조일·성분·KC 표시. 날짜 표기(YYYY.MM.DD / 까지 / 제조일+기간) 해석이 과제."},
    "I3": {"modality": "image", "name": "포장·박스 상태 사진", "render": False,
           "desc": "눌림·찢김·개봉 여부 → packaging_state·condition_grade 판정(M10 멀티모달 실험 대상)."},
    "I4": {"modality": "image", "name": "재고 더미·창고 사진", "render": False,
           "desc": "수량 추정(박스 수 세기)·보관 상태. 품목 식별은 어려움."},
    "I5": {"modality": "image", "name": "수기 장부·메모 사진", "render": False,
           "desc": "손글씨 OCR 후 T2 와 같은 처리. 숫자·단위 오독 위험."},
    "I6": {"modality": "image", "name": "화면 캡처(POS·쇼핑몰·엑셀)", "render": False,
           "desc": "표 OCR 후 S1~S3 처리. 쇼핑몰 캡처는 판매가(정상가 근거 seller_last_price)를 줌."},
    # --- 혼합 ---
    "M1": {"modality": "mixed", "name": "텍스트 + 사진", "render": False,
           "desc": "텍스트가 수량·가격, 사진이 품목·상태를 줌. 필드별 출처(모달리티) 기록이 필요."},
}
RENDERED_TYPES = [k for k, v in INPUT_TYPES.items() if v["render"]]
TEXT_TYPES = [k for k in RENDERED_TYPES if INPUT_TYPES[k]["modality"] == "text"]
SHEET_TYPES = [k for k in RENDERED_TYPES if INPUT_TYPES[k]["modality"] == "sheet"]

# 정답 필드(= product.json 의 추출 대상). category_code·brand.tier 는 입력에 절대 나타나지 않으므로 '추론 필드'.
GOLD_FIELDS = ["name", "brand_name", "unit_count", "net_content", "net_unit", "variant",
               "quantity_on_hand", "list_price_krw", "condition_grade", "packaging_state", "expiry_date"]
INFERRED_FIELDS = ["category_code", "brand_tier", "list_price_basis"]
# 필드별 표기 상태: explicit = 값이 그대로 적힘 / vague = 언급은 있으나 값 복원 불가("넉넉", "박스로")
#                   / implicit = 묘사로만(상태·포장) / absent = 없음 / na = 정답 자체가 null
PRESENCE = ("explicit", "vague", "implicit", "absent", "na")

# ---------------------------------------------------------------------------
# 2. 표기 변형 사전 (연구보조 가정 — 실 샘플로 교체 대상)
# ---------------------------------------------------------------------------
# 소분류 → 내용량 후보 (합성 v2 는 net_content 가 전부 null 이라 여기서 채운다)
CONTENT_BY_L2 = {
    "FD-PR": [(60, "g"), (120, "g"), (500, "g"), (1, "kg"), (240, "ml"), (500, "ml"), (1.5, "L")],
    "FD-HF": [(30, "ea"), (60, "ea"), (90, "ea"), (10, "g")],
    "LV-CL": [(1, "L"), (2.1, "L"), (3, "kg"), (100, "ea"), (30, "m")],
    "BT-CO": [(50, "ml"), (100, "ml"), (150, "ml"), (500, "ml"), (1, "L")],
    "BT-HC": [(50, "ea"), (100, "ea")],
    "HB-KD": [(80, "ea"), (100, "ea"), (240, "ml")],
    "HB-PL": [(2, "kg"), (7, "kg"), (50, "ea"), (100, "ea")],
}
UNIT_WRITE = {"g": ["g", "그램", "G"], "kg": ["kg", "키로", "KG"], "ml": ["ml", "mL", "미리"],
              "L": ["L", "리터", "l"], "ea": ["개", "매", "정", "포"], "m": ["m", "미터"]}
QTY_WRITE = ["{q}개", "{q}개 남음", "{q}개 있음", "재고 {q}", "{q}ea", "{q} 개", "{q}개 정리합니다", "총 {q}개"]
QTY_BOX_WRITE = ["{q}박스", "{q}박스 남음", "{q}box", "{q}상자"]          # unit_count>1 일 때: 묶음 단위 수량
UNIT_COUNT_WRITE = ["{n}입", "{n}개입", "x{n}", "*{n}", "{n}P", "{n}팩", "{n}개 묶음", "{n}개 1박스"]
PRICE_WRITE = ["정가 {p:,}원", "정상가 {p:,}", "소비자가 {p}원", "원래 {p:,}에 팔던거", "{man}만원", "판매가 {p:,}원", "{p}원짜리"]
EXPIRY_WRITE = ["유통기한 {yy}년{m}월", "유통기한 {Y}.{mm}.{dd}", "{Y}-{mm}-{dd}까지", "유통 {yy}.{m}", "기한 {Y}.{mm}",
                "유통기한 {yy}{mm}{dd}", "{m}월까지", "유통기한 {Y}년 {m}월 {d}일"]
EXPIRY_VAGUE = ["유통기한 넉넉함", "기한 많이 남음", "유통기한 아직 괜찮아요", "기한 얼마 안 남음"]
COND_PHRASES = {   # (condition_grade, packaging_state) → 묘사 후보. 등급 문자는 절대 안 씀(implicit)
    ("S", "sealed"): ["미개봉 새상품", "새거 그대로 밀봉", "박스 안 뜯음", "미개봉"],
    ("A", "sealed"): ["미개봉인데 전시했던거", "안 쓴거 새상품급", "미개봉 진열품"],
    ("A", "box_opened"): ["박스만 뜯음 사용 안함", "개봉만 했고 새거", "확인차 열어봄"],
    ("B", "box_opened"): ["박스 뜯었고 겉에 살짝 흠", "개봉 흔적 약간", "포장 조금 헐었어요"],
    ("B", "box_damaged"): ["박스 눌림 내용물 이상없음", "겉박스 찢어짐 내용 멀쩡", "상자 찌그러짐"],
    ("C", "box_damaged"): ["박스 많이 상함 안은 괜찮음", "겉면 변색 있음", "포장 훼손 심함"],
    ("C", "box_opened"): ["개봉 흔적 있고 겉 변색", "오래돼서 겉이 좀 바램"],
    ("B", "no_box"): ["박스 없음 벌크", "낱개로만 있음 박스 X", "박스 버려서 알맹이만"],
    ("C", "no_box"): ["박스 없고 흠집 있음", "벌크 상태 겉 하자"],
    ("A", "repackaged"): ["새 비닐로 재포장함", "재포장 상품"],
    ("B", "repackaged"): ["재포장했고 약간 흠", "다시 포장한거 겉 흔적"],
}
COND_FALLBACK = {"S": ["새상품", "미사용"], "A": ["거의 새것"], "B": ["약간 흠"], "C": ["하자 있음"]}
BRAND_WRITE = ["{b}", "{b} 제품", "브랜드 {b}", "({b})", "{b}꺼"]
KV_KEYS = {"name": ["품명", "상품", "제품명", "품목", "상품명"], "brand": ["브랜드", "제조사", "메이커"],
           "qty": ["수량", "재고", "남은수량", "보유"], "price": ["정가", "정상가", "소비자가", "가격"],
           "expiry": ["유통기한", "기한", "유통"], "cond": ["상태", "컨디션", "비고"], "spec": ["규격", "구성", "용량"]}
NARRATIVE_OPEN = ["매장 정리하면서 재고 처분합니다.", "폐업 준비 중이라 남은 물건 내놓습니다.", "창고에 오래 둔 재고예요.",
                  "시즌 지나서 안 나가는 상품 정리해요.", "거래처 반품 받은거 처리합니다."]
NARRATIVE_CLOSE = ["직접 오시면 더 드릴게요.", "택배 가능합니다.", "일괄로 가져가실 분 연락주세요.", "가격은 조정 가능.", ""]
SHEET_HEADERS = {
    "S1": ["품명", "브랜드", "규격", "옵션", "수량", "정상가", "유통기한", "상태", "포장"],
    "S2": ["상품", "수량", "가격", "비고"],
    "S3_pool": {"name": ["제품명", "품목", "상품명", "품명"], "brand": ["브랜드", "제조사", None],
                "qty": ["재고", "수량", "남은수량", "보유수량"], "price": ["소비자가", "정가", "원가", None],
                "expiry": ["기한", "유통기한", None], "note": ["비고", "참고", "메모"]},
}
HEADER_ALIASES = {  # 규칙 매퍼(하한선)용: 헤더 → 표준 열
    "name": {"품명", "상품", "제품명", "품목", "상품명"}, "brand": {"브랜드", "제조사", "메이커"},
    "spec": {"규격", "구성", "용량"}, "variant": {"옵션", "색상", "사이즈"}, "qty": {"수량", "재고", "남은수량", "보유수량", "보유"},
    "price": {"정상가", "정가", "소비자가", "가격", "원가", "판매가"}, "expiry": {"유통기한", "기한", "유통"},
    "cond": {"상태", "컨디션"}, "pack": {"포장", "포장상태"}, "note": {"비고", "참고", "메모"},
}


@dataclass
class Sample:
    sample_id: str
    input_type: str
    noise: int                       # 0 깨끗 / 1 띄어쓰기·구두점 / 2 + 오타·축약·이모티콘
    text: str | None                 # T1~T4
    rows: list[list[str]] | None     # S1~S3 (헤더 포함)
    golds: list[dict]                # 품목별 정답 (T2·S* 는 여러 개)
    presence: list[dict]             # 품목별 {field: PRESENCE}
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 3. 렌더러
# ---------------------------------------------------------------------------
class SampleRenderer:
    def __init__(self, products: list[dict], leaves: dict[str, C.Leaf], seed: int = 20261215):
        self.products = products
        self.leaves = leaves
        self.rng = np.random.default_rng(seed)

    # ---- 기본 조각 ----
    def _pick(self, xs):
        return xs[int(self.rng.integers(0, len(xs)))]

    def _content(self, p: dict) -> tuple[float | None, str | None]:
        if p["spec"].get("net_content"):
            return p["spec"]["net_content"], p["spec"]["net_unit"]
        pool = CONTENT_BY_L2.get(p["category_code"][:5])
        if self.leaves[p["category_code"]].expiry_class == "none":     # 내구재(의류·공구·완구…)는 내용량 없음
            pool = None
        if not pool or self.rng.random() < 0.25:
            return None, None
        return self._pick(pool)

    def _gold(self, p: dict, content) -> dict:
        nc, nu = content
        exp = p.get("expiry_date")
        return {"product_id": p["product_id"], "name": p["name"], "brand_name": p["brand"]["name"],
                "unit_count": p["spec"]["unit_count"], "net_content": nc, "net_unit": nu,
                "variant": p["spec"].get("variant"), "quantity_on_hand": p["quantity_on_hand"],
                "list_price_krw": p["list_price_krw"], "condition_grade": p["condition_grade"],
                "packaging_state": p["packaging_state"], "expiry_date": exp,
                "category_code": p["category_code"], "brand_tier": p["brand"]["tier"],
                "list_price_basis": p.get("list_price_basis", "unknown")}

    def _base_name(self, p: dict) -> str:
        # 합성 name = "<예시어> [variant] [N입]" → 예시어만 쓴다(규격·옵션은 따로 렌더링)
        leaf = self.leaves[p["category_code"]]
        for ex in sorted(leaf.examples, key=len, reverse=True):
            if p["name"].startswith(ex):
                return ex
        return p["name"].split(" ")[0]

    def _piece(self, kind: str, g: dict, pres: dict, p_drop: float) -> str | None:
        """필드 하나를 표기 변형으로 렌더링하고 presence 를 기록한다. None 이면 생략."""
        rng = self.rng
        if kind == "brand":
            if g["brand_name"] is None:
                pres["brand_name"] = "na"
                return "브랜드 없음" if rng.random() < 0.3 else None
            if rng.random() < p_drop:
                pres["brand_name"] = "absent"
                return None
            pres["brand_name"] = "explicit"
            return self._pick(BRAND_WRITE).format(b=g["brand_name"])
        if kind == "unit_count":
            if g["unit_count"] <= 1:
                pres["unit_count"] = "na"
                return None
            if rng.random() < p_drop:
                pres["unit_count"] = "vague" if rng.random() < 0.5 else "absent"
                return "박스 단위" if pres["unit_count"] == "vague" else None
            pres["unit_count"] = "explicit"
            return self._pick(UNIT_COUNT_WRITE).format(n=g["unit_count"])
        if kind == "content":
            if g["net_content"] is None:
                pres["net_content"] = pres["net_unit"] = "na"
                return None
            if rng.random() < p_drop:
                pres["net_content"] = pres["net_unit"] = "absent"
                return None
            pres["net_content"] = pres["net_unit"] = "explicit"
            v = g["net_content"]
            vs = str(int(v)) if float(v).is_integer() else str(v)
            return f"{vs}{self._pick(UNIT_WRITE[g['net_unit']])}"
        if kind == "variant":
            if not g["variant"]:
                pres["variant"] = "na"
                return None
            if rng.random() < p_drop:
                pres["variant"] = "absent"
                return None
            pres["variant"] = "explicit"
            return g["variant"]
        if kind == "qty":
            if rng.random() < p_drop * 0.4:          # 수량은 거의 항상 적는다
                pres["quantity_on_hand"] = "absent"
                return None
            pres["quantity_on_hand"] = "explicit"
            if g["unit_count"] > 1 and rng.random() < 0.5:
                return self._pick(QTY_BOX_WRITE).format(q=g["quantity_on_hand"])
            return self._pick(QTY_WRITE).format(q=g["quantity_on_hand"])
        if kind == "price":
            if rng.random() < p_drop:
                pres["list_price_krw"] = "absent"
                return None
            p = g["list_price_krw"]
            fmt = self._pick(PRICE_WRITE)
            if "{man}" in fmt:
                if p % 10000 != 0:
                    pres["list_price_krw"] = "vague"     # "3만원" 반올림 → 값 손실
                    return f"{p / 10000:.1f}만원".replace(".0만", "만")
                pres["list_price_krw"] = "explicit"
                return fmt.format(man=p // 10000)
            pres["list_price_krw"] = "explicit"
            return fmt.format(p=p)
        if kind == "expiry":
            if g["expiry_date"] is None:
                pres["expiry_date"] = "na"
                return None
            if rng.random() < p_drop:
                pres["expiry_date"] = "absent"
                return None
            d = date.fromisoformat(g["expiry_date"])
            if rng.random() < 0.15:
                pres["expiry_date"] = "vague"
                return self._pick(EXPIRY_VAGUE)
            fmt = self._pick(EXPIRY_WRITE)
            # 월·일 생략형은 값 일부 손실 → vague 가 아니라 explicit(월 단위) 로 두되 meta 에 정밀도 기록
            pres["expiry_date"] = "explicit"
            return fmt.format(Y=d.year, yy=d.year % 100, m=d.month, mm=f"{d.month:02d}", d=d.day, dd=f"{d.day:02d}")
        if kind == "cond":
            if rng.random() < p_drop:
                pres["condition_grade"] = pres["packaging_state"] = "absent"
                return None
            key = (g["condition_grade"], g["packaging_state"])
            if key in COND_PHRASES:
                pres["condition_grade"] = pres["packaging_state"] = "implicit"
                return self._pick(COND_PHRASES[key])
            pres["condition_grade"], pres["packaging_state"] = "implicit", "absent"
            return self._pick(COND_FALLBACK[g["condition_grade"]])
        raise KeyError(kind)

    def _noise(self, s: str, level: int) -> str:
        rng = self.rng
        if level <= 0:
            return s
        out = s
        # level 1: 띄어쓰기 붙이기/벌리기, 구두점 흔들기
        toks = out.split(" ")
        merged = []
        for t in toks:
            if merged and rng.random() < 0.25:
                merged[-1] += t
            else:
                merged.append(t)
        out = " ".join(merged)
        out = out.replace(",", self._pick([",", "", " ", ","]))
        if level >= 2:
            # 축약·오타·이모티콘 (오타는 한글 음절 하나를 이웃 음절로 바꾸는 대신 받침 탈락·자모 삽입만)
            subs = [("유통기한", "유통"), ("입니다", "임"), ("남음", "남았음"), ("정리합니다", "정리해요"), ("박스", "bx"),
                    ("개", "ㄱ"), ("미개봉", "미개봉ㅇㅇ"), ("새상품", "새상품!!"), ("원", "원~")]
            for a, b in subs:
                if a in out and rng.random() < 0.3:
                    out = out.replace(a, b, 1)
            if rng.random() < 0.5:
                out += self._pick([" ㅎㅎ", " ^^", "~", " ..", " 연락주세요", " ㅠㅠ"])
            if rng.random() < 0.3:
                out = out.lower()
        return out

    # ---- 품목 1개 → 조각들 ----
    def _item(self, p: dict, style: str, p_drop: float) -> tuple[dict, dict, dict]:
        """반환: (gold, presence, pieces{kind: str|None})"""
        g = self._gold(p, self._content(p))
        pres: dict = {}
        pieces = {k: self._piece(k, g, pres, p_drop) for k in
                  ("brand", "unit_count", "content", "variant", "qty", "price", "expiry", "cond")}
        pres["name"] = "explicit"
        for f in GOLD_FIELDS:
            pres.setdefault(f, "absent")
        pieces["name"] = self._base_name(p)
        return g, pres, pieces

    def _line_T1(self, pc: dict) -> str:
        head = [x for x in (pc["brand"], pc["name"], pc["content"], pc["variant"], pc["unit_count"]) if x]
        tail = [x for x in (pc["qty"], pc["cond"], pc["expiry"], pc["price"]) if x]
        if self.rng.random() < 0.5:
            tail = [x for x in (pc["qty"], pc["expiry"], pc["price"], pc["cond"]) if x]
        return " ".join(head + tail)

    def _line_T3(self, pc: dict) -> str:
        sent1 = " ".join(x for x in (pc["brand"], pc["name"], pc["content"], pc["variant"], pc["unit_count"]) if x)
        s = f"{self._pick(NARRATIVE_OPEN)} {sent1} {pc['qty'] or ''}".strip()
        if pc["cond"]:
            s += f". {pc['cond']}"
        if pc["expiry"]:
            s += f", {pc['expiry']}"
        if pc["price"]:
            s += f". {pc['price']}"
        s = s.rstrip(". ") + ". " + self._pick(NARRATIVE_CLOSE)
        return s.strip()

    def _line_T4(self, pc: dict) -> str:
        sep = self._pick([" / ", "\n", ", ", " | "])
        kv = [(self._pick(KV_KEYS["name"]), " ".join(x for x in (pc["name"], pc["content"], pc["variant"], pc["unit_count"]) if x))]
        if pc["brand"]:
            kv.append((self._pick(KV_KEYS["brand"]), pc["brand"]))
        if pc["qty"]:
            kv.append((self._pick(KV_KEYS["qty"]), re.sub(r"^(재고|총) ?", "", pc["qty"])))
        if pc["price"]:
            kv.append((self._pick(KV_KEYS["price"]), pc["price"]))
        if pc["expiry"]:
            kv.append((self._pick(KV_KEYS["expiry"]), re.sub(r"^(유통기한|유통|기한) ", "", pc["expiry"])))
        if pc["cond"]:
            kv.append((self._pick(KV_KEYS["cond"]), pc["cond"]))
        joiner = self._pick([": ", " : ", "="])
        return sep.join(f"{k}{joiner}{v}" for k, v in kv)

    # ---- 샘플 생성 ----
    def render_text(self, sid: str, itype: str, prods: list[dict], noise: int) -> Sample:
        p_drop = {0: 0.25, 1: 0.35, 2: 0.45}[noise]
        golds, press, lines = [], [], []
        for p in prods:
            g, pres, pc = self._item(p, itype, p_drop)
            if itype == "T3":
                line = self._line_T3(pc)
            elif itype == "T4":
                line = self._line_T4(pc)
            else:
                line = self._line_T1(pc)
            golds.append(g); press.append(pres); lines.append(self._noise(line, noise))
        if itype == "T2":
            bullet = self._pick(["{i}. ", "- ", "{i}) ", "", "• "])
            text = "\n".join(bullet.format(i=i + 1) + ln for i, ln in enumerate(lines))
            if self.rng.random() < 0.3:
                text = self._pick(["재고 정리 목록", "남은 물건들", "처분 리스트"]) + "\n" + text
        else:
            text = lines[0]
        return Sample(sid, itype, noise, text, None, golds, press, {"n_items": len(prods)})

    def render_sheet(self, sid: str, itype: str, prods: list[dict], noise: int) -> Sample:
        p_drop = {0: 0.1, 1: 0.2, 2: 0.3}[noise]
        golds, press, rows = [], [], []
        if itype == "S1":
            header = list(SHEET_HEADERS["S1"])
            for p in prods:
                g, pres, pc = self._item(p, itype, p_drop)
                # 표준형: 상태·포장은 enum 글자가 아니라 '미개봉/개봉' 식 단어 → implicit 유지
                cond = {"S": "새상품", "A": "미사용", "B": "약간 흠", "C": "하자"}[g["condition_grade"]] if pc["cond"] else ""
                pack = {"sealed": "미개봉", "box_opened": "개봉", "box_damaged": "박스 손상", "no_box": "박스 없음", "repackaged": "재포장"}[g["packaging_state"]] if pc["cond"] else ""
                spec = " ".join(x for x in (pc["content"], pc["unit_count"]) if x)
                rows.append([pc["name"], (g["brand_name"] or "") if pc["brand"] else "", spec, pc["variant"] or "",
                             str(g["quantity_on_hand"]) if pc["qty"] else "",
                             str(g["list_price_krw"]) if pc["price"] else "",
                             g["expiry_date"] if pc["expiry"] and pres["expiry_date"] == "explicit" else (pc["expiry"] or ""),
                             cond, pack])
                if pc["qty"]:
                    pres["quantity_on_hand"] = "explicit"
                if pc["price"]:
                    pres["list_price_krw"] = "explicit"
                golds.append(g); press.append(pres)
        elif itype == "S2":
            header = list(SHEET_HEADERS["S2"])
            for p in prods:
                g, pres, pc = self._item(p, itype, p_drop)
                item = " ".join(x for x in (pc["brand"], pc["name"], pc["content"], pc["variant"], pc["unit_count"]) if x)
                note = " ".join(x for x in (pc["cond"], pc["expiry"]) if x)
                rows.append([item, pc["qty"] or "", pc["price"] or "", note])
                golds.append(g); press.append(pres)
        else:  # S3: 헤더 변형 + 열 누락 + 비고에 묻힘
            pool = SHEET_HEADERS["S3_pool"]
            cols = {k: self._pick(v) for k, v in pool.items()}
            header = [h for h in cols.values() if h]
            for p in prods:
                g, pres, pc = self._item(p, itype, p_drop)
                item = " ".join(x for x in (pc["name"], pc["content"], pc["variant"], pc["unit_count"]) if x)
                if cols["brand"] is None and pc["brand"]:
                    item = f"{pc['brand']} {item}"
                note_bits = [pc["cond"]]
                if cols["expiry"] is None:
                    note_bits.append(pc["expiry"])
                if cols["price"] is None:
                    note_bits.append(pc["price"])
                row = {"name": item, "brand": (g["brand_name"] or "") if pc["brand"] else "",
                       "qty": pc["qty"] or "", "price": pc["price"] or "",
                       "expiry": pc["expiry"] or "", "note": " ".join(x for x in note_bits if x)}
                rows.append([row[k] for k, h in cols.items() if h])
                golds.append(g); press.append(pres)
        rows = [header] + rows
        if noise >= 1:   # 표 잡음: 빈 행·합계 행·제목 행
            if self.rng.random() < 0.5:
                rows = [["재고 목록 " + self._pick(["12월", "정리", "최종"])] + [""] * (len(header) - 1)] + rows
            if self.rng.random() < 0.5:
                rows.append(["합계"] + [""] * (len(header) - 1))
        return Sample(sid, itype, noise, None, rows, golds, press, {"n_items": len(prods), "header": header})

    def generate(self, n: int, types: list[str] | None = None, noise_levels=(0, 1, 2)) -> list[Sample]:
        types = types or RENDERED_TYPES
        out: list[Sample] = []
        idx = self.rng.permutation(len(self.products))
        pos = 0
        for i in range(n):
            itype = types[i % len(types)]
            noise = int(noise_levels[(i // len(types)) % len(noise_levels)])
            k = 1 if itype in ("T1", "T3", "T4") else (int(self.rng.integers(2, 6)) if itype == "T2" else int(self.rng.integers(3, 9)))
            if pos + k > len(idx):
                idx = self.rng.permutation(len(self.products)); pos = 0
            prods = [self.products[int(j)] for j in idx[pos:pos + k]]
            pos += k
            sid = f"D029-{i:04d}"
            out.append(self.render_text(sid, itype, prods, noise) if itype in TEXT_TYPES else self.render_sheet(sid, itype, prods, noise))
        return out


# ---------------------------------------------------------------------------
# 4. 규칙(정규식) 추출 하한선 — "LLM 없이 표면 패턴으로 얼마나 복원되나"
# ---------------------------------------------------------------------------
RE_QTY = re.compile(r"(?:재고|수량|보유|총)\s*[:=]?\s*(\d+)|(\d+)\s*(?:개|ea|박스|bx|box|상자)(?!입|\s*묶음|\s*1박스)", re.I)
RE_UNIT_COUNT = re.compile(r"(\d+)\s*(?:입|개입|P|팩|봉|개 묶음|개 1박스)|[x*×](\d+)(?!\d)", re.I)
RE_CONTENT = re.compile(r"(\d+(?:\.\d+)?)\s*(g|kg|ml|L|그램|키로|미리|리터|m|미터)(?![a-zA-Z가-힣])", re.I)
# 'ea' 계열(개·매·정·포)은 수량 표기와 겹쳐 규칙으로는 못 가른다 → 의도적으로 제외(§2 에서 ea 내용량 재현율 0 으로 드러남)
RE_PRICE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d{4,})\s*원?|(\d+(?:\.\d)?)\s*만\s*원")
RE_DATE = re.compile(r"(20\d{2})[.\-/년 ]\s*(\d{1,2})(?:[.\-/월 ]\s*(\d{1,2}))?|(\d{2})년\s*(\d{1,2})월|(\d{2})\.(\d{1,2})(?![.\d])|(\d{2})(\d{2})(\d{2})(?=까지|\b)")


def regex_probe(text: str) -> dict:
    """텍스트 한 덩어리(품목 1개 가정)에서 숫자 필드 4개 + 날짜를 규칙으로 뽑는다."""
    out: dict = {}
    m = RE_QTY.search(text)
    if m:
        out["quantity_on_hand"] = int(m.group(1) or m.group(2))
    m = RE_UNIT_COUNT.search(text)
    if m:
        out["unit_count"] = int(m.group(1) or m.group(2))
    m = RE_CONTENT.search(text)
    if m:
        out["net_content"] = float(m.group(1))
    for m in RE_PRICE.finditer(text):
        if m.group(2):
            out["list_price_krw"] = int(round(float(m.group(2)) * 10000))
            break
        v = int(m.group(1).replace(",", ""))
        before = text[max(0, m.start() - 6):m.start()]
        if re.search(r"(유통|기한|까지)\s*$", before) or re.fullmatch(r"20\d{6}|\d{6}", m.group(1)):
            continue                                                  # 날짜(20270419·270901) 제외
        if v >= 1000:
            out["list_price_krw"] = v
            break
    m = RE_DATE.search(text)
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
            out["expiry_month"] = f"{y:04d}-{mo:02d}"
            if d:
                out["expiry_date"] = f"{y:04d}-{mo:02d}-{d:02d}"
    return out


def probe_sample(s: Sample) -> list[dict]:
    """품목 단위 (gold vs regex) 비교. T2 는 줄 단위로 품목을 나눈다(정답 순서 가정 — 분리 성공 시 상한)."""
    if s.text is not None:
        units = [ln for ln in s.text.split("\n") if ln.strip()] if s.input_type == "T2" else [s.text]
        if s.input_type == "T2":
            units = [u for u in units if re.search(r"\d", u)] [:len(s.golds)]
            if len(units) != len(s.golds):
                units = (units + [""] * len(s.golds))[:len(s.golds)]
        elif s.input_type == "T4":
            units = [s.text.replace("\n", " / ")]
    else:
        header = s.meta["header"]
        # 헤더 행 찾기: 별칭 사전에 2개 이상 맞는 첫 행 (제목 행·빈 행을 건너뛰는 규칙)
        h_idx = next((i for i, r in enumerate(s.rows) if sum(any(c in al for al in HEADER_ALIASES.values()) for c in r) >= 2), 0)
        header = s.rows[h_idx]
        body = [r for r in s.rows[h_idx + 1:] if r and r[0] not in ("합계", "")]
        mapped = {j: next((k for k, al in HEADER_ALIASES.items() if h in al), None) for j, h in enumerate(header)}
        units = []
        for r in body:
            parts = []
            for j, v in enumerate(r):
                if not v:
                    continue
                k = mapped.get(j)
                if k == "qty":
                    parts.append(f"수량 {v}")
                elif k == "price":
                    parts.append(f"정가 {v}원" if v.isdigit() else v)
                elif k == "expiry":
                    parts.append(f"유통기한 {v}")
                else:
                    parts.append(v)
            units.append(" / ".join(parts))
        units = (units + [""] * len(s.golds))[:len(s.golds)]
    res = []
    for u, g, pres in zip(units, s.golds, s.presence):
        got = regex_probe(u)
        row = {"sample_id": s.sample_id, "input_type": s.input_type, "noise": s.noise}
        for f in ("quantity_on_hand", "unit_count", "net_content", "list_price_krw"):
            row[f"{f}_pres"] = pres[f]
            row[f"{f}_hit"] = (f in got and g[f] is not None and float(got[f]) == float(g[f]))
            row[f"{f}_false"] = (f in got and (g[f] is None or float(got[f]) != float(g[f])))
        row["expiry_date_pres"] = pres["expiry_date"]
        row["expiry_month_hit"] = ("expiry_month" in got and g["expiry_date"] is not None and got["expiry_month"] == g["expiry_date"][:7])
        row["expiry_date_hit"] = ("expiry_date" in got and got["expiry_date"] == g["expiry_date"])
        row["expiry_false"] = ("expiry_month" in got and (g["expiry_date"] is None or got["expiry_month"] != g["expiry_date"][:7]))
        res.append(row)
    return res


# ---------------------------------------------------------------------------
# 5. 입출력
# ---------------------------------------------------------------------------
def load_v2_products(path: Path = V2_PRODUCTS) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip() and not ln.startswith("#")]


def write_samples(samples: list[Sample], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    tp = out_dir / "samples_text.jsonl"
    with open(tp, "w", encoding="utf-8") as f:
        f.write("# D029 합성 입력 샘플(텍스트 T1~T4). 전부 합성 v2 상품에서 역렌더링. 실제 소상공인 입력 아님.\n")
        for s in samples:
            if s.text is not None:
                f.write(json.dumps({"sample_id": s.sample_id, "input_type": s.input_type, "noise": s.noise, "text": s.text,
                                    "golds": s.golds, "presence": s.presence}, ensure_ascii=False) + "\n")
    paths["text"] = tp
    gp = out_dir / "samples_sheet_gold.jsonl"
    with open(gp, "w", encoding="utf-8") as f:
        f.write("# D029 합성 입력 샘플(표 S1~S3)의 정답·표기 상태. 표 본문은 sheets/<sample_id>.csv. 전부 합성.\n")
        for s in samples:
            if s.rows is not None:
                f.write(json.dumps({"sample_id": s.sample_id, "input_type": s.input_type, "noise": s.noise, "header": s.meta["header"],
                                    "golds": s.golds, "presence": s.presence}, ensure_ascii=False) + "\n")
    paths["sheet_gold"] = gp
    sd = out_dir / "sheets"
    sd.mkdir(exist_ok=True)
    for s in samples:
        if s.rows is not None:
            with open(sd / f"{s.sample_id}.csv", "w", encoding="utf-8", newline="") as f:
                csv.writer(f).writerows(s.rows)
    paths["sheets"] = sd
    return paths


def presence_table(samples: list[Sample]) -> dict[tuple[str, str], Counter]:
    """(input_type, field) → Counter(presence)"""
    t: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for s in samples:
        for pres in s.presence:
            for f in GOLD_FIELDS:
                t[(s.input_type, f)][pres[f]] += 1
    return t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=210)
    ap.add_argument("--seed", type=int, default=20261215)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    leaves = {l.code: l for l in C.load()}
    r = SampleRenderer(load_v2_products(), leaves, seed=a.seed)
    samples = r.generate(a.n)
    paths = write_samples(samples, a.out)
    print(f"samples {len(samples)} → {paths['text']}, {paths['sheet_gold']}, {paths['sheets']}/")
    for s in samples[:7]:
        print("—", s.sample_id, s.input_type, "noise", s.noise)
        print(s.text if s.text is not None else "\n".join(",".join(r) for r in s.rows[:3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
