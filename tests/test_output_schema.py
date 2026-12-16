"""D030 추출 출력 스키마·검증기·변환기 테스트."""
import copy
from datetime import date

import pytest

from src.extract import output_schema as O
from src.extract import samples as X
from src.schema import categories as C
from src.schema import product as P


@pytest.fixture(scope="module")
def leaves():
    return {l.code: l for l in C.load()}


@pytest.fixture(scope="module")
def samples(leaves):
    r = X.SampleRenderer(X.load_v2_products(), leaves, seed=20261215)
    return r.generate(42)      # 유형 7 × 잡음 3 × 2


@pytest.fixture(scope="module")
def validator():
    return O._validator(O.load_schema())


def test_schema_loads_and_field_lists_match_schema():
    schema = O.load_schema()
    ex = schema["$defs"]["ItemExtract"]["properties"]["extracted"]
    inf = schema["$defs"]["ItemExtract"]["properties"]["inferred"]
    assert set(ex["properties"]) == set(O.EXTRACTED_FIELDS)
    assert set(ex["required"]) == set(O.EXTRACTED_REQUIRED)
    assert set(inf["properties"]) == set(O.INFERRED_FIELDS)
    assert set(inf["required"]) == set(O.INFERRED_REQUIRED)
    assert set(O.ENUM_VALUES["packaging_state"]) == set(P.load_schema()["properties"]["packaging_state"]["enum"])


def test_gold_oracle_validates_for_every_type(samples, validator, leaves):
    seen = set()
    for s in samples:
        rec, st = O.from_gold(s, leaves)
        errs, _ = O.validate(rec, validator, leaves, text=s.text, rows=s.rows)
        assert errs == [], (s.sample_id, errs[:3])
        assert len(rec["items"]) == len(s.golds)
        seen.add(s.input_type)
    assert seen == set(X.RENDERED_TYPES)


def test_regex_probe_wraps_and_validates(samples, validator, leaves):
    for s in samples:
        rec = O.from_regex_probe(s)
        errs, _ = O.validate(rec, validator, leaves, text=s.text, rows=s.rows)
        assert errs == [], (s.sample_id, errs[:3])
        for it in rec["items"]:
            for f, fl in it["extracted"].items():
                if fl["status"] == "extracted":
                    assert fl["evidence"], (s.sample_id, f)


def test_cross_rules_catch_mutations(samples, validator, leaves):
    s = next(x for x in samples if x.input_type == "T4" and x.noise == 0)
    base, _ = O.from_gold(s, leaves)
    assert O.validate(base, validator, leaves, text=s.text)[0] == []

    def broken(fn):
        r = copy.deepcopy(base)
        fn(r)
        return O.validate(r, validator, leaves, text=s.text)[0]

    assert broken(lambda r: r["items"][0]["extracted"]["quantity_on_hand"].update(evidence=[]))
    assert broken(lambda r: r["items"][0]["extracted"]["brand_name"].update(status="absent", value="X"))
    assert broken(lambda r: r["items"][0]["inferred"]["brand_tier"].update(status="extracted"))
    assert broken(lambda r: r["items"][0]["inferred"]["category_code"].update(value="ZZ-ZZ-ZZZ", candidates=[]))
    assert broken(lambda r: r["items"][0]["extracted"].update(hallucinated={"value": 1, "status": "absent"}))
    assert broken(lambda r: r["items"][0]["extracted"]["expiry_date"].update(value="2027-04", precision="day", status="extracted",
                                                                               evidence=[O.ev_text(s.text, 0, 2)]))
    assert broken(lambda r: r["input"].update(modalities=["sheet"]))


def test_date_policy_and_relative():
    f = {"value": "2027-04", "status": "extracted", "precision": "month"}
    assert O.date_from_field(f, "end") == "2027-04-30"
    assert O.date_from_field(f, "first") == "2027-04-01"
    assert O.date_from_field(f, "drop") is None
    assert O.date_from_field({"value": "2028-02", "status": "extracted", "precision": "relative"}, "end") == "2028-02-29"
    assert O.date_from_field({"value": "2027", "status": "extracted", "precision": "year"}, "end") == "2027-12-31"
    assert O.date_from_field({"value": "2027-04-03", "status": "extracted", "precision": "day"}, "drop") == "2027-04-03"
    assert O.date_from_field({"value": None, "status": "vague", "precision": "vague"}, "end") is None


def test_to_product_roundtrip_passes_d003_validator(samples, leaves):
    by_pid = {p["product_id"]: p for p in X.load_v2_products()}
    pv = P._validator(P.load_schema())
    n_ok = n = 0
    for s in samples:
        rec, _ = O.from_gold(s, leaves)
        for it, g in zip(rec["items"], s.golds):
            p = O.to_product(it, product_id=g["product_id"], acquired_date=by_pid[g["product_id"]]["acquired_date"], leaves=leaves)
            if p["list_price_krw"] is None or p["quantity_on_hand"] is None or p["expiry_date"] is None and g["expiry_date"]:
                continue        # 입력에 없는 필드는 product 필수 위반이 맞다
            n += 1
            errs = P.schema_errors(p, pv) or P.cross_errors(p, leaves, date(2026, 12, 16))
            n_ok += not errs
    assert n >= 20 and n_ok / n >= 0.9      # 남는 실패는 D003 교차 규칙(기한 경과·임박 등급) — 정책 의존


def test_price_per_and_man_won():
    it = O.empty_item(0, [{"modality": "text", "text": "x"}])
    it["extracted"]["list_price_krw"] = O.field(1500, "extracted", [{"modality": "text", "text": "1500"}], precision="exact", per="each")
    it["extracted"]["unit_count"] = O.field(24, "extracted", [{"modality": "text", "text": "24"}], precision="exact")
    p = O.to_product(it, product_id="P00000001", acquired_date="2026-01-01")
    assert p["list_price_krw"] == 36000 and p["spec"]["unit_count"] == 24
    assert O.field_match("list_price_krw", {"value": 11000}, 11100) is True
    assert O.field_match("list_price_krw", {"value": 10000}, 11100) is False
    assert O.field_match("expiry_date", {"value": "2027-04", "precision": "month"}, "2027-04-19") is True
    assert O.field_match("expiry_date", {"value": "2027-04-01", "precision": "day"}, "2027-04-19") is False
    assert O.field_match("quantity_on_hand", {"value": 3}, None) is None


def test_examples_file_validates(validator, leaves):
    import json
    n = 0
    with open(O.EXAMPLES_PATH, encoding="utf-8") as f:
        for ln in f:
            if ln.startswith("#") or not ln.strip():
                continue
            rec = json.loads(ln)
            assert O.validate(rec, validator, leaves)[0] == []
            n += 1
    assert n == 6
