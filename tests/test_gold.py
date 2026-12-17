"""D031 골드셋 템플릿·왕복 변환기·점검기·추첨·일치도 테스트 (전부 합성)."""
import copy

import pytest

from src.extract import gold as G
from src.extract import output_schema as O
from src.extract import samples as X
from src.schema import categories as C


@pytest.fixture(scope="module")
def leaves():
    return {l.code: l for l in C.load()}


@pytest.fixture(scope="module")
def samples(leaves):
    r = X.SampleRenderer(X.load_v2_products(), leaves, seed=20261215)
    return r.generate(84)      # 유형 7 × 잡음 3 × 4


@pytest.fixture(scope="module")
def validator():
    return O._validator(O.load_schema())


def test_template_columns_cover_required_fields():
    cols = G.template_columns()
    assert len(cols) == len(set(cols)) == 62
    for f in O.EXTRACTED_REQUIRED:
        assert {f"{f}_value", f"{f}_status", f"{f}_evidence"} <= set(cols)
    for f in O.INFERRED_REQUIRED:
        assert {f"{f}_value", f"{f}_status"} <= set(cols)
        assert f"{f}_evidence" not in cols
    assert "expiry_date_precision" in cols and "name_precision" not in cols


def test_roundtrip_every_type_validates_and_restores_spans(samples, leaves, validator):
    for s in samples[:21]:
        rec, _ = O.from_gold(s, leaves)
        rows = G.rows_from_record(rec, origin="synth", widen=(s.text, s.rows))
        assert len(rows) == len(s.golds)
        back, errs = G.record_from_rows(rows, text=s.text, sheet=s.rows, leaves=leaves)
        assert errs == []
        ve, _ = O.validate(back, validator, leaves)
        assert ve == [], (s.sample_id, ve[:3])
        rows2 = G.rows_from_record(back, origin="synth")
        for a, b in zip(rows, rows2):
            for c in G.COLUMNS:
                if c.endswith(("_value", "_status", "_precision")):
                    assert a[c] == b[c], (s.sample_id, c, a[c], b[c])


def test_widen_numeric_evidence():
    t = "오메가3 30매 3개 묶음 101상자 판매가 73,100원 x3"
    assert t[slice(*G.widen_numeric_evidence(t, 5, 7))] == "30매"
    assert t[slice(*G.widen_numeric_evidence(t, 9, 10))] == "3개 묶음"
    assert t[slice(*G.widen_numeric_evidence(t, 15, 18))] == "101상자"
    assert t[slice(*G.widen_numeric_evidence(t, 25, 31))] == "73,100원"
    assert t[slice(*G.widen_numeric_evidence(t, len(t) - 1, len(t)))] == "x3"


def test_check_row_passes_oracle_and_catches_corruption(samples, leaves):
    s = next(x for x in samples if x.input_type == "T1" and x.golds[0]["expiry_date"] and x.presence[0]["expiry_date"] == "explicit")
    rec, _ = O.from_gold(s, leaves)
    row = G.rows_from_record(rec, widen=(s.text, None))[0]
    assert G.check_row(row, text=s.text, leaves=leaves) == []
    bad = dict(row); bad["quantity_on_hand_evidence"] = ""
    assert any("evidence 비어" in e for e in G.check_row(bad, text=s.text, leaves=leaves))
    bad = dict(row); bad["name_evidence"] = "원문에없는것"
    assert any("원문에 없음" in e for e in G.check_row(bad, text=s.text, leaves=leaves))
    bad = dict(row); bad["category_code_status"] = "extracted"
    assert any("추론 영역" in e for e in G.check_row(bad, text=s.text, leaves=leaves))
    pend = G.placeholder_rows()[0]
    assert G.check_row(pend) == []


def test_select_samples_allocation_and_confusion(samples):
    alloc = {"T1": 4, "T2": 3, "S3": 3, "I2": 1}
    chosen, plan = G.select_samples(samples, allocation=alloc, seed=1, min_confusion=3)
    assert len(chosen) == 10
    assert sorted(s.input_type for s in chosen) == ["S3"] * 3 + ["T1"] * 4 + ["T2"] * 3
    assert plan["T1"]["noise"] == [2, 2, 0] or sum(plan["T1"]["noise"]) == 4
    assert plan["confusion"] >= 3
    assert plan["I2"] == {"n": 1, "rendered": False}
    again, _ = G.select_samples(samples, allocation=alloc, seed=1, min_confusion=3)
    assert [s.sample_id for s in again] == [s.sample_id for s in chosen]      # 결정적


def test_build_gold_rows_drop_grade_without_description(samples, leaves):
    _, rows, plan = G.build(samples, leaves, seed=3, label_date="2026-12-17")
    synth = [r for r in rows if r["label_status"] != "pending"]
    assert sum(r["label_status"] == "pending" for r in rows) == 6
    for r in synth:
        if r["condition_text_status"] == "absent":
            assert r["condition_grade_status"] == "absent" and r["condition_grade_value"] == ""
        if r["input_type"].startswith("S"):
            assert r["boundary_text"]
    assert plan["confusion"] >= G.MIN_CONFUSION


def test_agreement_tolerances():
    a = G.empty_row(); a.update(gold_id="x#0", list_price_krw_value="73100", list_price_krw_status="extracted", list_price_krw_evidence="73,100원",
                                expiry_date_value="2027-01-16", expiry_date_status="extracted", expiry_date_precision="day", expiry_date_evidence="2027-01-16",
                                condition_grade_value="B", condition_grade_status="inferred")
    b = copy.deepcopy(a); b.update(list_price_krw_value="73000", list_price_krw_evidence="73,100 원", expiry_date_value="2027-01", expiry_date_precision="month",
                                   condition_grade_value="C")
    agr = G.agreement([a], [b])
    assert agr["list_price_krw"]["value_match"] == 1.0 and agr["list_price_krw"]["evidence_match"] == 1.0
    assert agr["expiry_date"]["value_match"] == 0.0            # a(일) 기준으로 b 가 월만 적으면 불일치
    assert G.agreement([b], [a])["expiry_date"]["value_match"] == 1.0   # b(월) 기준으론 일치 — precision 비대칭
    assert agr["condition_grade"]["value_match"] == 0.0


def test_csv_write_read_roundtrip(tmp_path):
    rows = G.placeholder_rows()
    p = G.write_rows(rows, tmp_path / "t.csv")
    back = G.read_rows(p)
    assert back == [{c: r[c] for c in G.COLUMNS} for r in rows]
