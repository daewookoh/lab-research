"""D031b 과제 2 지표(구조화 정확도·품목 매칭·자동화율·표본 수) 테스트 — 전부 합성."""
import copy
from datetime import date

import pytest

from src.eval import extract_metrics as M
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
    return r.generate(84)


@pytest.fixture(scope="module")
def gold_pairs(samples, leaves):
    """(골드 레코드, 샘플) — 평면 골드 행을 거쳐 올린 레코드."""
    out = []
    for s in samples[:30]:
        rec, _ = O.from_gold(s, leaves)
        rows = G.rows_from_record(rec, widen=(s.text, s.rows))
        grec, errs = G.record_from_rows(rows, text=s.text, sheet=s.rows, leaves=leaves)
        assert not errs
        out.append((grec, s))
    return out


def test_self_evaluation_is_perfect(gold_pairs):
    a = M.evaluate([(g, g) for g, _ in gold_pairs], n_boot=20)
    c = a["composite"]
    assert c["extracted"]["acc"] == 1.0 and c["inferred"]["acc"] == 1.0 and c["all"]["acc"] == 1.0
    assert c["item_strict"]["acc"] == 1.0 and a["match"]["match_rate"] == 1.0 and a["match"]["spurious_rate"] == 0.0
    assert c["extracted"]["ci"] == (1.0, 1.0)
    assert c["all"]["n"] == sum(1 for g, _ in gold_pairs for it in g["items"] for f in M.COMPOSITE_EXTRACTED + M.INFERRED
                                if M.cell_class(f, it["extracted" if f in M.EXTRACTED else "inferred"][f]) == "V")


def test_cell_classes():
    assert M.cell_class("name", O.field("x", "extracted")) == "V"
    assert M.cell_class("name", O.field(None, "absent")) == "A"
    assert M.cell_class("expiry_date", O.field(None, "vague", precision="vague")) == "A"
    assert M.cell_class("name", O.field("x", "conflict")) == "X"
    assert M.cell_class("name", O.field(None, "extracted")) == "X"
    assert M.cell_class("condition_grade", O.field("A", "inferred")) == "V"


def _item(**kw):
    it = O.empty_item(0, [])
    for k, v in kw.items():
        area = "extracted" if k in M.EXTRACTED else "inferred"
        it[area][k] = v
    return it


def test_tolerance_rules_price_date_content_text():
    g = _item(list_price_krw=O.field(10000, "extracted", precision="exact"), expiry_date=O.field("2027-04-15", "extracted", precision="day"),
              net_content=O.field(1.5, "extracted", precision="exact"), net_unit=O.field("kg", "extracted"), name=O.field("브랜드A 초코 파이", "extracted"))
    ok = _item(list_price_krw=O.field(10400, "extracted", precision="exact"), expiry_date=O.field("2027-04-15", "extracted", precision="day"),
               net_content=O.field(1500, "extracted", precision="exact"), net_unit=O.field("g", "extracted"), name=O.field("브랜드a초코파이", "extracted"))
    bad = _item(list_price_krw=O.field(10600, "extracted", precision="exact"), expiry_date=O.field("2027-04", "extracted", precision="month"),
                net_content=O.field(1.5, "extracted", precision="exact"), net_unit=O.field("L", "extracted"), name=O.field("브랜드A 초코", "extracted"))
    for f in ("list_price_krw", "expiry_date", "net_content", "name"):
        assert M.value_correct(f, g, ok) is True, f
        assert M.value_correct(f, g, bad) is False, f
    # 골드가 월 정밀도면 월까지만 맞으면 되고, 예측이 더 정밀해도(입력에 없는 일) 오답
    gm = _item(expiry_date=O.field("2027-04", "extracted", precision="month"))
    assert M.value_correct("expiry_date", gm, _item(expiry_date=O.field("2027-04", "extracted", precision="month")))
    assert M.value_correct("expiry_date", gm, _item(expiry_date=O.field("2027-04", "extracted", precision="relative")))
    assert not M.value_correct("expiry_date", gm, _item(expiry_date=O.field("2027-04-30", "extracted", precision="day")))
    # 예측 값 없음 → 오답 ; A 칸은 값 없어야 정답
    assert M.value_correct("name", g, _item()) is False
    assert M.abstain_correct("name", _item()) and not M.abstain_correct("name", ok)


def test_grade_within_one_and_category_topk():
    g = _item(condition_grade=O.field("A", "inferred"), category_code=O.field("FD-PR-SNK", "inferred"))
    p = _item(condition_grade=O.field("B", "inferred"),
              category_code=O.field("FD-PR-BEV", "inferred", candidates=[{"value": "FD-PR-BEV", "score": .6}, {"value": "FD-PR-SNK", "score": .3}]))
    assert M.value_correct("condition_grade", g, p) is False and M.grade_within_one(g, p) is True
    assert M.value_correct("category_code", g, p) is False and M.category_topk(g, p, 3) is True and M.category_topk(g, p, 1) is False
    assert M.grade_within_one(g, _item(condition_grade=O.field("reject", "inferred"))) is False


def test_item_matching_iou_and_rows(gold_pairs):
    text_pair = next((g, s) for g, s in gold_pairs if s.text is not None and len(g["items"]) >= 2)
    g, s = text_pair
    merged = copy.deepcopy(g)
    merged["items"] = [merged["items"][0]]
    merged["items"][0]["boundary"] = {"evidence": [O.ev_text(s.text, 0, len(s.text))]}
    m = M.match_items(g, merged)
    assert len(m["pairs"]) <= 1 and len(m["unmatched_gold"]) >= len(g["items"]) - 1
    sheet_pair = next((g, s) for g, s in gold_pairs if s.rows is not None and len(g["items"]) >= 2)
    g, s = sheet_pair
    shifted = copy.deepcopy(g)
    for it in shifted["items"]:
        for e in it["boundary"]["evidence"]:
            e["row"] += 1
    m = M.match_items(g, shifted)                       # 한 행 밀리면 품목이 어긋나 짝지어진다(행 기준) — 마지막 골드 품목은 짝 없음
    assert all(gi != pi for gi, pi in m["pairs"]) and len(m["unmatched_gold"]) >= 1
    for it in shifted["items"]:
        for e in it["boundary"]["evidence"]:
            e["row"] += 100
    m = M.match_items(g, shifted)
    assert len(m["pairs"]) == 0 and len(m["spurious_pred"]) == len(g["items"])
    # 매칭 실패 품목의 V 칸은 오답, A 칸은 정답(drop 이면 제외)
    cells_w = M.score_pair(g, shifted, unmatched="wrong")
    cells_d = M.score_pair(g, shifted, unmatched="drop")
    assert cells_d == [] and all((not c["correct"]) if c["cls"] == "V" else c["correct"] for c in cells_w)


def test_probe_lower_bound_and_oracle_near_one(gold_pairs, leaves):
    pairs_p = [(g, O.from_regex_probe(s)) for g, s in gold_pairs]
    pairs_o = [(g, O.from_gold(s, leaves)[0]) for g, s in gold_pairs]
    ap, ao = M.evaluate(pairs_p, n_boot=0), M.evaluate(pairs_o, n_boot=0)
    assert ao["composite"]["numeric_group"]["acc"] == 1.0 and ao["composite"]["inferred"]["acc"] == 1.0
    assert 0.7 < ap["composite"]["numeric_group"]["acc"] < 1.0
    assert ap["composite"]["inferred"]["acc"] == 0.0 and ap["composite"]["text_group"]["acc"] == 0.0
    assert ap["composite"]["abstain_extracted"]["acc"] > 0.9
    assert ap["fields"]["quantity_on_hand"]["acc"] > ap["fields"]["net_content"]["acc"]


def test_automation_stages_and_rate(gold_pairs, leaves):
    prods = {p["product_id"]: p for p in X.load_v2_products()}
    rows = []
    for g, s in gold_pairs:
        for it, gd in zip(g["items"], s.golds):
            src = prods[gd["product_id"]]
            rows.append(M.automation_stages(it, product_id=gd["product_id"], acquired_date=src["acquired_date"], leaves=leaves, today=date(2026, 12, 18)))
    assert all(r["S1_matched"] for r in rows)
    assert all(r["S3_buy_price"] <= r["S2_product_ok"] <= r["S1_matched"] for r in rows)       # 단계는 단조
    passed = [r for r in rows if r["S3_buy_price"]]
    assert passed and all(r["buy_price_krw"] and 0.1 <= r["buy_ratio"] <= 0.5 for r in passed)
    none = M.automation_stages(None, product_id="x", acquired_date="2026-12-01", leaves=leaves, today=date(2026, 12, 18))
    assert not none["S1_matched"] and none["reason"] == "품목 매칭 실패"
    a, b = M.automation_rate(rows, "all"), M.automation_rate(rows, "priced")
    assert a["n"] == len(rows) and b["n"] == sum(r["has_price"] for r in rows) and b["S3_buy_price"] >= a["S3_buy_price"]
    # 시세 대체를 주면 가격 없음 탈락이 사라진다
    rows_fb = [M.automation_stages(it, product_id=gd["product_id"], acquired_date=prods[gd["product_id"]]["acquired_date"], leaves=leaves,
                                   today=date(2026, 12, 18), price_fallback_krw=prods[gd["product_id"]]["list_price_krw"])
               for g, s in gold_pairs for it, gd in zip(g["items"], s.golds)]
    assert all(r["has_price"] for r in rows_fb) and M.automation_rate(rows_fb)["S3_buy_price"] >= a["S3_buy_price"]


def test_sample_size_helpers():
    assert M.n_for_halfwidth(0.05) == 139
    assert abs(M.halfwidth(139) - 0.0499) < 0.001
    assert M.halfwidth(0) is None
