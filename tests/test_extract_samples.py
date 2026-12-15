"""D029 입력 유형 체계·합성 샘플 렌더러 테스트 (2026-12-15). 합성 v2 상품만 사용."""
import json

import pytest

from src.extract import samples as X
from src.schema import categories as C


@pytest.fixture(scope="module")
def renderer():
    leaves = {l.code: l for l in C.load()}
    prods = X.load_v2_products()[:600]
    return X.SampleRenderer(prods, leaves, seed=7)


def test_typology_shape():
    assert len(X.INPUT_TYPES) == 14
    assert X.RENDERED_TYPES == ["T1", "T2", "T3", "T4", "S1", "S2", "S3"]
    assert {X.INPUT_TYPES[k]["modality"] for k in X.INPUT_TYPES} == {"text", "sheet", "image", "mixed"}
    assert all(not X.INPUT_TYPES[k]["render"] for k in X.INPUT_TYPES if X.INPUT_TYPES[k]["modality"] in ("image", "mixed"))


def test_generate_is_deterministic_and_complete(renderer):
    leaves = {l.code: l for l in C.load()}
    a = X.SampleRenderer(renderer.products, leaves, seed=7).generate(21)
    b = X.SampleRenderer(renderer.products, leaves, seed=7).generate(21)
    assert [s.text for s in a] == [s.text for s in b] and [s.rows for s in a] == [s.rows for s in b]
    assert [s.input_type for s in a[:7]] == X.RENDERED_TYPES and {s.noise for s in a} == {0, 1, 2}
    for s in a:
        assert len(s.golds) == len(s.presence) == s.meta["n_items"]
        for pres, g in zip(s.presence, s.golds):
            assert set(pres) == set(X.GOLD_FIELDS)
            assert all(v in X.PRESENCE for v in pres.values())
            assert pres["name"] == "explicit"
            # na 는 정답이 null 일 때만, 정답이 null 이면 반드시 na
            for f in ("brand_name", "variant", "expiry_date", "net_content"):
                assert (pres[f] == "na") == (g[f] is None)
            if g["unit_count"] == 1:
                assert pres["unit_count"] == "na"
        if s.input_type in X.TEXT_TYPES:
            assert s.rows is None and s.text
            if s.input_type == "T2":
                assert s.text.count("\n") >= s.meta["n_items"] - 1
        else:
            assert s.text is None and s.rows[0] == s.meta["header"] or s.rows[1] == s.meta["header"]


def test_durables_have_no_content(renderer):
    leaves = renderer.leaves
    for s in renderer.generate(70):
        for g in s.golds:
            if leaves[g["category_code"]].expiry_class == "none":
                assert g["net_content"] is None


def test_condition_never_written_as_enum(renderer):
    for s in renderer.generate(28):
        blob = s.text if s.text is not None else json.dumps(s.rows, ensure_ascii=False)
        for g in s.golds:
            assert g["packaging_state"] not in blob          # 'sealed' 같은 enum 문자열이 입력에 안 나타남
        for pres in s.presence:
            assert pres["condition_grade"] in ("implicit", "absent")


def test_regex_probe_handwritten():
    got = X.regex_probe("스낵원 감자칩 60g*20봉 12박스 남음 유통기한 27년4월 정가 32,000원 미개봉")
    assert got == {"quantity_on_hand": 12, "unit_count": 20, "net_content": 60.0, "list_price_krw": 32000, "expiry_month": "2027-04"}
    got = X.regex_probe("품명: 토너 150ml / 수량: 7 / 가격: 2.5만원 / 유통기한 2027.08.31")
    assert got["quantity_on_hand"] == 7 and got["list_price_krw"] == 25000 and got["expiry_date"] == "2027-08-31"
    assert "unit_count" not in got
    assert X.regex_probe("블라우스 네이비/M 3개") == {"quantity_on_hand": 3}


def test_probe_sample_counts_hits_and_false(renderer):
    samples = renderer.generate(35)
    rows = []
    for s in samples:
        rows.extend(X.probe_sample(s))
    assert len(rows) == sum(s.meta["n_items"] for s in samples)
    # explicit 로 적힌 수량은 잡음 0 의 T1/T4 에서 절반 넘게 규칙으로 복원돼야 한다 (하한선이 0 이면 프로브가 고장)
    ex = [r for r in rows if r["input_type"] in ("T1", "T4") and r["noise"] == 0 and r["quantity_on_hand_pres"] == "explicit"]
    assert ex and sum(r["quantity_on_hand_hit"] for r in ex) / len(ex) > 0.5
    # absent/na 인 필드는 hit 가 될 수 없다
    for r in rows:
        for f in ("quantity_on_hand", "unit_count", "net_content", "list_price_krw"):
            if r[f"{f}_pres"] in ("absent", "na"):
                assert not r[f"{f}_hit"]


def test_write_samples(tmp_path, renderer):
    samples = renderer.generate(14)
    paths = X.write_samples(samples, tmp_path)
    lines = [l for l in open(paths["text"], encoding="utf-8") if not l.startswith("#")]
    assert len(lines) == sum(1 for s in samples if s.text is not None)
    assert len(list(paths["sheets"].glob("*.csv"))) == sum(1 for s in samples if s.rows is not None)
    t = X.presence_table(samples)
    assert sum(t[("T1", "quantity_on_hand")].values()) == 2
