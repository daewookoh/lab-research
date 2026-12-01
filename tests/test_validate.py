"""src/collect/validate.py 테스트 (D020). 규칙 R1~R6 + price.run 의 품질 게이트 + content_hash 의 notes 제외. 입력은 전부 합성."""
from datetime import date
from pathlib import Path

import pytest

from src.collect import pipeline as P
from src.collect import price as PR
from src.collect import price_synth as PSY
from src.collect import validate as V
from src.schema import market_price as MP

TODAY = date(2026, 12, 1)
NOV = [date(2026, 11, 5), date(2026, 11, 19)]
DEC = [date(2026, 12, 3), date(2026, 12, 17)]


@pytest.fixture(scope="module")
def items():
    return PR.load_items()


@pytest.fixture(scope="module")
def products():
    return MP.load_products()


@pytest.fixture(scope="module")
def rules():
    return V.load_rules()


@pytest.fixture(scope="module")
def dedup():
    return P.load_config()["dedup_keys"]


@pytest.fixture(scope="module")
def nov_csv(tmp_path_factory):
    p = tmp_path_factory.mktemp("inbox") / "price_go_kr_2026-11.csv"
    PSY.write_csv(PSY.make_rows(1, NOV), p, encoding="cp949")
    return p


def _records(csv, items, products, **kw):
    return PR.run(csv, items, products, TODAY, collected_by="synthetic", **kw)


def test_rules_file_consistent_with_code(rules):
    assert rules["version"] == "0.1"
    assert V.check_hash_fields(rules) == []
    assert set(rules["ratio_bounds"]) >= {"default", "price_go_kr"}
    assert rules["median_jump"]["warn_ratio"] == 0.30


def test_r1_source_specific_ratio_bounds(nov_csv, items, products, rules):
    s = _records(nov_csv, items, products)
    assert s["n_warnings"] >= 1 and all("정상가" in w for w in s["warnings"])  # D005: 신품 > 정상가
    assert V.check_ratio(s["records"], products, rules) == []                     # 참가격은 1.0 초과 정상
    online = [dict(r, source=dict(r["source"], platform="naver_apihub_shop")) for r in s["records"]]
    assert len(V.check_ratio(online, products, rules)) == s["n_warnings"]        # 온라인 소스는 기본 규칙 그대로
    tenth = [dict(r, price_median_krw=int(r["price_median_krw"] * 0.1)) for r in s["records"]]
    f = V.check_ratio(tenth, products, rules)
    assert len(f) == len(s["records"]) and all("하한" in x.message for x in f)


def test_r1_replaces_d005_ratio_warnings_when_gated(nov_csv, items, products, rules):
    s = _records(nov_csv, items, products, quality_rules=rules)
    assert s["n_warnings"] == 0 and s["quality"]["ok"] and s["quality"]["n_warn"] == 0


def test_r2_median_jump_within_batch_and_against_store(tmp_path, nov_csv, items, products, rules, dedup):
    store = P.Store(tmp_path / "store", dedup)
    assert _records(nov_csv, items, products, store=store, quality_rules=rules, expect_month="2026-11")["ingest"]["n_new"] == 18
    rows = PSY.make_rows(9, DEC)
    for r in rows:
        if r["조사일"] == DEC[0].isoformat() and r["GOOD_NAME"].startswith("캔커피"):
            r["판매가격"] = str(int(int(r["판매가격"].replace(",", "")) * 0.6))   # 11-19(저장소) → 12-03 −40%, 12-03 → 12-17 회복
    p = tmp_path / "dec.csv"
    PSY.write_csv(rows, p)
    s = PR.run(p, items, products, date(2027, 1, 5), store=store, collected_by="synthetic", quality_rules=rules, expect_month="2026-12")
    keys = sorted(f.key for f in s["quality"]["findings"] if f.rule == "R2")
    assert keys == ["P00000002/2026-12-03", "P00000002/2026-12-17"]
    assert all(f.level == "warn" for f in s["quality"]["findings"]) and s["ingest"]["n_new"] == 18  # warn 은 적재
    # 저장소 없이 보면 12-03 은 비교 대상이 없다
    s2 = PR.run(p, items, products, date(2027, 1, 5), collected_by="synthetic", quality_rules=rules, expect_month="2026-12")
    assert [f.key for f in s2["quality"]["findings"] if f.rule == "R2"] == ["P00000002/2026-12-17"]


def test_r2_gap_limit_and_block_ratio(rules):
    base = {"product_id": "P1", "source": {"platform": "x"}, "condition": "new"}
    recs = [dict(base, observed_at="2026-11-01", price_median_krw=100), dict(base, observed_at="2026-11-15", price_median_krw=150)]
    assert [f.level for f in V.check_median_jump(recs, rules)] == ["warn"]
    far = [dict(base, observed_at="2026-01-01", price_median_krw=100), dict(base, observed_at="2026-11-15", price_median_krw=150)]
    assert V.check_median_jump(far, rules) == []                                   # 90일 넘는 간격은 비교 안 함
    strict = dict(rules, median_jump=dict(rules["median_jump"], block_ratio=0.45))
    assert [f.level for f in V.check_median_jump(recs, strict)] == ["block"]


def test_r3_item_count_drop(tmp_path, nov_csv, items, products, rules, dedup):
    store = P.Store(tmp_path / "store", dedup)
    _records(nov_csv, items, products, store=store, quality_rules=rules, expect_month="2026-11")
    assert store.manifest()[-1]["per_item"]["PG01"] > 0                           # manifest 에 per_item 기록
    rows = [dict(r, GOOD_NAME=r["GOOD_NAME"].replace("감자칩", "포테이토칩")) for r in PSY.make_rows(9, DEC)]
    p = tmp_path / "dec.csv"
    PSY.write_csv(rows, p)
    s = PR.run(p, items, products, date(2027, 1, 5), store=store, collected_by="synthetic", quality_rules=rules, expect_month="2026-12")
    f = [x for x in s["quality"]["findings"] if x.rule == "R3"]
    assert [(x.level, x.key) for x in f] == [("block", "PG01")] and s["ingest"] is None
    s2 = PR.run(p, items, products, date(2027, 1, 5), store=store, collected_by="synthetic", quality_rules=rules, expect_month="2026-12", force=True)
    assert s2["ingest"]["n_in"] == 16 and s2["ingest"]["quality"]["forced"] is True
    # 단위 함수: 절반 이하 warn, 직전 표본 작으면 생략, 새 item warn
    f = V.check_item_counts({"A": 4, "B": 5, "C": 3}, {"A": 10, "B": 5}, rules)
    assert sorted((x.level, x.key) for x in f) == [("warn", "A"), ("warn", "C")]


def test_r4_file_month(tmp_path, nov_csv, items, products, rules, dedup):
    store = P.Store(tmp_path / "store", dedup)
    s1 = _records(nov_csv, items, products, store=store, quality_rules=rules)          # 12-01 실행 → 기대 2026-11
    assert s1["quality"]["ok"] and s1["ingest"]["n_new"] == 18
    s2 = _records(nov_csv, items, products, store=store, quality_rules=rules)          # 같은 파일 재실행
    assert not s2["quality"]["ok"] and s2["ingest"] is None
    assert any(f.rule == "R4" and "이미 있음" in f.message for f in s2["quality"]["findings"])
    s3 = PR.run(nov_csv, items, products, date(2027, 1, 5), collected_by="synthetic", quality_rules=rules)  # 기대 2026-12 에 11월 파일
    assert [f.rule for f in s3["quality"]["findings"] if f.level == "block"] == ["R4"]
    s4 = PR.run(nov_csv, items, products, date(2027, 1, 5), collected_by="synthetic", quality_rules=rules, expect_month="2026-11")
    assert s4["quality"]["ok"]
    assert V.previous_month(date(2027, 1, 5)) == "2026-12" and V.previous_month(date(2026, 3, 1)) == "2026-02"


def test_r5_empty_batch_blocks(tmp_path, items, products, rules):
    rows = [r for r in PSY.make_rows(1, NOV) if r["GOOD_NAME"] in {g[0] for g in PSY.GOODS[11:]}]
    p = tmp_path / "decoy.csv"
    PSY.write_csv(rows, p)
    s = _records(p, items, products, quality_rules=rules)
    assert s["n_records"] == 0 and s["quality"]["by_rule"] == {"R5/block": 1}


def test_r6_hash_fields_mismatch_blocks(rules):
    bad = dict(rules, content_hash_ignore={"market_price": ["created_at", "price_id", "run_id"]})
    f = V.check_hash_fields(bad)
    assert len(f) == 1 and f[0].level == "block" and f[0].key == "market_price"


def test_content_hash_ignores_notes_but_not_values(tmp_path, dedup):
    st = P.Store(tmp_path, dedup)
    base = {"product_id": "P00000001", "observed_at": "2026-11-26", "source": {"channel": "offline_store", "platform": "price_go_kr"},
            "condition": "new", "price_median_krw": 120, "notes": "a", "created_at": "t"}
    assert st.ingest("market_price", [base], "J")["n_new"] == 1
    assert st.ingest("market_price", [dict(base, notes="b", created_at="u")], "J")["n_dup"] == 1
    assert st.ingest("market_price", [dict(base, price_median_krw=121)], "J")["n_conflict"] == 1
    assert P.content_hash(base, table="market_price") == P.content_hash(dict(base, notes="zzz"), table="market_price")
    assert P.content_hash(base, table="market_price") != P.content_hash(dict(base, price_median_krw=1), table="market_price")


def test_cli_exit_codes(tmp_path, nov_csv, capsys):
    assert V.main(["--csv", str(nov_csv), "--today", "2026-12-01"]) == 0
    assert "품질 검사: 통과" in capsys.readouterr().out
    assert V.main(["--csv", str(nov_csv), "--today", "2027-01-05"]) == 2          # 전월 파일 block
    out = capsys.readouterr().out
    assert "차단" in out and "R4" in out
    assert PR.main(["--csv", str(nov_csv), "--today", "2027-01-05", "--store", str(tmp_path / "s"), "--synthetic-input"]) == 2
    assert not (tmp_path / "s" / "market_price").exists()                           # block 이면 적재 안 됨
    assert PR.main(["--csv", str(nov_csv), "--today", "2027-01-05", "--store", str(tmp_path / "s"), "--synthetic-input", "--expect-month", "2026-11"]) == 0
    assert (tmp_path / "s" / "market_price" / "price_go_kr" / "2026-11.jsonl").exists()
