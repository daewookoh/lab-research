"""D020 수집 결과 검증·품질 체크 점검 — 규칙 R1~R6 을 합성 참가격 CSV(D019 price_synth) 로 실제로 돌려 본다.

실행: python research/2026-12-01/validate_check.py > research/2026-12-01/validate_check.txt
데이터: 전부 합성(src/collect/price_synth.py). 실제 참가격 파일은 D018b 전까지 미수령.
저장소는 임시 폴더에 만들고 끝나면 지운다.

시나리오
  §1 D019 파일 그대로 — R1 소스별 범위(참가격 1.0 초과 정상) 로 D005 경고 8건이 0건이 되는지
  §2 R2 조사일 간 급변 — 다음 달 파일에서 상품 1개 +40%, 1개 −35%, 나머지 자연 변동 → 어느 것이 걸리는지 (묶음 안 비교 + 저장소 비교)
  §3 R3 item 행 수 급감 — 상품명 표기 변경(감자칩→포테이토칩)으로 PG01 0행 → block ; 업소 절반 누락 → warn
  §4 R4 월간 파일 판정 — 같은 파일 재적재 block, 전월 파일 block, expect-month 지정
  §5 R5 매칭 전멸 block ; R6 해시 필드 불일치 block ; notes 만 다른 레코드가 dup 이 되는지(D019 교훈)
  §6 R2 임계값 보정 — 합성 가격 변동(업소 간 σ=0.06, 결측 15%, 세일 8%) 아래서 월간 중앙값 비율의 자연 분포 → ±30% 의 오경보율
"""
from __future__ import annotations

import random
import statistics
import sys
import tempfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.collect import pipeline as P  # noqa: E402
from src.collect import price as PR  # noqa: E402
from src.collect import price_synth as PSY  # noqa: E402
from src.collect import validate as V  # noqa: E402
from src.schema import market_price as MP  # noqa: E402

HERE = Path(__file__).resolve().parent
TODAY = date(2026, 12, 1)
DATES_NOV = [date(2026, 11, 5), date(2026, 11, 19)]
DATES_DEC = [date(2026, 12, 3), date(2026, 12, 17)]
SEED = 20261127
CSV_NOV = ROOT / "research" / "2026-11-27" / "synth_price_go_kr.csv"

items = PR.load_items()
products = MP.load_products()
pcfg = P.load_config()
rules = V.load_rules()


def section(t):
    print(f"\n## {t}")


def counts(m):
    return {k: m[k] for k in ("n_in", "n_new", "n_dup", "n_conflict")}


def fmt(res, limit=12):
    return "  " + V.format_report(res, limit).replace("\n", "\n  ")


def write(rows, path, encoding="cp949"):
    PSY.write_csv(rows, path, encoding=encoding)
    return path


# ----- §1 ---------------------------------------------------------------------------------
section("1. R1 소스별 ratio 범위 — D019 합성 파일(11월, 상품 9 × 조사일 2)")
s_plain = PR.run(CSV_NOV, items, products, TODAY, collected_by="synthetic")
s_gate = PR.run(CSV_NOV, items, products, TODAY, collected_by="synthetic", quality_rules=rules)
print(f"D005 규칙(게이트 없음): 검증 오류 {s_plain['n_errors']} / 경고 {s_plain['n_warnings']} (전부 '신품 시세 > 정상가' 1.01~1.26배)")
print(f"D020 게이트(price_go_kr 범위 0.3~2.0, 신품>정상가 허용): 경고 {s_gate['n_warnings']} ; 품질 {s_gate['quality']['by_rule']} ok={s_gate['quality']['ok']}")
ratios = sorted(MP.price_ratio(r, products[r["product_id"]]) for r in s_gate["records"])
print(f"ratio 분포: min {ratios[0]:.2f} / median {statistics.median(ratios):.2f} / max {ratios[-1]:.2f} (n={len(ratios)})")
# 같은 레코드를 온라인 플랫폼으로 바꾸면 기본 범위가 적용돼 경고가 돌아와야 함
recs_online = [dict(r, source=dict(r["source"], platform="naver_apihub_shop", channel="price_comparison")) for r in s_gate["records"]]
f_online = V.check_ratio(recs_online, products, rules)
print(f"같은 레코드를 platform=naver_apihub_shop 으로 두면 R1 경고 {len(f_online)}건 (기본 범위: 신품 > 정상가 경고) — 기대 8:", "OK" if len(f_online) == 8 else "FAIL")
recs_half = [dict(r, price_median_krw=int(r["price_median_krw"] * 0.1)) for r in s_gate["records"]]
f_low = V.check_ratio(recs_half, products, rules)
print(f"중앙값을 1/10 로 줄이면(단위 착오 흉내) price_go_kr 하한 0.3 경고 {len(f_low)}건 — 기대 18:", "OK" if len(f_low) == 18 else "FAIL")

# ----- §2 ---------------------------------------------------------------------------------
section("2. R2 조사일 간 중앙값 급변 (±30%)")
rows_nov = PSY.make_rows(SEED, DATES_NOV)
rows_dec = PSY.make_rows(SEED + 7, DATES_DEC)
# 12월 두 번째 조사일에 감자칩(PG01 — 오리지널·사워크림 두 상품명이 한 item) +40%, 수분크림(PG07→P00000007) −35% 충격.
# 1차 실행에서는 감자칩 '오리지널' 한 상품명(행의 절반)에만 +40% 를 줬더니 중앙값이 +30% 를 못 넘겨 안 걸렸다(아래 '희석' 측정) → 두 상품명 모두에 준다.
rows_dec_half = [dict(r) for r in rows_dec]
for r in rows_dec:
    if r["조사일"] == DATES_DEC[1].isoformat():
        if r["GOOD_NAME"].startswith("감자칩"):
            r["판매가격"] = str(int(int(r["판매가격"].replace(",", "")) * 1.40))
        if r["GOOD_NAME"] == "수분크림 50ml":
            r["판매가격"] = str(int(int(r["판매가격"].replace(",", "")) * 0.65))
for r in rows_dec_half:
    if r["조사일"] == DATES_DEC[1].isoformat() and r["GOOD_NAME"] == "감자칩 오리지널 60g":
        r["판매가격"] = str(int(int(r["판매가격"].replace(",", "")) * 1.40))
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    store = P.Store(td / "store", pcfg["dedup_keys"])
    p_nov = write(rows_nov, td / "price_go_kr_2026-11.csv")
    p_dec = write(rows_dec, td / "price_go_kr_2026-12.csv")
    s_nov = PR.run(p_nov, items, products, TODAY, store=store, collected_by="synthetic", quality_rules=rules, expect_month="2026-11")
    print(f"11월 파일 적재: {counts(s_nov['ingest'])} ; 품질 {s_nov['quality']['by_rule']}")
    # 12월 파일: 묶음 안 비교(12-03 → 12-17) + 저장소 비교(11-19 → 12-03)
    s_dec = PR.run(p_dec, items, products, date(2027, 1, 5), store=store, collected_by="synthetic", quality_rules=rules, expect_month="2026-12")
    q = s_dec["quality"]
    r2 = [f for f in q["findings"] if f.rule == "R2"]
    print(f"12월 파일(감자칩 12-17 +40%, 수분크림 12-17 −35% 주입): R2 {len(r2)}건")
    for f in r2:
        print(f"  [{f.level}] {f.key}: {f.message}")
    hit = {f.key.split("/")[0] for f in r2}
    print("감자칩(P00000001)·수분크림(P00000007) 두 상품만 걸림:", "OK" if hit == {"P00000001", "P00000007"} else f"FAIL {hit}")
    # 희석: item 하나에 상품명 2개가 묶이면 한 상품명만 오른 충격은 중앙값에 절반만 반영된다
    s_half = PR.run(write(rows_dec_half, td / "dec_half.csv"), items, products, date(2027, 1, 5), collected_by="synthetic")
    med = {(r["product_id"], r["observed_at"]): r["price_median_krw"] for r in s_half["records"]}
    a, b = med[("P00000001", DATES_DEC[0].isoformat())], med[("P00000001", DATES_DEC[1].isoformat())]
    print(f"희석 측정 — 감자칩 행의 절반(오리지널만) +40%: PG01 중앙값 {a:,} → {b:,} = {b / a:.2f}배 → ±30% 에 안 걸림 (item 이 상품명 여러 개를 묶으면 충격이 희석)")
    print(f"적재: {counts(s_dec['ingest'])} (warn 만 있으면 적재) ; manifest quality={s_dec['ingest']['quality']}")
    # 저장소 비교: 12월 파일의 첫 조사일(12-03)은 묶음 안에 직전이 없으므로 저장소의 11-19 관측과 비교돼야 한다 — 캔커피 12-03 에 −40%
    rows_dec2 = PSY.make_rows(SEED + 7, DATES_DEC)
    for r in rows_dec2:
        if r["조사일"] == DATES_DEC[0].isoformat() and r["GOOD_NAME"].startswith("캔커피"):
            r["판매가격"] = str(int(int(r["판매가격"].replace(",", "")) * 0.60))
    store2 = P.Store(td / "store2", pcfg["dedup_keys"])
    PR.run(p_nov, items, products, TODAY, store=store2, collected_by="synthetic", quality_rules=rules, expect_month="2026-11")
    s_dec2 = PR.run(write(rows_dec2, td / "dec2.csv"), items, products, date(2027, 1, 5), store=store2, collected_by="synthetic", quality_rules=rules, expect_month="2026-12")
    r2b = [f for f in s_dec2["quality"]["findings"] if f.rule == "R2"]
    for f in r2b:
        print(f"  [{f.level}] {f.key}: {f.message}")
    print("저장소 11-19 → 파일 12-03 (gap 14일) 비교로 캔커피(P00000002) 12-03 이 걸리고, 12-17 은 12-03 대비 회복이라 또 걸림(1/0.6≈1.67):",
          "OK" if {f.key for f in r2b} == {"P00000002/2026-12-03", "P00000002/2026-12-17"} else f"FAIL {[f.key for f in r2b]}")
    s_nostore = PR.run(td / "dec2.csv", items, products, date(2027, 1, 5), store=None, collected_by="synthetic", quality_rules=rules, expect_month="2026-12")
    print(f"저장소 없이 같은 파일: R2 {[f.key for f in s_nostore['quality']['findings'] if f.rule == 'R2']} (12-03 은 비교 대상 없음)")

# ----- §3 ---------------------------------------------------------------------------------
section("3. R3 item 별 매칭 행 수 급감 (직전 manifest 의 per_item 과 비교)")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    store = P.Store(td / "store", pcfg["dedup_keys"])
    s1 = PR.run(write(rows_nov, td / "nov.csv"), items, products, TODAY, store=store, collected_by="synthetic", quality_rules=rules, expect_month="2026-11")
    print(f"11월 적재 per_item(manifest): {store.manifest()[-1]['per_item']}")
    # (a) 표기 변경: 감자칩 → 포테이토칩 (PG01 0행)
    rows_a = [dict(r, GOOD_NAME=r["GOOD_NAME"].replace("감자칩", "포테이토칩")) for r in PSY.make_rows(SEED + 7, DATES_DEC)]
    sa = PR.run(write(rows_a, td / "dec_a.csv"), items, products, date(2027, 1, 5), store=store, collected_by="synthetic", quality_rules=rules, expect_month="2026-12")
    r3 = [f for f in sa["quality"]["findings"] if f.rule == "R3"]
    print(f"(a) 감자칩→포테이토칩: R3 {[(f.level, f.key) for f in r3]} ; ok={sa['quality']['ok']} ; 적재={sa['ingest'] is not None}")
    print("    PG01 0행 block·적재 안 함:", "OK" if any(f.level == "block" and f.key == "PG01" for f in r3) and sa["ingest"] is None else "FAIL")
    print(f"    미매칭 상위: {sa['unmatched_top'][:3]}")
    # (b) 업소 절반 누락(p_missing 0.6) → 전 item 행 수 절반 이하 → warn
    rows_b = PSY.make_rows(SEED + 7, DATES_DEC, p_missing=0.6)
    sb = PR.run(write(rows_b, td / "dec_b.csv"), items, products, date(2027, 1, 5), store=store, collected_by="synthetic", quality_rules=rules, expect_month="2026-12")
    r3b = [f for f in sb["quality"]["findings"] if f.rule == "R3"]
    print(f"(b) 결측 60%: R3 warn {sum(1 for f in r3b if f.level == 'warn')} / block {sum(1 for f in r3b if f.level == 'block')} ; per_item {sb['per_item']} ; ok={sb['quality']['ok']} 적재={sb['ingest'] is not None}")
    # (c) --force 로 block 무시 적재
    sc = PR.run(write(rows_a, td / "dec_c.csv"), items, products, date(2027, 1, 5), store=store, collected_by="synthetic", quality_rules=rules, expect_month="2026-12", force=True)
    print(f"(c) (a) 를 force=True: 적재 {counts(sc['ingest'])} manifest quality={sc['ingest']['quality']}")

# ----- §4 ---------------------------------------------------------------------------------
section("4. R4 월간 파일 판정")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    store = P.Store(td / "store", pcfg["dedup_keys"])
    p_nov = write(rows_nov, td / "nov.csv")
    s1 = PR.run(p_nov, items, products, TODAY, store=store, collected_by="synthetic", quality_rules=rules)
    print(f"12-01 실행, 기대 달 기본(전달)=2026-11, 파일 달 {V.file_month(s1['records'])}: 품질 {s1['quality']['by_rule']} 적재 {counts(s1['ingest'])}")
    s2 = PR.run(p_nov, items, products, TODAY, store=store, collected_by="synthetic", quality_rules=rules)
    r4 = [f for f in s2["quality"]["findings"] if f.rule == "R4"]
    print(f"같은 파일 재실행: R4 {[(f.level, f.message[:40]) for f in r4]} ; 적재={s2['ingest'] is not None}")
    print("  조사일 전부 저장소에 있음 → block·적재 안 함 (D019 의 'dup 18' 은 이제 저장소 앞에서 멈춤):", "OK" if s2["ingest"] is None and any(f.level == "block" for f in r4) else "FAIL")
    s3 = PR.run(p_nov, items, products, date(2027, 1, 5), store=P.Store(td / "store2", pcfg["dedup_keys"]), collected_by="synthetic", quality_rules=rules)
    r4 = [f for f in s3["quality"]["findings"] if f.rule == "R4"]
    print(f"01-05 실행(기대 2026-12)에 11월 파일: R4 {[(f.level, f.message[:60]) for f in r4]} ; 적재={s3['ingest'] is not None}")
    print("  전월 파일 block:", "OK" if s3["ingest"] is None else "FAIL")
    s4 = PR.run(p_nov, items, products, date(2027, 1, 5), store=P.Store(td / "store3", pcfg["dedup_keys"]), collected_by="synthetic", quality_rules=rules, expect_month="2026-11")
    print(f"같은 실행에 --expect-month 2026-11: 품질 {s4['quality']['by_rule']} 적재 {counts(s4['ingest'])}")
    # 미래 조사일은 스키마 단계에서 오류 → 게이트 전에 멈춤
    rows_f = PSY.make_rows(SEED, [date(2026, 12, 20)])
    s5 = PR.run(write(rows_f, td / "fut.csv"), items, products, TODAY, store=store, collected_by="synthetic", quality_rules=rules)
    print(f"조사일 12-20 > 기준일 12-01: 스키마 검증 오류 {s5['n_errors']} → 게이트 실행 {s5['quality'] is not None} 적재 {s5['ingest'] is not None}")

# ----- §5 ---------------------------------------------------------------------------------
section("5. R5 매칭 전멸 / R6 해시 필드 / notes 만 다른 레코드")
rows_decoy = [r for r in rows_nov if r["GOOD_NAME"] in {g[0] for g in PSY.GOODS[11:]}]
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    s = PR.run(write(rows_decoy, td / "decoy.csv"), items, products, TODAY, collected_by="synthetic", quality_rules=rules)
    print(f"대조군만 있는 파일: 매칭 {s['n_matched']}행 → 레코드 {s['n_records']} ; 품질 {s['quality']['by_rule']} ok={s['quality']['ok']}")
bad_rules = dict(rules, content_hash_ignore={"market_price": ["created_at", "price_id", "run_id"]})
f6 = V.check_hash_fields(bad_rules)
print(f"규칙 파일의 해시 제외 목록에서 notes 를 빼면 R6: {[(f.level, f.message[:70]) for f in f6]}")
print(f"현재 코드 제외 목록: market_price={P.hash_ignore_fields('market_price')} trend_index={P.hash_ignore_fields('trend_index')} — 규칙과 일치:", "OK" if not V.check_hash_fields(rules) else "FAIL")
with tempfile.TemporaryDirectory() as td:
    store = P.Store(Path(td) / "store", pcfg["dedup_keys"])
    base = s_gate["records"][0]
    m1 = store.ingest("market_price", [base], "J")
    m2 = store.ingest("market_price", [dict(base, notes="같은 관측, notes 만 다름")], "J")
    m3 = store.ingest("market_price", [dict(base, price_max_krw=base["price_max_krw"] + 10)], "J")
    print(f"notes 만 다른 재적재: {counts(m2)} (D019 코드였으면 conflict) ; max 10원 차이: {counts(m3)} (conflict 유지)")
    print("  notes 는 dup, 관측값 차이는 conflict:", "OK" if (m2["n_dup"], m3["n_conflict"]) == (1, 1) else "FAIL")

# ----- §6 ---------------------------------------------------------------------------------
section("6. R2 임계값 보정 — 합성 자연 변동 아래서 월간 중앙값 비율 분포 (충격 없음)")
N = 60
nat_ratios, per_prod = [], {}
for i in range(N):
    a = PSY.make_rows(1000 + i, [date(2026, 11, 5)], n_bad=0)
    b = PSY.make_rows(2000 + i, [date(2026, 12, 3)], n_bad=0)
    # read_csv 는 파일 전용이라 메모리 행을 직접 내부 형식으로 변환
    def to_internal(rows):
        return [{"good_name": r["GOOD_NAME"], "survey_date": r["조사일"], "price": r["판매가격"], "store_name": r["SORE_NAME"],
                 "maker": r["제조사"], "sale_yn": r["세일여부"], "plus_one_yn": r["원플러스원"], "good_id": "", "store_id": ""} for r in rows]
    na, _ = PR.normalize_rows(to_internal(a))
    nb, _ = PR.normalize_rows(to_internal(b))
    ra, _ = PR.aggregate(PR.match_rows(na, items)[0], items, products)
    rb, _ = PR.aggregate(PR.match_rows(nb, items)[0], items, products)
    ma = {r["product_id"]: r["price_median_krw"] for r in ra}
    for r in rb:
        if r["product_id"] in ma and ma[r["product_id"]]:
            x = r["price_median_krw"] / ma[r["product_id"]]
            nat_ratios.append(x)
            per_prod.setdefault(r["product_id"], []).append(x)
nat_ratios.sort()
q = lambda p: nat_ratios[int(p * (len(nat_ratios) - 1))]
print(f"쌍 {len(nat_ratios)}개(상품 9 × {N}회): 비율 min {nat_ratios[0]:.3f} / p1 {q(0.01):.3f} / p5 {q(0.05):.3f} / median {q(0.5):.3f} / p95 {q(0.95):.3f} / p99 {q(0.99):.3f} / max {nat_ratios[-1]:.3f}")
for thr in (0.10, 0.15, 0.20, 0.30):
    fp = sum(1 for x in nat_ratios if abs(x - 1) > thr) / len(nat_ratios)
    print(f"  임계 ±{thr:.0%}: 오경보율 {fp:.1%}")
print("상품별 |비율−1| 최대:", {k: f"{max(abs(x - 1) for x in v):.3f}" for k, v in sorted(per_prod.items())})
print("→ 합성(업소 간 σ=0.06·결측 15%·세일 8%)에서는 ±30% 가 거의 울리지 않는다. 실 파일은 업소 구성·세일 비율이 달라 보정은 실데이터에서 다시.")

# 그림: 자연 변동 분포 + 임계선
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=150)
    ax.hist(nat_ratios, bins=40, color="#4C72B0", alpha=0.85)
    for thr, c in ((0.30, "#C44E52"), (0.15, "#DD8452")):
        ax.axvline(1 - thr, color=c, ls="--", lw=1, label=f"±{thr:.0%}")
        ax.axvline(1 + thr, color=c, ls="--", lw=1)
    ax.set_xlabel("월간 중앙값 비율 (12월 ÷ 11월, 합성·충격 없음)")
    ax.set_ylabel("쌍 수")
    ax.set_title(f"R2 자연 변동 — 상품 9 × {N}회 (합성 데이터)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(HERE / "fig1_r2_natural_variation.png")
    print(f"그림 저장: fig1_r2_natural_variation.png")
except Exception as e:  # 환경에 따라 폰트 경고만
    print("그림 실패:", e)
