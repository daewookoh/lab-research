# D020 — 수집 결과 검증 + 데이터 품질 체크 (2026-12-01)

AI 연구보조(Claude) 작성 / 연구책임자 승인 전 초안. **데이터는 전부 합성**(D019 `src/collect/price_synth.py`) — 실제 참가격 CSV 는 D018b 전까지 미수령이라 규칙의 숫자는 모두 가정이다.

## 1. 목적과 위치

D019 수집기는 "레코드 한 건이 스키마에 맞는가"(D005 3단계 검증)만 보고 적재했다. 실 파일이 오기 시작하면 그 사이에 **"이번 수집 묶음이 지난 수집과 견주어 이상하지 않은가"** 를 보는 게이트가 필요하다 — 포털이 아직 전월 파일을 주고 있을 때, 상품명 표기가 바뀌어 품목 매칭이 전멸했을 때, 어떤 상품의 중앙값이 한 달 만에 반토막 났을 때 그대로 적재하면 append-only 저장소에 잘못된 관측이 남고 지우지 못한다(D018 설계: 덮어쓰기 없음).

```
CSV → price.py(파싱·매칭·집계) → market_price 3단계 검증(D005) → [D020 품질 게이트] → Store.ingest(D018)
                                                                        │
                                                       block 있으면 적재 안 함(--force 로 무시), warn 은 manifest 에 기록
```

구현: `src/collect/validate.py` + 규칙 파일 `data/collect/quality_rules.yaml`(v0.1). `price.run(quality_rules=…)` 으로 붙고, CLI 는 `python -m src.collect.price --csv … --store …` 가 기본으로 게이트를 켠다(`--no-quality`, `--force`, `--expect-month`). 검사만 하려면 `python -m src.collect.validate --csv … [--store …]`(store 는 읽기만).

## 2. 규칙 R1~R6 (백로그 D020 명세 4건 + D019 이월 2건)

| 규칙 | 내용 | 단계 | 비교 대상 |
|---|---|---|---|
| R1 | 소스별 `price_ratio`(환산 중앙값 ÷ 정상가) 범위. D005 기본(0.1~1.5, 신품 1.0 초과 경고)을 플랫폼별로 덮어씀 — **참가격·경북은 0.3~2.0, 신품 > 정상가 허용**(낱개 오프라인가 > 묶음 정상가가 정상, D019), 중고 앱 0.05~1.2 | warn | 상품 정상가 |
| R2 | 같은 상품·플랫폼·상태의 연속 조사일 사이 중앙값 비율이 ±30% 를 넘으면 warn. 묶음 안의 앞 조사일, 첫 조사일은 **저장소의 마지막 관측**과 비교. 간격 90일 초과는 비교 안 함. `block_ratio` 는 기본 없음 | warn(옵션 block) | 묶음 + store |
| R3 | item 별 매칭 행 수를 **직전 실행 manifest 의 `per_item`** 과 비교 — 절반 이하 warn, **직전엔 있었는데 0 이면 block**(표기 변경이 가장 흔한 고장), 직전 10행 미만은 비율 판정 생략, 새 item 등장 warn | warn/block | store manifest |
| R4 | 월간 파일이 전월 것인지 — 조사일 최대값의 달 < 기대 달(기본 실행일의 전달, `--expect-month` 로 지정) 이면 block; 조사일이 전부 저장소에 이미 있으면 block(같은 파일 재적재) | block | 실행일 + store |
| R5 | 묶음 기본 — 레코드 0 block(매칭 전멸), 표본 3 미만 레코드 비율 > 30% warn, 미매칭 행 비율 > 99% warn | block/warn | 묶음 |
| R6 | 내용 해시 제외 필드 — `pipeline.content_hash` 의 제외 목록(`HASH_IGNORE`)이 규칙 파일 `content_hash_ignore` 와 다르면 block | block | 코드 vs 설정 |

R6 에 맞춰 `pipeline.py` 를 고쳤다: 해시 제외 목록을 테이블별 상수 `HASH_IGNORE` 로 명시하고 **`notes` 를 제외**했다(D019 고찰 — notes 한 글자 차이로 전부 conflict). 관측값(가격·n·unit_count·source·match_type·condition·shipping_included…)만 해시한다. `Store.ingest` 는 `content_hash(rec, table=…)` 로 호출하고, manifest 에 `per_item`·`survey_dates`·`quality{n_warn,n_block,forced}` 를 더 남긴다(R3 가 다음 달 이걸 읽는다).

## 3. 점검 결과 (`validate_check.py` → `validate_check.txt`, 전부 합성)

- **R1**: D019 파일 18 레코드 — D005 규칙 경고 8(신품 > 정상가 1.01~1.26배) → price_go_kr 범위에서 **0**. 같은 레코드를 `naver_apihub_shop` 으로 두면 8건 그대로, 중앙값을 1/10 로 줄이면 하한 0.3 경고 18/18. ratio 분포 0.76 / 0.96 / 1.26.
- **R2**: 12월 파일에 감자칩 12-17 +40%·수분크림 12-17 −35% 주입 → 정확히 그 둘(1.38배, 0.65배) warn, 적재는 됨(manifest quality n_warn 2). 저장소 비교: 11월 적재 후 12월 파일 첫 조사일(12-03)의 캔커피 −40% 가 **저장소의 11-19 관측과 비교돼** 0.59배로 걸리고, 12-17 은 회복(1.73배)으로 또 걸림; 저장소 없이 돌리면 12-03 은 비교 대상이 없어 12-17 만 남는다.
  - **희석**: 첫 실행에서 감자칩 '오리지널' 한 상품명(행의 절반)에만 +40% 를 줬더니 PG01 중앙값은 31,000 → 34,400 = **1.11배**로 ±30% 에 안 걸렸다. item 하나가 상품명 여러 개를 묶으면(PG01 = 오리지널+사워크림, PG08+PG09 = 물티슈 70매+100매) 한 상품명의 충격이 중앙값에서 희석된다. R2 는 상품(product_id) 단위라 **상품명 단위 급변은 못 본다**.
- **R3**: 감자칩 → 포테이토칩 표기 변경 → PG01 직전 98행 → 0행 **block, 적재 안 함**(미매칭 상위에 '포테이토칩 사워크림 60g' 56 이 올라와 매칭표 수정 단서가 된다). 결측 60% 파일은 item 2개가 절반 이하라 warn 2, 적재됨. `force=True` 면 block 이어도 적재되고 manifest 에 `forced: true` 가 남는다(이 경우 16건 전부 conflict — 다른 seed 라 가격이 다름).
- **R4**: 12-01 실행 + 11월 파일 → 통과·new 18. **같은 파일 재실행 → block**(조사일 전부 저장소에 있음; D019 의 "dup 18" 은 이제 저장소 앞에서 멈춘다). 01-05 실행(기대 12월)에 11월 파일 → "파일 달 2026-11 < 기대 2026-12" block; `--expect-month 2026-11` 을 주면 통과. 미래 조사일(12-20 > 12-01)은 D005 스키마 단계에서 오류 9 → 게이트 전에 멈춤.
- **R5/R6/해시**: 대조군만 있는 파일 → 레코드 0 → R5 block. 규칙 파일에서 notes 를 빼면 R6 block(코드 ≠ 설정). notes 만 다른 재적재 → **dup**(D019 코드였으면 conflict), max 10원 차이 → conflict 유지.
- **R2 임계값 보정** (충격 없는 합성 월간 쌍 540개 = 상품 9 × 60회): 비율 min 0.869 / p1 0.929 / p5 0.956 / median 1.000 / p95 1.048 / p99 1.097 / max 1.146. 오경보율 ±10% 1.5%, **±15% 이상 0.0%**. 상품별 |비율−1| 최대는 물티슈(P00000014, 두 item 합산) 0.146 이 가장 크고 나머지 0.04~0.07. 그림 `fig1_r2_natural_variation.png`.
- 테스트 `tests/test_validate.py` 11건, 전체 **269 passed**(기존 258 전부 유지 — D019 `run()` 은 `quality_rules` 를 안 주면 이전과 동일).

## 4. 고찰

- ±30% 는 합성에서는 오경보 0 이고 ±15% 로 내려도 0 이다. 그러나 합성의 업소 간 산포(σ=0.06)·결측 15%·세일 8% 는 전부 가정이라 **실 파일에서 자연 변동이 얼마나 되는지가 임계값을 정한다**. 실 파일 2개월분이 생기면 §6 과 같은 방법으로 분포를 다시 재고, 그때까지 ±30% 를 둔다(명세 그대로). 위 분포에서 물티슈만 0.146 까지 가는 것은 두 item(70매·100매)을 unit_count 로 환산해 합산하기 때문 — 환산 비율 가정(D019)이 흔들리면 R2 가 먼저 울릴 것이다.
- R3 의 "0 이면 block" 은 실 파일 첫 달엔 작동하지 않는다(직전 manifest 없음). 첫 달은 R5 의 미매칭 비율과 `unmatched_top` 을 사람이 보고 매칭표를 고치는 작업이 된다(D019 고찰과 동일). 둘째 달부터 자동.
- R4 는 "포털이 전월 파일을 아직 주고 있다" 를 **조사일로** 판정한다. 포털 파일명·갱신일 메타데이터는 못 봤으니(D018b) 조사일이 유일한 근거다. 월 중순 실행(J01 `when: 매월 15일`)에 전달 파일이 기대값이므로 기본을 `previous_month` 로 뒀다. 포털이 당월 조사분을 당월에 올리는 방식이면 `same_month` 로 바꿔야 한다 — 실 파일 1개를 보면 바로 안다.
- 해시에서 notes 를 뺀 것은 dup/conflict 판정을 바꾸는 변경이다. 수기 폼(D018)의 notes("품절" 등)도 이제 관측값이 아니라 메모로 취급된다. 수기 폼에서 "품절" 을 n_listings=0 으로 적는 규칙은 그대로이므로 정보 손실은 없다고 본다.
- 희석 문제는 규칙으로 못 풀고 item 설계의 문제다. 상품명 단위 급변을 보려면 item 단위(또는 참가격 GOOD_ID 단위) 중앙값을 따로 남겨야 하는데 `market_price` 는 product_id 단위다. D019 고찰의 "소분류 단위 시세 테이블" 질문과 같은 줄기 — D034/스키마 질문으로 넘긴다.
- 한계: 규칙 숫자 전부 가정. R2 는 중앙값만 보고 min/max·n 변화는 안 본다. R3 은 manifest 형식(D020 이후 `per_item`)에 의존. 저장소가 커지면 `last_observations`·`stored_dates_for` 가 테이블 전체를 읽는다(D018 §4 "파티션 색인" 과 같은 과제).

## 5. 산출물

- `src/collect/validate.py`(신규, 규칙 R1~R6·`validate_batch`·CLI), `data/collect/quality_rules.yaml`(신규 v0.1)
- `src/collect/pipeline.py`(`HASH_IGNORE`·`hash_ignore_fields`·`content_hash(table=)`), `src/collect/price.py`(`run(quality_rules, force, expect_month)`, manifest extra, CLI `--no-quality/--force/--expect-month`, 게이트 켜면 D005 ratio 경고를 R1 로 대체)
- `tests/test_validate.py`(11건, 전체 269 passed)
- `research/2026-12-01/validate_check.py`, `validate_check.txt`, `fig1_r2_natural_variation.png`
