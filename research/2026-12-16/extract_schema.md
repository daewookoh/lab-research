# D030 — LLM 구조화 추출 대상 필드 정의 + 출력 JSON 스키마 v0.1 (2026-12-16)

**데이터: 전부 합성.** 실제 소상공인 입력 샘플 0건(12-15 질문 1 미답). 스키마 검증은 D029 합성 샘플 420건(품목 1,396)을 정답에서 거꾸로 채운 **오라클 출력**과 D029 **규칙 프로브** 출력으로 했다. 수치는 스키마·검증기·변환기가 동작하는지와 표기 정밀도·근거 span 의 구조적 성질을 보여 주는 것이지 추출 성능이 아니다.

산출물: `data/schema/extract_output.json`(스키마), `data/schema/examples/extract_output_examples.jsonl`(예시 6), `src/extract/output_schema.py`(로더·검증기·변환기·오라클/프로브 생성기), `tests/test_output_schema.py`(+8, **339 passed**), `extract_schema_check.py/.txt`, `fig1_evidence_locate.png`, `fig2_precision.png`, `status_table.csv`, `evidence_locate_table.csv`, `probe_match_table.csv`, `field_map_table.csv`.

## 1. 설계 원칙 (D029 §5·§6 를 스키마로)

1. **추출(extracted) / 추론(inferred) 영역 분리.** 입력에 값이 적혀 있어 근거 span 을 가리킬 수 있는 필드와, 입력에 없어 분류·조회·추정으로 채우는 필드를 다른 객체에 둔다. 평가(D031b)는 두 영역을 따로 센다. 상태등급·포장상태는 D029 에서 explicit 0 이었으므로 **추론 영역**에 두고, 그 근거가 되는 묘사 원문은 추출 영역의 `condition_text`·`packaging_text` 로 둔다(묘사 → 등급 2단계).
2. **모든 필드가 같은 봉투를 쓴다.** `{value, status, precision?, evidence[], confidence, rationale}`. `status` 6값 — extracted / vague / inferred / absent / not_applicable / conflict — 는 D029 표기 상태 explicit / vague / implicit / absent / na 에 1:1 대응하고 conflict(입력 안에서 값이 어긋남)만 추가. `value` 는 status 가 absent·not_applicable 이면 null 이어야 하고, extracted·vague·conflict 는 evidence ≥ 1 이 필수(교차 규칙).
3. **정밀도는 값의 일부.** 날짜 `precision ∈ day/month/year/relative/vague` 와 값 문자열 길이(`YYYY-MM-DD`/`YYYY-MM`/`YYYY`)를 교차 검증으로 묶는다. 가격은 `exact/man_won/approx/range`, 정수·실수는 `exact/approx/range`(+`value_min/max`). D003 의 date 형이 월 단위 입력에 1일을 채우던 거짓 정밀도(D029 §5-4)는 변환 단계의 **정책 인자**로 분리했다(§4).
4. **근거 좌표는 모달리티별.** text 는 `(start, end)` 오프셋이고 `text[start:end] == evidence.text` 를 검사, sheet 는 `(row, col[, start, end])` 셀 좌표, image 는 `image_ref + bbox(0~1)`. 입력 메타 `text_length`·`sheet_shape`·`image_refs` 로 범위를 검사한다.
5. **품목 경계도 출력.** `items[].boundary.evidence` 가 이 품목이 입력의 어디인지(줄·행·영역)를 가리켜 D031b 품목 매칭의 기준이 된다. `unparsed[]` 는 어느 품목에도 못 넣은 조각.
6. **모호성은 숨기지 않는다.** `ambiguities[]` 에 `{evidence, fields, options, chosen}` — ea 내용량 vs 수량, 묶음 수 vs 수량 같은 D029 혼동 케이스를 추출기가 판단한 지점으로 남긴다. 골드셋에선 혼동 라벨, 운영에선 확인 질문 생성의 입력.
7. **`additionalProperties: false` 전면.** LLM 이 지어낸 키는 스키마 단계에서 떨어진다(§5 음성 시험).

## 2. 필드 목록 (`field_map_table.csv`)

| 영역 | 필드 | 형 | product.json 대응 | 비고 |
|---|---|---|---|---|
| extracted | name | Str | name(정규화 전 원문) | 정규화 상품명은 inferred.name_normalized |
| | brand_name | Str | brand.name | |
| | unit_count | Int | spec.unit_count | 단품은 not_applicable 또는 inferred 1 ; '박스 단위' 는 vague |
| | net_content / net_unit | Num / Enum(g·kg·ml·L·ea·m) | spec.net_content / net_unit | 짝 규칙 ; ea 역할 모호성 → ambiguities |
| | variant | Str | spec.variant | |
| | quantity_on_hand | Int | quantity_on_hand | 판매 1단위(묶음) 기준 |
| | list_price_krw | Price(+per, basis_text) | list_price_krw | per ∈ unit/each/lot/unknown — 변환 시 unit 으로 환산 |
| | expiry_date / manufacture_date | Date(+precision) | expiry_date / manufacture_date | 정책 end/first/drop |
| | condition_text / packaging_text | Str | — | 묘사 원문 span ; 등급·포장 추론의 근거 |
| | lot_price_krw | Price | — | 일괄가·희망 처분가(정상가와 구분), 선택 |
| inferred | condition_grade | Enum(S/A/B/C/reject) | condition_grade | 묘사 → 등급 ; reject = 재유통 불가 |
| | packaging_state | Enum | packaging_state | |
| | category_code (+candidates Top-k) | Enum | category_code | D028 시즌 피처·D012 v0 의 입력 |
| | brand_tier | Enum | brand.tier | 조회 |
| | list_price_basis | Enum | list_price_basis | basis_text 에서 |
| | size_class | Enum | spec.size_class | 비우면 카테고리 기본값, 선택 |
| | name_normalized | Str | name | 선택 |

필수: 추출 11(위 13 중 manufacture_date·lot_price_krw 제외) + 추론 5(size_class·name_normalized 제외). 입력 메타 `input{input_id, input_type(T1~M1·unknown), noise, modalities, text_length, sheet_shape, header_row, image_refs, source_ref}`, `extractor{name, version, model, run_at, prompt_id}`.

## 3. 검증 결과 (`extract_schema_check.txt`)

**§1 오라클 420 레코드·1,396 품목: 스키마 + 교차 오류 0, 경고 0.** 오라클은 정답 값과 D029 표기 상태로 status 를 정하고, 값의 표기를 원문에서 찾아 evidence 를 자동 부여한다. 못 찾으면 '추출' 이라 주장할 수 없으므로 inferred 로 강등해 센다.

- **근거 span 자동 부여율 전체 7,150/7,255 = .986** (fig1). 필드별 name .996 · 수량 .998 · 내용량 1.000 · 묶음 .987 · 기한 .984 · 브랜드 .983 · 가격 .966 · 상태 묘사 .968. 잡음 0 → 2 에서 브랜드 1.00→.94, 묶음 1.00→.95, 상태 묘사 .97→.95. 미부여 105건은 숫자 안 공백(`33 900원`)·구절 오타·이름 토큰 불일치 — **합성 골드셋은 근거 span 을 98.6% 자동으로 채울 수 있고, 나머지 1.4% 와 실 샘플은 사람이 채운다**(D031 템플릿의 evidence 열 비용 추정 근거).
- 상태 묘사는 띄어쓰기 무시 탐색이 필요했다(`박스 눌림내용물 이상없음`). 골드셋 라벨 지침에 "묘사 span 은 원문 그대로(공백·오타 포함)" 를 넣어야 한다.
- 오라클 status 분포(품목 1,396): 가격 extracted 1,023 / absent 337(.24), 수량 absent 145(.10), 기한 extracted 375 / vague 66 / absent 126 / not_applicable 822, 묶음 vague 38('박스 단위').

**§2 정밀도** (fig2). 기한이 적힌 품목 441 중 **day .55 · month .21 · relative(연도 없는 '12월까지') .09 · vague .15** — 즉 일 단위로 적힌 것은 절반이고, 표(S1)만 .85 가 일 단위. 가격 1,023 중 만원 표기 .11, 만원 반올림 오차 중앙값 .007·최대 .037 → **±5% 허용 오차면 전부 적중**(D031b 의 ±5% 제안은 만원 표기를 흡수한다; D029 가 'vague' 로 두던 `1.1만원` 은 D030 에선 extracted/man_won 으로 값을 살린다).
월·상대 표기 133건을 product.json date 로 바꾸는 정책: end(말일) 오차 중앙값 +15일·최대 +30, first(1일) −15·−30 — 당연한 결과지만 **D003 교차 규칙과 상호작용한다**: 기준일 2026-12-16 에서 "기한 임박(≤90일)" 판정이 end 는 9건(.068), first 는 3건(.023) 뒤집히고, §4 에서 first 정책은 "임박인데 등급 S/A → C 조정 필요" 를 11건 만든다(end 는 2건). drop 은 133건을 null 로 만들어 expiry_class 필수 소분류 100건이 검증 실패.

**§3 규칙 프로브를 스키마로 감싼 출력 420: 오류 0, extracted 필드 3,035건 전부 evidence 포함.** 정답 대조(임시 허용 오차) 수량 .958 · 묶음 .968 · 가격(±5%) .954 · 내용량 .561 · 기한 .876 — D029 §2 와 같은 프로브이므로 같은 숫자가 나오는 것이 맞고, **차이는 기한**: 스키마가 precision 을 들고 있어 '월 단위로 맞음' 을 거짓 일 적중 없이 셀 수 있다(D029 는 월 .884 / 일 .63 두 숫자).

**§4 product.json 왕복(오라클 → `to_product` → D003 검증기).** 정책 end: 통과 .587 · A 가격/수량 absent 라 필수 null .313 · B 기한 필수 소분류인데 입력에 없음 .089 · 기타 .011(기한 경과 3·임박 등급 2). 실패의 대부분은 스키마 문제가 아니라 **입력에 값이 없는 것**이다 — 합성 생략 확률(가정)이지만 실 입력도 가격·기한을 자주 빼먹을 것이므로, 운영 파이프라인에는 (a) 가격 absent → 시세 조회로 `list_price_basis=market_estimate` 채우기, (b) 기한 absent·vague → 확인 질문 또는 보류 큐, (c) 기한 경과 → `condition_grade=reject` 가 필요하다. 스키마는 reject 값과 absent 상태를 이미 가진다.

**§5 검증기 음성 시험 12/12 잡힘**: extracted 인데 evidence 없음, span ≠ evidence.text, 날짜 길이 ≠ precision, net_content 단위 짝, enum 밖 등급, 없는 소분류 코드, inferred 영역에 extracted, range 인데 min/max 없음, 스키마 밖 키(LLM 환각 키), absent 인데 value, item_index 순서, text_length 불일치.

**§6 크기.** 오라클 레코드 품목당 중앙값 3,254자(모든 키 포함), null·빈 배열·기본 precision 을 뺀 compact 는 2,441자(.75 배). LLM 출력 토큰 예산은 품목당 대략 2~4천 자 → T2·S* 의 품목 8개 입력이면 2~3만 자. **프롬프트에는 compact 형을 시키고 저장·평가는 전체 키로 정규화**하는 편이 낫다. 평면 CSV 골드셋 템플릿은 ≈92열이라 D031 은 필수 11+5 필드만 1차로.

## 4. 결정 사항 / 미결

- 결정(초안): 추출/추론 영역 분리, 공통 봉투, precision·evidence 좌표, boundary·ambiguities, `additionalProperties:false`, 날짜 변환 정책은 변환기 인자(`date_policy`, 기본 end).
- 미결 1: **날짜 정책 기본값** — end(말일)는 기한을 후하게 보고 first(1일)는 보수적. D003 의 "임박 → C 등급" 규칙과 맞물리므로 운영 판단(질문 1).
- 미결 2: **구조화 정확도 90% 의 분모**(12-15 질문 2) — 스키마는 두 영역을 분리해 두었으니 어느 쪽이든 셀 수 있다.
- 미결 3: 사진(I*)의 evidence 는 bbox 상대 좌표로만 정의했고 검증은 범위(0~1)뿐. M10 멀티모달 실험 전엔 손예시 1건.
- 미결 4: LLM 공급자의 구조화 출력(JSON mode) 모드가 `allOf`·`$ref`·`default`·`pattern` 을 지원하는지는 미확인(Q3 모델 선호 답변 후 D031b 때 그 공급자 문서로 확인). 스키마는 draft 2020-12 기준으로만 검증했다.

## 5. 한계

- 오라클은 정답을 알고 표기를 찾은 것이라 "근거 부여율" 은 골드셋 자동 채움의 상한이지 추출기 성능이 아니다. 규칙 프로브 수치는 D029 와 같은 하한선이다.
- 합성 상품명·브랜드(`브랜드C22`)라 name·brand 의 근거 탐색은 토큰 일치로 끝났고, 실 입력의 상품명 정규화·브랜드 추출 난이도는 반영 안 됨.
- 표 입력의 evidence 는 셀 좌표로 두었지만 규칙 프로브는 셀을 텍스트로 변환해 추출하므로 셀 안 오프셋을 되돌릴 수 없는 경우 셀 전체를 근거로 둔다(§3 의 evidence 포함 100% 는 그 완화된 기준).
- 기한 정밀도 분포(.55/.21/.09/.15)는 D029 렌더러의 표기 사전 비율을 되읽은 것이라 발견이 아니다. 발견은 "정밀도가 섞여 있으면 정책이 D003 교차 규칙 판정을 바꾼다" 는 구조적 사실뿐.
