# 추출 평가용 골드셋 (D031, v0.1 — 2026-12-17)

과제 2(LLM 상품정보 구조화)의 평가 정답. **한 행 = 입력 하나 안의 품목 하나.** 엑셀에서 열어 채우고 CSV(UTF-8)로 저장한다.

| 파일 | 내용 |
|---|---|
| `template.csv` | 빈 템플릿: 1행은 각 칸에 무엇을 적는지 설명, 그 아래 사진(I2·I3)·혼합(M1) 실 샘플 자리 6행(`label_status=pending`) |
| `gold_v0_synth.csv` | **합성** 골드 v0: D029 합성 샘플 44 입력(품목 141)을 D029 정답에서 자동으로 채운 것 + 실 샘플 자리 6행. 실제 소상공인 입력·실제 사람 라벨 아님. 실 샘플이 오면 같은 칸에 교체 |

생성·점검: `python -m src.extract.gold --build` / `python -m src.extract.gold --check data/gold/<파일>.csv`
(점검기는 status·enum·precision·근거 문자열이 원문에 있는지·추출/추론 영역 규칙을 본다. 설계 근거: `research/2026-12-17/gold_design.md`)

## 열 (62)

- **메타 14**: `gold_id`(= `sample_id#item_index`) · `sample_id` · `input_type`(T1~T4 / S1~S3 / I1~I6 / M1) · `noise`(0/1/2, 실 샘플은 빈칸) · `modality` · `origin`(synth/real) · `source_ref`(원문 파일 경로) · `item_index`(0부터) · `boundary_text`(품목 경계 원문: T2 는 그 줄, 표는 **행 전체를 공백으로 이은 것**, 사진은 빈칸) · `labeler` · `label_date` · `label_status`(draft/final/pending/skip) · `ambiguity`(혼동 케이스 `필드+필드;…`) · `note`
- **추출 필드 11** × `_value` · `_status` · `_evidence` (+ `_precision` 5개: unit_count·net_content·quantity_on_hand·list_price_krw·expiry_date)
  name · brand_name · unit_count · net_content · net_unit · variant · quantity_on_hand · list_price_krw · expiry_date · condition_text · packaging_text
- **추론 필드 5** × `_value` · `_status`: condition_grade(S/A/B/C/reject) · packaging_state(sealed/box_opened/box_damaged/no_box/repackaged) · category_code(`data/schema/categories.yaml` 소분류 코드) · brand_tier(major/mid/minor/unbranded/unknown) · list_price_basis(msrp/seller_last_price/market_estimate/unknown)

## 라벨 규칙

1. **입력에서 알 수 있는 것만 정답이다.** 상태·포장 묘사가 없으면 `condition_grade`·`packaging_state` 는 `absent`(값 비움, 평가 제외). 묘사 없이 등급을 적으려면 `note` 에 근거를 쓴다.
2. **`_status`** (추출 필드): `extracted` 값이 적혀 있어 그대로 옮김 / `vague` 언급은 있으나 값으로 못 옮김("넉넉함", "박스로") / `inferred` 입력에 없거나 묘사뿐이라 추정 / `absent` 언급 없음 / `not_applicable` 이 품목엔 해당 없음(기한 없는 상품의 기한, 낱개 상품의 묶음 수) / `conflict` 값이 둘 이상 어긋남(고른 값을 적고 근거에 둘 다). 추론 필드는 `inferred`/`absent`/`not_applicable` 만.
3. **`_evidence` 는 원문 그대로** — 공백·오타 포함, 복사해서 붙인다. `extracted`·`vague` 는 필수. 숫자 필드는 **숫자만 적지 말고 단위까지**(`3개`, `30매`, `73,100원`, `27년1월`) — 숫자만 적으면 원문에서 자리가 여러 곳이다. 둘 이상이면 ` || ` 로 잇는다. 표는 셀 문자열(또는 셀 안 일부).
4. **`_value`**: 숫자는 숫자만(`73100`, 쉼표·원 없이), 내용량은 `net_content`(숫자)+`net_unit`(g/kg/ml/L/ea/m) 짝으로, 날짜는 `YYYY-MM-DD`(일) / `YYYY-MM`(월·상대) / `YYYY`(연). `name` 은 적힌 상품명(브랜드·규격 제외), `variant` 는 옵션(색상·맛·호수).
5. **`_precision`**: 숫자 `exact`/`approx`("약 30개")/`range`("20~30개" 는 값에 하한) · 가격 `exact`/`man_won`("1.1만원" → 11000)/`approx`/`range` · 기한 `day`/`month`("27년 4월")/`year`/`relative`(연도 없는 "4월까지" → 기준일로 연도 보충, 값은 `YYYY-MM`)/`vague`("넉넉함", 값 비움).
6. **혼동 케이스**는 `ambiguity` 에 `net_content+quantity_on_hand`(낱개 수 vs 보유 수량), `unit_count+quantity_on_hand`(묶음 수 vs 수량) 처럼 적는다.
7. **표(S*)**: `boundary_text` 는 그 행 전체(헤더 제외). 상태·포장 열이 따로 있으면 `condition_text` ← 상태 셀, `packaging_text` ← 포장 셀. 둘이 한 셀이면 둘 다 같은 셀.
8. **사진(I*)·혼합(M1)**: `source_ref` 에 파일명, 근거엔 판독한 문자열(예: `2027.04.30`), `boundary_text` 비움. 두 사람이 같은 행을 채울 땐 `labeler` 만 다르게 두 벌 저장 → `src.extract.gold.agreement` 로 일치도.
9. 실 샘플은 개인정보·연락처를 지운 뒤 `data/collect/inbox/task2/` 에 두고, `origin=real`, `labeler` 에 이름, 끝나면 `label_status=final`.
