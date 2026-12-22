# D034a — 합성 데이터 v2.1 (1/2): 경과일 꼬리 수정 + 시즌·소분류 연동 검색 지수 (2026-12-22)

- 백로그: D034 를 쪼갠 첫 묶음 **D034a**. 남은 항목(판매자별 철회 랜덤효과 · 시즌 등록 편향 강화 · **등록 이력 2년치**(D027) · pyarrow parquet)은 **D034b** 로 백로그에 새로 적었다.
- **전부 합성 데이터.** v2(seed 20261118)와 v2.1(seed 20261222)은 기준일 2026-11-18 이 같다 — D014 분할 규약(P1 cutoff 07-01 · 롤링 05~08)을 그대로 쓰기 위해.
- 산출물: `data/synth/params_v2_1.yaml`, `data/synth/v2_1/{product,seller,market_price,transaction,trend_index}.jsonl.gz`, `v2_1_flat.csv.gz`, `v2_1_meta.json.gz`,
  `src/data/synth.py`(v2.1 분기), `tests/test_synth_v2_1.py`(+8, 363 passed), `synth_v2_1_check.py/.txt`, `synth_v2_1_summary.txt`, `fig1~3`, 표 CSV 5개.
- 재현: `python -m src.data.synth --params data/synth/params_v2_1.yaml --out data/synth/v2_1 --n-products 10000 --gzip --summary research/2026-12-22/synth_v2_1_summary.txt`(5.5초) → `python research/2026-12-22/synth_v2_1_check.py`(77초).

## 0. 왜 지금 이 항목인가

12-21 노트 5번대로: 백로그 todo 중 D023b 는 Q-D D1(철회 정의) 답변 대기, D026 은 12-31, D033 은 12-28 주라 **실행 가능한 항목은 D034 뿐**이다. D034 전체는 하루 분량이 넘어 (1) 경과일 꼬리, (2) `search_index` 교체 두 가지만 했다. (2) 는 D017 §결론 5 · D027 §6(D 층 `join_trend_index` 가 평가할 trend_index 데이터가 없음)이 요구한 것이다.

## 1. 바뀐 것 (생성기 `src/data/synth.py`, params `v2_1:` 절이 있을 때만 작동)

| # | v2 | v2.1 | 코드 |
|---|---|---|---|
| (a) 경과일 꼬리 | 배치 매입일 = ref − (U(1,270) + U(1,14)), 상품 간격 gap = U(1,14) 를 **하한만** 클립 → elapsed 최대 281 | gap 을 `[(ref−buy) − 270, (ref−buy) − 1]` 로 **양쪽** 클립 → elapsed ∈ [1, 270] 보장 | `gen_products` 5줄, `stats["elapsed_tail_clipped"]` |
| (b) 잠재 검색 지수 | 없음 | `rel(code, 달) = base_code × season_factor[season_state(code, 달)] × lognormal(1, .10)`, base_code ~ lognormal(0.6, 0.4) 클립 [0.1, 1.9] — "앵커('생수') 대비 배수"(D017 `rel_to_anchor` 척도). 소분류 30 × 16개월(2025-08 ~ 2026-11), 상품 생성 **전에** 뽑는다 | `gen_trend_latent` |
| (c) `market_price.search_index` | `uniform(0,100)` 노이즈, 채움 .6 | 관측월 rel × lognormal(1, .05) → `100 × rel / 2` 를 0~100 클립, 소수 1자리(`to_search_index` 규칙: 앵커=50, 2배=100), 채움 확률은 v2 와 같음 | `gen_market_prices` |
| (d) `trend_index` 테이블 | 없음 | `data/schema/trend_index.json`(D018) 레코드 480건: 달 안 최대=100 인 상대지수 `ratio`(네이버 데이터랩 per_request 흉내) + `anchor_ratio` + `rel_to_anchor` + `search_index`, platform=`synthetic`, run_id=`synth_v2.1_seed20261222` | `gen_trend_index`, `<out>/trend_index.jsonl.gz` |
| (e) 정답 | — | `meta.trend_latent{base_rel, rel}`, `product_latent.search_rel_listed_month` | `generate()` |

**v1·v2 params 는 바이트 단위로 같은 결과를 낸다** — v2 params 로 1,500건 생성한 해시가 수정 전후 동일(`755cf5dd…`), 테스트 `test_v2_params_unchanged_and_no_trend_table` 로 고정. 지수는 **T 에 새 인과 경로를 추가하지 않는다** — 시즌 승수와 같은 `season_state` 에서 파생된, 관측 가능한 대리 변수일 뿐이다(설계 선택; §5 에서 그 결과가 그대로 보인다).

## 2. 검증기

product 10,000 · seller 800 · market_price 14,958 · transaction 11,940 → D003·D005 4종 검증기 **오류 0**, trend_index 480 → D018 `validate_trend_records` **오류 0**(schema + dedup 키 + `rel_to_anchor = ratio / anchor_ratio` 교차). 요약 통계는 v2 와 같은 자리: 전체 상태 sold .591 / withdrawn .224 / partially .117 / listed .066 / disposed .002 (v2 .572/.236/.126/.064/.003), 잠재 T 중앙값 42.7 (v2 45.7), 시즌 in/near/neutral/off T 중앙값 41.7/45.3/32.1/69.2 (v2 44.4/48.1/32.8/69.1).

## 3. 경과일 꼬리 (fig1, `elapsed_table.csv`)

| | min | max | >270 | =270 (하루 기대 37) | =1 | 30일 구간 수 (0~30 … 240~270, >270) |
|---|---|---|---|---|---|---|
| v2 | 1 | **281** | 73 | 32 | 82 | 1146 1183 1173 1314 1192 955 1025 968 939 · **105** |
| v2.1 | 1 | **270** | 0 | **98** | 82 | 1120 1101 1150 1445 1213 923 1025 968 957 · 98 |

- 상한 클립 91건(0.91%)이 270 에 쌓여 =270 이 하루 기대의 2.6배. 하한(=1) 82건 쌓임은 v2 부터 있던 기존 클립. 둘 다 창 끝 하루에만 영향을 주는 수준이고 모델은 `elapsed_days` 를 피처로 쓰지 않는다(D021 금지 목록).
- 30일 구간 χ²(df 8) = 175.7 로 균등이 아니지만 이것은 꼬리와 무관 — `pre_season_listing_prob` .35 로 시즌 품목 2,343건을 "시즌 직전 달"에 다시 등록시키는 **설계 요소**(D011 §9-b)가 90~120일(7~8월 등록) 구간을 1,445 로 올린다. v2 도 같은 구간이 1,314 다.

## 4. search_index (fig2, `search_index_table.csv`)

| | 채움 | 평균 (sd) | 관측월 in | near | neutral | off |
|---|---|---|---|---|---|---|
| v2 uniform | .590 | 50.0 (29.0) | 49.2 | 50.5 | 50.9 | 50.0 |
| v2.1 | .601 | 38.1 (14.7) | **42.7** | 32.8 | 40.9 | **14.0** |

- v2 는 상태별 평균이 전부 50 — 수요 신호가 0 이었다(D017 §결론 5 확인). v2.1 은 in 42.7 > neutral 40.9 > near 32.8 > off 14.0. near 가 neutral 보다 낮은 것은 이번 시드에서 시즌 소분류 22개의 base 중앙값이 .47 로 비시즌 8개의 .80 보다 작게 뽑혔기 때문(표본 우연, 소분류 base 는 시즌 여부와 독립으로 뽑는다)이며, **같은 소분류 안에서는** in > near > off 가 항상 성립한다(설계상 1.6 : 1.2 : 0.7).
- 관측 지수 vs 잠재 지수(같은 소분류·달) ρ .991, log 오차 sd .049 (설계 .05), 100 포화 .006 — 관측 잡음이 설계대로 들어갔다.
- 등록월 지수(lag 0) vs log 시즌 승수 Spearman: 전체 −.355, **소분류 안 평균 −.859**(시즌 품목 20개 소분류); vs log 잠재 T −.134. 소분류 안에서는 지수가 시즌 승수의 거의 결정적 함수이고, 전체에서는 소분류 base 가 섞여 약해진다 — 의도한 구조.

## 5. trend_index 테이블 + D027 D 층 (`trend_join_table.csv`, `spec_table.csv`, `paired_ci_table.csv`, fig3)

- 480 레코드 = 30 소분류 × 16 개월, search_index min 9 / median 35 / p90 62 / max 100, 달별 ratio 최대=100 16/16, anchor_ratio 46~62. 시즌 소분류의 달별 max/min 중앙값 2.62 vs 비시즌 1.48 (설계 1.6/0.7 = 2.29 × 잡음).
- `join_trend_index(lag=1·2·3)` 커버리지 **1.000**(v2 에선 테이블이 없어 D027 D 층을 평가하지 못했다). s_trend_index(lag 1) 평균 34.6 sd 16.3.
- P1(cutoff 07-01, H=60; train 5,085 / test 4,194 — v2 같은 호출 5,104 / 4,095) 선형 AFT:

| 명세 | 열 | C | sold ±20% | σ | β(s_trend_index/100) |
|---|---|---|---|---|---|
| 15 (D021) | 69 | .725 | .170 | .829 | — |
| 16 SEASON | 68 | **.735** | .216 | .820 | — |
| 16 + s_trend_index(lag1) | 69 | .735 | .219 | .820 | −.014 ± .036 |
| 14 + s_trend_index(lag1) | 66 | .725 | .173 | .837 | −.041 ± .033 |

  짝 ΔC(판매자 클러스터 부트스트랩 200): 16 − 15 **+.010 [+.005, +.014]**(v2 D028 +.012 [+.007, +.016] 재현, 시드만 바뀐 재생성에 안정), 16+trend − 16 **−.000 [−.000, −.000]**, 14+trend − 15 −.000 [−.001, +.001], 16 − (14+trend) +.010 [+.005, +.014].
- v2 기준값 선형 15 .731 / 16 .743 → v2.1 .725 / .735. 시드 교체만으로 C 가 −.006~−.008 움직인다 — **같은 생성기의 시드 분산이 ±.01 수준**이라는 뜻이고, 이는 D032 보고서가 다른 날 수치를 한 분할에서 재현한 것과는 별개로, 기준값 표에 "시드 20261118 한 벌" 이라고 적어야 하는 이유다(이번 발견).

**발견: lag 1 검색 지수는 시즌 상태 위에서 ΔC 정확히 0, 시즌 상태 없이도(14+trend) 0 이다.** 이유 두 가지. (1) 설계상 지수는 `season_state` 의 함수이므로 상태 더미가 이미 모든 정보를 갖고 있다. (2) 상태 없이 넣은 경우에도 0 인 것은 lag 1 — 등록 **전달** 의 지수 — 가 등록월의 상태를 잘 대변하지 못하기 때문이다(near→in, in→off 경계 달에서 어긋남)과, 소분류 base 가 소분류 더미와 공선이라 `s_trend_index` 가 "소분류 안 달 변동" 만 남는데 그 변동이 소분류 안 등록월 분포에서 좁기 때문. β −.041 ± .033 (부호는 맞음: 지수 ↑ → T ↓) 로 유의하지 않다.

## 6. 함의·제안

1. **합성에서 trend_index 는 이제 "평가 가능" 하지만 "유용" 하지는 않다** — 그리고 그래야 정상이다. 실데이터에서 검색 지수가 가치를 가지려면 시즌 더미가 못 잡는 비정기 수요(바이럴·이슈·날씨)가 있어야 하는데 합성기엔 그 생성 과정이 없다. v2.1 에 "비정기 충격" 항을 넣어 지수에 독립 신호를 주는 것은 **정답을 심어 놓고 맞히는 일**이라 하지 않았다. 대신 D034b 에서 선택 항목으로 적어 두고 연구책임자 판단에 맡긴다(질문 2).
2. D027 D 층의 누출 규칙(lag ≥ 1)은 v2.1 trend_index 로 처음 실행됐다 — 코드 경로 확인용으로 충분. 실 트렌드 수집(D017b, 키 발급 대기)이 시작되면 같은 `join_trend_index` 에 그대로 꽂는다.
3. 기준값 표(D032 §3)에 **시드·params sha256** 열을 추가하는 것을 Q1 최종판 v1.0 작업에 넣는다. v2.1 로 기준값을 재계산하지는 않는다 — 기본 데이터는 v2 유지(D021~D032 수치의 재현성 보존), v2.1 은 D 층·D034b 실험용.
4. 2년치 등록 이력(D034b)은 기준일을 바꾸거나 창을 늘려야 해서 분할 규약(D014)까지 건드린다 — 하루 작업으로는 설계만 가능. D034b 착수 전 질문 3.

## 7. 한계

- 모든 분포가 가정(params 주석). 검색 지수의 수준(앵커의 0.6배)·시즌 배수(1.6/1.2/1.0/0.7)·잡음은 네이버 데이터랩 응답을 본 적이 없는 상태에서 정한 것 — D017b 샘플 호출 후 교체.
- 지수는 `season_state` 의 결정적 함수 + 잡음이라, 모델 비교에서 시즌 상태 이상의 정보를 줄 수 없다(설계). "지수가 시즌 더미보다 나은가" 는 이 데이터로 답할 수 없는 질문이다.
- v2.1 flat 은 v2 와 열이 같다(`search_rel_listed_month` 는 meta 에만). D 층 피처는 점검 스크립트가 `join_trend_index` 로 붙인다 — 모델 코드(`ensure_season`)에는 넣지 않았다.
- parquet 은 pyarrow 부재로 이번에도 CSV.gz 대체(D034b).
