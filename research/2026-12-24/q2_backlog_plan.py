"""D033 — Q2(2027.02~04) 백로그 일 단위 세분화 초안.

실행: python research/2026-12-24/q2_backlog_plan.py
출력:
  research/2026-12-24/calendar_table.csv     — 주별 근무일 수(공휴일 반영)
  research/2026-12-24/items_table.csv        — 항목 59개(묶음·선행 조건·답변 없이 가능 여부)
  research/2026-12-24/allocation_table.csv   — 묶음별 일수: 보고서 §9 제안 vs 초안 vs 무답변 시 실행 가능
  research/2026-12-24/schedule_table.csv     — 시나리오 S0(답변 0)·S1(전부 2월 1일 충족) 날짜 배정
  research/2026-12-24/fig1_allocation.png
  research/2026-12-24/fig2_schedule.png
  backlog/Q2.md                              — 초안(승인 전) — 이 스크립트가 생성

전부 계획 문서. 데이터·모델 수치 없음.
"""
from __future__ import annotations

import csv
import datetime as dt
from collections import Counter, OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for _f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"):
    if Path(_f).exists():
        font_manager.fontManager.addfont(_f)
plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. 달력
# 2027년 2~4월 공휴일(웹 검색 12-24: 설날 2/6(토)~2/8(월) + 대체공휴일 2/9(화), 삼일절 3/1(월)). 4월 없음.
HOLIDAYS = {
    dt.date(2027, 2, 8): "설날",
    dt.date(2027, 2, 9): "설날 대체공휴일",
    dt.date(2027, 3, 1): "삼일절",
}
Q2_START, Q2_END = dt.date(2027, 2, 1), dt.date(2027, 4, 30)


def working_days(start: dt.date, end: dt.date) -> list[dt.date]:
    d, out = start, []
    while d <= end:
        if d.weekday() < 5 and d not in HOLIDAYS:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


WD = working_days(Q2_START, Q2_END)
by_week: "OrderedDict[str, list[dt.date]]" = OrderedDict()
for d in WD:
    by_week.setdefault(f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}", []).append(d)
by_month = Counter(d.month for d in WD)

with open(OUT / "calendar_table.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["week", "first", "last", "working_days", "holidays_in_week"])
    for wk, days in by_week.items():
        mon = days[0] - dt.timedelta(days=days[0].weekday())
        hol = [f"{h:%m-%d} {n}" for h, n in HOLIDAYS.items() if mon <= h <= mon + dt.timedelta(days=4)]
        w.writerow([wk, days[0].isoformat(), days[-1].isoformat(), len(days), "; ".join(hol)])

# ---------------------------------------------------------------- 2. 항목
# needs: 착수에 필요한 외부 조건 코드.
#   pilot  = 파일럿 실데이터 수령(Q1)          A1~A4 = Q-A 사람 작업(참가격 CSV·robots·API HUB·GW API)
#   D1     = 철회·부분판매 정의(Q-D D1)        spec  = DEFAULT_SPEC 교체 승인(12-14 질문 1)
#   hist   = 2년치 이력 설계 답(12-22 질문 3)  llm   = LLM API 키 + 허용 호스트 + 모델 선호(Q3)
#   samples= 과제 2 실 입력 샘플(12-15 질문 4) labeler = 골드 라벨 작업자(12-17 질문 11)
#   plan   = Q2 재편안 승인(12-21 질문 1)
# alt: 조건이 안 채워졌을 때 그날 대신 할 수 있는 축소판(있으면 '답변 없이 가능' 으로 센다).
Item = dict
ITEMS: list[Item] = []


def add(id_, bundle, task, project, outputs, needs=(), alt=None, days=1):
    ITEMS.append(dict(id=id_, bundle=bundle, task=task, project=project, outputs=outputs,
                      needs=list(needs), alt=alt, days=days))


# --- Q2-A 실데이터 온보딩 (10) — 전부 pilot 조건, 수령 즉시 다른 묶음보다 앞세움
add("D035", "A", "실데이터 열 사전 매핑: 수령 파일 열 ↔ D003~D005 스키마 대응표, 결측·형식·단위 점검, 매핑 불가 열 질문", "과제1",
    "`data/real/README.md`, `data/real/column_map.yaml`, `src/data/real_map.py`, `research/<date>/real_onboarding_1.md`", needs=["pilot"])
add("D036", "A", "실데이터 적재기: 원본 → product/seller/transaction/market_price jsonl, 검증기 4종 실행, 오류·격리 목록", "과제1",
    "`src/data/real_load.py`, `tests/test_real_load.py`, `research/<date>/real_load.md`", needs=["pilot"])
add("D037", "A", "실데이터 품질 체크: `validate.py` R1~R6 + 중복·시간 역전·상태 라벨(철회 정의 D1 적용 — 답 없으면 '미판매 종료' 단일 라벨)", "과제1",
    "`research/<date>/real_quality.md`, `quality_report.csv`", needs=["pilot"])
add("D038", "A", "실데이터 EDA 1: 상태별·소분류별 KM, 철회율, **판매자 간 철회율 과분산**(12-23 제안 첫 측정치), 등록 이력 길이", "과제1",
    "`research/<date>/real_eda_1.md`, `fig1~3`", needs=["pilot"])
add("D039", "A", "실데이터 EDA 2: 가격비·시세 커버리지·브랜드·시즌 상태 분포, 합성 v2 대비 분포 차이표(KS·비율)", "과제1",
    "`research/<date>/real_eda_2.md`, `synth_vs_real_table.csv`", needs=["pilot"])
add("D040", "A", "실데이터 분할 규약: `split.py` cutoff·H 를 이력 길이에 맞게 재설정, 금지 열 재검토, 롤링 fold 수", "과제1",
    "`research/<date>/real_split.md`, `src/eval/split.py`(옵션)", needs=["pilot"])
add("D041", "A", "실데이터 기준값 재측정 1: 상수·소분류 KM·규칙 v0·선형 AFT 15/16 — Q1 보고서 §3 표를 실데이터 열로 교체", "과제1",
    "`research/<date>/real_baseline_1.md`, `baseline_table.csv`", needs=["pilot"])
add("D042", "A", "실데이터 기준값 재측정 2: GBM(HGB·LightGBM)·등급 F1(L1)·채널 Top-1·ECE60(순·CIF)", "과제1",
    "`research/<date>/real_baseline_2.md`, `grade_table.csv`, `channel_table.csv`", needs=["pilot"])
add("D043", "A", "합성 v2 교정: 실데이터 분포(판매기간·철회율·가격비·시즌 승수)로 `params_v3.yaml` 추정 → 재생성 → 검증기 → 오라클 복원 재점검", "과제1",
    "`data/synth/params_v3.yaml`, `data/synth/v3/`, `research/<date>/synth_v3_calib.md`", needs=["pilot"])
add("D044", "A", "실데이터 온보딩 정리: 열 의미 불명·이상치·정의 질문 목록, 합성 결론 중 뒤집힌 것 표", "과제1",
    "`research/<date>/real_onboarding_summary.md`", needs=["pilot"])

# --- Q2-B M7 유사상품 검색 프로토타입 (10)
add("D045", "B", "임베딩 후보 조사: 로컬 한국어 문장 임베딩 모델(설치·가중치 다운로드 가능 여부 — 12-24 huggingface.co 403 확인), 라이선스, 문자 n-gram TF-IDF·BM25 대체 기준선 설계", "과제1",
    "`research/<date>/embedding_survey.md`, `data/collect/embedding_candidates.yaml`")
add("D046", "B", "상품명 정규화 + 문자 n-gram TF-IDF 기준선: 합성 v2 상품명·브랜드·규격 → 벡터, 소분류 내 kNN, 같은 latent 품목 회수율@k(합성 정답)", "과제1",
    "`src/search/text_index.py`, `tests/test_text_index.py`, `research/<date>/knn_baseline.md`")
add("D047", "B", "로컬 임베딩 모델 vs TF-IDF 비교 — 가중치 반입 불가면 사람 반입 경로(`data/models/`) 명세만 쓰고 TF-IDF+BM25 로 확정", "과제1",
    "`research/<date>/embedding_compare.md`", alt="BM25 추가 + TF-IDF 대조만")
add("D048", "B", "시세 매칭 대체: D019 J01 토큰 매칭표 vs kNN 매칭 — 합성 참가격 CSV 235,632행에서 매칭률·대조군 오매칭률", "과제1",
    "`research/<date>/price_match_knn.md`, `match_table.csv`")
add("D049", "B", "콜드스타트 판매기간 사전: 신규 상품 → as-of 이웃 k 의 KM/AFT 가중 중앙값, P1 에서 소분류 KM 대비 ΔC(짝 CI)", "과제1",
    "`src/search/cold_start.py`, `research/<date>/cold_start.md`")
add("D050", "B", "kNN 피처를 선형 AFT 16 에 추가(이웃 판매기간 중앙값·이웃 가격비) ΔC 짝 CI, 누출 점검(as-of 이웃만·금지 열)", "과제1",
    "`research/<date>/knn_feature_ablation.md`, `paired_ci_table.csv`")
add("D051", "B", "속성 결합 하이브리드 점수(텍스트 유사도 × 카테고리·브랜드·규격 일치) 가중 탐색, 회수율@k·매칭률 변화", "과제1",
    "`research/<date>/hybrid_search.md`")
add("D052", "B", "검색 프로토타입 모듈: `python -m src.search.query \"상품명\"` → Top-k + 시세·판매기간 사전, 응답 시간·인덱스 크기", "과제1",
    "`src/search/query.py`, `tests/test_query.py`, `research/<date>/search_proto.md`")
add("D053", "B", "사진 임베딩 설계 메모(실 사진 0 → 설계만): 모델 후보·입력 규격·골드 I1~I6 연계·실 사진 수령 조건", "과제1",
    "`research/<date>/image_embedding_design.md`")
add("D054", "B", "M7 프로토타입 정리 문서 + 테스트 보강 + 한계(합성 상품명은 템플릿 생성이라 유사도 상한)", "과제1",
    "`research/<date>/m7_summary.md`")

# --- Q2-C 과제 1 심화 (12)
add("D055", "C", "D023b 1/2 경쟁위험: 원인별(판매·철회) 로그정규 AFT → Aalen–Johansen 판매 CIF 예측, v2.1b, ECE(CIF 60/90)·C 를 단일 AFT 와 짝 비교", "과제1",
    "`src/model/competing_aft.py`, `tests/test_competing_aft.py`, `research/<date>/competing_risk.md`",
    alt="철회 라벨 = 현 synth status 그대로(D1 답 오면 재실행)")
add("D056", "C", "D023b 2/2 철회 위험 피처: `seller_withdraw_rate`·채널 → 철회 AFT, 판매 CIF 변화, 등급 D 확률 vs L1 라벨 F1", "과제1",
    "`research/<date>/competing_risk_features.md`")
add("D057", "C", "LightGBM 재실행(12-24 pip 설치 성공 4.7.0): D022 HGB 설정을 lightgbm 동일 격자로, P1·롤링 ΔC(짝 CI)·학습 시간", "과제1",
    "`src/model/duration_gbm.py`(backend 옵션), `research/<date>/lightgbm_rerun.md`")
add("D058", "C", "LightGBM 2차 탐색 + 단조 제약(가격비↓·시즌 in↓) 시험, 보정 ECE60", "과제1",
    "`research/<date>/lightgbm_search2.md`, `search_results.csv`")
add("D059", "C", "판매자 랜덤효과 모델: 선형 AFT + 판매자 절편 수축(as-of) vs 타깃 인코딩, v2.1b 정답 u 회수율", "과제1",
    "`src/model/duration_linear.py`(seller_shrink), `research/<date>/seller_random_effect.md`")
add("D060", "C", "`DEFAULT_SPEC` 교체(승인 시) + 기준값 표 갱신(시드·params sha 열 추가) + 테스트 기준값 갱신", "과제1",
    "`src/model/duration_linear.py`, `research/<date>/baseline_table_v2.md`", needs=["spec"],
    alt="기준값 표에 시드·sha 열만 추가, SEASON_SPEC 병존 유지")
add("D061", "C", "D034c 1/3: `predraw_noise` 옵션(결과 분기 전 잡음 선추첨) + 거래 단위 짝 비교 재시도 + parquet 생성(12-24 pyarrow 설치 성공 27.0.0)", "과제1",
    "`src/data/synth.py`, `data/synth/*.parquet`, `research/<date>/synth_predraw.md`")
add("D062", "C", "D034c 2/3: 등록 이력 2년치 설계 — (a) 창 연장+최근 1년 분할 / (b) 기준일 이동 v3 중 답변대로, 분할 규약 변경 명세", "과제1",
    "`research/<date>/history_2y_design.md`", needs=["hist"])
add("D063", "C", "D034c 3/3: 2년치 생성 + D027 A·C 층(달 더미·train 지수) 재평가, test 커버리지", "과제1",
    "`data/synth/params_v3.yaml`, `research/<date>/history_2y_eval.md`", needs=["hist"])
add("D064", "C", "보정 통합 모듈: ECE60 순·CIF + 등급 경계 재조정을 하나의 후처리로, 롤링 4 fold 안정성", "과제1",
    "`src/model/calibrate.py`, `tests/test_calibrate.py`, `research/<date>/calibration.md`")
add("D065", "C", "모델 카드 v0: 입력 명세·금지 열·학습 규약·기준값·한계·실데이터 교체 자리", "과제1",
    "`research/<date>/model_card_v0.md`")
add("D066", "C", "과제 1 심화 정리: 심화 항목 전체 ΔC 표(짝 CI) + 테스트 보강", "과제1",
    "`research/<date>/task1_deepdive_summary.md`")

# --- Q2-D 과제 2 조기 착수 (15)
add("D067", "D", "실 입력 샘플 분류: `data/collect/inbox/task2/` 수령분을 D029 14 유형으로 분류, 경로별 비율·잡음 수준", "과제2",
    "`research/<date>/real_input_types.md`", needs=["samples"])
add("D068", "D", "LLM 접근 점검: API 키·허용 호스트·JSON mode·호출 비용 추정(연 300만원 내 건수), 모델 후보 2~3 — 키 없으면 dry-run 클라이언트까지", "과제2",
    "`src/extract/llm_client.py`, `research/<date>/llm_access.md`", alt="dry-run 클라이언트 + 비용 추정표")
add("D069", "D", "프롬프트 v0 설계: D030 스키마 → 시스템 프롬프트 + few-shot 3 + jsonschema 출력 검증기 + 재시도·거부 규칙", "과제2",
    "`data/prompts/extract_v0.md`, `src/extract/prompt.py`, `tests/test_prompt.py`")
add("D070", "D", "프롬프트 v0 합성 골드 44 입력 실행 → D031b 지표 첫 측정(추출 정확도·환각 없음·비용/건)", "과제2",
    "`research/<date>/extract_v0_eval.md`, `field_table.csv`", needs=["llm"],
    alt="규칙 프로브 + 모의 LLM(오라클 잡음) 로 평가 파이프라인만 통과")
add("D071", "D", "오류 분석 1: 필드별 실패 유형(기한 정밀도·내용량·묶음·표 열 분리) → 프롬프트 v0.1", "과제2",
    "`research/<date>/extract_error_analysis.md`", needs=["llm"], alt="프로브 오류 유형 분석")
add("D072", "D", "표 입력(S1~S3) 전처리: 헤더 행 탐지 + 셀 혼합 분리 → LLM 입력 포맷, 표 정확도 재측정", "과제2",
    "`src/extract/table_prep.py`, `tests/test_table_prep.py`, `research/<date>/table_prep.md`")
add("D073", "D", "골드 1차 라벨 지원: 50 입력 템플릿 선채움(규칙 프로브) + 라벨 지침 v1 + 일치도 점검 스크립트", "과제2",
    "`data/gold/round1/`, `data/gold/GUIDE.md`, `src/extract/gold.py`")
add("D074", "D", "골드 1차 라벨 수령 → 일치도·불일치 조정·확정 골드 v1", "과제2",
    "`data/gold/gold_v1.csv`, `research/<date>/gold_v1.md`", needs=["labeler"],
    alt="합성 골드로 조정 절차만 리허설")
add("D075", "D", "결측 채움 정책 실험: 가격·수량·등급 absent 시 시세 조회/보류 큐/기본값 → 자동화율 S1~S3 변화", "과제2",
    "`research/<date>/missing_policy.md`, `automation_table.csv`")
add("D076", "D", "매입가 역산 v0 연계: 추출 결과 → D003 등록 → v0 점수 → manual_review 비율 = 자동화율 첫 측정(합성·프로브)", "과제2",
    "`src/extract/to_product.py`, `research/<date>/automation_v0.md`")
add("D077", "D", "프롬프트 v0.2: 추론 필드(등급·포장) 근거 요구 + 보수적 absent, 환각 없음 재측정", "과제2",
    "`data/prompts/extract_v0_2.md`, `research/<date>/extract_v0_2_eval.md`", needs=["llm"],
    alt="프롬프트 문안·검증기만")
add("D078", "D", "저비용 vs 상위 모델 비용–정확도 표, 입력 유형별 라우팅 기준", "과제2",
    "`research/<date>/model_cost_table.md`", needs=["llm"], alt="비용 추정표만")
add("D079", "D", "배치 실행기 `src/extract/run.py`: 유형 라우팅(텍스트/표/사진 자리)·재시도·로그·결과 저장", "과제2",
    "`src/extract/run.py`, `tests/test_run.py`")
add("D080", "D", "과제 2 조기 착수 정리: 지표 표(골드 v0/v1)·골드 100 입력 제안 재확인·M9 남은 일", "과제2",
    "`research/<date>/task2_early_summary.md`")
add("D081", "D", "사진 추출 설계 메모(M10 선행): 샘플 규격·판정 라벨(포장 훼손·상태)·멀티모달 모델 후보·비용", "과제2",
    "`research/<date>/image_extract_design.md`")

# --- Q2-E 수집 가동 (5)
add("D082", "E", "J01 참가격 실파일 적재 → 매칭률·품질 규칙 R1~R5·manifest, 합성 CSV 결과와 대조", "과제1",
    "`research/<date>/j01_real.md`", needs=["A1"])
add("D083", "E", "J02 참가격 GW API 클라이언트 — 미승인 시 dry-run 스펙·응답 스키마 가정만", "과제1",
    "`src/collect/price_api.py`, `research/<date>/j02_client.md`", needs=["A4"], alt="dry-run 스펙")
add("D084", "E", "D017b 네이버 데이터랩 샘플 호출(8 호출 1회) — ratio 정규화 기준·앵커 자릿수·한도", "과제1",
    "`research/<date>/trend_sample_call.md`", needs=["A3"])
add("D085", "E", "수집 운영 절차: 월 1회 J01 실행 체크리스트·품질 리포트 템플릿·격리 처리 규칙", "과제1",
    "`data/collect/RUNBOOK.md`, `research/<date>/collect_runbook.md`")
add("D086", "E", "수집 현황 보고 + `price_sources.yaml` legal_notes 갱신(robots A2 수령분)", "과제1",
    "`research/<date>/collect_status.md`", needs=["A2"], alt="현황 보고만")

# --- Q2-F M8 보고서 v1 (3)
add("D087", "F", "Q2 보고서 v1 구조 + 재현 스크립트 확장(합성 축 + 실데이터 축 두 열)", "공통",
    "`research/<date>/Q2_report_check.py`")
add("D088", "F", "Q2 보고서 v1 본문·그림(규칙 vs ML, 등급 F1, 채널 분모 정의 후 Top-1, 과제 2 첫 측정)", "공통",
    "`research/<date>/Q2_report.md`, `fig1~3`")
add("D089", "F", "Q2 보고서 v1 검토 반영 + 4월 월간 정리 겸", "공통",
    "`research/<date>/monthly_2027-04.md`")

# --- 월간·분기 운영 (DAILY_RUN 6절)
add("D090", "운영", "2월 월간 정리", "공통", "`research/<date>/monthly_2027-02.md`")
add("D091", "운영", "3월 월간 정리", "공통", "`research/<date>/monthly_2027-03.md`")
add("D092", "운영", "Q3 백로그 일 단위 세분화 제안(4월 마지막 주)", "공통", "`backlog/Q3.md`")

assert len({i["id"] for i in ITEMS}) == len(ITEMS)
for it in ITEMS:
    it["unconditional"] = (not it["needs"]) or (it["alt"] is not None)

with open(OUT / "items_table.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "bundle", "project", "needs", "has_alt", "unconditional", "task"])
    for it in ITEMS:
        w.writerow([it["id"], it["bundle"], it["project"], "|".join(it["needs"]), int(it["alt"] is not None),
                    int(it["unconditional"]), it["task"]])

# ---------------------------------------------------------------- 3. 배분 표
REPORT_PLAN = {"A": 10, "B": 10, "C": 12, "D": 15, "E": 5, "F": 3, "운영": 0, "예비": 5}
draft = Counter(it["bundle"] for it in ITEMS)
uncond = Counter(it["bundle"] for it in ITEMS if it["unconditional"])
strict = Counter(it["bundle"] for it in ITEMS if not it["needs"])
total_draft = sum(draft.values())
reserve = len(WD) - total_draft
rows = []
for b in ["A", "B", "C", "D", "E", "F", "운영"]:
    rows.append([b, REPORT_PLAN[b], draft[b], strict[b], uncond[b]])
rows.append(["예비", REPORT_PLAN["예비"], reserve, "", ""])
rows.append(["합계", sum(REPORT_PLAN.values()), total_draft + reserve, sum(strict.values()), sum(uncond.values())])
with open(OUT / "allocation_table.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["bundle", "report_s9_days", "draft_days", "no_prereq_days", "runnable_without_answers_days"])
    w.writerows(rows)

# ---------------------------------------------------------------- 4. 시나리오 배정
# 순서 원칙: (1) 수령된 실데이터(A)는 다른 모든 것보다 먼저, (2) 그 외는 묶음 간 번갈아(C·B·D 앞머리를 2월에),
# (3) 월간 정리는 각 달 마지막 근무일, Q3 세분화는 4월 마지막 주, F 는 4월 셋째 주부터.
MONTH_LAST = {m: max(d for d in WD if d.month == m) for m in (2, 3, 4)}
FIXED = {"D090": MONTH_LAST[2], "D091": MONTH_LAST[3], "D089": MONTH_LAST[4]}
FIXED["D092"] = WD[WD.index(MONTH_LAST[4]) - 1]
FIXED["D088"] = WD[WD.index(MONTH_LAST[4]) - 2]
FIXED["D087"] = WD[WD.index(MONTH_LAST[4]) - 3]

INTERLEAVE = [  # 2월 첫 3주를 채우는 순서(답변 없이 가능한 것들 우선), 이후는 묶음 순환
    "D055", "D045", "D068", "D056", "D046", "D069", "D057", "D047", "D070", "D058", "D048", "D072",
]


def schedule(satisfied: set[str]) -> list[tuple[dt.date, str, str]]:
    """만족된 조건 집합으로 항목을 날짜에 배정. (date, id, mode) ; mode = full / alt / skipped."""
    pool = {it["id"]: it for it in ITEMS}
    free_days = [d for d in WD if d not in FIXED.values()]
    out = []
    ordered: list[str] = []
    # A 묶음(실데이터)은 조건 충족 시 최우선
    a_ids = [it["id"] for it in ITEMS if it["bundle"] == "A"]
    if "pilot" in satisfied:
        ordered += a_ids
    ordered += INTERLEAVE
    # 나머지는 묶음 C·B·D·E 를 순환
    rest = {b: [it["id"] for it in ITEMS if it["bundle"] == b and it["id"] not in ordered and it["id"] not in FIXED]
            for b in ("C", "B", "D", "E")}
    while any(rest.values()):
        for b in ("C", "B", "D", "E"):
            if rest[b]:
                ordered.append(rest[b].pop(0))
    if "pilot" not in satisfied:
        ordered += a_ids  # 맨 뒤 — 어차피 skipped
    di = 0
    for id_ in ordered:
        it = pool[id_]
        unmet = [n for n in it["needs"] if n not in satisfied]
        if not unmet:
            mode = "full"
        elif it["alt"]:
            mode = "alt"
        else:
            out.append((None, id_, "skipped:" + "|".join(unmet)))
            continue
        if di < len(free_days):
            out.append((free_days[di], id_, mode))
            di += 1
        else:
            out.append((None, id_, "overflow"))
    for id_, d in FIXED.items():
        out.append((d, id_, "fixed"))
    out.sort(key=lambda r: (r[0] is None, r[0] or dt.date.max, r[1]))
    return out


S0 = schedule(set())
S1 = schedule({"pilot", "A1", "A2", "A3", "A4", "D1", "spec", "hist", "llm", "samples", "labeler", "plan"})
with open(OUT / "schedule_table.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["scenario", "date", "week", "id", "bundle", "mode"])
    for name, s in (("S0_no_answers", S0), ("S1_all_answered_feb1", S1)):
        for d, id_, mode in s:
            b = next(it["bundle"] for it in ITEMS if it["id"] == id_)
            wk = f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}" if d else ""
            w.writerow([name, d.isoformat() if d else "", wk, id_, b, mode])


def summarize(name, s):
    c = Counter(m.split(":")[0] for _, m_id, m in s for m in [m])
    used = sum(1 for d, _, _ in s if d)
    idle = len(WD) - used
    return f"{name}: 배정 {used}/{len(WD)}일 (full {c['full']} · alt {c['alt']} · fixed {c['fixed']}), " \
           f"미배정 항목 skipped {c['skipped']} · overflow {c['overflow']}, 빈 근무일 {idle}"


# ---------------------------------------------------------------- 5. 그림
C1, C2, C3 = "#257de0", "#f47230", "#00b894"  # dataviz 기본 팔레트 슬롯 1·2·3 (light, 검증 완료)
bundles = ["A", "B", "C", "D", "E", "F", "운영", "예비"]
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
x = range(len(bundles))
rep = [REPORT_PLAN[b] for b in bundles]
dr = [draft[b] if b != "예비" else reserve for b in bundles]
un = [uncond[b] if b != "예비" else reserve for b in bundles]
wdt = 0.27
ax.bar([i - wdt for i in x], rep, wdt, color=C1, label="보고서 §9 제안(60일)")
ax.bar(x, dr, wdt, color=C2, label=f"초안({len(WD)}일)")
ax.bar([i + wdt for i in x], un, wdt, color=C3, label="답변 없이 실행 가능")
for i, v in enumerate(dr):
    ax.text(i, v + 0.3, str(v), ha="center", va="bottom", fontsize=8, color="#191919")
ax.set_xticks(list(x), bundles)
ax.set_ylabel("근무일")
ax.set_title("Q2 묶음별 일수 — 제안 vs 초안 vs 무답변 시 실행 가능", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig1_allocation.png")
plt.close(fig)

# 주별 배정(S0 vs S1) — 주 × 묶음 누적 막대, 두 패널
BCOL = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600", "E": "#ee7fac", "F": "#008a17", "운영": "#6a4ce2"}
fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), dpi=150, sharex=True)
weeks = list(by_week.keys())
for ax, (name, s) in zip(axes, (("S0 답변 0", S0), ("S1 전부 2/1 충족", S1))):
    bottom = [0] * len(weeks)
    for b in ["A", "B", "C", "D", "E", "F", "운영"]:
        vals = []
        for wk in weeks:
            vals.append(sum(1 for d, id_, m in s if d and f"{d.isocalendar()[0]}-W{d.isocalendar()[1]:02d}" == wk
                            and next(it["bundle"] for it in ITEMS if it["id"] == id_) == b))
        ax.bar(weeks, vals, bottom=bottom, color=BCOL[b], width=0.7, label=b, edgecolor="white", linewidth=1)
        bottom = [x1 + y1 for x1, y1 in zip(bottom, vals)]
    cap = [len(by_week[wk]) for wk in weeks]
    ax.plot(weeks, cap, color="#666666", linewidth=1.2, linestyle="--", label="근무일")
    ax.set_title(name, fontsize=9, loc="left")
    ax.set_ylabel("일")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.set_axisbelow(True)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=8, frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 0.0))
axes[1].tick_params(axis="x", labelrotation=45, labelsize=7)
fig.suptitle("주별 배정 — 점선은 그 주 근무일 수", fontsize=10)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "fig2_schedule.png")
plt.close(fig)

# ---------------------------------------------------------------- 6. backlog/Q2.md 생성
BUNDLE_TITLE = {
    "A": "Q2-A 실데이터 온보딩 (수령 즉시 최우선 — 파일럿 데이터 Q1 전제)",
    "B": "Q2-B M7 유사상품 검색 프로토타입",
    "C": "Q2-C 과제 1 심화 (경쟁위험·LightGBM·판매자 효과·DEFAULT_SPEC·D034c)",
    "D": "Q2-D 과제 2 조기 착수 (M9 당김)",
    "E": "Q2-E 수집 가동",
    "F": "Q2-F M8 비교 보고서 v1 (4월 넷째 주)",
    "운영": "월간·분기 운영 (DAILY_RUN 6절)",
}
NEED_TXT = {
    "pilot": "파일럿 실데이터 수령(Q1)", "A1": "Q-A A1 참가격 CSV", "A2": "Q-A A2 robots.txt", "A3": "Q-A A3 API HUB",
    "A4": "Q-A A4 GW API", "D1": "Q-D D1 철회 정의", "spec": "12-14 질문 1 DEFAULT_SPEC 승인",
    "hist": "12-22 질문 3 2년치 설계", "llm": "LLM API 키·허용 호스트·모델(Q3)", "samples": "12-15 질문 4 실 입력 샘플",
    "labeler": "12-17 질문 11 라벨 작업자", "plan": "12-21 질문 1 재편안 승인",
}
lines = []
lines.append("# Q2 백로그 (2027.02 ~ 2027.04) — **초안 v0.1 (D033, 2026-12-24) · 연구책임자 승인 전**")
lines.append("")
lines.append("형식: `- [status] ID | 작업 | 과제 | 산출물` — status는 todo / doing / done / blocked. "
             "`선행:` 이 적힌 항목은 그 조건이 채워질 때만 `[todo]` 로 취급하고, `(대안: …)` 이 있으면 조건 없이 대안 범위로 수행한다.")
lines.append("")
lines.append(f"근무일: 2월 {by_month[2]} · 3월 {by_month[3]} · 4월 {by_month[4]} = **{len(WD)}일** "
             f"(공휴일 {', '.join(f'{h:%m-%d} {n}' for h, n in HOLIDAYS.items())}). "
             f"항목 {total_draft} + 예비 {reserve}. 묶음 배분은 `research/2026-12-21/Q1_report.md` §9 제안(A 10/B 10/C 12/D 15/E 5/F 3 + 예비 5)을 따르되 "
             "월간 정리 2·Q3 세분화 1 을 더했다. 로드맵 원안(M5~M8)과의 대응: M5·M6 은 Q1 에 합성 기준 완료 → C 에서 심화, M7 → B, M8 → F. "
             "실데이터가 끝내 오지 않으면 A 10일은 예비로 돌아가 B·D 의 `(대안)` 항목을 본 범위로 올린다. "
             "생성: `research/2026-12-24/q2_backlog_plan.py`.")
lines.append("")
lines.append("순서 원칙: (1) 실데이터가 오면 A 를 모든 것보다 먼저, (2) 그 전엔 C·B·D 앞머리를 번갈아(2월), (3) E 는 사람 작업 도착 즉시, "
             "(4) F 는 4월 넷째 주, 월간 정리는 각 달 마지막 근무일. 하루 1~2시간 분량 1항목.")
lines.append("")
for b in ["A", "B", "C", "D", "E", "F", "운영"]:
    its = [it for it in ITEMS if it["bundle"] == b]
    lines.append(f"## {BUNDLE_TITLE[b]} — {len(its)}일")
    lines.append("")
    for it in its:
        pre = ""
        if it["needs"]:
            pre = " — 선행: " + ", ".join(NEED_TXT[n] for n in it["needs"])
        if it["alt"]:
            pre += f" (대안: {it['alt']})"
        status = "todo"
        lines.append(f"- [{status}] {it['id']} | {it['task']}{pre} | {it['project']} | {it['outputs']}")
    lines.append("")
lines.append("## 예비 / 이월")
lines.append("")
lines.append(f"- 예비 {reserve}일: 검토 반영·재실행·실데이터 수령 시 A 초과분. Q1 이월 가능 항목: D026(12월 월간 정리, 12-31), D032 최종판 v1.0(1월 말), D017b·D018b(blocked — A3·A2).")
lines.append("")
lines.append("## 보류 / 질문 (연구책임자 답변 필요)")
lines.append("")
lines.append("- Q1. 파일럿 실제 거래 데이터 수령 시점·형태 (A 묶음 10일의 착수 조건, 미수령 시 A → 예비)")
lines.append("- Q2. 이 초안의 묶음·배분 승인 (12-21 질문 1 재편안 A~F) — 승인 시 D033 done, 12-28 주에 확정판")
lines.append("- Q3. LLM API 키·허용 호스트·모델 선호 (D 묶음 중 llm 선행 5일: D070·D071·D077·D078 + D068 본 범위)")
lines.append("")
(ROOT / "backlog" / "Q2.md").write_text("\n".join(lines), encoding="utf-8")

# ---------------------------------------------------------------- 7. 콘솔 요약
print("== 근무일 ==")
print(f"2월 {by_month[2]} / 3월 {by_month[3]} / 4월 {by_month[4]} = {len(WD)}일 ; 공휴일 {[f'{h:%m-%d}' for h in HOLIDAYS]}")
print("주별:", ", ".join(f"{wk} {len(d)}" for wk, d in by_week.items()))
print("== 항목 ==")
print(f"항목 {total_draft} + 예비 {reserve} = {len(WD)}")
print("묶음별 (보고서 §9 / 초안 / 선행 없음 / 답변 없이 가능):")
for r in rows:
    print("  ", r)
needs_c = Counter(n for it in ITEMS for n in it["needs"])
print("선행 조건별 항목 수:", dict(needs_c))
print("== 시나리오 ==")
print(summarize("S0 답변 0        ", S0))
print(summarize("S1 전부 2/1 충족 ", S1))
for name, s in (("S0", S0), ("S1", S1)):
    print(f"  {name} 2월 배정:", " ".join(id_ for d, id_, m in s if d and d.month == 2))
print("backlog/Q2.md 줄 수:", len(lines))
