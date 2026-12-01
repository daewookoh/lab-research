"""수집 결과 검증 + 데이터 품질 체크 (D020).

스키마 검증(src.schema.market_price, 레코드 한 건의 형식)과 적재(src.collect.pipeline.Store, 중복·충돌) 사이에 들어가는
"묶음(batch) 단위" 품질 게이트. 규칙은 data/collect/quality_rules.yaml 에서 읽는다.

검사 항목 (백로그 D020)
  R1 소스별 price_ratio 경고 범위 — D005 기본 규칙(0.1~1.5, 신품 1.0 초과)을 플랫폼별로 덮어쓴다. 참가격은 1.0 초과가 정상.
  R2 조사일 간 중앙값 급변 — 같은 상품·플랫폼·상태의 연속 관측에서 |이번/직전 − 1| > 30% 면 warn. 직전은 묶음 안 앞 조사일 또는 저장소 마지막 관측.
  R3 item 별 매칭 행 수 급감 — 직전 실행(manifest 의 per_item)과 비교, 절반 이하 warn, 0 이면 block.
  R4 월간 파일이 전월 것인지 — 조사일 최대값의 달 < 기대 달이면 block, 조사일이 전부 이미 저장소에 있으면 block.
  R5 묶음 기본 — 레코드 0 block, 표본 부족 비율·미매칭 비율 warn.
  R6 내용 해시 대상 필드 — pipeline.content_hash 의 제외 목록을 규칙 파일과 대조(코드와 설정이 어긋나면 block).

결과는 Finding(level: warn|block, rule, message, key) 목록과 요약 dict. block 이 하나라도 있으면 적재하지 않는 것이 기본(--force 로 무시 가능).

사용법:
    python -m src.collect.validate --csv data/collect/inbox/price_go_kr_2026-11.csv --today 2026-12-01 [--store data/collect/store] [--expect-month 2026-11]
    python -m src.collect.validate --records out.jsonl --products data/synth/v2/products.jsonl.gz --today 2026-12-01   # 레코드 JSONL 직접 검사
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from pathlib import Path

import yaml

from src.collect import pipeline as P
from src.schema import market_price as MP

REPO_ROOT = Path(__file__).resolve().parents[2]
RULES_PATH = REPO_ROOT / "data" / "collect" / "quality_rules.yaml"


@dataclass
class Finding:
    level: str      # warn | block
    rule: str       # R1~R6
    message: str
    key: str = ""   # 어느 레코드·item 에 대한 것인지(product_id/observed_at, item_id 등)


def load_rules(path: Path = RULES_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ym(d: str | date) -> str:
    return (d if isinstance(d, str) else d.isoformat())[:7]


def previous_month(d: date) -> str:
    first = d.replace(day=1)
    return _ym(first - timedelta(days=1))


# ----- R1 소스별 ratio -------------------------------------------------------------------
def ratio_bounds(rules: dict, platform: str | None) -> dict:
    rb = rules["ratio_bounds"]
    return rb.get(platform or "", rb["default"])


def check_ratio(records: list[dict], products: dict[str, dict] | None, rules: dict) -> list[Finding]:
    """R1. products 가 없으면 건너뛴다. D005 경고 대신 플랫폼별 범위로 판정한다."""
    out: list[Finding] = []
    if products is None:
        return out
    for r in records:
        pr = products.get(r["product_id"])
        if pr is None:
            continue
        ratio = MP.price_ratio(r, pr)
        if ratio is None:
            continue
        b = ratio_bounds(rules, r["source"].get("platform"))
        key = f"{r['product_id']}/{r['observed_at']}"
        plat = r["source"].get("platform")
        if ratio > b["high"]:
            out.append(Finding("warn", "R1", f"{plat}: 환산 중앙값이 정상가의 {ratio:.2f}배 > 상한 {b['high']} → 정상가·매칭 확인", key))
        elif ratio < b["low"]:
            out.append(Finding("warn", "R1", f"{plat}: 환산 중앙값이 정상가의 {ratio:.2f}배 < 하한 {b['low']} → 단위 착오 의심", key))
        elif b.get("new_above_list") and r["condition"] == "new" and ratio > 1.0:
            out.append(Finding("warn", "R1", f"{plat}: 신품 시세가 정상가 초과 ({ratio:.2f}배)", key))
    return out


# ----- R2 조사일 간 중앙값 급변 -----------------------------------------------------------
def _series_key(r: dict) -> tuple:
    return (r["product_id"], r["source"].get("platform"), r["condition"])


def last_observations(store: P.Store | None, table: str = "market_price") -> dict[tuple, tuple[str, int]]:
    """저장소에서 (product, platform, condition) → (마지막 observed_at, 그때 median). 없으면 빈 dict."""
    out: dict[tuple, tuple[str, int]] = {}
    if store is None:
        return out
    tdir = store.root / table
    if not tdir.exists():
        return out
    for p in sorted(tdir.glob("*/*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("price_median_krw") is None:
                    continue
                k = _series_key(r)
                if k not in out or r["observed_at"] > out[k][0]:
                    out[k] = (r["observed_at"], r["price_median_krw"])
    return out


def check_median_jump(records: list[dict], rules: dict, prev: dict[tuple, tuple[str, int]] | None = None) -> list[Finding]:
    """R2. 묶음 안에서 조사일 순으로 보고, 첫 관측은 저장소의 마지막 관측(prev)과 비교한다."""
    cfg = rules["median_jump"]
    warn_r, block_r, max_gap = float(cfg["warn_ratio"]), cfg.get("block_ratio"), int(cfg.get("max_gap_days", 90))
    out: list[Finding] = []
    series: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("price_median_krw") is not None:
            series[_series_key(r)].append(r)
    for k, rs in series.items():
        rs.sort(key=lambda r: r["observed_at"])
        last = (prev or {}).get(k)
        for r in rs:
            if last is not None:
                d0, m0 = last
                gap = (date.fromisoformat(r["observed_at"]) - date.fromisoformat(d0)).days
                if 0 < gap <= max_gap and m0 > 0:
                    ratio = r["price_median_krw"] / m0
                    dev = abs(ratio - 1.0)
                    key = f"{k[0]}/{r['observed_at']}"
                    msg = f"{k[1]}: 중앙값 {m0:,} ({d0}) → {r['price_median_krw']:,} ({r['observed_at']}) = {ratio:.2f}배"
                    if block_r is not None and dev > float(block_r):
                        out.append(Finding("block", "R2", msg + f" (|Δ| > {block_r})", key))
                    elif dev > warn_r:
                        out.append(Finding("warn", "R2", msg + f" (|Δ| > {warn_r})", key))
            last = (r["observed_at"], r["price_median_krw"])
    return out


# ----- R3 item 별 매칭 행 수 급감 ----------------------------------------------------------
def previous_per_item(store: P.Store | None, job_id: str) -> dict[str, int] | None:
    """같은 job 의 직전 manifest 에 기록된 per_item(없으면 None). D019 는 per_item 을 manifest 에 넣지 않았다 → run() 에서 extra 로 추가."""
    if store is None:
        return None
    for m in reversed(store.manifest()):
        if m.get("job_id") == job_id and isinstance(m.get("per_item"), dict):
            return {k: int(v) for k, v in m["per_item"].items()}
    return None


def check_item_counts(per_item: dict[str, int], prev: dict[str, int] | None, rules: dict) -> list[Finding]:
    """R3. prev 가 없으면(첫 실행) 건너뛴다."""
    cfg = rules["item_count_drop"]
    out: list[Finding] = []
    if not prev:
        return out
    for item, n0 in sorted(prev.items()):
        n1 = int(per_item.get(item, 0))
        if n1 == 0 and n0 > 0:
            lvl = "block" if cfg.get("block_if_zero", True) else "warn"
            out.append(Finding(lvl, "R3", f"{item}: 직전 {n0}행 → 이번 0행 (상품명 표기 변경·품목 제외 의심)", item))
        elif n0 >= int(cfg.get("min_prev_rows", 10)) and n1 < n0 * float(cfg["warn_ratio"]):
            out.append(Finding("warn", "R3", f"{item}: 직전 {n0}행 → 이번 {n1}행 ({n1 / n0:.2f}배 < {cfg['warn_ratio']})", item))
    new_items = sorted(set(per_item) - set(prev))
    if new_items:
        out.append(Finding("warn", "R3", f"직전 실행에 없던 item 이 매칭됨: {new_items} (매칭표 변경 확인)", ",".join(new_items)))
    return out


# ----- R4 월간 파일 판정 -------------------------------------------------------------------
def file_month(records: list[dict]) -> str | None:
    dates = [r["observed_at"] for r in records]
    return _ym(max(dates)) if dates else None


def check_file_month(records: list[dict], today: date, rules: dict, expect_month: str | None = None,
                     stored_dates: set[str] | None = None) -> list[Finding]:
    """R4. expect_month 가 없으면 규칙(previous_month | same_month)으로 정한다."""
    cfg = rules["file_month"]
    out: list[Finding] = []
    fm = file_month(records)
    if fm is None:
        return out
    exp = expect_month or (previous_month(today) if cfg.get("expect", "previous_month") == "previous_month" else _ym(today))
    if fm < exp:
        out.append(Finding(cfg.get("older_than_expected", "block"), "R4", f"파일 달 {fm} < 기대 달 {exp} → 포털 갱신 전(전월 파일) 으로 판정", fm))
    elif fm > _ym(today):
        out.append(Finding(cfg.get("future_dates", "block"), "R4", f"파일 달 {fm} > 기준일 {today} 의 달", fm))
    if stored_dates:
        batch_dates = {r["observed_at"] for r in records}
        if batch_dates and batch_dates <= stored_dates:
            out.append(Finding(cfg.get("all_dates_already_stored", "block"), "R4",
                               f"조사일 {sorted(batch_dates)} 이 전부 저장소에 이미 있음 → 같은 파일 재적재", ",".join(sorted(batch_dates))))
    return out


def stored_dates_for(store: P.Store | None, platform: str, table: str = "market_price") -> set[str]:
    out: set[str] = set()
    if store is None:
        return out
    pdir = store.root / table / platform
    if not pdir.exists():
        return out
    for p in sorted(pdir.glob("*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    out.add(json.loads(line)["observed_at"])
    return out


# ----- R5 묶음 기본 ------------------------------------------------------------------------
def check_batch(records: list[dict], rules: dict, n_rows: int | None = None, n_matched: int | None = None) -> list[Finding]:
    cfg = rules["batch"]
    out: list[Finding] = []
    if len(records) < int(cfg.get("min_records", 1)):
        out.append(Finding("block", "R5", f"레코드 {len(records)}건 < 최소 {cfg.get('min_records', 1)} (매칭 전멸)", ""))
        return out
    low = sum(1 for r in records if r["n_listings"] < int(cfg.get("min_listings_warn", 3)))
    share = low / len(records)
    if share > float(cfg.get("low_listings_share_warn", 0.3)):
        out.append(Finding("warn", "R5", f"표본 {cfg.get('min_listings_warn', 3)} 미만 레코드 {low}/{len(records)} = {share:.0%} > {cfg.get('low_listings_share_warn', 0.3):.0%}", ""))
    if n_rows and n_matched is not None:
        um = 1 - n_matched / n_rows
        if um > float(cfg.get("unmatched_share_warn", 0.99)):
            out.append(Finding("warn", "R5", f"미매칭 행 비율 {um:.1%} > {cfg.get('unmatched_share_warn', 0.99):.0%} (매칭표가 파일 표기와 안 맞을 수 있음)", ""))
    return out


# ----- R6 내용 해시 대상 -----------------------------------------------------------------------
def check_hash_fields(rules: dict) -> list[Finding]:
    """pipeline.content_hash 의 기본 제외 목록이 규칙 파일과 같은지. 다르면 block(설정과 코드가 어긋난 채 적재하면 dup/conflict 판정이 바뀐다)."""
    out: list[Finding] = []
    want = rules.get("content_hash_ignore", {})
    for table, fields in want.items():
        have = set(P.hash_ignore_fields(table))
        if have != set(fields):
            out.append(Finding("block", "R6", f"{table}: content_hash 제외 필드 코드 {sorted(have)} ≠ 규칙 {sorted(fields)}", table))
    return out


# ----- 전체 ---------------------------------------------------------------------------------
def validate_batch(records: list[dict], products: dict[str, dict] | None, today: date, rules: dict | None = None,
                   store: P.Store | None = None, job_id: str | None = None, per_item: dict[str, int] | None = None,
                   n_rows: int | None = None, n_matched: int | None = None, expect_month: str | None = None,
                   check_month: bool = True) -> dict:
    """모든 규칙을 돌리고 {findings, n_warn, n_block, ok, by_rule} 를 돌려준다. ok = block 없음."""
    rules = rules or load_rules()
    f: list[Finding] = []
    f += check_hash_fields(rules)
    f += check_batch(records, rules, n_rows=n_rows, n_matched=n_matched)
    f += check_ratio(records, products, rules)
    f += check_median_jump(records, rules, prev=last_observations(store))
    if per_item is not None and job_id:
        f += check_item_counts(per_item, previous_per_item(store, job_id), rules)
    if check_month and records:
        platform = records[0]["source"].get("platform") or ""
        f += check_file_month(records, today, rules, expect_month=expect_month, stored_dates=stored_dates_for(store, platform))
    by_rule = Counter(f"{x.rule}/{x.level}" for x in f)
    return {
        "findings": f, "n_warn": sum(1 for x in f if x.level == "warn"), "n_block": sum(1 for x in f if x.level == "block"),
        "ok": not any(x.level == "block" for x in f), "by_rule": dict(sorted(by_rule.items())),
    }


def format_report(res: dict, limit: int = 30) -> str:
    lines = [f"품질 검사: {'통과' if res['ok'] else '차단'} — warn {res['n_warn']} / block {res['n_block']} ; 규칙별 {res['by_rule']}"]
    for x in res["findings"][:limit]:
        lines.append(f"  [{x.level}] {x.rule} {x.key}: {x.message}" if x.key else f"  [{x.level}] {x.rule}: {x.message}")
    if len(res["findings"]) > limit:
        lines.append(f"  … 외 {len(res['findings']) - limit}건")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="수집 결과 품질 검사 (D020)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--csv", type=Path, help="참가격 CSV → price.py 로 레코드를 만든 뒤 검사")
    g.add_argument("--records", type=Path, help="market_price 레코드 JSONL 을 직접 검사")
    ap.add_argument("--products", type=Path, default=None)
    ap.add_argument("--today", type=str, default=None)
    ap.add_argument("--store", type=Path, default=None, help="직전 관측·manifest 비교용 store root (읽기만)")
    ap.add_argument("--expect-month", type=str, default=None, help="YYYY-MM. 기본 실행일의 전달")
    ap.add_argument("--rules", type=Path, default=RULES_PATH)
    ap.add_argument("--json", type=Path, default=None, help="결과를 JSON 으로 저장")
    a = ap.parse_args(argv)

    today = date.fromisoformat(a.today) if a.today else date.today()
    products = MP.load_products(a.products) if a.products else MP.load_products()
    rules = load_rules(a.rules)
    store = P.Store(a.store, P.load_config()["dedup_keys"]) if a.store else None
    if a.csv:
        from src.collect import price as PR
        # store 는 읽기 전용 비교에만 쓴다(적재는 price.py 의 몫) — run 에 store 를 주지 않고 품질 검사만 store 를 본다
        s = PR.run(a.csv, PR.load_items(), products, today, store=None, quality_rules=rules, expect_month=a.expect_month)
        res = validate_batch(s["records"], products, today, rules, store=store, job_id=PR.JOB_ID, per_item=s["per_item"],
                             n_rows=s["n_rows"], n_matched=s["n_matched"], expect_month=a.expect_month)
        s["quality"] = None
        print(PR.format_summary(s))
    else:
        from src.schema.product import read_jsonl
        recs = read_jsonl(a.records)
        res = validate_batch(recs, products, today, rules, store=store, expect_month=a.expect_month)
    print(format_report(res))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({**{k: v for k, v in res.items() if k != "findings"}, "findings": [asdict(x) for x in res["findings"]]}, f, ensure_ascii=False, indent=1)
    return 0 if res["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
