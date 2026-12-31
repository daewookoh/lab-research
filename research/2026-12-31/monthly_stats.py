"""12월 월간 정리(D026)용 저장소 통계 — Git 이력·코드·테스트·백로그·검토 파일을 집계한다.

실행: python research/2026-12-31/monthly_stats.py > research/2026-12-31/monthly_stats.txt
(저장소 루트에서 실행. 외부 네트워크 없음. 데이터 통계는 합성 v2 요약 파일 기준.)
"""
from __future__ import annotations

import gzip
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MONTH = "2026-12"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def section(title: str) -> None:
    print(f"\n== {title} ==")


# ---------------------------------------------------------------- 1. 커밋 이력
section("1. 12월 커밋 이력 (main)")
log = git("log", "--date=short", "--format=%h|%ad|%an|%s",
          f"--since={MONTH}-01T00:00:00+09:00", f"--until={MONTH}-31T23:59:59+09:00")
rows = [l.split("|", 3) for l in log.strip().splitlines() if l]
by_date: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
for h, d, a, s in rows:
    by_date[d].append((h, a, s))
work_commits = [(h, d, s) for h, d, a, s in rows if re.match(r"D0\d\d[abc]?: ", s) and "연구노트" not in s]
note_commits = [(h, d, s) for h, d, a, s in rows if "연구노트" in s]
pi_commits = [(h, d, a, s) for h, d, a, s in rows if not re.match(r"D0\d\d", s)]
print(f"총 커밋 {len(rows)}건 / 작업 커밋 {len(work_commits)} / 노트·검토 커밋 {len(note_commits)} / 그 외(연구책임자 등) {len(pi_commits)}")
print(f"실행된 근무일(커밋 있는 날): {len(by_date)}일 — {', '.join(sorted(by_date))}")
print("연구책임자 커밋:")
for h, d, a, s in pi_commits:
    print(f"  {d} {h} {s}")

# 근무일 중 실행되지 않은 날
import datetime as dt
workdays = [dt.date(2026, 12, d) for d in range(1, 32) if dt.date(2026, 12, d).weekday() < 5 and d != 25]
ran = {dt.date.fromisoformat(d) for d in by_date}
missed = [d for d in workdays if d not in ran and d != dt.date(2026, 12, 31)]
print(f"12월 근무일 {len(workdays)}일(12-25 성탄절 제외), 자동 실행 기록 없는 날 {len(missed)}일: {', '.join(d.isoformat() for d in missed)}")

# ---------------------------------------------------------------- 2. 코드·테스트 규모
section("2. 코드·문서 규모 (현재 main)")
def count(glob_dir: str, pattern: str) -> tuple[int, int]:
    files = sorted((ROOT / glob_dir).rglob(pattern))
    files = [f for f in files if "__pycache__" not in f.parts]
    lines = sum(len(f.read_text(encoding="utf-8", errors="replace").splitlines()) for f in files)
    return len(files), lines

for d, pat, label in [("src", "*.py", "src/*.py"), ("tests", "*.py", "tests/*.py"),
                      ("research", "*.py", "research/**/*.py"), ("research", "*.md", "research/**/*.md"),
                      ("notes", "*.md", "notes/*.md"), ("review", "*.md", "review/*.md"),
                      ("data/schema", "*.json", "data/schema/*.json"), ("data", "*.yaml", "data/**/*.yaml")]:
    n, ln = count(d, pat)
    print(f"  {label:<24} {n:>3} 파일 {ln:>6} 줄")

tests_per_file = Counter()
for f in sorted((ROOT / "tests").glob("test_*.py")):
    tests_per_file[f.name] = len(re.findall(r"^\s*def test_", f.read_text(encoding="utf-8"), re.M))
print(f"  테스트 함수 {sum(tests_per_file.values())}개 / {len(tests_per_file)}파일: "
      + ", ".join(f"{k.removeprefix('test_').removesuffix('.py')} {v}" for k, v in tests_per_file.items()))
figs = [p for p in (ROOT / "research").rglob("*.png")]
print(f"  그림(png) {len(figs)}장")

# ---------------------------------------------------------------- 3. 백로그 상태
section("3. 백로그 상태 (backlog/Q1.md + Q2.md)")
for name in ("Q1", "Q2"):
    bl = (ROOT / f"backlog/{name}.md").read_text(encoding="utf-8")
    items = re.findall(r"^- \[(\w+)\] (D0\d\d[abc]?) \| (.+?) \| (과제\d|공통) \|", bl, re.M)
    print(f" [{name}]")
    status = Counter(s for s, *_ in items)
    print(f"  항목 {len(items)}건: " + ", ".join(f"{k} {v}" for k, v in sorted(status.items())))
    month_hdr = {}
    for m in re.finditer(r"^## (\S+ \d+월|\d{4}년 \d+월|\d{4}년 \d+월[^\n]*)[^\n]*\n(.*?)(?=^## |\Z)", bl, re.M | re.S):
        sec_items = re.findall(r"^- \[(\w+)\] (D0\d\d[abc]?)", m.group(2), re.M)
        c = Counter(s for s, _ in sec_items)
        print(f"  {m.group(1)}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    by_task = Counter((t, s) for s, _, _, t in items)
    print("  과제별: " + ", ".join(f"{t} {s} {n}" for (t, s), n in sorted(by_task.items())))
    print("  blocked/todo: " + ", ".join(f"{i}[{s}]" for s, i, *_ in items if s in ("blocked","todo")))
    print("  done 목록: " + ", ".join(i for s, i, *_ in items if s == "done"))

# ---------------------------------------------------------------- 4. 주간 검토·미답 질문
section("4. 주간 검토 파일 — 서명·답변 상태")
total_q = total_ans = 0
for f in sorted((ROOT / "review").glob("2026-W*.md")):
    if f.name < "2026-W49.md":
        continue
    t = f.read_text(encoding="utf-8")
    signed = bool(re.search(r"- \[(x|X|확인)\] 위 노트를 검토함", t))
    qs = re.findall(r"^\d+\. .*?\n\s+답변:(.*)$", t, re.M)
    answered = [a for a in qs if a.strip()]
    carried = len(re.findall(r"^\d+\. \(이월\)", t, re.M))
    total_q += len(qs) - carried
    total_ans += len(answered)
    comment_block = re.search(r"## 코멘트 / 방향 지시\n\n(.*?)\n\n## ", t, re.S)
    has_comment = bool(comment_block and comment_block.group(1).strip() not in ("", "(없으면 비워 둔다. 다음 주 실행에 반영된다.)"))
    print(f"  {f.name}: 서명 {'완료' if signed else '대기'} / 질문 {len(qs)}건(이월 묶음 {carried} 제외 신규 {len(qs)-carried}) / 답변 {len(answered)}건 / 코멘트 {'있음' if has_comment else '없음'}")
print(f"  합계: 신규 질문 {total_q}건, 답변 {total_ans}건")

# ---------------------------------------------------------------- 5. 합성 데이터·기준값
section("5. 합성 데이터 자산")
meta = json.loads(gzip.open(ROOT / "data/synth/v2_meta.json.gz", "rt", encoding="utf-8").read())
for k in ("version", "seed", "reference_date"):
    if k in meta:
        print(f"  v2 {k}: {meta[k]}")
print("  v2 건수: " + ", ".join(f"{k} {v:,}" for k, v in meta.get("n", {}).items()))
for name in ("v2_1", "v2_1b"):
    mp = ROOT / "data/synth" / f"{name}_meta.json.gz"
    if mp.exists():
        m2 = json.loads(gzip.open(mp, "rt", encoding="utf-8").read())
        print(f"  {name} seed {m2.get('seed')} 건수: " + ", ".join(f"{k} {v:,}" for k, v in m2.get("n", {}).items()))
for p in sorted((ROOT / "data/synth").glob("*.parquet")):
    print(f"  parquet {p.name} {p.stat().st_size/1024:.0f}KB")
for name in ("v1", "v2", "v2_1", "v2_1b"):
    d = ROOT / "data/synth" / name
    if d.exists():
        sizes = {p.name: p.stat().st_size for p in d.iterdir()}
        print(f"  {name}: " + ", ".join(f"{k} {v/1024:.0f}KB" for k, v in sorted(sizes.items())))
