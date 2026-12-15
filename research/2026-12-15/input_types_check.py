"""D029 점검 스크립트 (2026-12-15) — 입력 유형 체계 × 합성 샘플 × 규칙 추출 하한선.

실행: python research/2026-12-15/input_types_check.py > research/2026-12-15/input_types_check.txt
전부 합성 v2 상품(seed 20261118)에서 역렌더링한 샘플. 실제 소상공인 입력 아님.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.extract import samples as X  # noqa: E402
from src.schema import categories as C  # noqa: E402

OUT = Path(__file__).resolve().parent
plt.rcParams["font.family"] = ["Noto Sans CJK KR", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

N = 420          # 7 유형 × 3 잡음 × 20
SEED = 20261215

leaves = {l.code: l for l in C.load()}
prods = X.load_v2_products()
print(f"합성 v2 상품 {len(prods)}건 · 소분류 {len(leaves)} · 샘플 {N} (유형 7 × 잡음 3 × 20) · seed {SEED}")
r = X.SampleRenderer(prods, leaves, seed=SEED)
samples = r.generate(N)
paths = X.write_samples(samples, OUT / "samples")
n_items = sum(s.meta["n_items"] for s in samples)
print(f"품목 단위 정답 {n_items}건 (텍스트 {sum(s.meta['n_items'] for s in samples if s.text is not None)} / 표 {sum(s.meta['n_items'] for s in samples if s.rows is not None)})")
print(f"파일: {paths['text'].relative_to(ROOT)}, {paths['sheet_gold'].relative_to(ROOT)}, {paths['sheets'].relative_to(ROOT)}/ ({len(list(paths['sheets'].glob('*.csv')))} csv)")

# ---------------------------------------------------------------- §0 유형 체계
print("\n§0 입력 유형 체계 (렌더링 O = 오늘 합성 샘플 있음)")
for k, v in X.INPUT_TYPES.items():
    print(f"  {k} [{v['modality']:5s}] {'O' if v['render'] else '-'} {v['name']}: {v['desc']}")

# ---------------------------------------------------------------- §1 필드 표기 상태
print("\n§1 필드별 표기 상태 — 유형별 explicit / vague / implicit / absent / na 비율 (품목 단위)")
pt = X.presence_table(samples)
rows = []
for t in X.RENDERED_TYPES:
    for f in X.GOLD_FIELDS:
        c = pt[(t, f)]
        n = sum(c.values())
        rows.append({"input_type": t, "field": f, "n": n, **{p: c[p] / n for p in X.PRESENCE}})
pres_df = pd.DataFrame(rows)
pres_df.to_csv(OUT / "presence_table.csv", index=False, float_format="%.3f")
piv = pres_df.pivot(index="field", columns="input_type", values="explicit").loc[X.GOLD_FIELDS, X.RENDERED_TYPES]
print("  explicit 비율:")
print(piv.round(2).to_string())
piv_na = pres_df.pivot(index="field", columns="input_type", values="na").loc[X.GOLD_FIELDS, X.RENDERED_TYPES]
print("  정답 null(na) 비율(유형 무관, 합성 분포):", {f: round(float(piv_na.loc[f].mean()), 2) for f in X.GOLD_FIELDS if piv_na.loc[f].mean() > 0})
# 정답이 있는 것 중 명시 비율 = explicit / (1 − na)
cond = pres_df.assign(explicit_given=lambda d: d.explicit / (1 - d.na).clip(lower=1e-9))
piv_g = cond.pivot(index="field", columns="input_type", values="explicit_given").loc[X.GOLD_FIELDS, X.RENDERED_TYPES]
print("  정답이 있을 때 explicit 비율:")
print(piv_g.round(2).to_string())
imp = pres_df[pres_df.field == "condition_grade"].set_index("input_type")["implicit"]
print("  condition_grade implicit(묘사로만) 비율:", imp.round(2).to_dict(), "— explicit 0 (등급 문자는 입력에 절대 안 나타남)")
vag = pres_df[pres_df.field.isin(["expiry_date", "list_price_krw", "unit_count"])].pivot(index="field", columns="input_type", values="vague")
print("  vague(언급은 있으나 값 복원 불가) 비율:")
print(vag.round(2).to_string())
print("  추론 필드(입력에 절대 없음, 정답은 있음):", X.INFERRED_FIELDS, "→ category_code 는 소분류 30 중 하나로 분류, brand_tier 는 외부 지식, list_price_basis 는 표현('정가'/'팔던거')에서 추정")

# ---------------------------------------------------------------- §2 규칙 추출 하한선
print("\n§2 규칙(정규식) 추출 하한선 — explicit 로 적힌 필드의 복원율(hit) 과 오추출(false, 정답과 다른 값을 뽑음)")
prb = pd.DataFrame([row for s in samples for row in X.probe_sample(s)])
prb.to_csv(OUT / "regex_probe_rows.csv", index=False)
fields = ["quantity_on_hand", "unit_count", "net_content", "list_price_krw"]
rec = []
for t in X.RENDERED_TYPES:
    for nz in (0, 1, 2):
        d = prb[(prb.input_type == t) & (prb.noise == nz)]
        row = {"input_type": t, "noise": nz, "n": len(d)}
        for f in fields:
            e = d[d[f"{f}_pres"] == "explicit"]
            row[f"{f}_recall"] = e[f"{f}_hit"].mean() if len(e) else np.nan
            row[f"{f}_false"] = d[f"{f}_false"].mean()
        e = d[d["expiry_date_pres"] == "explicit"]
        row["expiry_month_recall"] = e["expiry_month_hit"].mean() if len(e) else np.nan
        row["expiry_false"] = d["expiry_false"].mean()
        rec.append(row)
rec_df = pd.DataFrame(rec)
rec_df.to_csv(OUT / "regex_recall_table.csv", index=False, float_format="%.3f")
print("  재현율(explicit 중 hit) — 유형 × 잡음:")
show = rec_df.set_index(["input_type", "noise"])[[f"{f}_recall" for f in fields] + ["expiry_month_recall"]]
show.columns = ["qty", "unit_cnt", "content", "price", "expiry(월)"]
print(show.round(2).to_string())
print("  오추출율(전체 품목 중 정답과 다른 값을 뽑음) — 유형 × 잡음:")
showf = rec_df.set_index(["input_type", "noise"])[[f"{f}_false" for f in fields] + ["expiry_false"]]
showf.columns = ["qty", "unit_cnt", "content", "price", "expiry"]
print(showf.round(2).to_string())
agg = {}
for f in fields + ["expiry_month"]:
    pres_col = "expiry_date_pres" if f == "expiry_month" else f"{f}_pres"
    e = prb[prb[pres_col] == "explicit"]
    agg[f] = (round(float(e[f"{f}_hit"].mean()), 3), len(e))
print("  전체 재현율(explicit 기준, n):", agg)
# 수량 vs 묶음 수 혼동
both = prb[(prb.quantity_on_hand_pres == "explicit") & (prb.unit_count_pres == "explicit")]
print(f"  수량·묶음수 둘 다 명시된 품목 {len(both)}: qty hit {both.quantity_on_hand_hit.mean():.2f} / unit_count hit {both.unit_count_hit.mean():.2f} / qty 오추출 {both.quantity_on_hand_false.mean():.2f}")
only_q = prb[(prb.quantity_on_hand_pres == "explicit") & (prb.unit_count_pres != "explicit")]
print(f"  수량만 명시된 품목 {len(only_q)}: qty hit {only_q.quantity_on_hand_hit.mean():.2f} / qty 오추출 {only_q.quantity_on_hand_false.mean():.2f}")
# 내용량: ea 계열(개·매·정·포) vs 질량·부피 단위
gold_unit = {(s.sample_id, g["product_id"]): g["net_unit"] for s in samples for g in s.golds}
pid_seq = [(s.sample_id, g["product_id"]) for s in samples for g in s.golds]
prb["net_unit"] = [gold_unit[k] for k in pid_seq]
ec = prb[prb.net_content_pres == "explicit"]
for lab, mask in (("ea 계열(개·매·정·포)", ec.net_unit == "ea"), ("질량·부피(g·kg·ml·L·m)", ec.net_unit != "ea")):
    d = ec[mask]
    print(f"  내용량 explicit 중 {lab} {len(d)}: 재현율 {d.net_content_hit.mean():.2f} — ea 는 수량 표기와 겹쳐 규칙으로 못 가름(의도적 제외)")
# 날짜 정밀도: 일 단위 복원
e = prb[prb.expiry_date_pres == "explicit"]
print(f"  유통기한 explicit {len(e)}: 월 단위 복원 {e.expiry_month_hit.mean():.2f} / 일 단위 복원 {e.expiry_date_hit.mean():.2f} (표기 8종 중 일까지 적는 건 4종)")

# ---------------------------------------------------------------- §3 표 헤더 매핑
print("\n§3 표(S1~S3) 헤더 → 표준 열 규칙 매핑 커버리지 (별칭 사전 HEADER_ALIASES)")
hm = []
for s in samples:
    if s.rows is None:
        continue
    header = s.meta["header"]
    mapped = [next((k for k, al in X.HEADER_ALIASES.items() if h in al), None) for h in header]
    keys = {k for k in mapped if k}
    hm.append({"input_type": s.input_type, "noise": s.noise, "n_cols": len(header), "mapped": sum(m is not None for m in mapped),
               "has_price_col": "price" in keys, "has_expiry_col": "expiry" in keys, "has_brand_col": "brand" in keys,
               "has_note": "note" in keys, "title_row": s.rows[0] != header, "total_row": s.rows[-1][0] == "합계"})
hm = pd.DataFrame(hm)
g = hm.groupby("input_type").agg(n=("n_cols", "size"), cols=("n_cols", "mean"), mapped=("mapped", "mean"),
                                 price_col=("has_price_col", "mean"), expiry_col=("has_expiry_col", "mean"),
                                 brand_col=("has_brand_col", "mean"), note_col=("has_note", "mean"),
                                 title_row=("title_row", "mean"), total_row=("total_row", "mean"))
print(g.round(2).to_string())
print("  → S3 에서 가격·기한 열이 없는 샘플은 그 값이 '비고' 자유텍스트에 들어가 T1 과 같은 처리가 필요")

# ---------------------------------------------------------------- §4 골드셋 배분 제안
print("\n§4 D031 골드셋 50건 배분 제안 (유형 × 잡음) — 실 샘플 수령 전 합성으로 채우고, 실 샘플이 오면 같은 칸에 교체")
alloc = {"T1": 10, "T2": 8, "T3": 6, "T4": 6, "S1": 4, "S2": 5, "S3": 5, "I1~I6": 4, "M1": 2}
print("  ", alloc, "합계", sum(alloc.values()))
print("   잡음은 유형 안에서 0/1/2 를 4:4:2 로. T2·S* 는 1건이 품목 2~8개라 품목 단위 정답은 ~150개.")

# ---------------------------------------------------------------- 그림
fig, ax = plt.subplots(figsize=(8.5, 5.2))
im = ax.imshow(piv_g.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(piv_g.columns))); ax.set_xticklabels(piv_g.columns)
ax.set_yticks(range(len(piv_g.index))); ax.set_yticklabels(piv_g.index)
for i in range(piv_g.shape[0]):
    for j in range(piv_g.shape[1]):
        v = piv_g.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.6 else "black")
ax.set_title("D029 정답이 있을 때 필드가 값으로 명시(explicit)되는 비율 — 유형별 (합성 샘플 420)")
fig.colorbar(im, ax=ax, fraction=0.03)
fig.tight_layout(); fig.savefig(OUT / "fig1_presence.png", dpi=130); plt.close(fig)

fig, axes = plt.subplots(1, 5, figsize=(14, 3.8), sharey=True)
for ax, (f, lab) in zip(axes, [("quantity_on_hand", "수량"), ("unit_count", "묶음 수"), ("net_content", "내용량"), ("list_price_krw", "정상가"), ("expiry_month", "유통기한(월)")]):
    for nz, c in zip((0, 1, 2), ("#2a6fdb", "#f0a202", "#d64545")):
        d = rec_df[rec_df.noise == nz].set_index("input_type")[f"{f}_recall"].reindex(X.RENDERED_TYPES)
        ax.plot(range(7), d.values, "o-", color=c, label=f"잡음 {nz}")
    ax.set_xticks(range(7)); ax.set_xticklabels(X.RENDERED_TYPES, fontsize=8); ax.set_ylim(0, 1.02); ax.set_title(lab, fontsize=10); ax.grid(alpha=.3)
axes[0].set_ylabel("규칙 재현율 (explicit 기준)"); axes[0].legend(fontsize=8)
fig.suptitle("D029 규칙(정규식) 추출 하한선 — 유형 × 잡음 (합성)")
fig.tight_layout(); fig.savefig(OUT / "fig2_regex_recall.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.8))
fl = rec_df.groupby("input_type")[[f"{f}_false" for f in fields] + ["expiry_false"]].mean().reindex(X.RENDERED_TYPES)
fl.columns = ["수량", "묶음 수", "내용량", "정상가", "유통기한"]
fl.plot.bar(ax=ax, width=0.8)
ax.set_ylabel("오추출율 (정답과 다른 값)"); ax.set_title("D029 규칙 추출의 오추출율 — 유형별 (잡음 평균, 합성)"); ax.grid(axis="y", alpha=.3)
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
fig.tight_layout(); fig.savefig(OUT / "fig3_regex_false.png", dpi=130); plt.close(fig)
print("\n그림: fig1_presence.png, fig2_regex_recall.png, fig3_regex_false.png ; 표: presence_table.csv, regex_recall_table.csv, regex_probe_rows.csv")
