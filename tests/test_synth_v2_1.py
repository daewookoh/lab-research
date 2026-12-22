"""D034a 합성 데이터 생성기 v2.1 테스트 — 작은 규모(상품 300·판매자 60). 경과일 꼬리 수정·검색 지수·trend_index 테이블·v2 불변."""
from __future__ import annotations

import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.collect.pipeline import validate_trend_records
from src.data.synth import DEFAULT_PARAMS, SynthGenerator, flatten, generate, load_params
from src.features.season import join_trend_index
from src.reflow.score_v0 import season_state
from src.schema import market_price as mp_mod
from src.schema.categories import load as load_categories

PARAMS_V2 = DEFAULT_PARAMS.parent / "params_v2.yaml"
PARAMS_V21 = DEFAULT_PARAMS.parent / "params_v2_1.yaml"
N_PRODUCTS, N_SELLERS = 300, 60


@pytest.fixture(scope="module")
def params():
    return load_params(PARAMS_V21)


@pytest.fixture(scope="module")
def gen(params):
    tables, meta = generate(params, n_products=N_PRODUCTS, n_sellers=N_SELLERS)
    return tables, meta


@pytest.fixture(scope="module")
def leaves():
    return {l.code: l for l in load_categories()}


def _digest(tables: dict) -> str:
    return hashlib.sha256(json.dumps(tables, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def test_params_and_meta(params, gen):
    _, meta = gen
    assert params["version"] == "2.1" and params["backlog_id"] == "D034a" and params["v2_1"]["elapsed_tail_fix"] is True
    assert params["reference_date"] == load_params(PARAMS_V2)["reference_date"], "v2 와 같은 기준일(분할 규약 재사용)"
    assert meta["version"] == "2.1" and meta["generated_for_backlog"] == "D034a" and meta["synthetic"] is True
    assert "trend_latent" in meta and set(meta["trend_latent"]["base_rel"]) == set(params["leaves"])


def test_v2_params_unchanged_and_no_trend_table():
    """v2 params 로는 v2.1 코드가 아무것도 바꾸지 않는다(난수 소비 없음·테이블 추가 없음)."""
    p2 = load_params(PARAMS_V2)
    t_a, m_a = generate(p2, n_products=120, n_sellers=30)
    assert "trend_index" not in t_a and "trend_latent" not in m_a and "elapsed_tail_clipped" not in m_a["generator_stats"]
    assert all("search_rel_listed_month" not in v for v in m_a["product_latent"].values())
    t_b, _ = generate(p2, n_products=120, n_sellers=30)
    assert _digest(t_a) == _digest(t_b), "같은 params·seed → 같은 출력(결정성)"


def test_elapsed_within_window(params, gen):
    _, meta = gen
    lo, hi = params["listing_window_days"]
    e = np.array([v["elapsed_days"] for v in meta["product_latent"].values()])
    assert e.min() >= lo and e.max() <= hi, (e.min(), e.max())
    # 거래 테이블에서도 listed_date ≥ ref − hi
    ref = date.fromisoformat(params["reference_date"])
    tables = gen[0]
    assert all((ref - date.fromisoformat(t["listing"]["listed_date"])).days <= hi for t in tables["transaction"])


def test_v2_tail_exceeds_window_without_fix():
    """대조: v2 params(수정 없음)는 더 큰 표본에서 경과일이 창 상한을 넘는다(D034 문제 재현)."""
    _, meta = generate(load_params(PARAMS_V2), n_products=1500, n_sellers=120)
    e = np.array([v["elapsed_days"] for v in meta["product_latent"].values()])
    assert e.max() > 270


def test_trend_index_table_valid(params, gen, leaves):
    tables, meta = gen
    tr = tables["trend_index"]
    mb = params["v2_1"]["search_index"]["months_back"]
    assert len(tr) == len(leaves) * (mb + 1)
    assert validate_trend_records(tr) == []
    periods = sorted({r["period"] for r in tr})
    assert periods[-1] == params["reference_date"][:7] + "-01" and all(p.endswith("-01") for p in periods)
    for r in tr:
        assert r["source"]["platform"] == "synthetic" and r["normalization"] == "per_request"
        assert 0 <= r["search_index"] <= 100 and 0 <= r["ratio"] <= 100
        rel = meta["trend_latent"]["rel"][f"{r['category_code']}|{r['period'][:7]}"]
        assert abs(r["rel_to_anchor"] - rel) < 0.02 * max(rel, 1e-6) + 1e-3
        assert abs(r["search_index"] - min(100.0, 100.0 * rel / params["v2_1"]["search_index"]["cap_multiple"])) <= 1.0   # meta rel 은 4자리 반올림
    # 같은 달 안 최대 ratio = 100 (앵커 포함)
    df = pd.DataFrame(tr)
    assert ((df.groupby("period").ratio.max() == 100) | (df.groupby("period").anchor_ratio.max() == 100)).all()


def test_trend_months_order():
    g = SynthGenerator(load_params(PARAMS_V21), seed=1, n_products=10, n_sellers=5, reference_date=date(2026, 11, 18))
    months = g.trend_months()
    assert months[0] == "2025-08" and months[-1] == "2026-11" and len(months) == 16


def test_search_index_season_linked(params, gen, leaves):
    tables, meta = gen
    prods = {p["product_id"]: p for p in tables["product"]}
    rows = []
    for r in tables["market_price"]:
        if r["search_index"] is None:
            continue
        code = prods[r["product_id"]]["category_code"]
        obs = date.fromisoformat(r["observed_at"])
        rel = meta["trend_latent"]["rel"][f"{code}|{obs.strftime('%Y-%m')}"]
        rows.append({"si": r["search_index"], "state": season_state(leaves[code].seasonality, obs.month),
                     "expect": min(100.0, 100.0 * rel / params["v2_1"]["search_index"]["cap_multiple"])})
    df = pd.DataFrame(rows)
    assert df.si.between(0, 100).all() and len(df) > 100
    assert np.corrcoef(df.si, df.expect)[0, 1] > 0.95, "관측 지수 = 잠재 지수 × 작은 잡음"
    m = df.groupby("state").si.mean()
    if {"in_season", "off_season"} <= set(m.index):
        assert m["in_season"] > m["off_season"]
    # 검증기 통과
    errs = mp_mod.validate_records(tables["market_price"], products=prods, today=date.fromisoformat(params["reference_date"]))
    assert errs == {}


def test_join_trend_index_full_coverage(gen):
    tables, meta = gen
    df = flatten(tables, meta)
    tr = pd.DataFrame(tables["trend_index"])
    for lag in (1, 3):
        j = join_trend_index(df, tr, lag_months=lag)
        assert j.s_trend_index.notna().all()
