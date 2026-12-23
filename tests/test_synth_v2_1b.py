"""D034b 합성 데이터 생성기 v2.1b 테스트 — 작은 규모(상품 400·판매자 80). 판매자 철회 랜덤효과·시즌 등록 편향 강화·v2.1 불변."""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.data.synth import DEFAULT_PARAMS, SynthGenerator, flatten, generate, load_params
from src.reflow.score_v0 import season_state
from src.schema import transaction as t_mod
from src.schema.categories import load as load_categories

PARAMS_V21 = DEFAULT_PARAMS.parent / "params_v2_1.yaml"
PARAMS_V21B = DEFAULT_PARAMS.parent / "params_v2_1b.yaml"
N_PRODUCTS, N_SELLERS = 400, 80


@pytest.fixture(scope="module")
def params():
    return load_params(PARAMS_V21B)


@pytest.fixture(scope="module")
def gen(params):
    return generate(params, n_products=N_PRODUCTS, n_sellers=N_SELLERS)


@pytest.fixture(scope="module")
def leaves():
    return {l.code: l for l in load_categories()}


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def test_params_and_meta(params, gen):
    _, meta = gen
    assert params["version"] == "2.1b" and params["backlog_id"] == "D034b"
    assert params["seed"] == load_params(PARAMS_V21)["seed"] and params["reference_date"] == load_params(PARAMS_V21)["reference_date"]
    ws, lb = params["v2_1"]["withdraw_seller"], params["v2_1"]["listing_season_bias"]
    assert ws["sigma"] > 0 and 0 <= abs(ws["corr_with_u"]) < 1 and 0 < lb["near_season"] + lb["in_season"] <= 1
    assert meta["version"] == "2.1b" and meta["synthetic"] is True
    assert all("v_withdraw" in v for v in meta["seller_latent"].values()) and len(meta["seller_latent"]) == N_SELLERS
    assert "in_season_relisted" in meta["generator_stats"]


def test_v2_1_params_unchanged():
    """v2.1 params 로는 v2.1b 코드 경로가 아무것도 바꾸지 않는다(별도 스트림 미생성·v 없음·거래 동일) — 결정성 + 키 부재."""
    p = load_params(PARAMS_V21)
    g = SynthGenerator(p, seed=p["seed"], n_products=50, n_sellers=10, reference_date=date.fromisoformat(p["reference_date"]))
    assert g.rng_w is None and g.WS == {}
    t_a, m_a = generate(p, n_products=200, n_sellers=40)
    t_b, _ = generate(p, n_products=200, n_sellers=40)
    assert _digest(t_a) == _digest(t_b)
    assert all("v_withdraw" not in v for v in m_a["seller_latent"].values())
    assert all(v["seller_v_withdraw"] == 0.0 for v in m_a["transaction_latent"].values())
    assert "in_season_relisted" not in m_a["generator_stats"]


def test_seller_v_distribution_and_corr(params, gen):
    _, meta = gen
    s = float(params["v2_1"]["withdraw_seller"]["sigma"])
    vs = np.array([v["v_withdraw"] for v in meta["seller_latent"].values()])
    us = np.array([v["u"] for v in meta["seller_latent"].values()])
    assert abs(vs.mean() - (-0.5 * s * s)) < 0.25 and 0.6 * s < vs.std() < 1.4 * s
    assert abs(np.corrcoef(us, vs)[0, 1]) < 0.35   # corr_with_u = 0


def test_corr_with_u_option():
    """corr_with_u 를 켜면 u 와 v 의 상관이 설계값 근처로 나온다(별도 스트림이라 u·상품은 그대로)."""
    p = copy.deepcopy(load_params(PARAMS_V21B))
    p["v2_1"]["withdraw_seller"]["corr_with_u"] = 0.8
    _, m = generate(p, n_products=200, n_sellers=300)
    us = np.array([v["u"] for v in m["seller_latent"].values()])
    vs = np.array([v["v_withdraw"] for v in m["seller_latent"].values()])
    assert np.corrcoef(us, vs)[0, 1] > 0.6
    _, m0 = generate(load_params(PARAMS_V21B), n_products=200, n_sellers=300)
    assert [v["u"] for v in m0["seller_latent"].values()] == us.tolist(), "u(주 스트림)는 v 설정과 무관"


def test_withdraw_effect_only_scales_W():
    """withdraw_seller 만 켠 생성은 v2.1 과 판매자·상품 단계가 동일하고(주 스트림 불변), W 평균이 exp(v) 배로 움직인다."""
    p21 = load_params(PARAMS_V21)
    pW = copy.deepcopy(p21)
    pW["v2_1"]["withdraw_seller"] = {"sigma": 0.5, "corr_with_u": 0.0}
    t21, m21 = generate(p21, n_products=300, n_sellers=60)
    tW, mW = generate(pW, n_products=300, n_sellers=60)
    assert _digest(t21["product"]) == _digest(tW["product"]) and _digest(t21["market_price"]) == _digest(tW["market_price"])
    assert [s["seller_id"] for s in t21["seller"]] == [s["seller_id"] for s in tW["seller"]]
    assert m21["product_to_seller"] == mW["product_to_seller"]
    # 거래 테이블은 결과 분기에 따라 난수 소비가 달라져 재추첨될 수 있다(점검 §2) — 그래도 판매자 v 와 철회 성향은 음의 상관
    df = flatten(tW, mW)
    g = df.assign(w=(df.status == "withdrawn").astype(float)).groupby("seller_id").agg(w=("w", "mean"), n=("w", "size"), v=("latent_seller_v_withdraw", "first"))
    g = g[g.n >= 5]
    assert len(g) >= 10 and g.v.corr(g.w, method="spearman") < -0.2


def test_listing_season_bias(params, gen, leaves):
    tables, meta = gen
    st = meta["generator_stats"]
    assert st["pre_season_relisted"] > 0 and st["in_season_relisted"] > 0
    lb = params["v2_1"]["listing_season_bias"]
    # 편향 비율 ≈ near : in = 0.45 : 0.15 (이항 오차 허용)
    ratio = st["in_season_relisted"] / (st["pre_season_relisted"] + st["in_season_relisted"])
    expect = lb["in_season"] / (lb["near_season"] + lb["in_season"])
    assert abs(ratio - expect) < 0.12
    # 재등록된 상품의 등록월 상태가 맞는지 — 시즌 소분류 상품의 in/near 비중이 v2.1(near 35%)보다 크다
    pl = meta["product_latent"]
    prods = {p["product_id"]: p for p in tables["product"]}
    states = [v["season_state"] for pid, v in pl.items() if leaves[prods[pid]["category_code"]].seasonality]
    share_biased = np.mean([s in ("in_season", "near_season") for s in states])
    assert share_biased > 0.7
    for pid, v in pl.items():
        assert v["season_state"] == season_state(leaves[prods[pid]["category_code"]].seasonality, date.fromisoformat(v["listed_date"]).month)


def test_validators_and_flat_column(params, gen, leaves):
    tables, meta = gen
    prods = {p["product_id"]: p for p in tables["product"]}
    assert t_mod.validate_records(tables["transaction"], products=prods, leaves=leaves, today=date.fromisoformat(params["reference_date"])) == {}
    df = flatten(tables, meta)
    assert "latent_seller_v_withdraw" in df.columns and df.latent_seller_v_withdraw.std() > 0
    v = pd.Series({sid: d["v_withdraw"] for sid, d in meta["seller_latent"].items()})
    assert np.allclose(df.latent_seller_v_withdraw, v.reindex(df.seller_id).to_numpy())
    lo, hi = params["listing_window_days"]
    e = np.array([x["elapsed_days"] for x in meta["product_latent"].values()])
    assert e.min() >= lo and e.max() <= hi
