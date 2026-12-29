"""D034c(1/3 = Q2 D061) 합성 생성기 v2.1c 테스트 — `predraw_noise`(결과 분기 전 잡음 선추첨) · parquet · load_flat. 작은 규모(상품 300·판매자 60).

전부 합성 데이터. 핵심 성질:
  (1) 옵션을 끄면(기본) v2.1·v2.1b params 의 출력이 바뀌지 않는다(바이트 단위 — 기존 기준값 보존).
  (2) 옵션을 켜면 같은 seed 에서 "W 만 다른" 두 params(v2.1 vs v2.1+withdraw_seller)의 거래 테이블이 거래 단위로 짝이 된다:
      거래 ID·상품·채널·잠재 T·등록가 전부 동일, W 는 exp(v_s) 배(ceil 반올림 안), 상태는 W 가 최초 사건을 바꾼 행에서만 다르다.
  (3) parquet 저장·load_flat 읽기가 flatten 과 같은 행·열을 돌려준다.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest

from src.data.synth import DEFAULT_PARAMS, SynthGenerator, flatten, generate, load_flat, load_params, write_outputs

PARAMS_V21 = DEFAULT_PARAMS.parent / "params_v2_1.yaml"
PARAMS_V21B = DEFAULT_PARAMS.parent / "params_v2_1b.yaml"
N_PRODUCTS, N_SELLERS = 300, 60


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


@pytest.fixture(scope="module")
def p21():
    return load_params(PARAMS_V21)


@pytest.fixture(scope="module")
def p21b():
    return load_params(PARAMS_V21B)


@pytest.fixture(scope="module")
def pair(p21, p21b):
    """같은 seed · predraw_noise 켬: A = v2.1, B = v2.1 + withdraw_seller(v2.1b 의 값) → W 만 다른 짝."""
    pA = copy.deepcopy(p21)
    pA["v2_1"]["predraw_noise"] = True
    pB = copy.deepcopy(pA)
    pB["v2_1"]["withdraw_seller"] = dict(p21b["v2_1"]["withdraw_seller"])
    tA, mA = generate(pA, n_products=N_PRODUCTS, n_sellers=N_SELLERS)
    tB, mB = generate(pB, n_products=N_PRODUCTS, n_sellers=N_SELLERS)
    return (tA, mA), (tB, mB)


def test_default_off_keeps_outputs(p21, p21b):
    """키가 없으면 predraw 는 꺼져 있고(meta 에 False) 출력은 키를 명시적으로 False 로 둔 것과 같다 — v2.1·v2.1b 커밋 데이터 불변."""
    for p in (p21, p21b):
        g = SynthGenerator(p, seed=p["seed"], n_products=10, n_sellers=5, reference_date=__import__("datetime").date.fromisoformat(p["reference_date"]))
        assert g.predraw is False
        t_a, m_a = generate(p, n_products=N_PRODUCTS, n_sellers=N_SELLERS)
        q = copy.deepcopy(p)
        q["v2_1"]["predraw_noise"] = False
        t_b, _ = generate(q, n_products=N_PRODUCTS, n_sellers=N_SELLERS)
        assert m_a["predraw_noise"] is False and _digest(t_a) == _digest(t_b)


def test_predraw_changes_only_transaction_stage(p21):
    """predraw 를 켜면 거래 결과는 재추첨되지만 판매자·상품·시세 단계는 바뀌지 않는다(옵션은 거래 단계 안에서만 난수를 소비)."""
    q = copy.deepcopy(p21)
    q["v2_1"]["predraw_noise"] = True
    t_off, _ = generate(p21, n_products=N_PRODUCTS, n_sellers=N_SELLERS)
    t_on, m_on = generate(q, n_products=N_PRODUCTS, n_sellers=N_SELLERS)
    assert m_on["predraw_noise"] is True
    for name in ("product", "market_price", "trend_index"):
        assert _digest(t_off[name]) == _digest(t_on[name]), name
    # 결과 분기 뒤 난수 소비가 달라져 거래는 재추첨됨(등록 건수도 거래 단계 난수라 건수까지 달라질 수 있음)
    assert _digest(t_off["transaction"]) != _digest(t_on["transaction"])
    assert abs(len(t_off["transaction"]) - len(t_on["transaction"])) < 0.05 * len(t_off["transaction"])


def test_pair_identical_except_withdrawal(pair):
    (tA, mA), (tB, mB) = pair
    for name in ("seller", "product", "market_price", "trend_index"):
        assert _digest(tA[name]) == _digest(tB[name]), name
    lA, lB = mA["transaction_latent"], mB["transaction_latent"]
    assert list(lA) == list(lB) and len(tA["transaction"]) == len(tB["transaction"])
    txA = {t["transaction_id"]: t for t in tA["transaction"]}
    txB = {t["transaction_id"]: t for t in tB["transaction"]}
    for k in lA:
        a, b = lA[k], lB[k]
        assert a["T_latent_days"] == b["T_latent_days"] and a["channel"] == b["channel"] and a["product_id"] == b["product_id"]
        assert a["dispose_days_D"] == b["dispose_days_D"] and a["elapsed_days"] == b["elapsed_days"]
        assert txA[k]["listing"] == txB[k]["listing"] and txA[k]["purchase"] == txB[k]["purchase"]


def test_pair_withdrawal_scaled_by_seller_v(pair):
    """W_B = ceil(W_A_raw × exp(v_s)) — 정수 ceil 전 원값은 없으므로 로그 비 vs v 의 상관과 ceil 허용 오차로 확인."""
    (tA, mA), (tB, mB) = pair
    v = {sid: d["v_withdraw"] for sid, d in mB["seller_latent"].items()}
    p2s = mB["product_to_seller"]
    lA, lB = mA["transaction_latent"], mB["transaction_latent"]
    logr, vv = [], []
    for k in lA:
        wa, wb = lA[k]["withdraw_days_W"], lB[k]["withdraw_days_W"]
        s = v[p2s[lA[k]["product_id"]]]
        # ceil 반올림: wa ∈ (raw, raw+1], wb ∈ (raw·e^s, raw·e^s+1] → wb ≤ ceil(wa·e^s) + 1 이고 wb ≥ ceil((wa−1)·e^s)
        assert math.ceil((wa - 1) * math.exp(s)) <= wb <= math.ceil(wa * math.exp(s)) + 1, (k, wa, wb, s)
        logr.append(math.log(wb / wa)); vv.append(s)
    assert np.corrcoef(logr, vv)[0, 1] > 0.95


def test_pair_status_differs_only_where_first_event_changes(pair):
    (tA, mA), (tB, mB) = pair
    lA, lB = mA["transaction_latent"], mB["transaction_latent"]
    n_diff = 0
    for k in lA:
        a, b = lA[k], lB[k]
        T, D, el = a["T_latent_days"], a["dispose_days_D"], a["elapsed_days"]
        Td = max(0, int(round(T)))
        firstA, firstB = min(Td, a["withdraw_days_W"], D), min(Td, b["withdraw_days_W"], D)
        # 최초 사건의 종류가 같으면 상태도 같아야 한다(분기 전 선추첨이라 부분판매 잡음도 같음)
        kindA = "cens" if firstA > el else ("sold" if firstA == Td else ("w" if firstA == a["withdraw_days_W"] else "d"))
        kindB = "cens" if firstB > el else ("sold" if firstB == Td else ("w" if firstB == b["withdraw_days_W"] else "d"))
        if kindA == kindB and kindA != "w":
            assert a["status"] == b["status"], k
        n_diff += a["status"] != b["status"]
    assert 0 < n_diff < 0.3 * len(lA)


def test_parquet_roundtrip_and_load_flat(tmp_path, p21b):
    pytest.importorskip("pyarrow")
    tables, meta = generate(p21b, n_products=120, n_sellers=30)
    out = tmp_path / "vx"
    paths = write_outputs(tables, meta, out, PARAMS_V21B, use_gzip=True, flat_csv=True)
    assert paths["parquet"].exists() and paths["flat_csv"].exists() and paths["meta"].exists()
    df = flatten(tables, meta)
    pq = load_flat("vx", synth_dir=tmp_path)
    assert pq.shape == df.shape and list(pq.columns) == list(df.columns)
    pd.testing.assert_frame_equal(pq, df)
    csv = pd.read_csv(paths["flat_csv"])
    assert csv.shape == pq.shape
    pd.testing.assert_series_equal(csv.latent_T_days, pq.latent_T_days, check_dtype=False)
    assert (csv.status == pq.status).all()
    # only_flat: JSONL·meta 없이 parquet 만
    out2 = tmp_path / "vy"
    paths2 = write_outputs(tables, meta, out2, PARAMS_V21B, only_flat=True)
    assert set(paths2) == {"parquet"} and not (out2 / "transaction.jsonl").exists()
    # parquet 없으면 CSV 로
    (tmp_path / "vx.parquet").unlink()
    assert len(load_flat("vx", synth_dir=tmp_path)) == len(df)
    with pytest.raises(FileNotFoundError):
        load_flat("nope", synth_dir=tmp_path)


def test_cli_predraw_flag(tmp_path):
    from src.data.synth import main
    rc = main(["--params", str(PARAMS_V21), "--out", str(tmp_path / "cli"), "--n-products", "60", "--n-sellers", "12",
               "--predraw-noise", "--only-flat", "--summary", str(tmp_path / "s.txt")])
    assert rc == 0 and (tmp_path / "cli.parquet").exists() or (tmp_path / "cli_flat.csv").exists()
    assert not (tmp_path / "cli" / "transaction.jsonl").exists()
