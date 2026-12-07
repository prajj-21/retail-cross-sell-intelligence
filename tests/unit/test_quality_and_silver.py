import pandas as pd
import pytest

from rcsi.common.config import load_config
from rcsi.common.runtime import RunContext
from rcsi.common.storage import LocalParquetStore
from rcsi.data.prepare import prepare_silver
from rcsi.quality.framework import QualityGateError, Rule, enforce_gate, run_rules
from rcsi.quality.rules import bronze_rules, reference_sets

TH = {"critical": 0.05, "high": 0.10, "medium": 0.20}


def _tables():
    cust = pd.DataFrame({"customer_id": ["C1", "C2", "C2", None], "registration_date": ["2024-01-01"] * 4,
                         "city": ["A", None, None, "B"], "region": ["N"] * 4})
    prod = pd.DataFrame({"product_id": ["P1", "P2", "P3"], "product_name": ["a", "b", "c"],
                         "category": ["Footwear", "footwear ", "Footwear"], "subcategory": ["S", "S", "S"],
                         "price": [100.0, 200.0, 0.0]})
    tx = pd.DataFrame({"transaction_id": ["T1", "T2", "T2", "T3", "T4"], "order_id": ["O1", "O1", "O1", "O2", "O3"],
                       "customer_id": ["C1", "C2", "C2", "CX", "C1"], "product_id": ["P1", "P2", "P2", "P1", "P9"],
                       "store_id": ["S1"] * 5, "transaction_date": ["2026-01-01"] * 5,
                       "quantity": [1, 1, 1, -1, 1], "unit_price": [100.0, 200, 200, 100, 100],
                       "discount": [0.0] * 5, "net_amount": [100.0, 200, 200, -100, 100], "sales_channel": ["Store"] * 5})
    return {"customers": cust, "products": prod, "transactions": tx}


def _res(tables):
    refs = reference_sets(tables, pd.Timestamp("2030-01-01"))
    return run_rules(bronze_rules(), tables, refs, TH, "bronze", "t").set_index(["table_name", "rule_name"])


def test_rules_detect_injected_defects():
    r = _res(_tables())
    assert r.loc[("transactions", "no_exact_duplicates"), "failed_records"] == 1
    assert r.loc[("transactions", "customer_fk_valid"), "failed_records"] == 1
    assert r.loc[("transactions", "product_fk_valid"), "failed_records"] == 1
    assert r.loc[("transactions", "quantity_positive"), "failed_records"] == 1
    assert r.loc[("transactions", "net_amount_non_negative"), "failed_records"] == 1
    assert r.loc[("products", "category_consistent"), "failed_records"] == 1
    assert r.loc[("products", "price_positive"), "failed_records"] == 1
    assert r.loc[("customers", "customer_id_not_null"), "failed_records"] == 1


def test_critical_failure_stops_pipeline():
    r = _res(_tables()).reset_index()      # product FK: 1/5 = 20% > 5% critical threshold
    with pytest.raises(QualityGateError, match="product_fk_valid"):
        enforce_gate(r)


def test_empty_table_fails_completeness():
    t = _tables()
    t["transactions"] = t["transactions"].head(0)
    r = _res(t)
    assert r.loc[("transactions", "table_not_empty"), "status"] == "FAIL"


def test_broken_rule_is_reported_not_skipped():
    bad = Rule("customers", "boom", "raises", "high", lambda d, r: d["no_such_col"])
    res = run_rules([bad], _tables(), {}, TH, "bronze", "t")
    assert res.iloc[0]["status"] == "FAIL" and "rule error" in res.iloc[0]["rule_description"]


def test_silver_dedupes_quarantines_and_reconciles(tmp_path):
    cfg = load_config("smoke_test")
    store = LocalParquetStore(tmp_path, "c", cfg.section("storage.schemas"))
    store.setup()
    for k, v in _tables().items():
        store.write(v, "bronze", k)
    ctx = RunContext(cfg, store, "t", "test")
    rec = prepare_silver(ctx).set_index("table_name")
    assert rec["reconciled"].all()
    tx = store.read("silver", "transactions")
    q = store.read("silver", "quarantine_transactions")
    assert set(tx["transaction_id"]) == {"T1", "T2"}                # T2 duplicate removed, T3/T4 quarantined
    assert set(q["quarantine_reason"]) == {"unknown customer_id", "unknown product_id"}
    p = store.read("silver", "products")
    assert set(p["category"]) == {"Footwear"}                         # spelling standardised
    assert "P3" not in set(p["product_id"])                           # non-positive price quarantined
    c = store.read("silver", "customers")
    assert c["customer_id"].is_unique and c["city"].notna().all()
