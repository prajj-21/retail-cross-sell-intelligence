import pandas as pd
import pytest

from rcsi.evaluation.ground_truth import build_ground_truth
from rcsi.features.build import (SilverData, customer_features, customer_product_interactions, split_dates)

T = pd.Timestamp


def _sd(extra_tx=None):
    cust = pd.DataFrame({"customer_id": ["A", "B"], "registration_date": [T("2025-01-01"), T("2025-06-01")],
                         "region": ["N", "S"], "age_group": ["25-34"] * 2, "loyalty_tier": ["Gold"] * 2,
                         "preferred_channel": ["Store"] * 2})
    prod = pd.DataFrame({"product_id": ["P1", "P2", "P3"], "product_name": ["x", "y", "z"],
                         "category": ["Topwear", "Bottomwear", "Footwear"], "subcategory": ["Shirts", "Trousers", "Socks"],
                         "price": [100.0, 200, 50], "launch_date": [T("2024-01-01")] * 3, "active_status": [True] * 3})
    tx = pd.DataFrame({"transaction_id": ["1", "2", "3", "4"], "order_id": ["o1", "o1", "o2", "o3"],
                       "customer_id": ["A", "A", "A", "B"], "product_id": ["P1", "P2", "P1", "P3"],
                       "store_id": ["S"] * 4, "transaction_date": [T("2026-01-10"), T("2026-01-10"), T("2026-03-01"), T("2026-02-01")],
                       "quantity": [1, 2, 1, 3], "unit_price": [100.0, 200, 100, 50], "discount": [0.0, 40, 0, 0],
                       "net_amount": [100.0, 360, 100, 150], "sales_channel": ["Store", "Store", "Online", "Store"]})
    if extra_tx is not None:
        tx = pd.concat([tx, extra_tx], ignore_index=True)
    return SilverData(customers=cust, products=prod, transactions=tx)


def test_rfm_values():
    f = customer_features(_sd(), T("2026-04-01")).set_index("customer_id")
    a = f.loc["A"]
    assert a["frequency_orders"] == 2 and a["monetary_value"] == pytest.approx(560)
    assert a["avg_order_value"] == pytest.approx(280) and a["recency_days"] == 31
    assert a["discount_sensitivity"] == pytest.approx(1 / 3) and a["online_share"] == pytest.approx(1 / 3)
    assert a["top_category"] == "Bottomwear" and a["distinct_categories"] == 2


def test_no_leakage_future_records_do_not_change_features():
    as_of = T("2026-04-01")
    future = pd.DataFrame({"transaction_id": ["9"], "order_id": ["o9"], "customer_id": ["A"], "product_id": ["P3"],
                           "store_id": ["S"], "transaction_date": [T("2026-05-01")], "quantity": [5],
                           "unit_price": [50.0], "discount": [0.0], "net_amount": [250.0], "sales_channel": ["Store"]})
    pd.testing.assert_frame_equal(customer_features(_sd(), as_of), customer_features(_sd(future), as_of))
    fc = {"recency_half_life_days": 90}
    pd.testing.assert_frame_equal(customer_product_interactions(_sd(), as_of, fc),
                                  customer_product_interactions(_sd(future), as_of, fc))


def test_recency_decay_half_life():
    i = customer_product_interactions(_sd(), T("2026-03-01") + pd.Timedelta(days=90), {"recency_half_life_days": 90,
                                                                                       "use_engagement_in_interactions": False})
    # P1 for A: qty 1 at exactly 90 days before (weight 0.5) + qty 1 at 49+90 days before
    row = i[(i.customer_id == "A") & (i.product_id == "P1")].iloc[0]
    assert row["strength"] == pytest.approx(0.5 + 0.5 ** ((90 + 50) / 90), rel=1e-6)


def test_split_dates_are_chronological():
    s = split_dates(T("2026-12-01"), 30, 60)
    assert s["val_start"] == T("2026-09-02") and s["test_start"] == T("2026-10-02") and s["val_start"] < s["test_start"]


def test_ground_truth_excludes_repeats_and_history():
    gt = build_ground_truth(_sd().transactions, _sd().products, T("2026-02-15"), T("2026-04-01"))
    # A re-bought P1 in the window -> repeat, not cross-sell; B has no history before window -> cold
    assert gt["warm"].empty
    assert len(gt["repeat"]) == 1 and gt["repeat"].iloc[0]["product_id"] == "P1"
    gt2 = build_ground_truth(_sd().transactions, _sd().products, T("2026-01-20"), T("2026-04-01"))
    assert set(gt2["cold"]["customer_id"]) == {"B"}
