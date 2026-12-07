import pandas as pd

from data_generator import generate_all
from data_generator.catalog import COMPLEMENTS

SMALL = dict(seed=5, n_customers=150, n_products=60, n_stores=3, target_transaction_lines=1200)


def test_generation_is_reproducible():
    a, b = generate_all(SMALL), generate_all(SMALL)
    for name in ["customers", "products", "transactions", "inventory", "returns", "engagement"]:
        pd.testing.assert_frame_equal(a[name], b[name])


def test_different_seed_changes_data():
    a, b = generate_all(SMALL), generate_all({**SMALL, "seed": 6})
    assert not a["transactions"].equals(b["transactions"])


def test_hidden_truth_not_in_source_tables():
    d = generate_all(SMALL)
    assert "persona" not in d["customers"].columns
    assert "popularity" not in d["products"].columns
    assert "persona" in d["synthetic_truth_personas"].columns


def test_expected_columns_and_volumes():
    d = generate_all(SMALL)
    tx = d["transactions"]
    assert {"transaction_id", "order_id", "customer_id", "product_id", "store_id", "transaction_date",
            "quantity", "unit_price", "discount", "net_amount", "sales_channel"} <= set(tx.columns)
    assert 0.6 * SMALL["target_transaction_lines"] < len(tx) < 1.5 * SMALL["target_transaction_lines"]
    assert (tx.groupby("order_id").size() > 1).mean() > 0.2         # multi-item baskets exist


def test_injected_quality_issues_are_logged():
    d = generate_all({**SMALL, "quality_issues": {"duplicate_transaction_rate": 0.02, "null_customer_rate": 0.01}})
    log = d["synthetic_injection_log"].query("table == 'transactions'").set_index("issue")["injected_rows"]
    assert log["exact_duplicates"] > 0 and log["null_customer"] > 0
    assert d["transactions"]["customer_id"].isna().sum() == log["null_customer"]


def test_complementary_structure_present(tiny_raw):
    """Same-basket co-occurrence of a hidden complement pair beats chance (lift > 1)."""
    tx = tiny_raw["transactions"].merge(tiny_raw["products"][["product_id", "subcategory"]], on="product_id")
    b = tx.groupby("order_id")["subcategory"].apply(set)
    n = len(b)
    a_, c_ = "Sneakers", "Socks"
    assert ("Socks", 0.50) in COMPLEMENTS["Sneakers"]
    pa = b.map(lambda s: a_ in s).mean()
    pc = b.map(lambda s: c_ in s).mean()
    pac = b.map(lambda s: a_ in s and c_ in s).mean()
    assert n > 100 and pac / (pa * pc) > 1.5
