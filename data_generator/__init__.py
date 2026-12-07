"""Reproducible synthetic retail data engine.

Entry point: ``generate_all(cfg)`` returns source-system tables plus hidden truth.
Deterministic: same seed + same config => identical output (tested).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .generate_customers import generate_customers
from .generate_products import generate_products
from .generate_supporting_data import (generate_inventory, generate_returns, generate_stores,
                                       inject_quality_issues)
from .generate_transactions import generate_transactions

__all__ = ["generate_all", "write_to_landing"]


def generate_all(syn: dict) -> dict[str, pd.DataFrame]:
    """Generate all datasets from the ``synthetic`` config section."""
    seed = int(syn.get("seed", 42))
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(syn.get("start_date", "2025-12-01"))
    end = start + pd.DateOffset(months=int(syn.get("months", 12))) - pd.Timedelta(days=1)

    stores = generate_stores(rng, int(syn.get("n_stores", 20)))
    customers, cust_truth = generate_customers(rng, int(syn["n_customers"]), start, end,
                                               float(syn.get("new_customer_share", 0.15)))
    products, prod_hidden = generate_products(rng, int(syn["n_products"]), start, end,
                                              float(syn.get("new_product_share", 0.08)),
                                              float(syn.get("inactive_product_share", 0.05)))
    tx, engagement = generate_transactions(rng, customers, cust_truth, products, prod_hidden, stores,
                                           start, end, int(syn.get("target_transaction_lines", 100000)))
    inventory = generate_inventory(rng, products, prod_hidden, stores, end + pd.Timedelta(hours=23))
    returns = generate_returns(rng, tx, products, end)

    data = dict(customers=customers, products=products, transactions=tx, stores=stores,
                inventory=inventory, returns=returns, engagement=engagement)
    log = inject_quality_issues(rng, data, syn.get("quality_issues", {}))

    data["synthetic_truth_personas"] = cust_truth
    data["synthetic_truth_products"] = prod_hidden
    data["synthetic_injection_log"] = pd.DataFrame(
        [(t, k, v) for t, d in log.items() for k, v in d.items()], columns=["table", "issue", "injected_rows"])
    return data


def write_to_landing(store, data: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Write generated tables to the landing schema (the 'source system')."""
    return {name: store.write(df, "landing", name, mode="overwrite") for name, df in data.items()}
