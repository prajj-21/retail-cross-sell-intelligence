"""Shared fixtures: small deterministic datasets built from the real generator."""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from rcsi.common.config import load_config  # noqa: E402
from rcsi.features.build import SilverData  # noqa: E402

NO_ISSUES = dict(duplicate_transaction_rate=0, null_customer_rate=0, invalid_quantity_rate=0,
                 invalid_product_fk_rate=0, negative_amount_rate=0, duplicate_customer_rate=0,
                 missing_city_rate=0, inconsistent_category_rate=0, duplicate_product_rows=0)


@pytest.fixture(scope="session")
def cfg():
    return load_config("smoke_test")


@pytest.fixture(scope="session")
def tiny_raw():
    from data_generator import generate_all
    return generate_all(dict(seed=11, n_customers=300, n_products=80, n_stores=4, target_transaction_lines=3000,
                             start_date="2025-12-01", months=12, quality_issues=NO_ISSUES))


@pytest.fixture(scope="session")
def silver(tiny_raw):
    d = tiny_raw
    return SilverData(customers=d["customers"], products=d["products"], transactions=d["transactions"],
                      returns=d["returns"], engagement=d["engagement"], inventory=d["inventory"], stores=d["stores"])


@pytest.fixture(scope="session")
def bundle(silver, cfg):
    from rcsi.models.bundle import build_bundle
    b, _ = build_bundle(silver, silver.data_end, cfg, als_params={"factors": 8, "iterations": 4})
    return b
