"""Data quality rule catalogue (contract-based, therefore source-independent)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .framework import Rule


def norm_category_key(s: pd.Series) -> pd.Series:
    """Normalisation key used to detect inconsistent category spellings."""
    return (s.astype(str).str.strip().str.lower().str.replace(r"\s+and\s+", " & ", regex=True)
            .str.replace(r"\s+", " ", regex=True))


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _dup_key(df: pd.DataFrame, key: str) -> pd.Series:
    d = df[[c for c in df.columns if not c.startswith("_")]]
    exact = d.duplicated(keep="first")
    return df[key].duplicated(keep="first") & ~exact


def _inconsistent_category(df: pd.DataFrame, _refs) -> pd.Series:
    key = norm_category_key(df["category"])
    canonical = df.groupby(key)["category"].agg(lambda s: s.value_counts().index[0])
    return df["category"] != key.map(canonical)


def _not_in(col: str, ref: str):
    def f(df, refs):
        allowed = refs.get(ref)
        if allowed is None:
            return pd.Series(False, index=df.index)
        return df[col].notna() & ~df[col].isin(allowed)
    return f


def _amount_mismatch(df, _refs):
    expected = _num(df["unit_price"]) * _num(df["quantity"]) - _num(df.get("discount", 0)).fillna(0)
    return (expected - _num(df["net_amount"])).abs() > 1.0


def _bad_ts(col: str):
    def f(df, refs):
        ts = pd.to_datetime(df[col], errors="coerce")
        upper = refs.get("max_valid_ts")
        return ts.isna() | ((ts > upper) if upper is not None else False)
    return f


WHY = {
    "pk_null": "Records without an identifier cannot be joined or attributed; they would silently disappear from features.",
    "pk_dup": "Duplicate keys double-count purchases and inflate popularity and interaction strength.",
    "exact_dup": "Exact duplicate lines (e.g. replayed POS files) inflate co-occurrence counts and lift.",
    "fk_customer": "Lines for unknown customers cannot build a purchase history and corrupt customer-level metrics.",
    "fk_product": "Unknown products cannot be recommended, described, or filtered by business rules.",
    "qty": "Zero/negative quantities are voids or data errors; they would create negative interaction strength.",
    "amount": "Negative revenue lines distort monetary features (RFM) and revenue EDA.",
    "mismatch": "Amount inconsistency signals pricing/discount feed problems; affects discount sensitivity features.",
    "ts": "Unparseable or future dates break the chronological split and can leak future information.",
    "category": "Inconsistent category labels split one category into several, weakening category affinity and rules.",
    "price": "Non-positive prices break price segmentation and monetary features.",
    "nonempty": "An empty table means an upstream extract failed; continuing would train on nothing.",
}


def bronze_rules() -> list[Rule]:
    R = Rule
    return [
        R("customers", "table_not_empty", "Customer table has rows", "critical", lambda d, r: pd.Series(False, index=d.index), WHY["nonempty"]),
        R("customers", "customer_id_not_null", "customer_id is populated", "critical", lambda d, r: d["customer_id"].isna(), WHY["pk_null"]),
        R("customers", "customer_id_unique", "customer_id is unique (excluding exact duplicates)", "high", lambda d, r: _dup_key(d, "customer_id"), WHY["pk_dup"]),
        R("customers", "no_exact_duplicates", "No exact duplicate customer rows", "medium", lambda d, r: d[[c for c in d.columns if not c.startswith('_')]].duplicated(), WHY["exact_dup"]),
        R("customers", "registration_date_valid", "registration_date parses and is not in the future", "high", _bad_ts("registration_date"), WHY["ts"]),
        R("customers", "city_not_null", "city is populated", "medium", lambda d, r: d["city"].isna() if "city" in d else pd.Series(False, index=d.index), "Missing geography weakens regional fallback recommendations."),

        R("products", "product_id_not_null", "product_id is populated", "critical", lambda d, r: d["product_id"].isna(), WHY["pk_null"]),
        R("products", "product_id_unique", "product_id unique (excluding exact duplicates)", "high", lambda d, r: _dup_key(d, "product_id"), WHY["pk_dup"]),
        R("products", "no_exact_duplicates", "No exact duplicate product rows", "medium", lambda d, r: d[[c for c in d.columns if not c.startswith('_')]].duplicated(), WHY["exact_dup"]),
        R("products", "price_positive", "price > 0", "high", lambda d, r: ~(_num(d["price"]) > 0), WHY["price"]),
        R("products", "category_consistent", "category spelling/casing is consistent", "medium", _inconsistent_category, WHY["category"]),
        R("products", "category_not_null", "category is populated", "high", lambda d, r: d["category"].isna(), WHY["category"]),

        R("transactions", "table_not_empty", "Transactions table has rows", "critical", lambda d, r: pd.Series(False, index=d.index), WHY["nonempty"]),
        R("transactions", "transaction_id_not_null", "transaction_id is populated", "critical", lambda d, r: d["transaction_id"].isna(), WHY["pk_null"]),
        R("transactions", "no_exact_duplicates", "No exact duplicate transaction lines", "high", lambda d, r: d[[c for c in d.columns if not c.startswith('_')]].duplicated(), WHY["exact_dup"]),
        R("transactions", "customer_id_not_null", "customer_id is populated", "high", lambda d, r: d["customer_id"].isna(), WHY["fk_customer"]),
        R("transactions", "customer_fk_valid", "customer_id exists in customer master", "high", _not_in("customer_id", "customer_ids"), WHY["fk_customer"]),
        R("transactions", "product_fk_valid", "product_id exists in product master", "critical", _not_in("product_id", "product_ids"), WHY["fk_product"]),
        R("transactions", "store_fk_valid", "store_id exists in store master", "medium", _not_in("store_id", "store_ids"), "Unknown stores break store-level reporting and channel features."),
        R("transactions", "quantity_positive", "quantity > 0", "high", lambda d, r: ~(_num(d["quantity"]) > 0), WHY["qty"]),
        R("transactions", "net_amount_non_negative", "net_amount >= 0", "high", lambda d, r: _num(d["net_amount"]) < 0, WHY["amount"]),
        R("transactions", "net_amount_consistent", "net_amount = unit_price*quantity - discount (±1)", "medium", _amount_mismatch, WHY["mismatch"]),
        R("transactions", "transaction_date_valid", "transaction_date parses and is not in the future", "critical", _bad_ts("transaction_date"), WHY["ts"]),

        R("inventory", "quantity_non_negative", "available_quantity >= 0", "medium", lambda d, r: _num(d["available_quantity"]) < 0, "Negative stock would wrongly mark products available."),
        R("inventory", "product_fk_valid", "product_id exists in product master", "medium", _not_in("product_id", "product_ids"), WHY["fk_product"]),
        R("returns", "transaction_fk_valid", "transaction_id exists in transactions", "medium", _not_in("transaction_id", "transaction_ids"), "Orphan returns cannot be netted off the original purchase."),
        R("returns", "returned_quantity_positive", "returned_quantity > 0", "medium", lambda d, r: ~(_num(d["returned_quantity"]) > 0), WHY["qty"]),
        R("engagement", "customer_fk_valid", "customer_id exists in customer master", "medium", _not_in("customer_id", "customer_ids"), WHY["fk_customer"]),
        R("engagement", "event_timestamp_valid", "event_timestamp parses and is not in the future", "medium", _bad_ts("event_timestamp"), WHY["ts"]),
    ]


def silver_rules() -> list[Rule]:
    """Post-cleaning assertions: these should all PASS — they verify the Silver contract."""
    keep = {"customer_id_not_null", "customer_id_unique", "no_exact_duplicates", "product_id_not_null",
            "product_id_unique", "price_positive", "category_consistent", "transaction_id_not_null",
            "customer_fk_valid", "product_fk_valid", "quantity_positive", "net_amount_non_negative",
            "transaction_date_valid", "customer_id_not_null"}
    return [r for r in bronze_rules() if r.name in keep]


def reference_sets(tables: dict[str, pd.DataFrame], max_valid_ts) -> dict:
    refs = {"max_valid_ts": max_valid_ts}
    if "customers" in tables:
        refs["customer_ids"] = set(tables["customers"]["customer_id"].dropna())
    if "products" in tables:
        refs["product_ids"] = set(tables["products"]["product_id"].dropna())
    if "stores" in tables:
        refs["store_ids"] = set(tables["stores"]["store_id"].dropna())
    if "transactions" in tables:
        refs["transaction_ids"] = set(tables["transactions"]["transaction_id"].dropna())
    return refs
