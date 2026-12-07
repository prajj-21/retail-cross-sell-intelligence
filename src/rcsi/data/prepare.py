"""Bronze -> Silver: standardise, de-duplicate, validate, quarantine and reconcile.

Every removed record is accounted for: exact duplicates are counted, invalid records
are written to ``silver.quarantine_<entity>`` with a reason, and
``monitoring.reconciliation`` proves bronze_rows = silver_rows + removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.runtime import RunContext, utcnow
from ..data.contracts import CONTRACTS
from ..quality.rules import norm_category_key

TRUE_SET = {"true", "1", "yes", "y", "t"}


def _to_bool(s: pd.Series, default: bool) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(default).astype(bool)
    txt = s.astype(str).str.strip().str.lower()
    return np.where(s.isna(), default, txt.isin(TRUE_SET)).astype(bool)


def cast_to_contract(df: pd.DataFrame, entity: str) -> pd.DataFrame:
    """Cast contract columns to their declared types (invalid values -> NaN/NaT)."""
    contract = CONTRACTS[entity]
    out = df[[c for c in contract.column_names if c in df.columns]].copy()
    for col in out.columns:
        t = contract.dtype(col)
        if t == "string":
            out[col] = out[col].astype("string").str.strip().astype(object).where(out[col].notna(), None)
        elif t in ("int", "float"):
            out[col] = pd.to_numeric(out[col], errors="coerce")
        elif t == "date":
            out[col] = pd.to_datetime(out[col], errors="coerce").dt.normalize()
        elif t == "timestamp":
            out[col] = pd.to_datetime(out[col], errors="coerce")
        elif t == "bool":
            out[col] = _to_bool(out[col], default=(entity == "products"))
    return out


def _canonical_categories(cat: pd.Series) -> pd.Series:
    """Map every spelling variant onto the most frequent variant of the same normalised key."""
    key = norm_category_key(cat)
    canonical = cat.groupby(key).agg(lambda s: s.value_counts().index[0])
    return key.map(canonical)


def _quarantine(df: pd.DataFrame, mask: pd.Series, reason: str, bucket: list) -> pd.DataFrame:
    if mask.any():
        q = df[mask].copy()
        q["quarantine_reason"] = reason
        bucket.append(q)
    return df[~mask]


def prepare_silver(ctx: RunContext) -> pd.DataFrame:
    store, run_id = ctx.store, ctx.run_id
    recon = []
    bronze = {e: store.read("bronze", e) for e in CONTRACTS if store.exists("bronze", e)}

    def record(entity, b_rows, exact_dups, key_dups, quarantined, silver_df, amount_col=None, b_amount=None):
        recon.append(dict(run_id=run_id, table_name=entity, bronze_rows=b_rows, exact_duplicates_removed=exact_dups,
                          key_duplicates_removed=key_dups, quarantined_rows=quarantined, silver_rows=len(silver_df),
                          reconciled=bool(b_rows == len(silver_df) + exact_dups + key_dups + quarantined),
                          bronze_amount=b_amount, silver_amount=(float(silver_df[amount_col].sum()) if amount_col else None),
                          reconciled_at=utcnow()))

    # ---------------------------------------------------------------- customers
    raw = bronze["customers"]
    c = cast_to_contract(raw, "customers")
    n0 = len(c); c = c.drop_duplicates(); exact = n0 - len(c)
    qb: list = []
    c = _quarantine(c, c["customer_id"].isna(), "null customer_id", qb)
    c = _quarantine(c, c["registration_date"].isna(), "invalid registration_date", qb)
    n1 = len(c); c = c.sort_values("registration_date").drop_duplicates("customer_id", keep="first"); kd = n1 - len(c)
    for col, default in [("city", "Unknown"), ("region", "Unknown"), ("age_group", "Unknown"),
                         ("loyalty_tier", "Unknown"), ("preferred_channel", "Unknown")]:
        if col not in c:
            c[col] = default
        c[col] = c[col].fillna(default)
    if "whatsapp_opt_in" not in c:
        c["whatsapp_opt_in"] = False
    customers = c.reset_index(drop=True)
    store.write(customers, "silver", "customers")
    store.write(pd.concat(qb) if qb else customers.head(0).assign(quarantine_reason=""), "silver", "quarantine_customers")
    record("customers", len(raw), exact, kd, sum(len(x) for x in qb), customers)

    # ---------------------------------------------------------------- products
    raw = bronze["products"]
    p = cast_to_contract(raw, "products")
    n0 = len(p); p = p.drop_duplicates(); exact = n0 - len(p)
    qb = []
    p = _quarantine(p, p["product_id"].isna(), "null product_id", qb)
    p = _quarantine(p, ~(p["price"] > 0), "non-positive price", qb)
    p["category"] = _canonical_categories(p["category"])
    p["subcategory"] = _canonical_categories(p["subcategory"])
    n1 = len(p); p = p.drop_duplicates("product_id", keep="first"); kd = n1 - len(p)
    if "price_segment" not in p or p["price_segment"].isna().all():
        p["price_segment"] = p.groupby("subcategory")["price"].transform(
            lambda s: pd.qcut(s.rank(method="first"), min(3, len(s)), labels=["budget", "mid", "premium"][:min(3, len(s))]).astype(str))
    if "brand" not in p:
        p["brand"] = "Unknown"
    if "active_status" not in p:
        p["active_status"] = True
    if "launch_date" not in p:
        p["launch_date"] = pd.NaT
    products = p.reset_index(drop=True)
    store.write(products, "silver", "products")
    store.write(pd.concat(qb) if qb else products.head(0).assign(quarantine_reason=""), "silver", "quarantine_products")
    record("products", len(raw), exact, kd, sum(len(x) for x in qb), products)

    # ---------------------------------------------------------------- stores
    stores = None
    if "stores" in bronze:
        raw = bronze["stores"]
        s = cast_to_contract(raw, "stores")
        n0 = len(s); s = s.drop_duplicates(); exact = n0 - len(s)
        n1 = len(s); s = s.dropna(subset=["store_id"]).drop_duplicates("store_id"); kd = n1 - len(s)
        stores = s.reset_index(drop=True)
        store.write(stores, "silver", "stores")
        record("stores", len(raw), exact, kd, 0, stores)

    # ---------------------------------------------------------------- transactions
    raw = bronze["transactions"]
    t = cast_to_contract(raw, "transactions")
    b_amount = float(pd.to_numeric(raw["net_amount"], errors="coerce").sum())
    n0 = len(t); t = t.drop_duplicates(); exact = n0 - len(t)
    qb = []
    now = utcnow() + pd.Timedelta(days=1)
    t = _quarantine(t, t["transaction_id"].isna(), "null transaction_id", qb)
    t = _quarantine(t, t["customer_id"].isna(), "null customer_id", qb)
    t = _quarantine(t, ~t["customer_id"].isin(set(customers["customer_id"])), "unknown customer_id", qb)
    t = _quarantine(t, ~t["product_id"].isin(set(products["product_id"])), "unknown product_id", qb)
    t = _quarantine(t, t["transaction_date"].isna() | (t["transaction_date"] > now), "invalid transaction_date", qb)
    t = _quarantine(t, ~(t["quantity"] > 0), "non-positive quantity", qb)
    t = _quarantine(t, t["net_amount"] < 0, "negative net_amount", qb)
    n1 = len(t); t = t.drop_duplicates("transaction_id", keep="first"); kd = n1 - len(t)
    t["discount"] = t["discount"].fillna(0.0) if "discount" in t else 0.0
    t["quantity"] = t["quantity"].astype(int)
    if "sales_channel" not in t:
        t["sales_channel"] = "Unknown"
    if stores is not None and "store_id" in t:
        # unknown store is a MEDIUM issue: keep the line, standardise the store id
        t.loc[~t["store_id"].isin(set(stores["store_id"])), "store_id"] = "UNKNOWN"
    t["order_id"] = t["order_id"].fillna(t["transaction_id"])
    transactions = t.sort_values("transaction_date").reset_index(drop=True)
    store.write(transactions, "silver", "transactions")
    qdf = pd.concat(qb) if qb else transactions.head(0).assign(quarantine_reason="")
    store.write(qdf, "silver", "quarantine_transactions")
    record("transactions", len(raw), exact, kd, len(qdf), transactions, "net_amount", b_amount)

    # ---------------------------------------------------------------- optional entities
    valid_tx = set(transactions["transaction_id"])
    valid_p, valid_c = set(products["product_id"]), set(customers["customer_id"])
    for entity, checks in {
        "returns": [("transaction_id", valid_tx, "unknown transaction_id")],
        "inventory": [("product_id", valid_p, "unknown product_id")],
        "engagement": [("customer_id", valid_c, "unknown customer_id"), ("product_id", valid_p, "unknown product_id")],
    }.items():
        if entity not in bronze:
            continue
        raw = bronze[entity]
        d = cast_to_contract(raw, entity)
        n0 = len(d); d = d.drop_duplicates(); exact = n0 - len(d)
        qb = []
        for col, valid, reason in checks:
            d = _quarantine(d, ~d[col].isin(valid), reason, qb)
        num_col = {"returns": "returned_quantity", "inventory": "available_quantity"}.get(entity)
        if num_col:
            d = _quarantine(d, ~(d[num_col] >= (1 if entity == "returns" else 0)), f"invalid {num_col}", qb)
        ts_col = {"returns": "return_date", "engagement": "event_timestamp"}.get(entity)
        if ts_col:
            d = _quarantine(d, d[ts_col].isna(), f"invalid {ts_col}", qb)
        d = d.reset_index(drop=True)
        store.write(d, "silver", entity)
        record(entity, len(raw), exact, 0, sum(len(x) for x in qb), d)

    recon_df = pd.DataFrame(recon)
    store.write(recon_df, "monitoring", "reconciliation", mode="append")
    if not recon_df["reconciled"].all():
        raise RuntimeError(f"Bronze-to-Silver reconciliation failed:\n{recon_df[~recon_df['reconciled']]}")
    return recon_df
