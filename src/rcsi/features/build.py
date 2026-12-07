"""Point-in-time feature engineering.

Every function takes an ``as_of`` timestamp and uses ONLY records strictly before it.
This is what prevents leakage: features for a model evaluated on window [T, T+60d)
are built from data < T. ``tests/unit/test_features.py`` verifies that adding future
records does not change any feature value.

Common features (this module) are model-agnostic. Model-specific transformations
(e.g. the ALS confidence matrix, association baskets) live in ``rcsi.models``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ENGAGEMENT_DEFAULT = {"view": 0.1, "wishlist": 0.3, "add_to_cart": 0.5}


@dataclass
class SilverData:
    customers: pd.DataFrame
    products: pd.DataFrame
    transactions: pd.DataFrame
    returns: pd.DataFrame | None = None
    engagement: pd.DataFrame | None = None
    inventory: pd.DataFrame | None = None
    stores: pd.DataFrame | None = None

    @classmethod
    def load(cls, store) -> "SilverData":
        opt = lambda n: store.read("silver", n) if store.exists("silver", n) else None  # noqa: E731
        return cls(customers=store.read("silver", "customers"), products=store.read("silver", "products"),
                   transactions=store.read("silver", "transactions"), returns=opt("returns"),
                   engagement=opt("engagement"), inventory=opt("inventory"), stores=opt("stores"))

    @property
    def data_end(self) -> pd.Timestamp:
        """Exclusive end of observed data (midnight after the last transaction day)."""
        return pd.to_datetime(self.transactions["transaction_date"]).max().normalize() + pd.Timedelta(days=1)


def split_dates(data_end: pd.Timestamp, validation_days: int, test_days: int) -> dict[str, pd.Timestamp]:
    """Chronological split. Windows are half-open [start, end)."""
    test_start = data_end - pd.Timedelta(days=test_days)
    val_start = test_start - pd.Timedelta(days=validation_days)
    return {"val_start": val_start, "test_start": test_start, "data_end": data_end}


def _before(df: pd.DataFrame | None, col: str, as_of: pd.Timestamp) -> pd.DataFrame | None:
    if df is None or len(df) == 0:
        return df
    return df[pd.to_datetime(df[col]) < as_of]


def _decay(days: pd.Series, half_life: float) -> pd.Series:
    return np.power(0.5, days.clip(lower=0) / half_life)


def customer_product_interactions(sd: SilverData, as_of: pd.Timestamp, cfg_features: dict) -> pd.DataFrame:
    """Implicit-feedback strength per (customer, product) as of ``as_of``.

    strength = purchase_weight * sum(decayed quantity)
             - return_penalty * sum(decayed returned quantity)
             + sum(decayed engagement weight)          [if enabled]
    decay = 0.5 ** (age_days / half_life)
    """
    hl = float(cfg_features.get("recency_half_life_days", 90))
    tx = _before(sd.transactions, "transaction_date", as_of).copy()
    tx["age_days"] = (as_of - pd.to_datetime(tx["transaction_date"])).dt.total_seconds() / 86400
    tx["w"] = tx["quantity"] * _decay(tx["age_days"], hl)
    g = tx.groupby(["customer_id", "product_id"]).agg(
        purchase_count=("order_id", "nunique"), total_quantity=("quantity", "sum"),
        total_net_amount=("net_amount", "sum"), first_purchase_date=("transaction_date", "min"),
        last_purchase_date=("transaction_date", "max"), decayed_quantity=("w", "sum")).reset_index()
    g["strength"] = float(cfg_features.get("purchase_weight", 1.0)) * g["decayed_quantity"]

    rt = _before(sd.returns, "return_date", as_of)
    if rt is not None and len(rt):
        r = rt.merge(tx[["transaction_id", "customer_id"]], on="transaction_id", how="inner")
        r["age_days"] = (as_of - pd.to_datetime(r["return_date"])).dt.days
        r["rw"] = r["returned_quantity"] * _decay(r["age_days"], hl)
        rg = r.groupby(["customer_id", "product_id"]).agg(returned_quantity=("returned_quantity", "sum"),
                                                          decayed_returns=("rw", "sum")).reset_index()
        g = g.merge(rg, on=["customer_id", "product_id"], how="left")
    else:
        g["returned_quantity"], g["decayed_returns"] = 0, 0.0
    g[["returned_quantity", "decayed_returns"]] = g[["returned_quantity", "decayed_returns"]].fillna(0)
    g["strength"] -= float(cfg_features.get("return_penalty", 1.0)) * g["decayed_returns"]

    g["engagement_score"] = 0.0
    ev = _before(sd.engagement, "event_timestamp", as_of)
    if cfg_features.get("use_engagement_in_interactions", True) and ev is not None and len(ev):
        weights = cfg_features.get("engagement_weights", ENGAGEMENT_DEFAULT)
        e = ev.copy()
        e["age_days"] = (as_of - pd.to_datetime(e["event_timestamp"])).dt.total_seconds() / 86400
        e["ew"] = e["event_type"].map(weights).fillna(0) * _decay(e["age_days"], hl)
        eg = e.groupby(["customer_id", "product_id"])["ew"].sum().rename("engagement_score").reset_index()
        g = g.drop(columns="engagement_score").merge(eg, on=["customer_id", "product_id"], how="outer")
        for col in ["purchase_count", "total_quantity", "total_net_amount", "decayed_quantity", "strength",
                    "returned_quantity", "decayed_returns", "engagement_score"]:
            g[col] = g[col].fillna(0)
        g["strength"] = g["strength"] + g["engagement_score"]
    g["strength"] = g["strength"].clip(lower=0)
    g["is_purchased"] = g["purchase_count"] > 0
    g["as_of_date"] = as_of
    return g[g["strength"] > 0].reset_index(drop=True)


def customer_features(sd: SilverData, as_of: pd.Timestamp) -> pd.DataFrame:
    """RFM-style and behavioural customer features as of ``as_of`` (all registered customers)."""
    tx = _before(sd.transactions, "transaction_date", as_of)
    tx = tx.merge(sd.products[["product_id", "category"]], on="product_id", how="left")
    orders = tx.groupby(["customer_id", "order_id"]).agg(order_value=("net_amount", "sum"),
                                                         lines=("transaction_id", "count")).reset_index()
    o = orders.groupby("customer_id").agg(frequency_orders=("order_id", "nunique"),
                                          monetary_value=("order_value", "sum"),
                                          avg_order_value=("order_value", "mean"),
                                          avg_basket_size=("lines", "mean"))
    t = tx.groupby("customer_id").agg(last_purchase=("transaction_date", "max"),
                                      first_purchase=("transaction_date", "min"),
                                      total_units=("quantity", "sum"),
                                      distinct_products=("product_id", "nunique"),
                                      distinct_categories=("category", "nunique"),
                                      discount_sensitivity=("discount", lambda s: float((s > 0).mean())),
                                      online_share=("sales_channel", lambda s: float((s == "Online").mean())))
    top_cat = (tx.groupby(["customer_id", "category"])["net_amount"].sum().reset_index()
               .sort_values("net_amount", ascending=False).drop_duplicates("customer_id")
               .set_index("customer_id")["category"].rename("top_category"))
    f = o.join(t).join(top_cat)
    f["recency_days"] = (as_of - pd.to_datetime(f["last_purchase"])).dt.days

    rt = _before(sd.returns, "return_date", as_of)
    if rt is not None and len(rt):
        rr = rt.merge(tx[["transaction_id", "customer_id"]], on="transaction_id")
        f = f.join(rr.groupby("customer_id")["returned_quantity"].sum().rename("returned_units"))
    f["returned_units"] = f.get("returned_units", 0)
    f["returned_units"] = f["returned_units"].fillna(0)
    f["return_rate"] = (f["returned_units"] / f["total_units"]).clip(0, 1)

    cust = sd.customers[pd.to_datetime(sd.customers["registration_date"]) < as_of]
    out = cust[["customer_id", "registration_date", "region", "age_group", "loyalty_tier",
                "preferred_channel"]].merge(f.reset_index(), on="customer_id", how="left")
    out["tenure_days"] = (as_of - pd.to_datetime(out["registration_date"])).dt.days
    out["has_history"] = out["frequency_orders"].fillna(0) > 0
    out["preferred_channel_observed"] = np.where(~out["has_history"], "None",
                                                 np.where(out["online_share"] >= 0.5, "Online", "Store"))
    num_cols = ["frequency_orders", "monetary_value", "avg_order_value", "avg_basket_size", "total_units",
                "distinct_products", "distinct_categories", "discount_sensitivity", "online_share",
                "returned_units", "return_rate"]
    out[num_cols] = out[num_cols].fillna(0.0)
    out["top_category"] = out["top_category"].fillna("None")
    out["as_of_date"] = as_of
    return out.drop(columns=["last_purchase", "first_purchase"])


def customer_category_affinity(sd: SilverData, as_of: pd.Timestamp, half_life: float = 90) -> pd.DataFrame:
    """Recency-decayed share of each customer's spend by category (sums to 1 per customer)."""
    tx = _before(sd.transactions, "transaction_date", as_of).merge(
        sd.products[["product_id", "category"]], on="product_id")
    tx["w"] = tx["net_amount"] * _decay((as_of - pd.to_datetime(tx["transaction_date"])).dt.days, half_life)
    g = tx.groupby(["customer_id", "category"]).agg(spend=("net_amount", "sum"), decayed_spend=("w", "sum"),
                                                    lines=("transaction_id", "count")).reset_index()
    tot = g.groupby("customer_id")[["spend", "decayed_spend"]].transform("sum")
    g["spend_share"] = g["spend"] / tot["spend"].replace(0, np.nan)
    g["affinity"] = g["decayed_spend"] / tot["decayed_spend"].replace(0, np.nan)
    g[["spend_share", "affinity"]] = g[["spend_share", "affinity"]].fillna(0)
    g["affinity_rank"] = g.groupby("customer_id")["affinity"].rank(ascending=False, method="first").astype(int)
    g["as_of_date"] = as_of
    return g


def product_features(sd: SilverData, as_of: pd.Timestamp, popularity_days: int = 90) -> pd.DataFrame:
    tx = _before(sd.transactions, "transaction_date", as_of)
    recent = tx[pd.to_datetime(tx["transaction_date"]) >= as_of - pd.Timedelta(days=popularity_days)]
    g = tx.groupby("product_id").agg(buyers=("customer_id", "nunique"), units=("quantity", "sum"),
                                     revenue=("net_amount", "sum"), orders=("order_id", "nunique"))
    g = g.join(recent.groupby("product_id")["customer_id"].nunique().rename("recent_buyers"))
    out = sd.products.merge(g.reset_index(), on="product_id", how="left")
    for c in ["buyers", "units", "revenue", "orders", "recent_buyers"]:
        out[c] = out[c].fillna(0)
    out["popularity_rank"] = out["recent_buyers"].rank(ascending=False, method="min").astype(int)
    rt = _before(sd.returns, "return_date", as_of)
    if rt is not None and len(rt):
        out = out.merge(rt.groupby("product_id")["returned_quantity"].sum().rename("returned_units").reset_index(),
                        on="product_id", how="left")
    out["returned_units"] = out.get("returned_units", 0)
    out["returned_units"] = out["returned_units"].fillna(0)
    out["return_rate"] = np.where(out["units"] > 0, out["returned_units"] / out["units"].replace(0, 1), 0.0)
    out["days_since_launch"] = (as_of - pd.to_datetime(out["launch_date"])).dt.days
    out = out.merge(product_availability(sd), on="product_id", how="left")
    out["is_available"] = out["is_available"].fillna(sd.inventory is None)
    out["available_quantity_total"] = out["available_quantity_total"].fillna(0)
    out["as_of_date"] = as_of
    return out


def product_availability(sd: SilverData) -> pd.DataFrame:
    """Current-snapshot availability. Only valid for *serving*, never for back-testing."""
    if sd.inventory is None or len(sd.inventory) == 0:
        return pd.DataFrame({"product_id": sd.products["product_id"], "is_available": True,
                             "available_quantity_total": np.nan})
    inv = sd.inventory.groupby("product_id")["available_quantity"].sum().rename("available_quantity_total")
    df = inv.reset_index()
    df["is_available"] = df["available_quantity_total"] > 0
    return df
