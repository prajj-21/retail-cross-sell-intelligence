"""Stores, inventory snapshot, returns and controlled data-quality issue injection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .catalog import REGION_WEIGHTS, REGIONS

STORE_TYPES = ["Flagship", "Mall", "High Street", "Standalone"]
RETURN_RATE = {"Footwear": 0.10, "Topwear": 0.08, "Bottomwear": 0.08, "Ethnic Wear": 0.06, "Winterwear": 0.06}
RETURN_REASONS = ["Size issue", "Quality concern", "Changed mind", "Colour mismatch", "Damaged item"]


def generate_stores(rng: np.random.Generator, n_stores: int) -> pd.DataFrame:
    n_physical = max(1, n_stores - 1)
    regions = list(REGION_WEIGHTS)
    # guarantee every region has a store, then fill by weight
    assigned = regions[:min(len(regions), n_physical)]
    assigned += list(rng.choice(regions, size=n_physical - len(assigned), p=list(REGION_WEIGHTS.values())))
    rows = []
    for i, region in enumerate(assigned, start=1):
        city = REGIONS[region][rng.integers(len(REGIONS[region]))]
        stype = STORE_TYPES[rng.integers(len(STORE_TYPES))]
        rows.append(dict(store_id=f"S{i:03d}", store_name=f"{city} {stype} Store", city=city,
                         region=region, store_type=stype))
    rows.append(dict(store_id=f"S{n_physical + 1:03d}", store_name="E-commerce Fulfilment Centre",
                     city="Online", region="All India", store_type="Online"))
    return pd.DataFrame(rows)


def generate_inventory(rng: np.random.Generator, products: pd.DataFrame, hidden_p: pd.DataFrame,
                       stores: pd.DataFrame, snapshot_ts: pd.Timestamp) -> pd.DataFrame:
    pop = hidden_p.set_index("product_id").loc[products["product_id"], "popularity"].to_numpy()
    pop_rank = pd.Series(pop).rank(pct=True).to_numpy()
    active = products["active_status"].to_numpy()
    global_oos = rng.random(len(products)) < 0.04          # ~4% sold out everywhere
    rows = []
    for _, s in stores.iterrows():
        online = s["store_type"] == "Online"
        stocked = np.ones(len(products), bool) if online else rng.random(len(products)) < (0.35 + 0.5 * pop_rank)
        qty = rng.poisson(40 if online else 8, len(products))
        qty = np.where(~active | global_oos, 0, qty)
        qty = np.where(rng.random(len(products)) < 0.06, 0, qty)   # local stock-outs
        for i in np.where(stocked)[0]:
            q = int(qty[i])
            status = "out_of_stock" if q == 0 else ("low_stock" if q <= 5 else "in_stock")
            rows.append((products["product_id"].iat[i], s["store_id"], q, status, snapshot_ts))
    return pd.DataFrame(rows, columns=["product_id", "store_id", "available_quantity", "availability_status",
                                       "last_updated"])


def generate_returns(rng: np.random.Generator, tx: pd.DataFrame, products: pd.DataFrame,
                     end: pd.Timestamp) -> pd.DataFrame:
    cat = tx["product_id"].map(products.set_index("product_id")["category"])
    rate = cat.map(RETURN_RATE).fillna(0.03).to_numpy()
    mask = rng.random(len(tx)) < rate
    r = tx.loc[mask, ["transaction_id", "product_id", "transaction_date", "quantity"]].copy()
    r["return_date"] = (pd.to_datetime(r["transaction_date"]) +
                        pd.to_timedelta(rng.integers(3, 21, len(r)), unit="D")).dt.normalize()
    r = r[r["return_date"] <= end]
    r["returned_quantity"] = np.where(rng.random(len(r)) < 0.9, r["quantity"], 1)
    r["return_reason"] = rng.choice(RETURN_REASONS, size=len(r), p=[0.4, 0.2, 0.2, 0.12, 0.08])
    r = r.reset_index(drop=True)
    r.insert(0, "return_id", [f"R{i:07d}" for i in range(1, len(r) + 1)])
    r["return_date"] = r["return_date"].dt.date
    return r[["return_id", "transaction_id", "product_id", "return_date", "returned_quantity", "return_reason"]]


def inject_quality_issues(rng: np.random.Generator, data: dict[str, pd.DataFrame], q: dict) -> dict[str, dict]:
    """Inject controlled, documented data-quality defects. Returns a log of what was injected."""
    log: dict[str, dict] = {}
    tx = data["transactions"].copy()
    n = len(tx)

    def pick(rate: float) -> np.ndarray:
        k = int(round(n * rate))
        return rng.choice(n, size=k, replace=False) if k else np.array([], dtype=int)

    null_idx = pick(q.get("null_customer_rate", 0))
    tx.loc[tx.index[null_idx], "customer_id"] = None
    qty_idx = pick(q.get("invalid_quantity_rate", 0))
    tx.loc[tx.index[qty_idx], "quantity"] = rng.choice([0, -1], size=len(qty_idx))
    fk_idx = pick(q.get("invalid_product_fk_rate", 0))
    tx.loc[tx.index[fk_idx], "product_id"] = [f"P9{rng.integers(1000, 9999)}" for _ in fk_idx]
    neg_idx = pick(q.get("negative_amount_rate", 0))
    tx.loc[tx.index[neg_idx], "net_amount"] = -tx.loc[tx.index[neg_idx], "net_amount"].abs()
    dup_idx = pick(q.get("duplicate_transaction_rate", 0))
    tx = pd.concat([tx, tx.iloc[dup_idx]], ignore_index=True)
    data["transactions"] = tx
    log["transactions"] = dict(null_customer=len(null_idx), invalid_quantity=len(qty_idx),
                               invalid_product_fk=len(fk_idx), negative_amount=len(neg_idx),
                               exact_duplicates=len(dup_idx))

    cu = data["customers"].copy()
    miss = rng.random(len(cu)) < q.get("missing_city_rate", 0)
    cu.loc[miss, "city"] = None
    dup = rng.choice(len(cu), size=int(round(len(cu) * q.get("duplicate_customer_rate", 0))), replace=False)
    cu = pd.concat([cu, cu.iloc[dup]], ignore_index=True)
    data["customers"] = cu
    log["customers"] = dict(missing_city=int(miss.sum()), exact_duplicates=len(dup))

    pr = data["products"].copy()
    bad = rng.random(len(pr)) < q.get("inconsistent_category_rate", 0)
    variants = [str.lower, str.upper, lambda s: s + " ", lambda s: " " + s.replace("&", "and")]
    pr.loc[bad, "category"] = [variants[rng.integers(len(variants))](c) for c in pr.loc[bad, "category"]]
    k = int(q.get("duplicate_product_rows", 0))
    pr = pd.concat([pr, pr.iloc[rng.choice(len(pr), size=k, replace=False)]], ignore_index=True)
    data["products"] = pr
    log["products"] = dict(inconsistent_category=int(bad.sum()), exact_duplicates=k)
    return log
