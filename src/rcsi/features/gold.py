"""Gold layer: reusable analytical + feature tables.

Two snapshots of customer features are stored (``as_of_date`` column):
  * reference = test cutoff (what the evaluated model saw)    -> drift baseline
  * current   = data_end (what the production model sees)     -> drift comparison
"""
from __future__ import annotations

import pandas as pd

from ..common.runtime import RunContext
from ..models.association import mine_pair_rules
from .build import (SilverData, customer_category_affinity, customer_features, customer_product_interactions,
                    product_features, split_dates)


def build_gold(ctx: RunContext) -> dict[str, int]:
    cfg, store = ctx.cfg, ctx.store
    sd = SilverData.load(store)
    sp = split_dates(sd.data_end, int(cfg.get("split.validation_days", 30)), int(cfg.get("split.test_days", 60)))
    fc = cfg.section("features")
    now = sp["data_end"]
    counts = {}

    # Purchase history (one row per line, enriched) — the app's customer profile view
    hist = sd.transactions.merge(sd.products[["product_id", "product_name", "category", "subcategory", "brand",
                                              "price_segment"]], on="product_id", how="left")
    counts["customer_purchase_history"] = store.write(hist, "gold", "customer_purchase_history")

    ref = customer_features(sd, sp["test_start"]).assign(snapshot="reference")
    cur = customer_features(sd, now).assign(snapshot="current")
    counts["customer_features"] = store.write(pd.concat([ref, cur], ignore_index=True), "gold", "customer_features")
    counts["product_features"] = store.write(product_features(sd, now, int(cfg.get("models.popularity.lookback_days", 90))),
                                             "gold", "product_features")
    counts["customer_category_affinity"] = store.write(
        customer_category_affinity(sd, now, fc.get("recency_half_life_days", 90)), "gold", "customer_category_affinity")
    counts["customer_product_interactions"] = store.write(customer_product_interactions(sd, now, fc), "gold",
                                                          "customer_product_interactions")

    a = cfg.section("models.association")
    tx = sd.transactions[["order_id", "product_id"]].rename(columns={"order_id": "basket_id"})
    pr = mine_pair_rules(tx, "product_id", min_pair_count=int(a.get("min_pair_count", 4)), min_lift=1.0)
    names = sd.products.set_index("product_id")[["product_name", "category", "subcategory"]]
    pr = pr.join(names.add_prefix("antecedent_"), on="antecedent").join(names.add_prefix("consequent_"), on="consequent")
    counts["product_associations"] = store.write(pr, "gold", "product_associations")
    txc = sd.transactions[["order_id", "product_id"]].merge(sd.products[["product_id", "category"]], on="product_id")
    cr = mine_pair_rules(txc.rename(columns={"order_id": "basket_id"}), "category", min_pair_count=1)
    counts["category_associations"] = store.write(cr, "gold", "category_associations")
    ctx.log.info("Gold tables: %s", counts)
    return counts
