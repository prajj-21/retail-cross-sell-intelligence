"""Ground-truth construction for temporal hold-out evaluation.

Cross-sell target (primary):
  for a cutoff T and window [T, T+H), the relevant items for customer u are the products
  u bought in the window that u had NOT bought before T ("new-to-customer" products).
  Repeat purchases are excluded — predicting that someone re-buys socks is repeat-purchase
  prediction, not cross-sell.

Evaluated population ("warm" customers): customers with >= 1 purchase before T and >= 1
new-to-customer purchase in the window. Cold-start customers (no purchase before T) are
evaluated separately because every strategy falls back to the same popularity logic.
"""
from __future__ import annotations

import pandas as pd


def build_ground_truth(transactions: pd.DataFrame, products: pd.DataFrame, start: pd.Timestamp,
                       end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    ts = pd.to_datetime(transactions["transaction_date"])
    before = transactions[ts < start]
    window = transactions[(ts >= start) & (ts < end)]
    owned = before[["customer_id", "product_id"]].drop_duplicates()
    w = window[["customer_id", "product_id"]].drop_duplicates()
    w = w.merge(owned.assign(_owned=1), on=["customer_id", "product_id"], how="left")
    history_customers = set(before["customer_id"])
    w["is_novel"] = w["_owned"].isna()
    w["has_history"] = w["customer_id"].isin(history_customers)
    novel = w[w["is_novel"]].drop(columns="_owned")
    warm = novel[novel["has_history"]][["customer_id", "product_id"]]
    cold = novel[~novel["has_history"]][["customer_id", "product_id"]]
    repeat = w[~w["is_novel"]][["customer_id", "product_id"]]

    # Category-level cross-sell: categories bought in the window that the customer never bought before
    cat = products[["product_id", "category"]]
    prev_cat = before.merge(cat, on="product_id")[["customer_id", "category"]].drop_duplicates()
    win_cat = window.merge(cat, on="product_id")[["customer_id", "category"]].drop_duplicates()
    new_cat = win_cat.merge(prev_cat.assign(_p=1), on=["customer_id", "category"], how="left")
    new_cat = new_cat[new_cat["_p"].isna() & new_cat["customer_id"].isin(history_customers)].drop(columns="_p")

    light = before.groupby("customer_id")["order_id"].nunique()
    light_ids = set(light[light <= 2].index)
    return dict(warm=warm, cold=cold, repeat=repeat, new_categories=new_cat,
                light=warm[warm["customer_id"].isin(light_ids)],
                stats=pd.DataFrame([dict(window_start=start, window_end=end,
                                         window_lines=len(window), window_customers=window["customer_id"].nunique(),
                                         warm_customers=warm["customer_id"].nunique(),
                                         cold_customers=cold["customer_id"].nunique(),
                                         novel_pairs=len(novel), repeat_pairs=len(repeat),
                                         repeat_share=len(repeat) / max(1, len(w)))]))
