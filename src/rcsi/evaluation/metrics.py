"""Ranking metrics for Top-K recommendation (binary relevance).

For one customer with recommended list R (ordered, length K) and relevant set T:

  Precision@K = |R_K ∩ T| / K
  Recall@K    = |R_K ∩ T| / |T|
  HitRate@K   = 1 if |R_K ∩ T| > 0 else 0
  DCG@K       = Σ_{i=1..K} rel_i / log2(i + 1)
  NDCG@K      = DCG@K / IDCG@K   (IDCG = DCG of a perfect ranking: min(|T|, K) hits at the top)
  AP@K        = (1 / min(|T|, K)) Σ_{i=1..K} Precision@i · rel_i ;  MAP@K = mean over customers

Worked example: R = [A, B, C, D, E], T = {B, E, X}, K = 5
  hits at ranks 2 and 5 -> Precision@5 = 2/5 = 0.40, Recall@5 = 2/3 = 0.667, Hit = 1
  DCG = 1/log2(3) + 1/log2(6) = 0.631 + 0.387 = 1.018
  IDCG = 1/log2(2) + 1/log2(3) + 1/log2(4) = 1 + 0.631 + 0.5 = 2.131 -> NDCG@5 = 0.478
  AP@5 = (1/3) * (P@2 + P@5) = (1/3) * (0.5 + 0.4) = 0.30

Aggregate metrics:
  customer_coverage = share of evaluated customers who received >= 1 recommendation
  catalog_coverage  = distinct recommended products / catalogue size
  diversity         = mean over customers of (distinct subcategories in list / list length)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def per_customer_metrics(recs: pd.DataFrame, truth: pd.DataFrame, k: int) -> pd.DataFrame:
    """recs: customer_id, product_id, rank ; truth: customer_id, product_id (relevant items)."""
    r = recs[recs["rank"] <= k][["customer_id", "product_id", "rank"]]
    t = truth[["customer_id", "product_id"]].drop_duplicates()
    n_truth = t.groupby("customer_id").size().rename("n_truth")
    hits = r.merge(t.assign(rel=1), on=["customer_id", "product_id"], how="left")
    hits["rel"] = hits["rel"].fillna(0)
    hits = hits.sort_values(["customer_id", "rank"])
    hits["dcg"] = hits["rel"] / np.log2(hits["rank"] + 1)
    hits["cum_hits"] = hits.groupby("customer_id")["rel"].cumsum()
    hits["prec_at_i_rel"] = hits["cum_hits"] / hits["rank"] * hits["rel"]
    g = hits.groupby("customer_id").agg(n_hits=("rel", "sum"), dcg=("dcg", "sum"), ap_sum=("prec_at_i_rel", "sum"),
                                       n_recs=("product_id", "count"))
    customers = n_truth.index
    g = g.reindex(customers).fillna(0).join(n_truth)
    ideal = np.minimum(g["n_truth"], k).astype(int)
    idcg_table = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(2, k + 2)))])
    g["precision"] = g["n_hits"] / k
    g["recall"] = g["n_hits"] / g["n_truth"]
    g["hit"] = (g["n_hits"] > 0).astype(float)
    g["ndcg"] = g["dcg"] / idcg_table[ideal]
    g["ap"] = g["ap_sum"] / ideal
    return g


def evaluate(recs: pd.DataFrame, truth: pd.DataFrame, k_values: list[int], catalog_size: int,
             products: pd.DataFrame) -> dict[str, float]:
    """Return a flat dict of metric_name -> value over customers present in ``truth``."""
    out: dict[str, float] = {}
    eval_customers = truth["customer_id"].unique()
    r = recs[recs["customer_id"].isin(eval_customers)]
    for k in k_values:
        m = per_customer_metrics(r, truth, k)
        out[f"precision_at_{k}"] = float(m["precision"].mean())
        out[f"recall_at_{k}"] = float(m["recall"].mean())
        out[f"ndcg_at_{k}"] = float(m["ndcg"].mean())
        out[f"hit_rate_at_{k}"] = float(m["hit"].mean())
        out[f"map_at_{k}"] = float(m["ap"].mean())
    kmax = max(k_values)
    rk = r[r["rank"] <= kmax]
    out["customer_coverage"] = float(rk["customer_id"].nunique() / max(1, len(eval_customers)))
    out["catalog_coverage"] = float(rk["product_id"].nunique() / max(1, catalog_size))
    sub = rk[["customer_id", "product_id"]].merge(products[["product_id", "subcategory"]], on="product_id", how="left")
    div = sub.groupby("customer_id").agg(n=("product_id", "count"), d=("subcategory", "nunique"))
    out["diversity"] = float((div["d"] / div["n"]).mean()) if len(div) else 0.0
    out["n_eval_customers"] = float(len(eval_customers))
    return out


def category_hit_rate(recs: pd.DataFrame, truth_categories: pd.DataFrame, k: int, products: pd.DataFrame) -> float:
    """Share of customers for whom any Top-K item is in a category they bought for the FIRST time in the window."""
    if truth_categories.empty:
        return float("nan")
    r = recs[recs["rank"] <= k][["customer_id", "product_id"]].merge(products[["product_id", "category"]], on="product_id")
    hits = r.merge(truth_categories, on=["customer_id", "category"])
    return float(hits["customer_id"].nunique() / truth_categories["customer_id"].nunique())
