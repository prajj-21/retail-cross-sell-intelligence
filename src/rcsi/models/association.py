"""Market basket analysis (association rules) for complementary products.

Algorithm
---------
Pairwise association rules A -> B mined from baskets (orders by default):

    support(A)      = |baskets containing A| / |baskets|
    support(A, B)   = |baskets containing A and B| / |baskets|
    confidence(A→B) = support(A, B) / support(A)          "P(B | A)"
    lift(A→B)       = confidence(A→B) / support(B)        ">1 = bought together more than chance"

Worked example (also in docs/algorithm_explanation.md): 1,000 baskets, 100 contain
Shirts, 80 contain Belts, 30 contain both. support(Shirt,Belt)=0.03,
confidence(Shirt→Belt)=30/100=0.30, lift=0.30/0.08=3.75.

This is the 2-itemset case of Apriori/FP-Growth. For cross-sell we only need
"item -> complementary item" rules, and exhaustive pair counting is exact and cheap at
POC scale (pairs are counted with a self-join on basket id). Rules are mined at two
levels of the hierarchy:

* product level      (specific, but sparse for long-tail products)
* subcategory level  (dense "Shirts -> Belts" knowledge; used as a back-off so that
                      long-tail and new products can still receive association evidence)

Customer scoring: for each product in the customer's history (weighted by recency),
sum the confidences of rules pointing to each consequent. The strongest contributing
rule is kept as *evidence* for the explanation.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..common.storage import to_parquet_safe
from .base import Recommender, TrainingData


def mine_pair_rules(baskets: pd.DataFrame, item_col: str, basket_col: str = "basket_id",
                    min_pair_count: int = 2, min_confidence: float = 0.0, min_lift: float = 0.0,
                    max_rules_per_antecedent: int | None = None) -> pd.DataFrame:
    """Exact pairwise rule mining. ``baskets`` has one row per (basket, item)."""
    b = baskets[[basket_col, item_col]].drop_duplicates()
    n_baskets = b[basket_col].nunique()
    if n_baskets == 0:
        return pd.DataFrame(columns=["antecedent", "consequent", "pair_count", "antecedent_count",
                                     "consequent_count", "support", "confidence", "lift"])
    item_count = b.groupby(item_col)[basket_col].nunique()
    # only multi-item baskets can produce pairs
    sizes = b.groupby(basket_col)[item_col].transform("size")
    multi = b[sizes > 1]
    pairs = multi.merge(multi, on=basket_col, suffixes=("_a", "_b"))
    pairs = pairs[pairs[f"{item_col}_a"] != pairs[f"{item_col}_b"]]
    pc = pairs.groupby([f"{item_col}_a", f"{item_col}_b"]).size().rename("pair_count").reset_index()
    pc.columns = ["antecedent", "consequent", "pair_count"]
    pc = pc[pc["pair_count"] >= min_pair_count]
    pc["antecedent_count"] = pc["antecedent"].map(item_count).values
    pc["consequent_count"] = pc["consequent"].map(item_count).values
    pc["support"] = pc["pair_count"] / n_baskets
    pc["confidence"] = pc["pair_count"] / pc["antecedent_count"]
    pc["lift"] = pc["confidence"] / (pc["consequent_count"] / n_baskets)
    pc = pc[(pc["confidence"] >= min_confidence) & (pc["lift"] >= min_lift)]
    pc = pc.sort_values(["antecedent", "confidence"], ascending=[True, False])
    if max_rules_per_antecedent:
        pc = pc.groupby("antecedent").head(max_rules_per_antecedent)
    pc["n_baskets"] = n_baskets
    return pc.reset_index(drop=True)


class AssociationRecommender(Recommender):
    name = "association"

    def __init__(self, basket_level: str = "order", min_pair_count: int = 4, min_confidence: float = 0.02,
                 min_lift: float = 1.1, subcategory_backoff_weight: float = 0.5,
                 max_rules_per_antecedent: int = 50, blocked_category_pairs: list | None = None,
                 backoff_products_per_subcategory: int = 5):
        self.basket_level = basket_level
        self.min_pair_count = min_pair_count
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.subcategory_backoff_weight = subcategory_backoff_weight
        self.max_rules_per_antecedent = max_rules_per_antecedent
        self.blocked_category_pairs = [tuple(p) for p in (blocked_category_pairs or [])]
        self.backoff_products_per_subcategory = backoff_products_per_subcategory
        self.product_rules = pd.DataFrame()
        self.subcat_rules = pd.DataFrame()
        self.subcat_top_products = pd.DataFrame()
        self.history = pd.DataFrame()
        self.products = pd.DataFrame()

    @property
    def params(self) -> dict:
        return dict(basket_level=self.basket_level, min_pair_count=self.min_pair_count,
                    min_confidence=self.min_confidence, min_lift=self.min_lift,
                    subcategory_backoff_weight=self.subcategory_backoff_weight,
                    max_rules_per_antecedent=self.max_rules_per_antecedent,
                    blocked_category_pairs=[list(p) for p in self.blocked_category_pairs],
                    backoff_products_per_subcategory=self.backoff_products_per_subcategory)

    def fit(self, td: TrainingData) -> "AssociationRecommender":
        p = td.products[["product_id", "product_name", "category", "subcategory"]]
        self.products = p.reset_index(drop=True)
        tx = td.transactions[["order_id", "customer_id", "product_id"]].copy()
        tx["basket_id"] = tx["order_id"] if self.basket_level == "order" else tx["customer_id"]
        kw = dict(min_confidence=self.min_confidence, min_lift=self.min_lift,
                  max_rules_per_antecedent=self.max_rules_per_antecedent)
        pr = mine_pair_rules(tx, "product_id", min_pair_count=self.min_pair_count, **kw)
        tx = tx.merge(p, on="product_id")
        sr = mine_pair_rules(tx, "subcategory", min_pair_count=max(2, self.min_pair_count), **kw)
        cat_of_product = p.set_index("product_id")["category"]
        cat_of_sub = p.drop_duplicates("subcategory").set_index("subcategory")["category"]
        pr = self._drop_blocked(pr, cat_of_product)
        sr = self._drop_blocked(sr, cat_of_sub)
        self.product_rules, self.subcat_rules = pr, sr
        # Most-bought products per subcategory in the trailing 90 days (back-off expansion)
        recent = td.transactions[pd.to_datetime(td.transactions["transaction_date"]) >= td.as_of - pd.Timedelta(days=90)]
        pop = recent.groupby("product_id")["customer_id"].nunique().rename("buyers").reset_index().merge(p, on="product_id")
        pop["share"] = pop["buyers"] / pop.groupby("subcategory")["buyers"].transform("max")
        self.subcat_top_products = (pop.sort_values("buyers", ascending=False)
                                    .groupby("subcategory").head(self.backoff_products_per_subcategory)
                                    [["subcategory", "product_id", "share"]].reset_index(drop=True))
        h = td.interactions[td.interactions["is_purchased"]][["customer_id", "product_id", "decayed_quantity",
                                                              "last_purchase_date"]].copy()
        h["w"] = h["decayed_quantity"] / h.groupby("customer_id")["decayed_quantity"].transform("max")
        self.history = h.merge(p[["product_id", "subcategory"]], on="product_id")
        return self

    def _drop_blocked(self, rules: pd.DataFrame, cat_map: pd.Series) -> pd.DataFrame:
        if rules.empty or not self.blocked_category_pairs:
            return rules
        ca, cb = rules["antecedent"].map(cat_map), rules["consequent"].map(cat_map)
        blocked = set(self.blocked_category_pairs) | {(b, a) for a, b in self.blocked_category_pairs}
        mask = [(a, b) in blocked for a, b in zip(ca, cb)]
        return rules[~np.array(mask, dtype=bool)].reset_index(drop=True)

    def candidates(self, customer_ids, top_n: int = 100, owned: pd.DataFrame | None = None) -> pd.DataFrame:
        cols = ["customer_id", "product_id", "score", "evidence_type", "evidence_antecedent",
                "evidence_confidence", "evidence_lift", "evidence_purchase_date"]
        ids = pd.Index(pd.unique(pd.Series(list(customer_ids))))
        out = []
        for start in range(0, len(ids), 2000):           # chunk to bound memory
            chunk = ids[start:start + 2000]
            h = self.history[self.history["customer_id"].isin(chunk)]
            if h.empty:
                continue
            parts = []
            if not self.product_rules.empty:
                pr = h.merge(self.product_rules, left_on="product_id", right_on="antecedent")
                pr["contrib"] = pr["w"] * pr["confidence"]
                pr = pr.rename(columns={"product_id": "antecedent_product"})
                pr["product_id"] = pr["consequent"]
                pr["evidence_type"] = "product_rule"
                parts.append(pr[["customer_id", "product_id", "contrib", "evidence_type", "antecedent_product",
                                 "confidence", "lift", "last_purchase_date"]])
            if not self.subcat_rules.empty and self.subcategory_backoff_weight > 0:
                hs = (h.sort_values("w", ascending=False)
                      .drop_duplicates(["customer_id", "subcategory"]))   # strongest product per subcategory
                sr = hs.merge(self.subcat_rules, left_on="subcategory", right_on="antecedent")
                sr = sr.rename(columns={"product_id": "antecedent_product"}).merge(
                    self.subcat_top_products, left_on="consequent", right_on="subcategory", suffixes=("", "_c"))
                sr["contrib"] = self.subcategory_backoff_weight * sr["w"] * sr["confidence"] * sr["share"]
                sr["evidence_type"] = "subcategory_rule"
                parts.append(sr[["customer_id", "product_id", "contrib", "evidence_type", "antecedent_product",
                                 "confidence", "lift", "last_purchase_date"]])
            if not parts:
                continue
            allc = pd.concat(parts, ignore_index=True)
            if owned is not None and len(owned):
                allc = allc.merge(owned[["customer_id", "product_id"]].assign(_own=1),
                                  on=["customer_id", "product_id"], how="left")
                allc = allc[allc["_own"].isna()].drop(columns="_own")
            if allc.empty:
                continue
            score = allc.groupby(["customer_id", "product_id"])["contrib"].sum().rename("score")
            best = allc.sort_values("contrib", ascending=False).drop_duplicates(["customer_id", "product_id"])
            best = best.set_index(["customer_id", "product_id"]).join(score).reset_index()
            best = best.rename(columns={"antecedent_product": "evidence_antecedent", "confidence": "evidence_confidence",
                                        "lift": "evidence_lift", "last_purchase_date": "evidence_purchase_date"})
            best = best.sort_values(["customer_id", "score"], ascending=[True, False]).groupby("customer_id").head(top_n)
            out.append(best[cols])
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)

    def _save(self, path: Path) -> None:
        for name in ["product_rules", "subcat_rules", "subcat_top_products", "history", "products"]:
            to_parquet_safe(getattr(self, name), path / f"{name}.parquet")

    def _load(self, path: Path) -> None:
        for name in ["product_rules", "subcat_rules", "subcat_top_products", "history", "products"]:
            setattr(self, name, pd.read_parquet(path / f"{name}.parquet"))
