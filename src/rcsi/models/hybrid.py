"""Lightweight hybrid: weighted blend of normalised component scores.

hybrid(u, i) = w_als * norm_als(u,i) + w_assoc * norm_assoc(u,i)
             + w_pop * pop(i) + w_aff * norm_affinity(u, category(i))

* norm_als   : min-max of ALS scores within the customer's ALS candidate list
* norm_assoc : association score / customer's max association score
* pop        : global popularity score in [0, 1]
* affinity   : customer's recency-weighted spend share in the product's category,
               divided by the customer's top category share (an engineered feature)

Candidates are the UNION of each component's top-N lists — we never score the full
customer x product Cartesian product. Weights are tuned on the validation window.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .als import ALSRecommender
from .association import AssociationRecommender
from .base import Recommender, TrainingData
from .popularity import PopularityRecommender

COMPONENTS = ("als", "association", "popularity", "category_affinity")


class HybridRecommender(Recommender):
    name = "hybrid"

    def __init__(self, weights: dict | None = None, als_top_n: int = 100, association_top_n: int = 100,
                 popularity_top_n: int = 50):
        self.weights = {k: float((weights or {}).get(k, 0.0)) for k in COMPONENTS}
        self.als_top_n, self.association_top_n, self.popularity_top_n = als_top_n, association_top_n, popularity_top_n
        self.als: ALSRecommender | None = None
        self.association: AssociationRecommender | None = None
        self.popularity: PopularityRecommender | None = None
        self.category_affinity = pd.DataFrame()
        self.product_category = pd.Series(dtype=object)

    @property
    def params(self) -> dict:
        return dict(weights=self.weights, als_top_n=self.als_top_n, association_top_n=self.association_top_n,
                    popularity_top_n=self.popularity_top_n)

    def attach(self, als, association, popularity, category_affinity: pd.DataFrame, products: pd.DataFrame):
        """Reuse already-fitted components (avoids refitting during weight tuning)."""
        self.als, self.association, self.popularity = als, association, popularity
        ca = category_affinity[["customer_id", "category", "affinity"]].copy()
        ca["affinity_norm"] = ca["affinity"] / ca.groupby("customer_id")["affinity"].transform("max")
        self.category_affinity = ca
        self.product_category = products.set_index("product_id")["category"]
        return self

    def fit(self, td: TrainingData, als_params: dict | None = None, assoc_params: dict | None = None,
            pop_params: dict | None = None) -> "HybridRecommender":
        return self.attach(ALSRecommender(**(als_params or {})).fit(td),
                           AssociationRecommender(**(assoc_params or {})).fit(td),
                           PopularityRecommender(**(pop_params or {})).fit(td),
                           td.category_affinity, td.products)

    def candidates(self, customer_ids, top_n: int = 100, owned: pd.DataFrame | None = None) -> pd.DataFrame:
        ids = pd.unique(pd.Series(list(customer_ids)))
        key = ["customer_id", "product_id"]
        a = self.als.candidates(ids, self.als_top_n, owned)[key + ["score"]].rename(columns={"score": "s_als"})
        rng = a.groupby("customer_id")["s_als"].agg(["min", "max"])
        a = a.join(rng, on="customer_id")
        a["n_als"] = np.where(a["max"] > a["min"], (a["s_als"] - a["min"]) / (a["max"] - a["min"]), 1.0)
        b = self.association.candidates(ids, self.association_top_n, owned).rename(columns={"score": "s_assoc"})
        b["n_assoc"] = b["s_assoc"] / b.groupby("customer_id")["s_assoc"].transform("max")
        p = self.popularity.candidates(ids, self.popularity_top_n, owned)[key]
        df = (a[key + ["s_als", "n_als"]].merge(b, on=key, how="outer").merge(p, on=key, how="outer"))
        pop_map = self.popularity.global_scores.set_index("product_id")["score"]
        df["n_pop"] = df["product_id"].map(pop_map).fillna(0.0)
        df["category"] = df["product_id"].map(self.product_category)
        df = df.merge(self.category_affinity[["customer_id", "category", "affinity_norm"]], on=["customer_id", "category"],
                      how="left")
        for c in ["n_als", "n_assoc", "affinity_norm"]:
            df[c] = df[c].fillna(0.0)
        w = self.weights
        df["c_als"] = w["als"] * df["n_als"]
        df["c_association"] = w["association"] * df["n_assoc"]
        df["c_popularity"] = w["popularity"] * df["n_pop"]
        df["c_category_affinity"] = w["category_affinity"] * df["affinity_norm"]
        df["score"] = df[["c_als", "c_association", "c_popularity", "c_category_affinity"]].sum(axis=1)
        df["evidence_type"] = df["evidence_type"].fillna("collaborative_filtering")
        df = df.sort_values(["customer_id", "score"], ascending=[True, False]).groupby("customer_id").head(top_n)
        return df.drop(columns=["category"]).reset_index(drop=True)
