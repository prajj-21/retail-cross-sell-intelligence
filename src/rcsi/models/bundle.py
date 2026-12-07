"""ModelBundle: everything the recommendation engine needs, as one versionable unit.

The bundle is what gets logged to MLflow and registered in Unity Catalog. It contains
the fitted component models plus the small reference tables required at inference time
(product catalogue + availability, customer segment attributes, purchase history,
category affinity). It is pure pandas/numpy, so it runs identically in batch jobs,
in the Streamlit app and inside a Model Serving container.

Production note: the embedded history is a snapshot taken at training time. In a
production system this would be read from an online feature store (e.g. Lakebase /
online tables) at request time; see docs/low_level_design.md.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..common.config import Config
from ..features.build import (SilverData, customer_category_affinity, customer_product_interactions,
                              product_features)
from .als import ALSRecommender
from .association import AssociationRecommender
from ..common.storage import to_parquet_safe
from .base import TrainingData
from .hybrid import HybridRecommender
from .popularity import PopularityRecommender

STRATEGIES = ("popularity", "association", "als", "hybrid")


@dataclass
class ModelBundle:
    as_of: pd.Timestamp
    products: pd.DataFrame
    customers: pd.DataFrame
    history: pd.DataFrame
    category_affinity: pd.DataFrame
    popularity: PopularityRecommender
    association: AssociationRecommender
    als: ALSRecommender
    hybrid_weights: dict
    rules: dict
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ models
    def model(self, strategy: str):
        if strategy == "popularity":
            return self.popularity
        if strategy == "association":
            return self.association
        if strategy == "als":
            return self.als
        if strategy == "hybrid":
            return HybridRecommender(self.hybrid_weights, **self.meta.get("candidate_sizes", {})).attach(
                self.als, self.association, self.popularity, self.category_affinity, self.products)
        raise ValueError(f"Unknown strategy '{strategy}'. Available: {STRATEGIES}")

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
        for name in ["products", "customers", "history", "category_affinity"]:
            to_parquet_safe(getattr(self, name), path / f"{name}.parquet")
        self.popularity.save(path / "popularity")
        self.association.save(path / "association")
        self.als.save(path / "als")
        (path / "bundle.json").write_text(json.dumps(dict(as_of=str(self.as_of), hybrid_weights=self.hybrid_weights,
                                                          rules=self.rules, meta=self.meta), indent=2, default=str))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ModelBundle":
        path = Path(path)
        info = json.loads((path / "bundle.json").read_text())
        rd = lambda n: pd.read_parquet(path / f"{n}.parquet")  # noqa: E731
        return cls(as_of=pd.Timestamp(info["as_of"]), products=rd("products"), customers=rd("customers"),
                   history=rd("history"), category_affinity=rd("category_affinity"),
                   popularity=PopularityRecommender.load(path / "popularity"),
                   association=AssociationRecommender.load(path / "association"),
                   als=ALSRecommender.load(path / "als"), hybrid_weights=info["hybrid_weights"],
                   rules=info["rules"], meta=info["meta"])


def training_data(sd: SilverData, as_of: pd.Timestamp, cfg: Config) -> TrainingData:
    """Point-in-time slice of Silver + engineered features for a given cutoff."""
    tx = sd.transactions[pd.to_datetime(sd.transactions["transaction_date"]) < as_of]
    cust = sd.customers[pd.to_datetime(sd.customers["registration_date"]) < as_of]
    feats = cfg.section("features")
    return TrainingData(as_of=as_of, transactions=tx, products=sd.products, customers=cust,
                        interactions=customer_product_interactions(sd, as_of, feats),
                        category_affinity=customer_category_affinity(sd, as_of, feats.get("recency_half_life_days", 90)))


def build_bundle(sd: SilverData, as_of: pd.Timestamp, cfg: Config, als_params: dict | None = None,
                 hybrid_weights: dict | None = None, td: TrainingData | None = None,
                 default_strategy: str = "hybrid") -> tuple[ModelBundle, dict]:
    """Fit all component models at ``as_of`` and assemble a bundle. Returns (bundle, timings)."""
    import time
    td = td or training_data(sd, as_of, cfg)
    timings = {}
    t = time.perf_counter()
    pop = PopularityRecommender(**cfg.section("models.popularity")).fit(td)
    timings["popularity"] = time.perf_counter() - t
    t = time.perf_counter()
    assoc = AssociationRecommender(**cfg.section("models.association"),
                                   blocked_category_pairs=cfg.get("recommendation.blocked_category_pairs", [])).fit(td)
    timings["association"] = time.perf_counter() - t
    t = time.perf_counter()
    base_als = {k: v for k, v in cfg.section("models.als").items() if k != "tuning_grid"}
    als = ALSRecommender(**{**base_als, **(als_params or {})}).fit(td)
    timings["als"] = time.perf_counter() - t

    pf = product_features(sd, as_of)
    products = pf[["product_id", "product_name", "category", "subcategory", "brand", "price", "price_segment",
                   "active_status", "is_available", "available_quantity_total", "recent_buyers"]].copy()
    cust_cols = [c for c in ["customer_id", "region", "age_group", "loyalty_tier", "whatsapp_opt_in", "city"]
                 if c in sd.customers.columns]
    hist = td.interactions[["customer_id", "product_id", "purchase_count", "last_purchase_date", "decayed_quantity",
                            "is_purchased", "strength"]].copy()
    bundle = ModelBundle(
        as_of=as_of, products=products, customers=sd.customers[cust_cols].copy(), history=hist,
        category_affinity=td.category_affinity[["customer_id", "category", "affinity", "spend_share", "affinity_rank"]],
        popularity=pop, association=assoc, als=als,
        hybrid_weights=dict(hybrid_weights or cfg.get("models.hybrid.weights")),
        rules=cfg.section("recommendation"),
        meta=dict(default_strategy=default_strategy, popularity_lookback_days=pop.lookback_days,
                  candidate_sizes=dict(als_top_n=cfg.get("models.candidates.als_top_n", 100),
                                       association_top_n=cfg.get("models.candidates.association_top_n", 100),
                                       popularity_top_n=cfg.get("models.candidates.popularity_top_n", 50)),
                  training_rows=int(len(td.transactions)), training_customers=int(td.interactions["customer_id"].nunique())))
    return bundle, timings
