"""Popularity baseline (global and segment-level).

score(product) = distinct buyers in the trailing ``lookback_days`` / max over products

Segment popularity (region x age_group) is the cold-start fallback: it uses only
customer attributes known at registration, so it is available for brand-new customers.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..common.storage import to_parquet_safe
from .base import Recommender, TrainingData


class PopularityRecommender(Recommender):
    name = "popularity"

    def __init__(self, lookback_days: int = 90, segment_columns: list | None = None, min_segment_buyers: int = 3):
        self.lookback_days = lookback_days
        self.segment_columns = list(segment_columns or ["region", "age_group"])
        self.min_segment_buyers = min_segment_buyers
        self.global_scores = pd.DataFrame()
        self.segment_scores = pd.DataFrame()
        self.customer_segments = pd.DataFrame()

    @property
    def params(self) -> dict:
        return dict(lookback_days=self.lookback_days, segment_columns=self.segment_columns,
                    min_segment_buyers=self.min_segment_buyers)

    def fit(self, td: TrainingData) -> "PopularityRecommender":
        tx = td.transactions
        recent = tx[pd.to_datetime(tx["transaction_date"]) >= td.as_of - pd.Timedelta(days=self.lookback_days)]
        g = recent.groupby("product_id")["customer_id"].nunique().rename("buyers").reset_index()
        g["score"] = g["buyers"] / max(1, g["buyers"].max())
        self.global_scores = g.sort_values("score", ascending=False).reset_index(drop=True)

        seg = td.customers[["customer_id"] + self.segment_columns]
        r = recent.merge(seg, on="customer_id")
        s = r.groupby(self.segment_columns + ["product_id"])["customer_id"].nunique().rename("buyers").reset_index()
        s = s[s["buyers"] >= self.min_segment_buyers]
        s["score"] = s["buyers"] / s.groupby(self.segment_columns)["buyers"].transform("max")
        self.segment_scores = s.sort_values(self.segment_columns + ["score"], ascending=[True] * len(self.segment_columns) + [False])
        self.customer_segments = seg.reset_index(drop=True)
        return self

    def _exclude(self, df: pd.DataFrame, owned: pd.DataFrame | None) -> pd.DataFrame:
        if owned is None or owned.empty:
            return df
        df = df.merge(owned[["customer_id", "product_id"]].assign(_own=1), on=["customer_id", "product_id"], how="left")
        return df[df["_own"].isna()].drop(columns="_own")

    def candidates(self, customer_ids, top_n: int = 50, owned: pd.DataFrame | None = None) -> pd.DataFrame:
        ids = pd.DataFrame({"customer_id": pd.unique(pd.Series(list(customer_ids)))})
        pool = self.global_scores.head(top_n + 100)[["product_id", "score"]]
        df = ids.merge(pool, how="cross")
        df = self._exclude(df, owned)
        df = df.sort_values(["customer_id", "score"], ascending=[True, False]).groupby("customer_id").head(top_n)
        df["evidence_type"] = "global_popularity"
        return df.reset_index(drop=True)

    def segment_candidates(self, customers: pd.DataFrame, top_n: int = 50, owned: pd.DataFrame | None = None) -> pd.DataFrame:
        """Cold-start fallback: popularity within the customer's segment, topped up with global popularity."""
        cols = [c for c in self.segment_columns if c in customers.columns]
        c = customers[["customer_id"] + cols].drop_duplicates("customer_id")
        seg = c.merge(self.segment_scores, on=cols, how="inner")[["customer_id", "product_id", "score"]]
        seg = self._exclude(seg, owned).assign(evidence_type="segment_popularity")
        glob = self.candidates(c["customer_id"], top_n, owned)
        glob["score"] = glob["score"] * 0.5            # rank global below segment evidence
        df = pd.concat([seg, glob], ignore_index=True).drop_duplicates(["customer_id", "product_id"], keep="first")
        return (df.sort_values(["customer_id", "score"], ascending=[True, False])
                .groupby("customer_id").head(top_n).reset_index(drop=True))

    def _save(self, path: Path) -> None:
        to_parquet_safe(self.global_scores, path / "global_scores.parquet")
        to_parquet_safe(self.segment_scores, path / "segment_scores.parquet")

    def _load(self, path: Path) -> None:
        self.global_scores = pd.read_parquet(path / "global_scores.parquet")
        self.segment_scores = pd.read_parquet(path / "segment_scores.parquet")
