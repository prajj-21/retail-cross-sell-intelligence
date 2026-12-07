"""Common recommender interface.

Every model implements the same lifecycle so the engine, evaluation and serving code
never depend on a specific algorithm:

    fit(TrainingData) -> self
    candidates(customer_ids, top_n, exclude_owned) -> DataFrame[customer_id, product_id, score, ...]
    save(dir) / load(dir)
    params -> dict (logged to MLflow)

Each model converts the common ``TrainingData`` into its own input format internally
(baskets for association rules, a sparse confidence matrix for ALS, counts for popularity)
— these are the "model-specific adapters".
"""
from __future__ import annotations

import abc
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass
class TrainingData:
    as_of: pd.Timestamp
    transactions: pd.DataFrame          # silver transactions strictly before as_of
    products: pd.DataFrame              # silver products (catalogue)
    customers: pd.DataFrame             # silver customers registered before as_of
    interactions: pd.DataFrame          # gold customer_product_interactions as of as_of
    category_affinity: pd.DataFrame     # gold customer_category_affinity as of as_of
    meta: dict = field(default_factory=dict)


class Recommender(abc.ABC):
    name: str = "base"

    @abc.abstractmethod
    def fit(self, td: TrainingData) -> "Recommender": ...

    @abc.abstractmethod
    def candidates(self, customer_ids, top_n: int, owned: pd.DataFrame | None = None) -> pd.DataFrame:
        """Return scored candidates. ``owned`` = (customer_id, product_id) pairs to skip."""

    @property
    def params(self) -> dict:
        return {}

    # --------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "params.json").write_text(json.dumps(self.params, default=str, indent=2))
        self._save(path)

    @classmethod
    def load(cls, path: str | Path) -> "Recommender":
        path = Path(path)
        obj = cls(**json.loads((path / "params.json").read_text()))
        obj._load(path)
        return obj

    def _save(self, path: Path) -> None: ...

    def _load(self, path: Path) -> None: ...
