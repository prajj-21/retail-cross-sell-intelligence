"""MLflow pyfunc wrapper: the deployable recommender.

Request (MLflow scoring protocol, e.g. Databricks Model Serving):
    {"dataframe_records": [{"customer_id": "C000123", "top_k": 5, "strategy": "hybrid"}]}
``top_k`` and ``strategy`` are optional (defaults: bundle rules / champion strategy).

Response: one row per recommendation, following the recommendation output contract.
Unknown customers receive a popularity fallback (reason_code=global_popularity) — this
is genuine model-side logic, not an error.
"""
from __future__ import annotations

import pandas as pd

try:
    import mlflow.pyfunc
    _Base = mlflow.pyfunc.PythonModel
except ImportError:  # pragma: no cover - allows import without mlflow
    _Base = object

MAX_TOP_K_DEFAULT = 50


class RequestValidationError(ValueError):
    pass


def validate_request(df: pd.DataFrame, strategies, max_top_k: int, default_top_k: int, default_strategy: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    if "customer_id" not in df.columns:
        raise RequestValidationError("Request must contain a 'customer_id' column.")
    if df.empty:
        raise RequestValidationError("Request contains no rows.")
    df = df.copy()
    if df["customer_id"].isna().any() or (df["customer_id"].astype(str).str.strip() == "").any():
        raise RequestValidationError("customer_id must be a non-empty string.")
    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    if "top_k" not in df.columns:
        df["top_k"] = default_top_k
    df["top_k"] = pd.to_numeric(df["top_k"], errors="coerce").fillna(default_top_k)
    if ((df["top_k"] < 1) | (df["top_k"] > max_top_k) | (df["top_k"] % 1 != 0)).any():
        raise RequestValidationError(f"top_k must be an integer between 1 and {max_top_k}.")
    df["top_k"] = df["top_k"].astype(int)
    if "strategy" not in df.columns:
        df["strategy"] = default_strategy
    df["strategy"] = df["strategy"].fillna(default_strategy).astype(str)
    bad = set(df["strategy"]) - set(strategies)
    if bad:
        raise RequestValidationError(f"Unknown strategy {sorted(bad)}. Available: {list(strategies)}")
    return df


class CrossSellRecommenderModel(_Base):
    def load_context(self, context):
        from rcsi.inference.engine import RecommendationEngine
        from rcsi.models.bundle import STRATEGIES, ModelBundle
        self.bundle = ModelBundle.load(context.artifacts["bundle"])
        self.engine = RecommendationEngine(self.bundle)
        self.strategies = STRATEGIES
        cfg = getattr(context, "model_config", None) or {}
        self.max_top_k = int(cfg.get("max_top_k", MAX_TOP_K_DEFAULT))
        self.model_version = str(cfg.get("model_version", self.bundle.meta.get("training_run_id", "unknown")))

    def predict(self, context, model_input, params=None):
        params = params or {}
        req = validate_request(model_input, self.strategies, self.max_top_k,
                               int(self.bundle.rules.get("top_k", 10)), self.bundle.meta.get("default_strategy", "hybrid"))
        frames = []
        for (k, strat), grp in req.groupby(["top_k", "strategy"]):
            frames.append(self.engine.recommend(grp["customer_id"].tolist(), strategy=strat, top_k=int(k),
                                                run_id=str(params.get("run_id", "online")),
                                                model_version=str(params.get("model_version", self.model_version))))
        out = pd.concat(frames, ignore_index=True)
        # JSON-friendly timestamps for REST responses
        for c in ["generated_at", "valid_until"]:
            out[c] = pd.to_datetime(out[c]).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        return out
