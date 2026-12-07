"""MLflow environment setup for local (SQLite + file artifacts) and Databricks (UC registry)."""
from __future__ import annotations

from pathlib import Path

from .config import Config, repo_root


def _abs_sqlite(uri: str) -> str:
    prefix = "sqlite:///"
    if uri.startswith(prefix) and not uri[len(prefix):].startswith("/"):
        p = repo_root() / uri[len(prefix):]
        p.parent.mkdir(parents=True, exist_ok=True)
        return prefix + str(p)
    return uri


def registered_model_name(cfg: Config, backend: str | None = None) -> str:
    backend = backend or cfg.get("storage.backend", "local")
    name = cfg.get("mlflow.model_name", "cross_sell_recommender")
    if backend == "databricks":
        return f"{cfg.require('storage.catalog')}.{cfg.get('storage.schemas.ml', 'ml')}.{name}"
    return name


def setup_mlflow(cfg: Config, backend: str | None = None) -> str:
    """Configure tracking + registry; returns the experiment id."""
    import mlflow
    backend = backend or cfg.get("storage.backend", "local")
    if backend == "databricks":
        mlflow.set_tracking_uri("databricks")
        mlflow.set_registry_uri("databricks-uc")
        exp_name = cfg.get("mlflow.databricks_experiment_path")
        exp = mlflow.set_experiment(exp_name)
        return exp.experiment_id
    uri = _abs_sqlite(cfg.get("mlflow.local_tracking_uri", "sqlite:///lakehouse/mlflow.db"))
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    exp_name = cfg.get("mlflow.experiment_name", "retail-cross-sell-intelligence")
    art = Path(cfg.get("mlflow.local_artifact_root", "./lakehouse/mlartifacts"))
    art = art if art.is_absolute() else repo_root() / art
    art.mkdir(parents=True, exist_ok=True)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(exp_name)
    exp_id = exp.experiment_id if exp else client.create_experiment(exp_name, artifact_location=art.as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id
