"""Model approval / promotion.

Default flow: training registers a version and sets @champion automatically when guardrails pass.
With ``mlflow.require_manual_approval: true`` training sets @challenger instead, and a human
promotes it after review:

    python -m rcsi.models.registry --config demo --list
    python -m rcsi.models.registry --config demo --promote 3 --approver "jane.doe" --note "reviewed metrics"
"""
from __future__ import annotations

import argparse

import pandas as pd

from ..common.mlflow_utils import registered_model_name, setup_mlflow
from ..common.runtime import utcnow


def list_versions(cfg) -> pd.DataFrame:
    import mlflow
    setup_mlflow(cfg)
    name = registered_model_name(cfg)
    c = mlflow.tracking.MlflowClient()
    rows = []
    for mv in c.search_model_versions(f"name='{name}'"):
        full = c.get_model_version(name, mv.version)
        rows.append(dict(version=int(mv.version), aliases=",".join(getattr(full, "aliases", []) or []),
                         default_strategy=full.tags.get("default_strategy"), run_id=mv.run_id,
                         created=pd.to_datetime(mv.creation_timestamp, unit="ms"), **{k: v for k, v in full.tags.items()
                                                                                     if k.startswith("validation_")}))
    return pd.DataFrame(rows).sort_values("version", ascending=False)


def promote(cfg, store, version: str, approver: str, note: str = "") -> None:
    import mlflow
    setup_mlflow(cfg)
    name = registered_model_name(cfg)
    c = mlflow.tracking.MlflowClient()
    alias = cfg.get("mlflow.champion_alias", "champion")
    c.set_registered_model_alias(name, alias, str(version))
    c.set_model_version_tag(name, str(version), "approved_by", approver)
    c.set_model_version_tag(name, str(version), "approval_note", note[:500])
    mv = c.get_model_version(name, str(version))
    store.write(pd.DataFrame([dict(registered_model=name, version=str(version), alias=alias,
                                   default_strategy=mv.tags.get("default_strategy"), mlflow_run_id=mv.run_id,
                                   training_run_id=f"manual-approval:{approver}", dataset_version=mv.tags.get("dataset_version"),
                                   data_end=pd.NaT, registered_at=utcnow(), als_params="", hybrid_weights="")]),
                "ml", "model_registry_log", mode="append")


def main(argv=None):
    from ..common.config import load_config
    from ..common.storage import get_store
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="demo")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--promote", default=None)
    ap.add_argument("--approver", default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.promote:
        if not a.approver:
            ap.error("--approver is required to promote a model version")
        promote(cfg, get_store(cfg), a.promote, a.approver, a.note)
    print(list_versions(cfg).to_string(index=False))


if __name__ == "__main__":
    main()
