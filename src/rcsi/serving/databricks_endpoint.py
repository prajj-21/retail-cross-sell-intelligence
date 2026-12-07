"""Deploy / query the champion model on Databricks Model Serving.

    python -m rcsi.serving.databricks_endpoint deploy --config demo
    python -m rcsi.serving.databricks_endpoint query  --config demo --customer C000123 --top-k 5

Uses the Databricks SDK with the ambient auth (notebook, job, CLI profile or app service
principal). Requires CAN_MANAGE on the endpoint and EXECUTE on the UC model.

STATUS: written against the public databricks-sdk ServingEndpoints API. It was NOT executed
while building this POC because no workspace was available (see BUILD_STATUS.md).
Why serving works for this model: the pyfunc only needs pandas/numpy/scipy/pyarrow and the
bundled factor matrices — no Spark session is required inside the serving container.
"""
from __future__ import annotations

import argparse
import json
import time


def deploy(cfg, version: str | None = None):
    import mlflow
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

    from ..common.mlflow_utils import registered_model_name, setup_mlflow
    setup_mlflow(cfg, "databricks")
    name = registered_model_name(cfg, "databricks")
    if version is None:
        version = mlflow.tracking.MlflowClient().get_model_version_by_alias(
            name, cfg.get("mlflow.champion_alias", "champion")).version
    w = WorkspaceClient()
    endpoint = cfg.get("serving.endpoint_name")
    entity = ServedEntityInput(entity_name=name, entity_version=str(version),
                               workload_size=cfg.get("serving.workload_size", "Small"),
                               scale_to_zero_enabled=bool(cfg.get("serving.scale_to_zero_enabled", True)))
    existing = {e.name for e in w.serving_endpoints.list()}
    if endpoint in existing:
        w.serving_endpoints.update_config_and_wait(name=endpoint, served_entities=[entity])
    else:
        w.serving_endpoints.create_and_wait(name=endpoint, config=EndpointCoreConfigInput(served_entities=[entity]))
    return endpoint, version


def query(cfg, customer_id: str, top_k: int = 5, strategy: str | None = None) -> dict:
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    rec = {"customer_id": customer_id, "top_k": top_k}
    if strategy:
        rec["strategy"] = strategy
    t0 = time.perf_counter()
    resp = w.serving_endpoints.query(name=cfg.get("serving.endpoint_name"), dataframe_records=[rec])
    return {"predictions": resp.predictions, "latency_ms": (time.perf_counter() - t0) * 1000}


def main(argv=None):
    from ..common.config import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["deploy", "query"])
    ap.add_argument("--config", default="demo")
    ap.add_argument("--version", default=None)
    ap.add_argument("--customer", default=None)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--catalog", default=None)
    ap.add_argument("--schema-prefix", default=None)
    a = ap.parse_args(argv)
    if a.schema_prefix is not None:
        import os
        os.environ["RCSI_SCHEMA_PREFIX"] = a.schema_prefix
    cfg = load_config(a.config, {"storage": {"backend": "databricks", **({"catalog": a.catalog} if a.catalog else {})}})
    if a.action == "deploy":
        print(deploy(cfg, a.version))
    else:
        print(json.dumps(query(cfg, a.customer, a.top_k), indent=2, default=str))


if __name__ == "__main__":
    main()
