"""Batch inference: champion model -> Top-K for all eligible customers -> validated Delta output."""
from __future__ import annotations

import time

import pandas as pd

from ..common.mlflow_utils import registered_model_name, setup_mlflow
from ..common.runtime import RunContext, utcnow
from .engine import OUTPUT_COLUMNS


class OutputValidationError(RuntimeError):
    pass


def load_champion(cfg, backend: str | None = None, alias: str | None = None):
    """Load the aliased registered model. Returns (pyfunc_model, version, uri)."""
    import mlflow
    setup_mlflow(cfg, backend)
    name = registered_model_name(cfg, backend)
    alias = alias or cfg.get("mlflow.champion_alias", "champion")
    client = mlflow.tracking.MlflowClient()
    mv = client.get_model_version_by_alias(name, alias)
    uri = f"models:/{name}@{alias}"
    return mlflow.pyfunc.load_model(uri), str(mv.version), uri


def validate_output(recs: pd.DataFrame, bundle, top_k: int, run_id: str) -> pd.DataFrame:
    """Contract + business-rule assertions on the published output."""
    p = bundle.products.set_index("product_id")
    owned = bundle.history[bundle.history["is_purchased"]][["customer_id", "product_id"]]
    m = recs.merge(owned.rename(columns={"product_id": "recommended_entity_id"}).assign(_o=1),
                   on=["customer_id", "recommended_entity_id"], how="left")
    prod = p.reindex(recs["recommended_entity_id"])
    checks = [
        ("contract_columns_present", "All output-contract columns exist", int(len(set(OUTPUT_COLUMNS) - set(recs.columns)))),
        ("no_duplicate_recommendations", "No duplicate (customer, product)",
         int(recs.duplicated(["customer_id", "recommended_entity_id"]).sum())),
        ("ranks_contiguous", "Ranks are 1..n per customer",
         int((recs.groupby("customer_id")["recommendation_rank"].apply(lambda s: list(s.sort_values()) != list(range(1, len(s) + 1)))).sum())),
        ("max_top_k", f"At most {top_k} recommendations per customer",
         int((recs.groupby("customer_id").size() > top_k).sum())),
        ("no_owned_products", "No previously purchased product recommended",
         int(m["_o"].notna().sum()) if bundle.rules.get("exclude_purchased", True) else 0),
        ("no_inactive_products", "No inactive product recommended", int((~prod["active_status"].astype(bool)).sum())),
        ("no_unavailable_products", "No out-of-stock product recommended",
         int((~prod["is_available"].astype(bool)).sum()) if bundle.rules.get("require_availability", True) else 0),
        ("score_range", "0 < score <= 1", int((~recs["recommendation_score"].between(1e-9, 1.0)).sum())),
        ("reason_present", "Every recommendation has a reason", int(recs["recommendation_reason"].isna().sum())),
    ]
    df = pd.DataFrame([dict(run_id=run_id, check_name=n, description=d, failed_records=f,
                            status="PASS" if f == 0 else "FAIL", checked_at=utcnow()) for n, d, f in checks])
    return df


def run_batch_inference(ctx: RunContext) -> dict:
    cfg, store = ctx.cfg, ctx.store
    t0 = time.perf_counter()
    model, version, uri = load_champion(cfg)
    py = model.unwrap_python_model()
    engine, bundle = py.engine, py.bundle
    strategy = bundle.meta.get("default_strategy", "hybrid")
    top_k = int(cfg.get("recommendation.top_k", 10))
    customers = store.read("silver", "customers")["customer_id"]
    recs, excl = engine.recommend(customers, strategy=strategy, top_k=top_k, run_id=ctx.run_id,
                                  model_version=version, return_exclusions=True)
    dur = time.perf_counter() - t0
    val = validate_output(recs, bundle, top_k, ctx.run_id)
    store.write(val, "monitoring", "output_validation", mode="append")
    if (val["status"] == "FAIL").any():
        raise OutputValidationError(f"Recommendation output validation failed:\n{val[val['status'] == 'FAIL']}")

    store.write(recs, "serving", "recommendations", mode="overwrite")          # latest published signals
    store.write(recs, "serving", "recommendations_history", mode="append")     # for score-drift monitoring
    ex = excl.groupby("exclusion_reason").size().rename("excluded_candidates").reset_index()
    ex["run_id"], ex["evaluated_at"] = ctx.run_id, utcnow()
    store.write(ex, "monitoring", "rule_exclusions", mode="append")
    n_c = len(customers)
    metrics = dict(run_id=ctx.run_id, model_uri=uri, model_version=version, strategy=strategy,
                   customers_scored=n_c, customers_with_recs=int(recs["customer_id"].nunique()),
                   customer_coverage=float(recs["customer_id"].nunique() / max(1, n_c)),
                   recommendations=len(recs), avg_recs_per_customer=float(len(recs) / max(1, recs["customer_id"].nunique())),
                   model_share=float((recs["recommendation_source"] == "model").mean()),
                   fallback_share=float((recs["recommendation_source"] == "fallback").mean()),
                   distinct_products=int(recs["recommended_entity_id"].nunique()),
                   catalog_coverage=float(recs["recommended_entity_id"].nunique() / max(1, len(bundle.products))),
                   score_mean=float(recs["recommendation_score"].mean()),
                   score_p50=float(recs["recommendation_score"].median()),
                   eligible_share=float(recs["is_eligible"].mean()), duration_seconds=dur, executed_at=utcnow())
    store.write(pd.DataFrame([metrics]), "monitoring", "batch_metrics", mode="append")
    ctx.log.info("Batch inference v%s (%s): %d recs for %d customers in %.1fs", version, strategy, len(recs),
                 metrics["customers_with_recs"], dur)
    return metrics
