"""Pipeline orchestrator — one entry point for local runs, notebooks and Lakeflow Jobs.

    python -m rcsi.pipeline --config smoke_test --job all
    python -m rcsi.pipeline --config demo --job training
    python -m rcsi.pipeline --config demo --stages batch_inference,activation

Every stage is idempotent (overwrite semantics for derived tables, append for run logs),
so failed jobs can be safely re-run. Each stage is recorded in monitoring.pipeline_runs.
"""
from __future__ import annotations

import argparse
import sys
import time

from .common.config import load_config
from .common.runtime import RunContext, get_logger, new_run_id
from .common.storage import get_store


def stage_setup(ctx):
    with ctx.task("setup") as r:
        ctx.store.setup()
        r.message = f"catalog={ctx.store.catalog} schemas={list(ctx.store.schemas.values())}"


def stage_generate_data(ctx):
    with ctx.task("generate_data") as r:
        if ctx.cfg.get("source.type") != "synthetic":
            r.message = "skipped: source.type is not synthetic"
            return
        from data_generator import generate_all, write_to_landing
        counts = write_to_landing(ctx.store, generate_all(ctx.cfg.section("synthetic")))
        r.rows_out = counts.get("transactions", 0)
        r.message = str({k: v for k, v in counts.items() if not k.startswith("synthetic_")})


def stage_ingest_bronze(ctx):
    from .data.source_adapter import ingest_to_bronze
    with ctx.task("ingest_bronze") as r:
        counts = ingest_to_bronze(ctx)
        r.rows_out = sum(counts.values())
        r.message = str(counts)


def _assess(ctx, layer, enforce=True):
    from .quality.assessment import assess_layer
    with ctx.task(f"assess_{layer}") as r:
        res = assess_layer(ctx, layer, enforce=enforce)
        r.rows_in = int(res["records_checked"].sum())
        r.message = str(res["status"].value_counts().to_dict())


def stage_assess_bronze(ctx):
    _assess(ctx, "bronze")


def stage_assess_silver(ctx):
    _assess(ctx, "silver")


def stage_prepare_silver(ctx):
    from .data.prepare import prepare_silver
    with ctx.task("prepare_silver") as r:
        rec = prepare_silver(ctx)
        r.rows_in = int(rec["bronze_rows"].sum())
        r.rows_out = int(rec["silver_rows"].sum())
        r.message = f"quarantined={int(rec['quarantined_rows'].sum())} duplicates={int(rec['exact_duplicates_removed'].sum())}"


def stage_eda(ctx):
    from .analysis.eda import run_eda
    with ctx.task("eda") as r:
        r.rows_out = sum(run_eda(ctx).values())


def stage_features(ctx):
    from .features.gold import build_gold
    with ctx.task("features") as r:
        c = build_gold(ctx)
        r.rows_out = sum(c.values())
        r.message = str(c)


def stage_train(ctx):
    from .models.training import train_and_register
    with ctx.task("train_evaluate_register") as r:
        res = train_and_register(ctx)
        r.message = f"champion={res['champion']} {res['model_name']} v{res['version']} alias={res['alias']}"


def stage_batch_inference(ctx):
    from .inference.batch import run_batch_inference
    with ctx.task("batch_inference") as r:
        m = run_batch_inference(ctx)
        r.rows_in, r.rows_out = m["customers_scored"], m["recommendations"]
        r.message = f"model v{m['model_version']} ({m['strategy']}) coverage={m['customer_coverage']:.3f}"


def stage_activation(ctx):
    from .activation.simulator import run_activation_simulation
    with ctx.task("activation_simulation") as r:
        m = run_activation_simulation(ctx)
        r.rows_out = m["rows"]
        r.message = f"simulated audience customers={m['audience_customers']} (no messages sent)"


def stage_monitoring(ctx):
    from .monitoring.drift import run_monitoring
    with ctx.task("drift_monitoring") as r:
        df = run_monitoring(ctx)
        r.rows_out = len(df)
        r.message = str(df.groupby("scenario")["status"].value_counts().to_dict())


def stage_export_app_snapshot(ctx):
    """Copy result tables to a UC volume so the Databricks App can read them without a SQL warehouse."""
    from .common.storage import export_snapshot, snapshot_root
    with ctx.task("export_app_snapshot") as r:
        if ctx.cfg.get("storage.backend") != "databricks" or not ctx.cfg.get("app_snapshot.enabled", True):
            r.message = "skipped: only needed on Databricks (local app reads the lakehouse directly)"
            return
        cat, sch = ctx.store.catalog, ctx.store.schema_name("serving")
        vol = ctx.cfg.get("app_snapshot.volume", "app_snapshot")
        ctx.store.spark.sql(f"CREATE VOLUME IF NOT EXISTS {cat}.{sch}.{vol}")
        layers = [l for l in ["landing", "silver", "gold", "ml", "serving", "monitoring"]]
        counts = export_snapshot(ctx.store, snapshot_root(ctx.cfg), layers)
        r.rows_out = sum(counts.values())
        r.message = f"{len(counts)} tables -> {snapshot_root(ctx.cfg)}"


STAGES = {
    "setup": stage_setup, "generate_data": stage_generate_data, "ingest_bronze": stage_ingest_bronze,
    "assess_bronze": stage_assess_bronze, "prepare_silver": stage_prepare_silver,
    "assess_silver": stage_assess_silver, "eda": stage_eda, "features": stage_features, "train": stage_train,
    "batch_inference": stage_batch_inference, "activation": stage_activation, "monitoring": stage_monitoring,
    "export_app_snapshot": stage_export_app_snapshot,
}
JOBS = {
    "setup": ["setup", "generate_data", "ingest_bronze"],
    "training": ["assess_bronze", "prepare_silver", "assess_silver", "eda", "features", "train"],
    "inference": ["assess_bronze", "prepare_silver", "assess_silver", "features", "batch_inference", "activation"],
    "monitoring": ["assess_silver", "monitoring", "export_app_snapshot"],
}
JOBS["inference"].append("export_app_snapshot")
JOBS["all"] = JOBS["setup"] + JOBS["training"] + ["batch_inference", "activation", "monitoring", "export_app_snapshot"]


def run(config: str, job: str = "all", stages: list[str] | None = None, run_id: str | None = None,
        backend: str | None = None, spark=None, catalog: str | None = None) -> RunContext:
    cfg = load_config(config)
    if backend:
        cfg = cfg.with_overrides({"storage": {"backend": backend}})
    if catalog:  # bundle variable `catalog` wins over the config file
        cfg = cfg.with_overrides({"storage": {"catalog": catalog}})
    store = get_store(cfg, spark=spark)
    ctx = RunContext(cfg=cfg, store=store, run_id=run_id or new_run_id(job), job_name=job)
    store.setup()
    todo = stages or JOBS[job]
    log = get_logger("rcsi.pipeline")
    log.info("Run %s | env=%s | backend=%s | stages=%s", ctx.run_id, cfg.environment,
             cfg.get("storage.backend"), todo)
    t0 = time.perf_counter()
    for s in todo:
        if s not in STAGES:
            raise ValueError(f"Unknown stage '{s}'. Available: {list(STAGES)}")
        STAGES[s](ctx)
    log.info("Run %s finished in %.1fs", ctx.run_id, time.perf_counter() - t0)
    return ctx


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Retail Cross-Sell Intelligence pipeline")
    ap.add_argument("--config", default="demo", help="config name (configs/<name>.yaml) or path")
    ap.add_argument("--job", default="all", choices=list(JOBS))
    ap.add_argument("--stages", default=None, help="comma-separated stage list (overrides --job)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--backend", default=None, choices=["local", "databricks"])
    ap.add_argument("--catalog", default=None, help="override storage.catalog (Unity Catalog catalog name)")
    ap.add_argument("--schema-prefix", default=None,
                    help="prefix for every POC schema, e.g. rcsi_ (use in shared catalogs)")
    a = ap.parse_args(argv)
    if a.schema_prefix is not None:
        import os
        os.environ["RCSI_SCHEMA_PREFIX"] = a.schema_prefix
    run(a.config, a.job, a.stages.split(",") if a.stages else None, a.run_id, a.backend, catalog=a.catalog)
    return 0


if __name__ == "__main__":
    sys.exit(main())
