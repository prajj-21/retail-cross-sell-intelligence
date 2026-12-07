"""Data assessment stage: profile + validate a layer, persist results, enforce the gate."""
from __future__ import annotations

import pandas as pd

from ..common.runtime import RunContext, utcnow
from ..data.contracts import CONTRACTS
from .framework import enforce_gate, profile_table, run_rules
from .rules import bronze_rules, reference_sets, silver_rules


def load_layer(ctx: RunContext, layer: str) -> dict[str, pd.DataFrame]:
    tables = {}
    for entity in CONTRACTS:
        if ctx.store.exists(layer, entity):
            tables[entity] = ctx.store.read(layer, entity)
    return tables


def freshness_row(ctx: RunContext, tx: pd.DataFrame, layer: str) -> dict:
    max_days = int(ctx.cfg.get("quality.freshness_max_days", 45))
    latest = pd.to_datetime(tx["transaction_date"], errors="coerce").max()
    age = (utcnow() - latest).days if pd.notna(latest) else 10 ** 6
    return dict(run_id=ctx.run_id, layer=layer, table_name="transactions", rule_name="data_freshness",
                rule_description=f"Latest transaction is at most {max_days} days old (latest={latest}, age={age}d)",
                severity="high", records_checked=1, failed_records=int(age > max_days),
                failure_pct=float(age > max_days), threshold=0.0, status="PASS" if age <= max_days else "FAIL",
                why_it_matters="Stale data produces recommendations that ignore recent behaviour and seasonality.",
                executed_at=utcnow())


def assess_layer(ctx: RunContext, layer: str = "bronze", enforce: bool = True) -> pd.DataFrame:
    tables = load_layer(ctx, layer)
    refs = reference_sets(tables, max_valid_ts=utcnow() + pd.Timedelta(days=1))
    thresholds = ctx.cfg.section("quality.default_thresholds")
    rules = bronze_rules() if layer == "bronze" else silver_rules()
    results = run_rules(rules, tables, refs, thresholds, layer, ctx.run_id)
    if "transactions" in tables:
        results = pd.concat([results, pd.DataFrame([freshness_row(ctx, tables["transactions"], layer)])],
                            ignore_index=True)
    profiles = pd.concat([profile_table(df, name, layer, ctx.run_id) for name, df in tables.items()],
                         ignore_index=True)
    ctx.store.write(results, "monitoring", "dq_results", mode="append")
    ctx.store.write(profiles, "monitoring", "data_profile", mode="append")
    summary = results["status"].value_counts().to_dict()
    ctx.log.info("DQ %s summary: %s", layer, summary)
    if enforce:
        enforce_gate(results, bool(ctx.cfg.get("quality.stop_on_critical", True)))
    return results
