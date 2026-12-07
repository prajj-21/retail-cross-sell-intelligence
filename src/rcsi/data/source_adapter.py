"""Configurable data source adapter -> Bronze.

Reads each entity from the configured source (synthetic landing tables, existing
Delta tables, or CSV/Parquet files), renames columns onto the internal contract,
validates the schema and writes Bronze tables with lineage metadata.

Bronze deliberately keeps source *values* untouched (no type coercion, no
de-duplication) so data quality can be assessed against what the source really sent.
"""
from __future__ import annotations

import difflib
from pathlib import Path

import pandas as pd

from ..common.config import Config, repo_root
from ..common.runtime import RunContext, utcnow
from ..common.storage import TableStore
from .contracts import CONTRACTS, EntityContract


class SchemaValidationError(ValueError):
    """Raised when a source dataset cannot satisfy the internal data contract."""


def _read_source(cfg: Config, store: TableStore, entity: str) -> pd.DataFrame | None:
    src_type = cfg.get("source.type", "synthetic")
    table = (cfg.section("source.tables") or {}).get(entity)
    if not table:
        return None
    if src_type == "synthetic":
        if not store.exists("landing", table):
            return None
        return store.read("landing", table)
    if src_type == "files":
        path = Path(table)
        if not path.is_absolute():
            path = repo_root() / path
        if not path.exists():
            return None
        fmt = cfg.get("source.file_format", "parquet")
        # Read everything as text for CSV: Bronze preserves raw values; Silver casts.
        return pd.read_csv(path, dtype=str, keep_default_na=True) if fmt == "csv" else pd.read_parquet(path)
    if src_type == "delta":
        spark = getattr(store, "spark", None)
        if spark is None:
            from pyspark.sql import SparkSession
            spark = SparkSession.builder.getOrCreate()
        if not spark.catalog.tableExists(table):
            return None
        from ..common.storage import clean_attrs
        return clean_attrs(spark.table(table).toPandas())
    raise ValueError(f"Unsupported source.type '{src_type}'")


def apply_mapping(df: pd.DataFrame, contract: EntityContract, mapping: dict[str, str] | None) -> pd.DataFrame:
    """Rename source columns -> contract columns and validate required columns exist."""
    mapping = mapping or {}
    rename = {src: tgt for tgt, src in mapping.items() if src in df.columns}
    missing_mapped = [f"{tgt} <- {src}" for tgt, src in mapping.items() if src not in df.columns]
    out = df.rename(columns=rename)

    missing = [c for c in contract.required_columns if c not in out.columns]
    if missing:
        hints = []
        for c in missing:
            close = difflib.get_close_matches(c, list(df.columns), n=3, cutoff=0.4)
            hints.append(f"  - '{c}' (closest source columns: {close or 'none'})")
        raise SchemaValidationError(
            f"Source for entity '{contract.entity}' does not satisfy the contract.\n"
            f"Missing required columns:\n" + "\n".join(hints) +
            (f"\nMapped source columns not found: {missing_mapped}" if missing_mapped else "") +
            f"\nAvailable source columns: {list(df.columns)}\n"
            f"Fix: add the mapping under source.column_mapping.{contract.entity} in your config.")

    keep = [c for c in contract.column_names if c in out.columns]
    return out[keep].copy()


def ingest_to_bronze(ctx: RunContext) -> dict[str, int]:
    cfg, store = ctx.cfg, ctx.store
    mapping_all = cfg.section("source.column_mapping") or {}
    counts: dict[str, int] = {}
    for entity, contract in CONTRACTS.items():
        raw = _read_source(cfg, store, entity)
        if raw is None:
            if contract.required_entity:
                raise SchemaValidationError(f"Required entity '{entity}' not found in source "
                                            f"(source.type={cfg.get('source.type')}).")
            ctx.log.warning("Optional entity '%s' not available — downstream features degrade gracefully.", entity)
            continue
        df = apply_mapping(raw, contract, mapping_all.get(entity))
        df["_source_system"] = cfg.get("source.type")
        df["_ingested_at"] = utcnow()
        df["_run_id"] = ctx.run_id
        counts[entity] = store.write(df, "bronze", entity, mode="overwrite")
        ctx.log.info("Bronze %-12s %8d rows", entity, counts[entity])
    return counts
