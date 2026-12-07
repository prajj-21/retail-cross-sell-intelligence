"""Table storage abstraction.

All pipeline modules read and write *logical* tables (``layer`` + ``name``) through
a ``TableStore``. The physical implementation is selected by configuration:

* ``LocalParquetStore``    — <local_root>/<catalog>/<schema>/<table>.parquet
                             (laptop / CI / this POC's verified path)
* ``DatabricksSparkStore`` — Unity Catalog Delta tables via Spark
                             (Lakeflow Jobs and notebooks on Databricks)
* ``DatabricksSqlStore``   — read-only access via a SQL warehouse
                             (Databricks Apps; no Spark in the app container)

Processing logic itself is pandas/numpy. At the POC volume (~100k lines) this runs
comfortably on a single serverless driver and keeps the *same code* usable inside a
Model Serving container. The scale-out path (Spark ALS / FPGrowth) is documented in
docs/low_level_design.md.
"""
from __future__ import annotations

import abc
import os
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import Config, repo_root


class TableNotFoundError(LookupError):
    pass


def clean_attrs(df: pd.DataFrame) -> pd.DataFrame:
    """Drop pandas ``DataFrame.attrs`` metadata.

    On Databricks (Spark Connect) ``toPandas()`` attaches non-JSON objects such as ``PlanMetrics``
    to ``df.attrs``; pandas' ``to_parquet`` then fails trying to JSON-encode them, and attrs also
    propagate through merges. We never use attrs, so they are cleared at every boundary.
    """
    df.attrs = {}
    return df


def to_parquet_safe(df: pd.DataFrame, path, **kw) -> None:
    out = df.copy(deep=False)
    out.attrs = {}
    out.to_parquet(path, index=False, **kw)


class TableStore(abc.ABC):
    def __init__(self, catalog: str, schemas: dict[str, str]):
        self.catalog = catalog
        self.schemas = schemas

    def schema_name(self, layer: str) -> str:
        if layer not in self.schemas:
            raise KeyError(f"Unknown layer '{layer}'. Configured: {sorted(self.schemas)}")
        return self.schemas[layer]

    def fqn(self, layer: str, name: str) -> str:
        return f"{self.catalog}.{self.schema_name(layer)}.{name}"

    @abc.abstractmethod
    def read(self, layer: str, name: str, columns: Iterable[str] | None = None) -> pd.DataFrame: ...

    @abc.abstractmethod
    def write(self, df: pd.DataFrame, layer: str, name: str, mode: str = "overwrite") -> int: ...

    @abc.abstractmethod
    def exists(self, layer: str, name: str) -> bool: ...

    @abc.abstractmethod
    def list_tables(self, layer: str) -> list[str]: ...

    def setup(self) -> None:
        """Create catalog/schemas if the backend supports it (idempotent)."""

    def read_or_empty(self, layer: str, name: str) -> pd.DataFrame:
        try:
            return self.read(layer, name)
        except TableNotFoundError:
            return pd.DataFrame()


# --------------------------------------------------------------------------- local
class LocalParquetStore(TableStore):
    def __init__(self, root: str | os.PathLike, catalog: str, schemas: dict[str, str]):
        super().__init__(catalog, schemas)
        root = Path(root)
        self.root = root if root.is_absolute() else (repo_root() / root)

    def _path(self, layer: str, name: str) -> Path:
        return self.root / self.catalog / self.schema_name(layer) / f"{name}.parquet"

    def setup(self) -> None:
        for layer in self.schemas:
            (self.root / self.catalog / self.schema_name(layer)).mkdir(parents=True, exist_ok=True)

    def read(self, layer, name, columns=None):
        p = self._path(layer, name)
        if not p.exists():
            raise TableNotFoundError(self.fqn(layer, name))
        return pd.read_parquet(p, columns=list(columns) if columns else None)

    def write(self, df, layer, name, mode="overwrite"):
        p = self._path(layer, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        if mode == "append" and p.exists():
            existing = pd.read_parquet(p)
            df = pd.concat([existing, df], ignore_index=True)
        elif mode not in ("overwrite", "append"):
            raise ValueError(f"Unsupported write mode: {mode}")
        tmp = p.with_suffix(".tmp")
        to_parquet_safe(df, tmp)                 # write-then-rename = atomic replace
        tmp.replace(p)
        return len(df)

    def exists(self, layer, name):
        return self._path(layer, name).exists()

    def list_tables(self, layer):
        d = self.root / self.catalog / self.schema_name(layer)
        return sorted(p.stem for p in d.glob("*.parquet")) if d.exists() else []


# ----------------------------------------------------------------------- databricks
class DatabricksSparkStore(TableStore):
    """Unity Catalog Delta tables through the active SparkSession.

    NOTE: written against the public Spark/Delta APIs; NOT executed in the build
    environment of this POC (no workspace access). See BUILD_STATUS.md.
    """

    def __init__(self, catalog: str, schemas: dict[str, str], spark=None, table_format: str = "delta"):
        super().__init__(catalog, schemas)
        self.table_format = table_format     # "delta" on Databricks; "parquet" for local Spark tests
        if spark is None:
            from pyspark.sql import SparkSession
            spark = SparkSession.builder.getOrCreate()
        self.spark = spark

    def setup(self) -> None:
        if self.catalog != "spark_catalog":          # local Spark has a single built-in catalog
            try:
                self.spark.sql(f"CREATE CATALOG IF NOT EXISTS {self.catalog}")
            except Exception as exc:  # noqa: BLE001 - CREATE CATALOG usually needs metastore-admin rights
                if not self.spark.sql(f"SHOW CATALOGS LIKE '{self.catalog}'").count():
                    raise PermissionError(f"Catalog '{self.catalog}' does not exist and could not be created "
                                          f"({exc}). Ask an admin to create it or set RCSI_CATALOG.") from exc
        for layer in self.schemas:
            self.spark.sql(f"CREATE SCHEMA IF NOT EXISTS {self.catalog}.{self.schema_name(layer)}")

    def read(self, layer, name, columns=None):
        if not self.exists(layer, name):
            raise TableNotFoundError(self.fqn(layer, name))
        sdf = self.spark.table(self.fqn(layer, name))
        if columns:
            sdf = sdf.select(*columns)
        return clean_attrs(sdf.toPandas())

    def write(self, df, layer, name, mode="overwrite"):
        df = df.copy()
        for c in df.columns:   # all-null object columns would become VOID type, which Delta rejects
            if df[c].dtype == object and df[c].isna().all():
                df[c] = df[c].astype("string")
        if len(df) == 0:
            from pyspark.sql.types import StringType, StructField, StructType
            sdf = self.spark.createDataFrame([], StructType([StructField(c, StringType()) for c in df.columns]))
        else:
            sdf = self.spark.createDataFrame(df)
        w = sdf.write.format(self.table_format).mode(mode)
        if self.table_format == "delta":
            w = (w.option("overwriteSchema", "true" if mode == "overwrite" else "false")
                 .option("mergeSchema", "true" if mode == "append" else "false"))
        w.saveAsTable(self.fqn(layer, name))
        return len(df)

    def exists(self, layer, name):
        return bool(self.spark.catalog.tableExists(self.fqn(layer, name)))

    def list_tables(self, layer):
        rows = self.spark.sql(f"SHOW TABLES IN {self.catalog}.{self.schema_name(layer)}").collect()
        return sorted(r["tableName"] for r in rows)


class DatabricksSqlStore(TableStore):
    """Read-only store for Databricks Apps using the SQL connector + app OAuth.

    Requires env DATABRICKS_WAREHOUSE_ID (injected through app.yaml resources).
    Not executed in the build environment of this POC (no workspace access).
    """

    def __init__(self, catalog: str, schemas: dict[str, str]):
        super().__init__(catalog, schemas)
        from databricks import sql  # type: ignore
        from databricks.sdk.core import Config as SdkConfig  # type: ignore
        self._sql = sql
        self._cfg = SdkConfig()
        self._http_path = f"/sql/1.0/warehouses/{os.environ['DATABRICKS_WAREHOUSE_ID']}"

    def _query(self, q: str) -> pd.DataFrame:
        with self._sql.connect(server_hostname=self._cfg.host, http_path=self._http_path,
                               credentials_provider=lambda: self._cfg.authenticate) as conn:
            with conn.cursor() as cur:
                cur.execute(q)
                return clean_attrs(cur.fetchall_arrow().to_pandas())

    def read(self, layer, name, columns=None):
        cols = ", ".join(f"`{c}`" for c in columns) if columns else "*"
        try:
            return self._query(f"SELECT {cols} FROM {self.fqn(layer, name)}")
        except Exception as exc:  # noqa: BLE001
            if "TABLE_OR_VIEW_NOT_FOUND" in str(exc):
                raise TableNotFoundError(self.fqn(layer, name)) from exc
            raise

    def write(self, df, layer, name, mode="overwrite"):
        raise PermissionError("DatabricksSqlStore is read-only (used by the app).")

    def exists(self, layer, name):
        return name in self.list_tables(layer)

    def list_tables(self, layer):
        df = self._query(f"SHOW TABLES IN {self.catalog}.{self.schema_name(layer)}")
        return sorted(df["tableName"].tolist()) if len(df) else []


class VolumeSnapshotStore(TableStore):
    """Read-only store over a Parquet snapshot in a Unity Catalog volume, via the Files API.

    Lets the Databricks App work WITHOUT a SQL warehouse: the pipeline's ``export_app_snapshot``
    stage writes <volume>/<catalog>/<schema>/<table>.parquet; the app downloads files on demand.
    Requires the app to have READ VOLUME on the volume (add it as an app resource).
    """

    def __init__(self, root: str, catalog: str, schemas: dict[str, str], client=None):
        super().__init__(catalog, schemas)
        self.root = root.rstrip("/")
        if client is None:
            from databricks.sdk import WorkspaceClient  # type: ignore
            client = WorkspaceClient()
        self.w = client

    def _dir(self, layer: str) -> str:
        return f"{self.root}/{self.catalog}/{self.schema_name(layer)}"

    def read(self, layer, name, columns=None):
        import io
        path = f"{self._dir(layer)}/{name}.parquet"
        try:
            data = self.w.files.download(path).contents.read()
        except Exception as exc:  # noqa: BLE001
            if "NOT_FOUND" in str(exc) or "404" in str(exc) or "does not exist" in str(exc).lower():
                raise TableNotFoundError(f"{self.fqn(layer, name)} (snapshot {path})") from exc
            raise
        return clean_attrs(pd.read_parquet(io.BytesIO(data), columns=list(columns) if columns else None))

    def write(self, df, layer, name, mode="overwrite"):
        raise PermissionError("VolumeSnapshotStore is read-only (used by the app).")

    def exists(self, layer, name):
        return name in self.list_tables(layer)

    def list_tables(self, layer):
        try:
            entries = self.w.files.list_directory_contents(self._dir(layer))
            return sorted(e.name[:-8] for e in entries if e.name and e.name.endswith(".parquet"))
        except Exception:  # noqa: BLE001
            return []


def export_snapshot(store: TableStore, root: str, layers: list[str]) -> dict[str, int]:
    """Copy every table of ``layers`` to <root>/<catalog>/<schema>/<table>.parquet (direct writes,
    no rename, so it works on volume paths)."""
    out = {}
    for layer in layers:
        d = Path(root) / store.catalog / store.schema_name(layer)
        d.mkdir(parents=True, exist_ok=True)
        for t in store.list_tables(layer):
            df = store.read(layer, t)
            to_parquet_safe(df, d / f"{t}.parquet")
            out[f"{layer}.{t}"] = len(df)
    return out


def get_store(cfg: Config, backend: str | None = None, spark=None) -> TableStore:
    backend = backend or cfg.get("storage.backend", "local")
    catalog = cfg.require("storage.catalog")
    schemas = cfg.section("storage.schemas")
    if backend == "local":
        return LocalParquetStore(cfg.get("storage.local_root", "./lakehouse"), catalog, schemas)
    if backend == "databricks":
        return DatabricksSparkStore(catalog, schemas, spark=spark)
    if backend == "databricks_sql":
        return DatabricksSqlStore(catalog, schemas)
    if backend == "databricks_volume":
        return VolumeSnapshotStore(snapshot_root(cfg), catalog, schemas)
    raise ValueError(f"Unknown storage backend '{backend}'")


def snapshot_root(cfg: Config) -> str:
    """/Volumes/<catalog>/<serving schema>/<volume name> — where the app snapshot lives."""
    vol = cfg.get("app_snapshot.volume", "app_snapshot")
    return f"/Volumes/{cfg.require('storage.catalog')}/{cfg.get('storage.schemas.serving')}/{vol}"
