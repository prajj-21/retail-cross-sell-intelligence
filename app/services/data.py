"""Data access for the app. Every number shown in the UI is read from pipeline outputs here.

Backends (env RCSI_STORAGE_BACKEND):
  local          -> Parquet lakehouse written by the pipeline (default)
  databricks_sql -> Unity Catalog tables through a SQL warehouse (Databricks Apps)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
for p in (APP_DIR / "_vendor", APP_DIR.parent / "src", APP_DIR.parent):     # repo layout or vendored app bundle
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))
if (APP_DIR.parent / "configs").exists():
    os.environ.setdefault("RCSI_REPO_ROOT", str(APP_DIR.parent))
elif (APP_DIR / "_vendor" / "configs").exists():
    os.environ.setdefault("RCSI_REPO_ROOT", str(APP_DIR / "_vendor"))

from rcsi.common.config import load_config  # noqa: E402
from rcsi.common.storage import TableNotFoundError, get_store  # noqa: E402


@st.cache_resource(show_spinner=False)
def get_cfg():
    cfg = load_config(os.environ.get("RCSI_CONFIG", "demo"))
    # Inside a Databricks App, MLflow/registry calls must target the workspace (UC), not a local store
    if os.environ.get("RCSI_STORAGE_BACKEND", "").startswith("databricks"):
        cfg = cfg.with_overrides({"storage": {"backend": "databricks"}})
    return cfg


@st.cache_resource(show_spinner=False)
def store():
    cfg = get_cfg()
    backend = os.environ.get("RCSI_STORAGE_BACKEND") or cfg.get("storage.backend", "local")
    return get_store(cfg, backend=backend)


@st.cache_data(ttl=300, show_spinner=False)
def read(layer: str, name: str) -> pd.DataFrame:
    """Read a table; returns an empty frame if it does not exist yet (pipeline not run)."""
    try:
        return store().read(layer, name)
    except TableNotFoundError:
        return pd.DataFrame()


def table_name(layer: str, name: str) -> str:
    return store().fqn(layer, name)


@st.cache_data(ttl=300, show_spinner=False)
def list_tables(layer: str) -> list[str]:
    try:
        return store().list_tables(layer)
    except Exception:  # noqa: BLE001
        return []


def latest(df: pd.DataFrame, col: str = "run_id", order_col: str | None = None) -> pd.DataFrame:
    """Rows belonging to the most recent run in an append-only log table."""
    if df.empty or col not in df:
        return df
    if order_col and order_col in df:
        last = df.sort_values(order_col)[col].iloc[-1]
    else:
        last = df[col].iloc[-1]
    return df[df[col] == last]


def kpi_value(name: str, default="—"):
    k = read("gold", "eda_kpis")
    if k.empty:
        return default
    s = k.set_index("metric")["value"]
    return s.get(name, default)
