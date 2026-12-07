"""Recommendation execution modes for the Recommendation Studio.

1. LIVE_MODEL  — load the registered champion model (MLflow pyfunc) and run it in-process.
                 Genuine on-demand inference: candidates generated + scored per request.
2. ENDPOINT    — call a serving endpoint (local uvicorn service or Databricks Model Serving)
                 with the MLflow scoring protocol. Configure RCSI_SERVING_URL (+ DATABRICKS_TOKEN)
                 or RCSI_SERVING_ENDPOINT (Databricks SDK auth, e.g. inside Databricks Apps).
3. BATCH       — read precomputed results from serving.recommendations (last batch job).
"""
from __future__ import annotations

import os
import time

import pandas as pd
import streamlit as st

from .data import get_cfg, read

LIVE_MODEL = "Live model inference (registered champion, in-app)"
ENDPOINT = "Serving endpoint (REST)"
BATCH = "Precomputed batch results"


def available_modes() -> list[str]:
    modes = [LIVE_MODEL]
    if os.environ.get("RCSI_SERVING_URL") or os.environ.get("RCSI_SERVING_ENDPOINT"):
        modes.append(ENDPOINT)
    modes.append(BATCH)
    return modes


@st.cache_resource(show_spinner="Loading the registered champion model from MLflow...")
def champion():
    from rcsi.inference.batch import load_champion
    model, version, uri = load_champion(get_cfg())
    return model, version, uri


def run_live(customer_id: str, strategy: str, top_k: int):
    model, version, _ = champion()
    engine = model.unwrap_python_model().engine
    t0 = time.perf_counter()
    recs, excl = engine.recommend([customer_id], strategy=strategy, top_k=top_k, run_id="app-live",
                                  model_version=version, return_exclusions=True)
    return recs, excl, (time.perf_counter() - t0) * 1000


def run_endpoint(customer_id: str, strategy: str, top_k: int):
    body = {"dataframe_records": [{"customer_id": customer_id, "top_k": top_k, "strategy": strategy}]}
    t0 = time.perf_counter()
    if os.environ.get("RCSI_SERVING_URL"):
        import requests
        headers = {"Authorization": f"Bearer {os.environ['DATABRICKS_TOKEN']}"} if os.environ.get("DATABRICKS_TOKEN") else {}
        r = requests.post(os.environ["RCSI_SERVING_URL"], json=body, headers=headers, timeout=60)
        if r.status_code != 200:
            raise RuntimeError(f"Endpoint returned {r.status_code}: {r.text[:300]}")
        preds = r.json()["predictions"]
    else:
        from databricks.sdk import WorkspaceClient
        resp = WorkspaceClient().serving_endpoints.query(name=os.environ["RCSI_SERVING_ENDPOINT"],
                                                         dataframe_records=body["dataframe_records"])
        preds = resp.predictions
    return pd.DataFrame(preds), pd.DataFrame(), (time.perf_counter() - t0) * 1000


def run_batch(customer_id: str, top_k: int):
    recs = read("serving", "recommendations")
    if recs.empty:
        return recs, pd.DataFrame(), 0.0
    r = recs[(recs["customer_id"] == customer_id) & (recs["recommendation_rank"] <= top_k)]
    return r.sort_values("recommendation_rank"), pd.DataFrame(), 0.0
