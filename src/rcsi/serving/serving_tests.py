"""Serving test harness: functional scenarios + latency, recorded in monitoring.serving_tests.

Runs against the local service in-process (FastAPI TestClient — same HTTP stack, no
network) or a remote URL (local uvicorn or a Databricks endpoint invocation URL with a
token from the environment; tokens are never stored in config).
"""
from __future__ import annotations

import os
import statistics
import time

import pandas as pd

from ..common.runtime import RunContext, utcnow


def scenarios(known_customer: str, cold_customer: str | None) -> list[tuple[str, dict, int]]:
    s = [
        ("valid_known_customer", {"dataframe_records": [{"customer_id": known_customer, "top_k": 5}]}, 200),
        ("valid_strategy_override", {"dataframe_records": [{"customer_id": known_customer, "top_k": 3, "strategy": "association"}]}, 200),
        ("batch_of_requests", {"dataframe_records": [{"customer_id": known_customer, "top_k": 5},
                                                     {"customer_id": "C999999", "top_k": 5}]}, 200),
        ("unknown_customer_fallback", {"dataframe_records": [{"customer_id": "C999999", "top_k": 5}]}, 200),
        ("missing_customer_id", {"dataframe_records": [{"top_k": 5}]}, 400),
        ("invalid_top_k", {"dataframe_records": [{"customer_id": known_customer, "top_k": 0}]}, 400),
        ("top_k_too_large", {"dataframe_records": [{"customer_id": known_customer, "top_k": 10_000}]}, 400),
        ("unknown_strategy", {"dataframe_records": [{"customer_id": known_customer, "strategy": "deep_magic"}]}, 400),
        ("empty_request", {"dataframe_records": []}, 400),
        ("malformed_body", {"foo": "bar"}, 400),
    ]
    if cold_customer:
        s.insert(3, ("registered_customer_without_history", {"dataframe_records": [{"customer_id": cold_customer, "top_k": 5}]}, 200))
    return s


def run_serving_tests(ctx: RunContext, client=None, url: str | None = None, n_latency: int = 50) -> pd.DataFrame:
    store = ctx.store
    recs = store.read("serving", "recommendations")
    hist = store.read("gold", "customer_purchase_history")
    known = hist["customer_id"].iloc[0]
    cust = store.read("silver", "customers")
    cold = next(iter(set(cust["customer_id"]) - set(hist["customer_id"])), None)
    headers = {}
    if url and os.environ.get("DATABRICKS_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['DATABRICKS_TOKEN']}"

    def post(body):
        if client is not None:
            return client.post("/invocations", json=body)
        import requests as rq
        return rq.post(url, json=body, headers=headers, timeout=60)

    rows = []
    for name, body, expected in scenarios(known, cold):
        t0 = time.perf_counter()
        r = post(body)
        ms = (time.perf_counter() - t0) * 1000
        detail = ""
        ok = r.status_code == expected
        if r.status_code == 200:
            preds = r.json().get("predictions", [])
            detail = f"{len(preds)} recommendations; reason_codes={sorted({p['reason_code'] for p in preds})}"
            ok = ok and len(preds) > 0
        else:
            detail = r.json().get("message", "")[:200]
        rows.append(dict(run_id=ctx.run_id, target=url or "in-process", scenario=name, expected_status=expected,
                         actual_status=r.status_code, passed=bool(ok), latency_ms=round(ms, 2), detail=detail,
                         tested_at=utcnow()))
    # latency profile on distinct known customers
    sample = recs["customer_id"].drop_duplicates().sample(min(n_latency, recs["customer_id"].nunique()), random_state=1)
    lat, failures = [], 0
    for c in sample:
        t0 = time.perf_counter()
        r = post({"dataframe_records": [{"customer_id": c, "top_k": 10}]})
        lat.append((time.perf_counter() - t0) * 1000)
        failures += int(r.status_code != 200 or not r.json().get("predictions"))
    lat.sort()
    rows.append(dict(run_id=ctx.run_id, target=url or "in-process", scenario=f"latency_profile_n{len(lat)}",
                     expected_status=200, actual_status=200 if failures == 0 else 500, passed=failures == 0,
                     latency_ms=round(statistics.median(lat), 2),
                     detail=f"p50={statistics.median(lat):.1f}ms p95={lat[int(0.95 * (len(lat) - 1))]:.1f}ms max={lat[-1]:.1f}ms failures={failures}",
                     tested_at=utcnow()))
    df = pd.DataFrame(rows)
    store.write(df, "monitoring", "serving_tests", mode="append")
    return df
