"""Local online-inference service (fallback for Databricks Model Serving).

It loads the SAME registered MLflow model (``models:/<name>@champion``) and speaks the
SAME request protocol as a Databricks Model Serving endpoint, so clients (the app, the
test harness) are identical in both environments:

    POST /invocations   {"dataframe_records": [{"customer_id": "C000123", "top_k": 5}]}
                        -> {"predictions": [...], "model_version": "3", "latency_ms": 41.2}
    GET  /health        -> model metadata

This is genuine on-demand model execution: candidates are generated and scored per
request by the pyfunc model — it is NOT a lookup of precomputed batch results.
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .pyfunc_model import RequestValidationError


def parse_payload(payload: dict) -> pd.DataFrame:
    if not isinstance(payload, dict):
        raise RequestValidationError("Body must be a JSON object.")
    if "dataframe_records" in payload:
        return pd.DataFrame(payload["dataframe_records"])
    if "dataframe_split" in payload:
        s = payload["dataframe_split"]
        return pd.DataFrame(s.get("data", []), columns=s.get("columns"))
    if "inputs" in payload:
        return pd.DataFrame(payload["inputs"])
    if "customer_id" in payload:          # convenience single-request form
        return pd.DataFrame([payload])
    raise RequestValidationError("Expected 'dataframe_records', 'dataframe_split', 'inputs' or 'customer_id'.")


def create_app(model, model_version: str, model_uri: str):
    app = FastAPI(title="Retail Cross-Sell Intelligence — local serving", version="1.0")
    py = model.unwrap_python_model()

    @app.get("/health")
    def health():
        b = py.bundle
        return {"status": "ready", "model_uri": model_uri, "model_version": model_version,
                "default_strategy": b.meta.get("default_strategy"), "trained_as_of": str(b.as_of),
                "customers_with_history": int(b.history["customer_id"].nunique()), "mode": "online_model_inference"}

    @app.post("/invocations")
    async def invocations(request: Request):
        t0 = time.perf_counter()
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001
            return JSONResponse({"error_code": "BAD_REQUEST", "message": "Body is not valid JSON."}, status_code=400)
        try:
            df = parse_payload(body)
            out = model.predict(df, params={"model_version": model_version})
        except RequestValidationError as exc:
            return JSONResponse({"error_code": "INVALID_PARAMETER_VALUE", "message": str(exc)}, status_code=400)
        except Exception as exc:  # noqa: BLE001 - mapped to a 400 when it is an input-schema error
            msg = str(exc)
            code = 400 if ("schema" in msg.lower() or "customer_id" in msg) else 500
            return JSONResponse({"error_code": "INVALID_INPUT" if code == 400 else "INTERNAL_ERROR",
                                 "message": msg[:500]}, status_code=code)
        ms = (time.perf_counter() - t0) * 1000
        return JSONResponse({"predictions": out.to_dict(orient="records"), "model_version": model_version,
                             "latency_ms": round(ms, 2)}, headers={"X-Inference-Ms": f"{ms:.2f}"})

    return app


def main(argv=None):
    from ..common.config import load_config
    from ..inference.batch import load_champion
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="demo")
    ap.add_argument("--port", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    model, version, uri = load_champion(cfg)
    import uvicorn
    uvicorn.run(create_app(model, version, uri), host="127.0.0.1", port=a.port or int(cfg.get("serving.local_port", 8765)))


if __name__ == "__main__":
    main()
