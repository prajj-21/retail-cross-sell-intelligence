"""Run the serving test harness.

    python scripts/test_serving.py --config demo                 # in-process local service
    python scripts/test_serving.py --config demo --url http://127.0.0.1:8765/invocations
    DATABRICKS_TOKEN=... python scripts/test_serving.py --config demo \
        --url https://<workspace>/serving-endpoints/rcsi-cross-sell-recommender/invocations
"""
import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parents[1])]

from rcsi.common.config import load_config  # noqa: E402
from rcsi.common.runtime import RunContext, new_run_id  # noqa: E402
from rcsi.common.storage import get_store  # noqa: E402
from rcsi.serving.serving_tests import run_serving_tests  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="demo")
    ap.add_argument("--url", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ctx = RunContext(cfg, get_store(cfg), new_run_id("serving-test"), "serving_tests")
    client = None
    if not a.url:
        from fastapi.testclient import TestClient
        from rcsi.inference.batch import load_champion
        from rcsi.serving.api import create_app
        model, version, uri = load_champion(cfg)
        client = TestClient(create_app(model, version, uri))
    with ctx.task("serving_tests") as r:
        df = run_serving_tests(ctx, client=client, url=a.url)
        r.message = f"{int(df['passed'].sum())}/{len(df)} passed"
        failed = df[~df["passed"]]
    print(df[["scenario", "expected_status", "actual_status", "passed", "latency_ms", "detail"]].to_string(index=False))
    if len(failed):
        # recorded as FAILED in monitoring.pipeline_runs by re-raising inside a task context
        with ctx.task("serving_tests_assert"):
            raise AssertionError(f"{len(failed)} serving scenario(s) failed: {failed['scenario'].tolist()}")
    sys.exit(0)
