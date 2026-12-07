"""Smoke tests: the CLI entry point (as Lakeflow Jobs invoke it) and the Spark storage path."""
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_cli_runs_setup_and_training_jobs(tmp_path):
    env = {**os.environ, "RCSI_LOCAL_ROOT": str(tmp_path), "RCSI_MLFLOW_URI": f"sqlite:///{tmp_path}/m.db",
           "RCSI_MLFLOW_ARTIFACTS": str(tmp_path / "art"), "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}",
           "MLFLOW_DISABLE_AGENT_HINT": "1"}
    for job in ["setup", "training", "inference", "monitoring"]:
        r = subprocess.run([sys.executable, "-m", "rcsi.pipeline", "--config", "smoke_test", "--job", job],
                           env=env, cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
    runs = pd.read_parquet(tmp_path / "retail_cross_sell_smoke" / "monitoring" / "pipeline_runs.parquet")
    assert set(runs["job_name"]) == {"setup", "training", "inference", "monitoring"}
    assert (runs["status"] == "SUCCEEDED").all()


def test_cli_rejects_unknown_stage():
    r = subprocess.run([sys.executable, "-m", "rcsi.pipeline", "--config", "smoke_test", "--stages", "nope"],
                       env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}"}, cwd=ROOT, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode != 0 and "Unknown stage" in r.stderr


@pytest.mark.spark
def test_spark_store_roundtrip(tmp_path):
    """Exercises DatabricksSparkStore against a real local SparkSession (parquet instead of Delta)."""
    pyspark = pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    from rcsi.common.storage import DatabricksSparkStore
    spark = (SparkSession.builder.master("local[1]").appName("rcsi-test")
             .config("spark.sql.warehouse.dir", str(tmp_path / "wh")).config("spark.ui.enabled", "false").getOrCreate())
    try:
        st = DatabricksSparkStore("spark_catalog", {"silver": "rcsi_silver"}, spark=spark, table_format="parquet")
        st.setup()
        df = pd.DataFrame({"customer_id": ["C1", "C2"], "spend": [10.5, 20.0]})
        assert st.write(df, "silver", "t") == 2
        assert st.exists("silver", "t") and "t" in st.list_tables("silver")
        st.write(df, "silver", "t", mode="append")
        assert len(st.read("silver", "t")) == 4
        assert list(st.read("silver", "t", columns=["spend"]).columns) == ["spend"]
        st.write(df.head(0), "silver", "empty")
        assert st.exists("silver", "empty")
    finally:
        spark.stop()
