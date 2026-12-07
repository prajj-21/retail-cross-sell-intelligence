"""End-to-end pipeline tests (smoke volumes) in an isolated temporary lakehouse + MLflow store."""
import pandas as pd
import pytest

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def iso_env(tmp_path_factory, monkeypatch_module):
    root = tmp_path_factory.mktemp("lake")
    monkeypatch_module.setenv("RCSI_LOCAL_ROOT", str(root))
    monkeypatch_module.setenv("RCSI_MLFLOW_URI", f"sqlite:///{root}/mlflow.db")
    monkeypatch_module.setenv("RCSI_MLFLOW_ARTIFACTS", str(root / "mlartifacts"))
    monkeypatch_module.setenv("RCSI_EXTERNAL_DIR", str(root / "_external"))
    return root


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def smoke_run(iso_env):
    from rcsi.pipeline import run
    return run("smoke_test", "all")


def test_full_pipeline_produces_all_layers(smoke_run):
    s = smoke_run.store
    for layer, table in [("bronze", "transactions"), ("silver", "transactions"), ("silver", "quarantine_transactions"),
                         ("gold", "customer_features"), ("gold", "product_associations"), ("ml", "model_evaluation"),
                         ("ml", "model_selection"), ("serving", "recommendations"), ("serving", "activation_audience"),
                         ("monitoring", "dq_results"), ("monitoring", "drift_results"), ("monitoring", "pipeline_runs")]:
        assert s.exists(layer, table), f"{layer}.{table} missing"
    runs = s.read("monitoring", "pipeline_runs")
    assert (runs["status"] == "SUCCEEDED").all()
    assert s.read("monitoring", "reconciliation")["reconciled"].all()


def test_injected_defects_detected_and_quarantined(smoke_run):
    s = smoke_run.store
    dq = s.read("monitoring", "dq_results")
    bronze = dq[dq["layer"] == "bronze"].set_index(["table_name", "rule_name"])
    assert bronze.loc[("transactions", "no_exact_duplicates"), "failed_records"] > 0
    assert bronze.loc[("transactions", "product_fk_valid"), "failed_records"] > 0
    assert (dq[dq["layer"] == "silver"]["status"] == "PASS").all()


def test_model_registered_and_metrics_real(smoke_run):
    import mlflow
    from rcsi.common.mlflow_utils import setup_mlflow
    setup_mlflow(smoke_run.cfg)
    mv = mlflow.tracking.MlflowClient().get_model_version_by_alias("cross_sell_recommender", "champion")
    assert int(mv.version) >= 1
    ev = smoke_run.store.read("ml", "model_evaluation")
    assert set(ev["model_name"]) == {"popularity", "association", "als", "hybrid"}
    assert set(ev["window"]) == {"validation", "test"}
    assert ev[ev["metric"] == "ndcg_at_10"]["value"].between(0, 1).all()


def test_batch_rerun_is_idempotent(smoke_run):
    from rcsi.pipeline import run
    before = smoke_run.store.read("serving", "recommendations")
    ctx = run("smoke_test", stages=["batch_inference"])
    after = ctx.store.read("serving", "recommendations")
    assert len(after) == len(before)
    cols = ["customer_id", "recommended_entity_id", "recommendation_rank"]
    pd.testing.assert_frame_equal(before[cols].reset_index(drop=True), after[cols].reset_index(drop=True))
    assert (ctx.store.read("monitoring", "output_validation")["status"] == "PASS").all()
    # second batch enables actual prediction-drift evaluation
    run("smoke_test", stages=["monitoring"])
    dr = ctx.store.read("monitoring", "drift_results")
    pred = dr[(dr["drift_type"] == "prediction") & (dr["status"] != "NOT_EVALUATED")]
    assert len(pred) and pred["value"].abs().max() < 0.01    # same model + data => no prediction drift


def test_online_serving_api(smoke_run):
    from fastapi.testclient import TestClient
    from rcsi.inference.batch import load_champion
    from rcsi.serving.api import create_app
    model, version, uri = load_champion(smoke_run.cfg)
    c = TestClient(create_app(model, version, uri))
    assert c.get("/health").json()["status"] == "ready"
    cid = smoke_run.store.read("serving", "recommendations")["customer_id"].iloc[0]
    r = c.post("/invocations", json={"dataframe_records": [{"customer_id": cid, "top_k": 3}]})
    assert r.status_code == 200 and len(r.json()["predictions"]) == 3
    assert c.post("/invocations", json={"dataframe_records": [{"customer_id": cid, "top_k": -1}]}).status_code == 400
    assert c.post("/invocations", json={"nope": 1}).status_code == 400


def test_quality_gate_stops_pipeline(smoke_run):
    from rcsi.pipeline import run
    from rcsi.quality.framework import QualityGateError
    s = smoke_run.store
    tx = s.read("bronze", "transactions")
    bad = tx.copy()
    bad.loc[bad.sample(frac=0.2, random_state=0).index, "product_id"] = "P_UNKNOWN"
    s.write(bad, "bronze", "transactions")
    try:
        with pytest.raises(QualityGateError):
            run("smoke_test", stages=["assess_bronze"])
        runs = s.read("monitoring", "pipeline_runs")
        assert runs.iloc[-1]["status"] == "FAILED"
    finally:
        s.write(tx, "bronze", "transactions")


def test_alternative_source_schema_runs_through_adapter(iso_env):
    """Different column names + CSV files: only the YAML mapping changes."""
    import importlib.util
    from pathlib import Path
    from rcsi.pipeline import run
    spec = importlib.util.spec_from_file_location("alt", Path(__file__).parents[2] / "scripts" / "make_alt_schema_source.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files = mod.main("alt_schema_demo")
    assert "cust_no" in files["customers"][1]
    ctx = run("alt_schema_demo", stages=["setup", "ingest_bronze", "assess_bronze", "prepare_silver",
                                         "assess_silver", "features"])
    b = ctx.store.read("bronze", "transactions")
    assert {"customer_id", "product_id", "transaction_date"} <= set(b.columns)
    assert ctx.store.read("gold", "customer_features")["frequency_orders"].sum() > 0
