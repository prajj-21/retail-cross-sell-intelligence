# Databricks notebook source
# MAGIC %md # 07 · Model evaluation and comparison
# MAGIC
# MAGIC Reads the evaluation results persisted by training (identical to the values logged in MLflow) and the MLflow runs.
# MAGIC
# MAGIC _Independent internal POC — synthetic data only._
# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt
# COMMAND ----------

dbutils.library.restartPython()
# COMMAND ----------

import os, sys
sys.path[:0] = [os.path.abspath("../src"), os.path.abspath("..")]
os.environ["RCSI_REPO_ROOT"] = os.path.abspath("..")
dbutils.widgets.text("config", "smoke_test", "Config (configs/<name>.yaml)")
dbutils.widgets.text("catalog", "db_certification", "Unity Catalog catalog (must exist)")
dbutils.widgets.text("schema_prefix", "rcsi_", "Schema prefix (unique in a shared catalog)")
os.environ["RCSI_CATALOG"] = dbutils.widgets.get("catalog")        # picked up by ${RCSI_CATALOG:...}
os.environ["RCSI_SCHEMA_PREFIX"] = dbutils.widgets.get("schema_prefix")  # picked up by ${RCSI_SCHEMA_PREFIX:}
CONFIG = os.path.abspath(f"../configs/{dbutils.widgets.get('config')}.yaml")

from rcsi.pipeline import run
from rcsi.common.config import load_config
cfg = load_config(CONFIG, {"storage": {"backend": "databricks"}})
CAT = cfg.get("storage.catalog")
PFX = os.environ["RCSI_SCHEMA_PREFIX"]
print("Config:", CONFIG, "| catalog:", CAT, "| schemas:", list(cfg.section("storage.schemas").values()))
# COMMAND ----------

display(spark.sql(f"""SELECT window, segment, metric, model_name, round(value, 4) AS value FROM {CAT}.{PFX}ml.model_evaluation
WHERE training_run_id = (SELECT max_by(training_run_id, evaluated_at) FROM {CAT}.{PFX}ml.model_evaluation)
AND metric IN ('ndcg_at_10','precision_at_10','recall_at_10','hit_rate_at_10','catalog_coverage','diversity')"""))
# COMMAND ----------

import mlflow
from rcsi.common.mlflow_utils import setup_mlflow
setup_mlflow(cfg, "databricks")
display(mlflow.search_runs(filter_string="attributes.run_name LIKE 'model-%'", max_results=20))
