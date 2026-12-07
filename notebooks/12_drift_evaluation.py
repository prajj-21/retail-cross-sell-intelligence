# Databricks notebook source
# MAGIC %md # 12 · Drift evaluation and monitoring
# MAGIC
# MAGIC PSI (numeric) and Jensen–Shannon (categorical) drift between the reference and current feature snapshots,
# MAGIC prediction drift between batch runs, coverage change, plus a clearly-labelled **simulated** drift scenario.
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
dbutils.widgets.text("catalog", "retail_cross_sell_demo", "Unity Catalog catalog (must exist)")
os.environ["RCSI_CATALOG"] = dbutils.widgets.get("catalog")   # picked up by ${RCSI_CATALOG:...} in the configs
CONFIG = os.path.abspath(f"../configs/{dbutils.widgets.get('config')}.yaml")

from rcsi.pipeline import run
from rcsi.common.config import load_config
cfg = load_config(CONFIG, {"storage": {"backend": "databricks"}})
CAT = cfg.get("storage.catalog")
print("Config:", CONFIG, "| catalog:", CAT)
# COMMAND ----------

ctx = run(CONFIG, stages=["monitoring"], backend="databricks", spark=spark)
# COMMAND ----------

display(spark.sql(f"SELECT scenario, drift_type, feature, method, round(value,4) value, status FROM {CAT}.monitoring.drift_results WHERE run_id = (SELECT max_by(run_id, evaluated_at) FROM {CAT}.monitoring.drift_results) ORDER BY scenario, value DESC"))
