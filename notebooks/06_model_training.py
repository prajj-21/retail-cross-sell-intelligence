# Databricks notebook source
# MAGIC %md # 06 · Model training, tuning, evaluation, selection and registration
# MAGIC
# MAGIC Runs the full temporal protocol: tune on validation → select on validation → report on untouched test window →
# MAGIC refit on all data → log pyfunc bundle to MLflow → register in Unity Catalog → alias `@champion`.
# MAGIC Training uses the single-node NumPy ALS so the result is directly servable (see docs/low_level_design.md).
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

ctx = run(CONFIG, stages=["train"], backend="databricks", spark=spark)
# COMMAND ----------

display(spark.sql(f"SELECT model_name, val_primary, test_primary, customer_coverage, catalog_coverage, guardrails_passed, champion, selection_reason FROM {CAT}.{PFX}ml.model_selection ORDER BY selected_at DESC LIMIT 4"))
