# Databricks notebook source
# MAGIC %md # 03 · Silver: cleaning, quarantine and reconciliation
# MAGIC
# MAGIC Casts to contract types, removes duplicates, quarantines invalid records with a reason, standardises categories and
# MAGIC proves **bronze rows = silver + duplicates + quarantined**.
# MAGIC
# MAGIC **Outputs:** `silver.*`, `silver.quarantine_*`, `monitoring.reconciliation` · **Next:** 04 / 05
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

ctx = run(CONFIG, stages=["prepare_silver", "assess_silver"], backend="databricks", spark=spark)
# COMMAND ----------

display(spark.sql(f"SELECT * FROM {CAT}.monitoring.reconciliation ORDER BY reconciled_at DESC LIMIT 7"))
# COMMAND ----------

display(spark.sql(f"SELECT quarantine_reason, count(*) AS rows FROM {CAT}.silver.quarantine_transactions GROUP BY 1"))
