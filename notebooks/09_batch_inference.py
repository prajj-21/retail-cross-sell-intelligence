# Databricks notebook source
# MAGIC %md # 09 · Batch inference
# MAGIC
# MAGIC Loads `@champion`, generates Top-K for every customer (candidates → scores → business rules → ranking → reasons),
# MAGIC validates the output contract and publishes `serving.recommendations`.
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

ctx = run(CONFIG, stages=["batch_inference"], backend="databricks", spark=spark)
# COMMAND ----------

display(spark.sql(f"SELECT * FROM {CAT}.monitoring.output_validation ORDER BY checked_at DESC LIMIT 9"))
# COMMAND ----------

display(spark.sql(f"SELECT * FROM {CAT}.serving.recommendations LIMIT 50"))
