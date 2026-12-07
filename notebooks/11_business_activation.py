# Databricks notebook source
# MAGIC %md # 11 · Business activation (simulation)
# MAGIC
# MAGIC Builds an eligible audience (consent, rank, score, availability), renders personalised messages and a Reverse ETL
# MAGIC payload preview. **Nothing is sent**: live mode is not implemented and raises.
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

ctx = run(CONFIG, stages=["activation"], backend="databricks", spark=spark)
# COMMAND ----------

display(spark.sql(f"SELECT customer_id, product_name, recommendation_rank, reason_code, message_preview FROM {CAT}.serving.activation_audience LIMIT 30"))
