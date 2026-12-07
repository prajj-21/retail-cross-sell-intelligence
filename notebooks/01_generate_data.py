# Databricks notebook source
# MAGIC %md # 01 · Synthetic data generation and Bronze ingestion
# MAGIC
# MAGIC Generates the synthetic **source system** (landing schema) from behaviour-driven personas, then ingests it into
# MAGIC Bronze through the configurable **source adapter**. Hidden personas are written only to `landing.synthetic_truth_*`
# MAGIC and never ingested.
# MAGIC
# MAGIC **Inputs:** `synthetic` config section · **Outputs:** `landing.*`, `bronze.*` · **Next:** 02_data_assessment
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

ctx = run(CONFIG, stages=["generate_data", "ingest_bronze"], backend="databricks", spark=spark)
# COMMAND ----------

display(spark.table(f"{CAT}.landing.synthetic_injection_log"))   # documented, controlled DQ defects
# COMMAND ----------

for t in ["customers", "products", "transactions", "stores", "inventory", "returns", "engagement"]:
    print(f"{t:12s}", spark.table(f"{CAT}.bronze.{t}").count())
