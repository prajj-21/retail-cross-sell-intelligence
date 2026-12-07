# Databricks notebook source
# MAGIC %md # 04 · Exploratory data analysis
# MAGIC
# MAGIC Computes reusable `gold.eda_*` tables and a data-driven insight per analysis (what / why / how / result /
# MAGIC implication for model choice). The app charts these tables directly.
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

ctx = run(CONFIG, stages=["eda"], backend="databricks", spark=spark)
# COMMAND ----------

display(spark.table(f"{CAT}.{PFX}gold.eda_insights"))
# COMMAND ----------

display(spark.table(f"{CAT}.{PFX}gold.eda_monthly_sales"))
# COMMAND ----------

display(spark.sql(f"SELECT * FROM {CAT}.{PFX}gold.eda_subcategory_rules WHERE confidence > 0.1 ORDER BY lift DESC LIMIT 20"))
