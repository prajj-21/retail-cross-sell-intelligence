# Databricks notebook source
# MAGIC %md # 05 · Point-in-time feature engineering
# MAGIC
# MAGIC Builds Gold features using only data **before** each cutoff (leakage prevention, tested in
# MAGIC `tests/unit/test_features_and_splits.py`). Two customer-feature snapshots are stored: reference (test cutoff) and current.
# MAGIC
# MAGIC **Outputs:** `gold.customer_features`, `product_features`, `customer_category_affinity`, `customer_product_interactions`,
# MAGIC `product_associations`, `category_associations`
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

ctx = run(CONFIG, stages=["features"], backend="databricks", spark=spark)
# COMMAND ----------

display(spark.sql(f"SELECT snapshot, as_of_date, count(*) customers, avg(monetary_value) avg_spend, avg(recency_days) avg_recency FROM {CAT}.gold.customer_features GROUP BY 1,2"))
# COMMAND ----------

display(spark.sql(f"SELECT * FROM {CAT}.gold.customer_product_interactions ORDER BY strength DESC LIMIT 20"))
