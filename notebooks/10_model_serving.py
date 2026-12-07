# Databricks notebook source
# MAGIC %md # 10 · Online model serving
# MAGIC
# MAGIC Deploys the `@champion` version to Databricks Model Serving (scale-to-zero, Small) and runs the functional and
# MAGIC latency test harness. The pyfunc needs only pandas/numpy/scipy — no Spark in the serving container.
# MAGIC If Model Serving is unavailable, run the local fallback: `python -m rcsi.serving.api --config demo`.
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

from rcsi.serving.databricks_endpoint import deploy, query
endpoint, version = deploy(cfg)
print("Endpoint", endpoint, "serving version", version)
# COMMAND ----------

cid = spark.table(f"{CAT}.serving.recommendations").first()["customer_id"]
res = query(cfg, cid, top_k=5)
print(f"{res['latency_ms']:.0f} ms"); display(res["predictions"])
# COMMAND ----------

# Unknown customer -> fallback; invalid top_k -> 400
print(query(cfg, "C999999", 3)["predictions"][:1])
try:
    query(cfg, cid, 0)
except Exception as e:
    print("Rejected as expected:", str(e)[:200])
