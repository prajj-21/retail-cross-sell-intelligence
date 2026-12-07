# Databricks notebook source
# MAGIC %md # 99 · Bootstrap: run the complete POC end to end
# MAGIC
# MAGIC One notebook that executes every stage in order (setup → data → quality → Silver → EDA → features → training →
# MAGIC registration → batch inference → activation → monitoring). Use this for the first run; use the Lakeflow Jobs afterwards.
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

ctx = run(CONFIG, job="all", backend="databricks", spark=spark)
# COMMAND ----------

display(spark.sql(f"SELECT task_name, status, duration_seconds, rows_in, rows_out, message FROM {CAT}.monitoring.pipeline_runs WHERE run_id = '{ctx.run_id}' ORDER BY started_at"))
