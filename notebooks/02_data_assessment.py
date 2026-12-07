# Databricks notebook source
# MAGIC %md # 02 · Automated data assessment and quality gate
# MAGIC
# MAGIC Profiles every Bronze column and evaluates ~30 severity-tagged rules. A **critical** rule above its threshold raises
# MAGIC `QualityGateError` and stops the job — dependent processing never runs on broken data.
# MAGIC
# MAGIC **Outputs:** `monitoring.dq_results`, `monitoring.data_profile` · **Next:** 03_data_preparation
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

ctx = run(CONFIG, stages=["assess_bronze"], backend="databricks", spark=spark)
# COMMAND ----------

display(spark.sql(f"""SELECT table_name, rule_name, severity, records_checked, failed_records, failure_pct, status, why_it_matters
FROM {CAT}.{PFX}monitoring.dq_results WHERE run_id = (SELECT max_by(run_id, executed_at) FROM {CAT}.{PFX}monitoring.dq_results WHERE layer='bronze')
ORDER BY status DESC, failure_pct DESC"""))
# COMMAND ----------

display(spark.sql(f"SELECT * FROM {CAT}.{PFX}monitoring.data_profile WHERE layer='bronze' AND table_name='transactions'"))
