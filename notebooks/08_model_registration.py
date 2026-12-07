# Databricks notebook source
# MAGIC %md # 08 · Model registry, versions and approval
# MAGIC
# MAGIC Lists registered versions and aliases. When `mlflow.require_manual_approval: true`, training sets `@challenger` and
# MAGIC a reviewer promotes it here (recorded in `ml.model_registry_log` and as version tags).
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

from rcsi.models.registry import list_versions, promote
display(list_versions(cfg))
# COMMAND ----------

dbutils.widgets.text("promote_version", "", "Version to promote to @champion (blank = none)")
v = dbutils.widgets.get("promote_version")
if v:
    from rcsi.common.storage import get_store
    promote(cfg, get_store(cfg, spark=spark), v, approver=spark.sql("SELECT current_user()").first()[0], note="notebook approval")
    display(list_versions(cfg))
