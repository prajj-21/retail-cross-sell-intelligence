# Databricks notebook source
# MAGIC %md # 00 · Environment setup and compatibility checks
# MAGIC
# MAGIC Verifies the workspace can run this POC **before** anything is built: runtime/Python version, Unity Catalog
# MAGIC privileges, MLflow tracking + UC model registry, and Model Serving availability. Then creates the catalog/schemas.
# MAGIC
# MAGIC **Inputs:** config · **Outputs:** catalog + schemas · **Next:** 01_generate_data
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

import sys, platform, mlflow, pandas, numpy, scipy
print("Python", sys.version.split()[0], "| mlflow", mlflow.__version__, "| pandas", pandas.__version__,
      "| numpy", numpy.__version__, "| scipy", scipy.__version__)
print("Spark", spark.version)
# COMMAND ----------

# Unity Catalog: can we create (or at least use) the catalog and schemas?
ctx = run(CONFIG, stages=["setup"], backend="databricks", spark=spark)
display(spark.sql(f"SHOW SCHEMAS IN {CAT}"))
# COMMAND ----------

# MLflow tracking + Unity Catalog model registry
from rcsi.common.mlflow_utils import setup_mlflow, registered_model_name
exp_id = setup_mlflow(cfg, "databricks")
print("Experiment:", exp_id, "| registered model will be:", registered_model_name(cfg, "databricks"))
# COMMAND ----------

# Model Serving availability (listing endpoints requires workspace access to serving)
try:
    from databricks.sdk import WorkspaceClient
    eps = [e.name for e in WorkspaceClient().serving_endpoints.list()]
    print("Model Serving reachable; existing endpoints:", len(eps))
except Exception as e:
    print("Model Serving NOT available from this workspace/identity -> use the local serving fallback:", e)
