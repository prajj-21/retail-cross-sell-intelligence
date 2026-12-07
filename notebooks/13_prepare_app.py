# Databricks notebook source
# MAGIC %md # 13 · Prepare the Databricks App (Git-folder deployments without the CLI)
# MAGIC
# MAGIC A Databricks App only receives its own folder (`app/`). This notebook copies the pipeline package
# MAGIC (`src/rcsi`) and `configs/` into `app/_vendor/` inside this Git folder, and sets the catalog the app reads.
# MAGIC Free: it only copies files. Then create the app in the UI (instructions printed at the end).
# MAGIC
# MAGIC _Independent internal POC — synthetic data only._
# COMMAND ----------

import os, shutil
dbutils.widgets.text("catalog", "db_certification", "Unity Catalog catalog used by the pipeline")
dbutils.widgets.text("schema_prefix", "rcsi_", "Schema prefix used by the pipeline")
CATALOG = dbutils.widgets.get("catalog")
PFX = dbutils.widgets.get("schema_prefix")
ROOT = os.path.abspath("..")
APP = os.path.join(ROOT, "app")
VENDOR = os.path.join(APP, "_vendor")
shutil.rmtree(VENDOR, ignore_errors=True)
shutil.copytree(os.path.join(ROOT, "src", "rcsi"), os.path.join(VENDOR, "rcsi"),
                ignore=shutil.ignore_patterns("__pycache__"))
shutil.copytree(os.path.join(ROOT, "configs"), os.path.join(VENDOR, "configs"))
print("Vendored into", VENDOR, "->", os.listdir(VENDOR))

# COMMAND ----------

# Point the app at the catalog the pipeline wrote to
path = os.path.join(APP, "app.yaml")
txt = open(path).read()
import re
txt = re.sub(r'(- name: RCSI_CATALOG\n\s+value: )"[^"]*"', rf'\1"{CATALOG}"', txt)
txt = re.sub(r'(- name: RCSI_SCHEMA_PREFIX\n\s+value: )"[^"]*"', rf'\1"{PFX}"', txt)
open(path, "w").write(txt)
print(txt)

# COMMAND ----------

print(f"""Next steps in the UI (creating the app is free; a RUNNING app is billed per hour):
0. Make sure 99_bootstrap ran the 'export_app_snapshot' stage (it writes the tables the app shows to
   /Volumes/{CATALOG}/{PFX}serving/app_snapshot). No SQL warehouse is needed.
1. Compute -> Apps -> your app -> Settings. Leave 'Git repository URL' EMPTY.
2. Resources -> Add resource -> Unity Catalog volume -> {CATALOG}.{PFX}serving.app_snapshot
   -> permission 'Can read' -> resource key: snapshot-volume   (remove any SQL warehouse resource)
3. Deploy -> source code path:  {APP}
4. Optional, for the Studio's live model mode (run in SQL editor; principal is shown on the app page):
   GRANT EXECUTE ON MODEL {CATALOG}.{PFX}ml.cross_sell_recommender TO `<app-service-principal>`;
   Without it, use the Studio's 'Precomputed batch results' mode.
5. After the demo: Apps -> your app -> Stop  (stops the hourly charge)""")
