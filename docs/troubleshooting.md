# Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| App shows "No … available yet. Run the pipeline" | Tables not produced for the selected config | `python -m rcsi.pipeline --config demo --job all`; check `RCSI_CONFIG` matches |
| `QualityGateError: Critical data quality failure(s)` | A critical rule breached its threshold | Inspect `monitoring.dq_results` (Data Explorer → Quality rules); fix the source or (with sign-off) adjust `quality.default_thresholds` |
| `SchemaValidationError … Missing required columns` | Source columns not mapped | Add `source.column_mapping.<entity>` entries; the error lists the closest source column names |
| `RuntimeError: Bronze-to-Silver reconciliation failed` | Row accounting mismatch (code change) | Inspect `monitoring.reconciliation`; a Silver change dropped rows without quarantining them |
| `OutputValidationError` in batch inference | A business rule or contract check failed | See `monitoring.output_validation`; nothing was published |
| `RESOURCE_DOES_NOT_EXIST … alias champion` | No model registered for this config / MLflow store | Run the training job; check `RCSI_MLFLOW_URI` points to the same store |
| Training slow | Large ALS grid | Reduce `models.als.tuning_grid`, or use `smoke_test` |
| `PermissionError: Catalog … could not be created` (Databricks) | No CREATE CATALOG privilege | Ask an admin to create it, or set `RCSI_CATALOG` / bundle var `catalog` to an existing catalog |
| App on Databricks: `ModuleNotFoundError: rcsi` | Package not vendored | Run `bash scripts/package_app.sh` before `bundle deploy` |
| App on Databricks: warehouse errors | Resource not bound / no SELECT grant | Check `resources/app.app.yml` warehouse id and UC grants in deployment_guide.md |
| Model Serving build fails | Pinned versions unavailable for the serving Python | Re-train on the target runtime (requirements are pinned from the training environment) |
| Serving returns 400 "Failed to enforce schema" | Missing `customer_id` or wrong types | Send `{"dataframe_records":[{"customer_id":"C000017","top_k":5}]}` |
| Studio "Serving endpoint" mode missing | No endpoint configured | Set `RCSI_SERVING_URL` (local) or `RCSI_SERVING_ENDPOINT` (Databricks) |
| Different numbers after re-running | Changed config/seed or appended runs | Seeds are fixed; ML tables are append-only — the app shows the latest training run (selector on ML page) |
| MLflow agent-hint log noise | MLflow ≥ 3.x | `export MLFLOW_DISABLE_AGENT_HINT=1` |
| Spark test skipped | pyspark/Java not installed | `pip install pyspark` + Java 17+; it is optional |
