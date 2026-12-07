# Retail Cross-Sell Intelligence
**From Retail Data to Personalized Business Actions** — a Databricks-based proof of concept.

> **Independent internal POC using synthetic data only.** Inspired by a fashion & lifestyle retail cross-sell use
> case. No client data, credentials or branding are used. Results on synthetic data do not establish real-world
> effectiveness. Databricks deployment artefacts are included but were **not executed on a workspace** during the
> build — see [BUILD_STATUS.md](BUILD_STATUS.md).

It recommends **complementary products** each customer is likely to buy next (shirt → trousers/belt, sneakers →
socks, handbag → wallet, kurta → earrings) with ranked scores, evidence-based explanations and activation-ready
signals, end to end: synthetic data → Bronze/Silver/Gold → data quality gate → EDA → point-in-time features →
four models → temporal evaluation in MLflow → registered `@champion` → recommendation engine with business rules →
batch + online inference → activation simulation → drift monitoring → 8-page Streamlit app.

## Results at a glance (recorded run, synthetic data, test window 2 Oct – 30 Nov 2026)

| @10, 5,991 customers | Popularity | Association | ALS | **Hybrid (selected on validation)** |
|---|---|---|---|---|
| NDCG | 0.117 | 0.114 | 0.096 | **0.132** |
| Hit rate | 0.396 | 0.391 | 0.325 | **0.432** |
| Catalogue coverage | 0.044 | 0.242 | 0.540 | **0.276** |

Data quality: 30 Bronze rules (20 pass, 10 warn — every injected defect detected), 19/19 Silver rules pass;
100,079 Bronze lines = 98,936 Silver + 498 duplicates + 645 quarantined. Online serving: 12/12 tests, p50 ≈ 170 ms.
Tests: **60 passed**.

## Quick start (local — verified)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
export MLFLOW_DISABLE_AGENT_HINT=1

python -m rcsi.pipeline --config smoke_test --job all     # 20 s sanity run
python -m rcsi.pipeline --config demo --job all           # full demo volume, ~3-4 min
python scripts/test_serving.py --config demo              # online serving functional + latency tests
streamlit run app/app.py                                   # http://localhost:8501
python -m pytest tests                                     # 60 tests (~70 s; app tests need the demo run)
```
Or everything at once: `bash scripts/run_demo.sh`.

Useful extras:
```bash
python -m rcsi.serving.api --config demo                  # REST service (MLflow protocol) on :8765
curl -s localhost:8765/invocations -H 'Content-Type: application/json' \
     -d '{"dataframe_records":[{"customer_id":"C000017","top_k":5}]}'
python -m rcsi.models.registry --config demo --list       # registered versions / aliases
python scripts/customer_walkthrough.py --config demo      # regenerate docs/customer_walkthrough.md
python scripts/make_alt_schema_source.py && python -m rcsi.pipeline --config alt_schema_demo --job all  # different source schema
mlflow ui --backend-store-uri sqlite:///lakehouse/mlflow.db
```

## Databricks (implemented, not verified here)

```bash
bash scripts/package_app.sh
databricks bundle deploy -t dev --var="warehouse_id=<ID>" --var="catalog=<existing catalog>"
databricks bundle run rcsi_setup_job -t dev --var="warehouse_id=<ID>"   # then training, inference, monitoring, rcsi_app
```
**Costs:** deploying is free; running jobs, the app, the SQL warehouse and the optional serving endpoint is billed —
see [docs/cost_guide.md](docs/cost_guide.md). Or run `notebooks/99_bootstrap_end_to_end` from a Git folder. Details, permissions and fallbacks:
[docs/deployment_guide.md](docs/deployment_guide.md).

## Pipeline jobs and stages

| Job (`--job`) | Stages |
|---|---|
| `setup` | setup → generate_data → ingest_bronze |
| `training` | assess_bronze → prepare_silver → assess_silver → eda → features → train (tune · evaluate · select · register) |
| `inference` | assess_bronze → prepare_silver → assess_silver → features → batch_inference → activation |
| `monitoring` | assess_silver → monitoring (drift) |
| `all` | setup + training + batch_inference + activation + monitoring |

Every stage is idempotent and logged to `monitoring.pipeline_runs`.

## Configuration
`configs/demo.yaml` (default volumes) · `smoke_test.yaml` (small, fast) · `client_template.yaml` (real data) ·
`alt_schema_demo.yaml` (renamed-column CSV source). Inheritance via `extends:`; environment overrides via
`${VAR:default}` (`RCSI_STORAGE_BACKEND`, `RCSI_CATALOG`, `RCSI_LOCAL_ROOT`, `RCSI_MLFLOW_URI`, ...). No secrets in files.

## Documentation
| Document | Contents |
|---|---|
| [executive_summary.md](docs/executive_summary.md) | business problem, objectives, scope/exclusions, results, limitations, roadmap |
| [architecture.md](docs/architecture.md) | 7 Mermaid diagrams + layer responsibilities |
| [low_level_design.md](docs/low_level_design.md) | modules, interfaces, output contract, MLflow, serving, orchestration, monitoring, security, scale path |
| [knowledge_transfer.md](docs/knowledge_transfer.md) | every module: what / why / inputs / processing / outputs / next / concepts / alternatives / limitations / client changes |
| [customer_walkthrough.md](docs/customer_walkthrough.md) | one real customer traced from raw records to activation (generated) |
| [data_dictionary.md](docs/data_dictionary.md) | contracts + every table and column (generated from the data) |
| [feature_dictionary.md](docs/feature_dictionary.md) | every feature, logic, consumer models, limitations |
| [algorithm_explanation.md](docs/algorithm_explanation.md) | popularity, association rules, ALS, hybrid with worked examples |
| [evaluation_metrics.md](docs/evaluation_metrics.md) | protocol, formulas, worked examples, results |
| [deployment_guide.md](docs/deployment_guide.md) · [client_onboarding.md](docs/client_onboarding.md) | how to run / how to plug in real data |
| [demo_script.md](docs/demo_script.md) · [technical_faq.md](docs/technical_faq.md) · [troubleshooting.md](docs/troubleshooting.md) | demo, architect Q&A, fixes |

## Repository
```
configs/  data_generator/  src/rcsi/  notebooks/  app/  resources/  scripts/  tests/  docs/
databricks.yml  pyproject.toml  requirements.txt  BUILD_STATUS.md
```
