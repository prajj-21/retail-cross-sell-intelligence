# Architecture — Retail Cross-Sell Intelligence

> Independent internal POC on synthetic data. Diagrams are Mermaid (render in GitHub, GitLab, VS Code, Databricks Markdown).

## 1. High-level system architecture

```mermaid
flowchart LR
  subgraph Sources
    SYN[Synthetic generator<br/>personas · complements · DQ defects]
    CLI[Future client data<br/>Delta tables / CSV / Parquet]
  end
  ADP[Configurable source adapter<br/>YAML mapping → data contracts]
  subgraph UC["Unity Catalog — catalog retail_cross_sell_demo (Delta)"]
    BR[(bronze)] --> SI[(silver<br/>+ quarantine)] --> GO[(gold<br/>features · rules · EDA)]
    ML[(ml<br/>evaluation · selection)]
    SV[(serving<br/>recommendations)]
    MO[(monitoring<br/>runs · DQ · drift)]
  end
  DQ{{Quality gate}}
  TR[Training & temporal evaluation<br/>popularity · association · ALS · hybrid]
  MLF[MLflow tracking<br/>UC Model Registry @champion]
  ENG[Recommendation engine<br/>candidates · rules · Top-K · reasons]
  BAT[Lakeflow batch inference]
  ON[Model Serving endpoint<br/>or local REST fallback]
  APP[Databricks App · Streamlit]
  ACT[Activation simulation]
  SYN --> ADP
  CLI --> ADP
  ADP --> BR
  BR --> DQ --> SI
  GO --> TR --> MLF --> ENG
  TR --> ML
  ENG --> BAT --> SV --> APP
  ENG --> ON --> APP
  SV --> ACT
  DQ --> MO
  BAT --> MO
```

## 2. End-to-end data flow

```mermaid
flowchart TD
  L[landing.* — source system tables] -->|ingest_bronze: rename to contract, add lineage| B[bronze.*]
  B -->|assess_bronze: profile + 30 rules| R[monitoring.dq_results / data_profile]
  R -->|critical rule > threshold| X[[QualityGateError — stop]]
  B -->|prepare_silver: cast, dedupe, quarantine, canonicalise| S[silver.*]
  B -->|invalid records + reason| Q[silver.quarantine_*]
  S --> REC[monitoring.reconciliation<br/>bronze = silver + dups + quarantined]
  S -->|eda| E[gold.eda_* + eda_insights]
  S -->|features at cutoff T| G[gold.customer_features · product_features · affinity · interactions · associations]
  G -->|train| M[ml.model_evaluation · tuning_results · model_selection]
  M -->|register| U[(UC model @champion)]
  U -->|batch_inference| SV[serving.recommendations + history]
  SV -->|activation| A[serving.activation_audience]
  SV -->|monitoring| D[monitoring.drift_results]
```

## 3. Model training workflow

```mermaid
flowchart LR
  subgraph T["Chronological split (half-open windows)"]
    H[history] --> V[validation 30d] --> TE[test 60d]
  end
  A1[Fit all components at val_start] --> A2[ALS grid on validation]
  A2 --> A3[Hybrid weight grid on validation]
  A3 --> B[Evaluate 4 strategies on validation<br/>→ SELECT champion with guardrails]
  B --> C[Refit at test_start → report TEST metrics<br/>never used for selection]
  C --> D[Refit on all data with champion as default]
  D --> E[Log pyfunc bundle + signature to MLflow]
  E --> F[Register version in UC]
  F --> G{manual approval<br/>required?}
  G -->|no| H1["@champion"]
  G -->|yes| H2["@challenger → reviewer promotes"]
```

## 4. Recommendation inference workflow

```mermaid
sequenceDiagram
  participant C as Caller (batch job / app / API)
  participant P as Pyfunc model (@champion)
  participant E as RecommendationEngine
  participant M as Strategy model(s)
  C->>P: customer_id, top_k, strategy?
  P->>P: validate request (schema, top_k range, strategy)
  P->>E: recommend(ids, strategy, top_k)
  E->>E: 1-2 identify customer, fetch owned products
  alt has purchase history
    E->>M: 3-5 candidates (top-N per component, owned excluded) + scores
  end
  E->>E: fallback candidates (segment → global popularity)
  E->>E: 6-7 business rules (inactive, out of stock, owned, restrictions), dedupe
  E->>E: 8-10 diversity cap, rank, Top-K
  E->>E: 11 evidence-based reason per item
  E-->>P: rows in output contract
  P-->>C: predictions (JSON) / Delta rows (batch)
```

## 5. Application architecture

```mermaid
flowchart LR
  U[User browser] --> APP[Streamlit app<br/>8 pages]
  APP --> DS[services/data.py<br/>TableStore]
  APP --> RS[services/recommender.py]
  DS -->|local| PQ[(Parquet lakehouse)]
  DS -->|Databricks App| SQL[SQL warehouse → UC tables]
  RS -->|Live model| MLF[MLflow registry → pyfunc in-process]
  RS -->|Endpoint| EP[Model Serving / local REST]
  RS -->|Batch| SV[(serving.recommendations)]
  APP --> MLQ["MLflow search_runs<br/>(parameters, versions)"]
```

## 6. Business activation workflow

```mermaid
flowchart LR
  SV[(serving.recommendations)] --> F[Filters: rank, score, category,<br/>source, eligibility]
  F --> AUD[Audience]
  H[(gold.customer_purchase_history)] --> AUD
  C[(silver.customers — consent)] --> AUD
  AUD --> MSG["Message rendering<br/>(template + anchor purchase)"]
  AUD --> ETL[Reverse ETL payload preview]
  MSG --> X[[SIMULATION — nothing sent]]
  ETL --> X
  X -. production path, not implemented .-> CRM[CRM / WhatsApp BSP<br/>consent re-check · frequency cap · control group]
```

## 7. Future client data integration

```mermaid
flowchart TD
  D[Data discovery & profiling of client tables] --> MAP[Fill configs/client.yaml<br/>tables + column_mapping]
  MAP --> V{Adapter contract validation}
  V -->|missing columns| ERR[Actionable error with closest-match hints] --> MAP
  V -->|ok| RUN[Run setup + training jobs unchanged]
  RUN --> BASE[Re-baseline DQ thresholds with data owners]
  BASE --> FE[Revisit features, complement definitions, business rules]
  FE --> EXP["Re-run model shortlist on real data<br/>(same evaluation protocol)"]
  EXP --> PILOT[Controlled campaign pilot with hold-out group]
```

## Layers — purpose, inputs, outputs, dependencies

| Layer / component | Purpose | Inputs | Outputs | Depends on |
|---|---|---|---|---|
| Source adapter | Decouple the platform from any source system | `source.*` config, source tables/files | `bronze.*` | data contracts |
| Bronze | Faithful, auditable copy | adapter output | contract-named raw tables + lineage | adapter |
| Quality gate | Stop bad data early, measure every defect | Bronze | `monitoring.dq_results`, `data_profile` | rule catalogue, thresholds |
| Silver | One trusted, typed version of each entity | Bronze | `silver.*`, `silver.quarantine_*`, reconciliation | gate passed |
| EDA | Understand behaviour, justify model choices | Silver | `gold.eda_*`, `eda_insights` | Silver |
| Gold features | Reusable point-in-time features & rules | Silver + cutoff | customer/product features, affinity, interactions, associations | Silver |
| Training & evaluation | Fair comparison against a baseline | Silver + Gold at 3 cutoffs | `ml.*`, MLflow runs | Gold |
| Registry | Versioned, approvable deployment unit | final bundle | UC model version + alias | training |
| Engine | Policy (rules) separated from models | bundle + request | output-contract rows | registry |
| Batch inference | Campaign-scale signals | `@champion`, customers | `serving.recommendations` | engine |
| Online inference | Real-time touchpoints | `@champion`, request | JSON predictions | engine |
| App | Demonstration & exploration | all tables, MLflow, model | 8 pages | everything |
| Activation | Show the path to business action safely | recommendations, consent | audience, previews | batch |
| Monitoring | Detect change, prove runs happened | run logs, snapshots, batches | `monitoring.*` | all stages |

Orchestration (Lakeflow Jobs) and configuration (YAML) span every layer: each job task runs one idempotent stage
and records itself in `monitoring.pipeline_runs` under the job's run id.
