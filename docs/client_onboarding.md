# Client data onboarding guide

Goal: replace synthetic data with real client data while reusing the platform, and **re-validate everything that
depends on the data itself**.

## 1. Discovery (before any code)
* Inventory candidate tables: customer/loyalty master, article/SKU master with hierarchy, POS + e-commerce order
  lines, returns, store master, stock snapshots, digital events, consent.
* For each: owner, refresh frequency, history depth (≥ 12 months recommended), grain, keys, PII classification.
* Confirm customer identity resolution across channels (loyalty ID vs phone vs e-mail) — the single biggest risk.
* Agree what "cross-sell" means commercially (category pairs, exclusions, margin rules, brand exclusivity).

## 2. Map to the contracts
Copy `configs/client_template.yaml` → `configs/client.yaml`:
```yaml
source:
  type: delta                       # or files (CSV/Parquet on a Volume)
  tables: {transactions: client_catalog.pos.sales_line, ...}
  column_mapping:
    transactions: {transaction_id: LINE_ID, order_id: BILL_NO, customer_id: CUST_ID, ...}
```
Required entities: customers, products, transactions. Optional: stores, inventory, returns, engagement (features
degrade gracefully if absent). Run the adapter alone — it reports any missing column with the closest source names:
```bash
python -m rcsi.pipeline --config client --stages setup,ingest_bronze,assess_bronze --backend databricks
```
If values need translation (channel codes, category codes, Y/N flags), add it in `src/rcsi/data/prepare.py`.

## 3. Assess and agree quality
Review `monitoring.dq_results` and `data_profile` with data owners; set thresholds in `quality.default_thresholds`;
add client-specific rules in `src/rcsi/quality/rules.py` (e.g. valid store formats, price ranges, returns after sale date).

## 4. Re-validate features and business rules
* Check half-life, engagement weights, price segmentation, category hierarchy depth (dept/class/subclass).
* Add features that matter in fashion (size/fit, colour, occasion, margin) — keep the `as_of` contract + leakage test.
* Agree `recommendation.*`: excluded categories/brands, blocked pairs, diversity cap, validity, eligibility/consent.

## 5. Re-run model experimentation
`python -m rcsi.pipeline --config client --job training --backend databricks`. Expect different winners. Extend tuning
grids; enable `mlflow.require_manual_approval: true` so a human promotes the champion.

## 6. Measure business impact properly
Offline metrics only rank approaches. Business impact requires a **controlled pilot**: random hold-out group, one
channel, fixed period, pre-registered success metric (incremental revenue/margin per customer), consent and
frequency caps. Only then can uplift be claimed.

## Reusable vs. needs new work

| Component | Reusable? | Client work |
|---|---|---|
| Contracts, adapter, storage, run logging | ✓ | mapping only |
| DQ framework | ✓ | thresholds, extra rules |
| Silver | ✓ mostly | code/value mappings, SCD handling |
| EDA | ✓ | interpretation |
| Features | ✓ framework | new features, tuning of decay/weights |
| Models & interfaces | ✓ | re-tune, possibly new candidates |
| Evaluation protocol & metrics | ✓ | business-weighted metrics |
| Engine & output contract | ✓ | client rules |
| MLflow/registry/serving | ✓ | online feature lookup for freshness |
| App | ✓ | branding-neutral; config switch |
| Activation | simulation only | real integration needs authorisation, consent, security review |
| Synthetic generator | not used | kept for tests |
