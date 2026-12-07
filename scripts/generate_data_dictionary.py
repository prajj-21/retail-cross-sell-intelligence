"""Generate docs/data_dictionary.md from the ACTUAL tables in the lakehouse (schemas, row counts)
plus curated descriptions of grain, keys, purpose and columns.

    python scripts/generate_data_dictionary.py --config demo
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from rcsi.common.config import load_config  # noqa: E402
from rcsi.common.storage import get_store  # noqa: E402
from rcsi.data.contracts import CONTRACTS  # noqa: E402

TABLES = {  # (layer, table): (grain, key, purpose, consumers)
    ("landing", "*"): ("as generated", "-", "Synthetic 'source system'. In client mode this layer is replaced by client tables.", "source adapter"),
    ("bronze", "*"): ("same as source", "contract PK (not enforced)", "Contract-mapped raw copy + lineage columns (_source_system, _ingested_at, _run_id). Values untouched so DQ measures what the source sent.", "quality assessment, Silver"),
    ("silver", "customers"): ("1 row per customer", "customer_id", "Typed, de-duplicated customer master; missing geography set to 'Unknown'.", "features, segment fallback, activation"),
    ("silver", "products"): ("1 row per product", "product_id", "Typed product master; category spellings canonicalised; price_segment derived if absent.", "all downstream"),
    ("silver", "transactions"): ("1 row per order line", "transaction_id", "Valid order lines only (FK-valid, positive quantity, non-negative amount, valid date).", "EDA, features, training, ground truth"),
    ("silver", "returns"): ("1 row per return", "return_id", "Returns linked to valid transactions.", "interaction strength, return rates"),
    ("silver", "inventory"): ("1 row per product x store", "product_id, store_id", "Current stock snapshot.", "availability rule (serving only)"),
    ("silver", "engagement"): ("1 row per event", "-", "Views / wishlist / add-to-cart events.", "interaction strength"),
    ("silver", "stores"): ("1 row per store", "store_id", "Store master incl. the online fulfilment centre.", "EDA"),
    ("silver", "quarantine_*"): ("1 row per rejected record", "-", "Invalid records with quarantine_reason. Never deleted silently.", "Data Explorer, data owners"),
    ("gold", "customer_purchase_history"): ("1 row per order line", "transaction_id", "Silver lines enriched with product attributes.", "app profile, activation anchor"),
    ("gold", "customer_features"): ("1 row per customer per snapshot", "customer_id, snapshot", "Point-in-time RFM/behaviour features; snapshot=reference (test cutoff) and current (data end).", "segments, drift monitoring, app"),
    ("gold", "product_features"): ("1 row per product", "product_id", "Popularity, return rate, availability, days since launch.", "engine, app"),
    ("gold", "customer_category_affinity"): ("1 row per customer x category", "customer_id, category", "Recency-weighted spend share per category.", "hybrid model, explanations"),
    ("gold", "customer_product_interactions"): ("1 row per customer x product", "customer_id, product_id", "Implicit-feedback strength (decayed purchases - returns + engagement).", "ALS, owned-product rule"),
    ("gold", "product_associations"): ("1 row per product rule", "antecedent, consequent", "Pairwise product rules (support, confidence, lift) on full history.", "app, analysis"),
    ("gold", "category_associations"): ("1 row per category rule", "antecedent, consequent", "Category-level rules (lift heatmap).", "app"),
    ("gold", "training_dataset"): ("1 row per customer x product", "customer_id, product_id", "Interactions as of the test cutoff (what the evaluated models trained on).", "audit/reproducibility"),
    ("gold", "evaluation_dataset"): ("1 row per customer x product", "customer_id, product_id", "Test-window ground truth: products new to the customer.", "audit/reproducibility"),
    ("gold", "eda_*"): ("analysis-specific", "-", "Reusable EDA outputs; eda_insights holds computed what/why/how/result/implication text.", "app"),
    ("ml", "model_evaluation"): ("1 row per run x model x window x segment x metric", "training_run_id, model_name, window, segment, metric", "Every evaluation metric (same values logged to MLflow).", "app, selection"),
    ("ml", "tuning_results"): ("1 row per tuning trial", "training_run_id, tuning, params", "ALS grid + hybrid weight grid on validation.", "app"),
    ("ml", "model_selection"): ("1 row per run x model", "training_run_id, model_name", "Selection candidates, guardrails, champion flag and reason.", "app, governance"),
    ("ml", "model_registry_log"): ("1 row per registration/approval", "registered_model, version", "Registered version, alias, strategy, params, dataset version.", "app, governance"),
    ("ml", "evaluation_window_stats"): ("1 row per run", "training_run_id", "Ground-truth statistics of the test window (incl. repeat share).", "app"),
    ("serving", "recommendations"): ("1 row per customer x recommended product", "recommendation_id", "Latest published recommendation signals (output contract).", "app, activation, CRM"),
    ("serving", "recommendations_history"): ("as above, all batches", "recommendation_id, run_id", "Append-only history for prediction-drift monitoring.", "monitoring"),
    ("serving", "activation_audience"): ("1 row per customer x product in audience", "customer_id, recommended_entity_id", "Simulated campaign audience with message preview.", "app"),
    ("monitoring", "*"): ("append-only log", "run_id", "Run logs, DQ results, profiles, reconciliation, drift, batch metrics, validation, serving tests.", "Monitoring page, audit"),
}

COLS = {
    "recommendation_id": "Deterministic hash of run, customer, product, strategy", "recommended_entity_id": "Recommended product_id",
    "entity_type": "Granularity of the recommendation (product)", "recommendation_score": "Relative ranking score in (0,1] within the customer's list — NOT a probability",
    "recommendation_rank": "1 = best", "recommendation_reason": "Evidence-based explanation", "reason_code": "Machine-readable reason (association_product, association_subcategory, collaborative_filtering, popularity, category_affinity, segment_popularity, global_popularity)",
    "recommendation_source": "model (personalised) or fallback (popularity for thin/no history)", "model_name": "Strategy that produced the list",
    "model_version": "Registered model version", "generated_at": "UTC generation time", "valid_until": "generated_at + recommendation.valid_days",
    "run_id": "Pipeline / job run id", "is_eligible": "Eligible for activation: WhatsApp consent AND product active and in stock",
    "strength": "Implicit-feedback strength (decayed qty − decayed returns + decayed engagement)", "decayed_quantity": "Σ quantity × 0.5^(age/half-life)",
    "engagement_score": "Σ engagement weight × decay", "is_purchased": "Customer bought the product before as_of",
    "recency_days": "Days since last purchase at as_of", "frequency_orders": "Distinct orders before as_of", "monetary_value": "Σ net_amount before as_of",
    "avg_order_value": "monetary_value / frequency_orders", "avg_basket_size": "Mean lines per order", "discount_sensitivity": "Share of lines with a discount",
    "online_share": "Share of lines bought online", "distinct_categories": "Categories purchased", "top_category": "Category with highest spend",
    "tenure_days": "Days since registration at as_of", "return_rate": "Returned units / purchased units", "has_history": "≥1 purchase before as_of",
    "snapshot": "reference (test cutoff) | current (data end)", "as_of_date": "Exclusive cutoff used to compute the row",
    "affinity": "Recency-weighted spend share of the category", "spend_share": "Unweighted spend share", "support": "P(A and B)", "confidence": "P(B | A)",
    "lift": "confidence / P(B)", "pair_count": "Baskets containing both items", "antecedent": "If-part of the rule", "consequent": "Then-part of the rule",
    "quarantine_reason": "Why the record was rejected", "status": "PASS/WARN/FAIL (DQ), SUCCEEDED/FAILED (runs), OK/WARN/ALERT (drift)",
}


def main(config):
    cfg = load_config(config)
    st = get_store(cfg)
    contract_desc = {c.name: c.description for ct in CONTRACTS.values() for c in ct.columns if c.description}
    out = [f"# Data dictionary\n\n_Generated by `scripts/generate_data_dictionary.py --config {config}` from the actual "
           f"tables in catalog `{st.catalog}` (row counts as of generation). Grain/keys/purpose are curated; column types are read from the data._\n",
           "Keys are logical (Delta/Parquet do not enforce them); uniqueness is asserted by DQ rules and tests.\n",
           "## Internal data contracts (source-independent)\n"]
    for e, c in CONTRACTS.items():
        out.append(f"### `{e}` — {c.grain}; key: {', '.join(c.primary_key) or '-'}; {'required' if c.required_entity else 'optional'} entity\n")
        out.append("| column | type | required | description |\n|---|---|---|---|")
        out += [f"| {x.name} | {x.dtype} | {'yes' if x.required else 'no'} | {x.description} |" for x in c.columns]
        out.append("")
    for layer in ["landing", "bronze", "silver", "gold", "ml", "serving", "monitoring"]:
        out.append(f"## Layer `{layer}` (`{st.catalog}.{st.schema_name(layer)}`)\n")
        for t in st.list_tables(layer):
            meta = TABLES.get((layer, t)) or TABLES.get((layer, t.split("_")[0] + "_*")) or TABLES.get((layer, "*"))
            df = st.read(layer, t)
            out.append(f"### `{t}` — {len(df):,} rows\n")
            if meta:
                out.append(f"**Grain:** {meta[0]} · **Key:** {meta[1]} · **Used by:** {meta[3]}  \n{meta[2]}\n")
            if layer in ("landing",) and t.startswith("synthetic_"):
                out.append("_Synthetic ground truth — never ingested, never visible to models._\n")
            out.append("| column | type | description |\n|---|---|---|")
            out += [f"| {c} | {df[c].dtype} | {COLS.get(c, contract_desc.get(c, ''))} |" for c in df.columns]
            out.append("")
    (ROOT / "docs" / "data_dictionary.md").write_text("\n".join(out))
    print("Wrote docs/data_dictionary.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="demo")
    main(ap.parse_args().config)
