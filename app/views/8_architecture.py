import numpy as np
import pandas as pd
import streamlit as st
from components.ui import header, note
from services.data import get_cfg, read

header("Operate", "Architecture & How It Works",
       "Every stage as Input → Processing → Output → Next stage, with worked examples from this run's data")
cfg = get_cfg()

st.graphviz_chart("""
digraph A { rankdir=TB; bgcolor="transparent"; compound=true;
 node [shape=box, style="rounded,filled", fillcolor="#f7f8fa", color="#cfcfcf", fontname="Helvetica", fontsize=10];
 edge [color="#9a9a9a"];
 subgraph cluster_src { label="Sources"; color="#dddddd"; syn [label="Synthetic generator\\n(personas, complements, DQ defects)"]; cli [label="Future client data\\n(Delta tables / CSV / Parquet)"]; }
 ad [label="Configurable source adapter\\nYAML column mapping → data contracts"];
 subgraph cluster_lake { label="Unity Catalog — retail_cross_sell_demo (Delta)"; color="#c9d9ef";
   b [label="bronze"]; s [label="silver + quarantine"]; g [label="gold features / rules / EDA"]; m [label="ml results"]; v [label="serving signals"]; mo [label="monitoring"]; }
 dq [label="Profiling & validation\\nquality gate"];
 tr [label="Training & temporal evaluation\\npopularity · association · ALS · hybrid"];
 mlf [label="MLflow tracking\\nUC model registry @champion"];
 eng [label="Recommendation engine\\ncandidates · rules · Top-K · reasons"];
 bat [label="Lakeflow batch inference"]; srv [label="Model Serving / local REST"];
 app [label="Databricks App (Streamlit)"]; act [label="Activation simulation\\n(audiences, Reverse ETL preview)"];
 syn->ad; cli->ad; ad->b; b->dq->s->g->tr->mlf->eng; eng->bat->v; eng->srv->app; v->app; v->act; tr->m;
 dq->mo; bat->mo; }
""", use_container_width=True)

STAGES = [
    ("1. Source adapter → Bronze", "Source tables named in YAML (synthetic landing tables, Delta tables, or files).",
     "Rename source columns onto the internal contract (src/rcsi/data/contracts.py), check required columns exist "
     "(clear error with closest-match hints if not), add lineage columns. Values are NOT altered.",
     "bronze.customers / products / transactions / stores / inventory / returns / engagement", "Quality assessment",
     "Decouples everything downstream from the source system; onboarding real data = new mapping, same pipeline."),
    ("2. Data quality gate", "Bronze tables", "Profile every column; evaluate ~30 severity-tagged rules (nulls, "
     "duplicates, FK integrity, quantities, amounts, dates, category spelling, freshness). A critical rule above its "
     "threshold raises QualityGateError and stops the job.", "monitoring.dq_results, monitoring.data_profile",
     "Silver preparation", "Bad data silently produces confident but wrong recommendations; failing fast is cheaper."),
    ("3. Silver", "Bronze tables", "Cast to contract types; remove exact duplicates; quarantine invalid records with a "
     "reason; canonicalise category spellings; de-duplicate keys; reconcile counts.",
     "silver.*, silver.quarantine_*, monitoring.reconciliation", "EDA and features",
     "One trusted, typed, documented version of each entity."),
    ("4. Gold features", "Silver + a cutoff date", "Point-in-time features using only data before the cutoff: RFM, "
     "category affinity, recency-decayed interaction strength, product popularity/returns/availability, association rules.",
     "gold.customer_features (reference + current snapshots), product_features, customer_category_affinity, "
     "customer_product_interactions, product/category_associations", "Training",
     "Point-in-time correctness is what prevents leakage from the future into training."),
    ("5. Training & evaluation", "Silver + Gold at three cutoffs", "Tune on validation, select on validation, report "
     "on an untouched test window; refit on all data; log everything to MLflow.",
     "ml.model_evaluation, ml.tuning_results, ml.model_selection, MLflow runs", "Registration",
     "A fair, reproducible comparison against a popularity baseline."),
    ("6. Registry", "Final fitted bundle", "Package factors, rules and reference tables as one MLflow pyfunc with a "
     "signature; register a new version; set alias @champion (or @challenger when manual approval is on).",
     "Registered model version", "Batch and online inference", "Versioned, reproducible, rollback-able deployments."),
    ("7. Recommendation engine", "Customer IDs, strategy, Top-K", "Candidates from the model (or segment fallback), "
     "business rules (inactive, out of stock, owned, restricted), diversity cap, rank, evidence-based reason.",
     "Rows in the recommendation output contract", "Batch table / REST response",
     "Separating rules from models lets merchandising change policy without retraining."),
    ("8. Batch & online inference", "Registered @champion model", "Batch: score every customer, validate output, "
     "publish. Online: same model executed per request behind the MLflow scoring protocol.",
     "serving.recommendations; JSON predictions", "App, activation, monitoring",
     "Batch for campaigns; online for real-time touchpoints — one model for both."),
    ("9. Activation (simulation)", "serving.recommendations", "Filter by rank/score/category/eligibility, render "
     "messages, build a Reverse ETL payload preview. Nothing is sent.", "serving.activation_audience, monitoring.activation_log",
     "Business review", "Shows how model output becomes a campaign — safely."),
    ("10. Monitoring", "Run logs, feature snapshots, batch outputs", "PSI / Jensen–Shannon drift, coverage change, "
     "output validation, serving tests; plus a labelled simulated-drift scenario.", "monitoring.*",
     "Retraining decision", "Detects when the world the model learned from has changed."),
]
for title, inp, proc, out, nxt, why in STAGES:
    with st.expander(title):
        a, b, c, d = st.columns(4)
        a.markdown(f"**Input**  \n{inp}")
        b.markdown(f"**Processing**  \n{proc}")
        c.markdown(f"**Output**  \n{out}")
        d.markdown(f"**Next stage**  \n{nxt}")
        st.caption(f"Why: {why}")

st.subheader("Worked examples from this run")
tab1, tab2, tab3, tab4 = st.tabs(["Association rule", "Implicit feedback strength", "Temporal split", "Ranking metric"])
with tab1:
    sr = read("gold", "eda_subcategory_rules")
    if len(sr):
        r = sr[(sr["confidence"] > 0.1)].sort_values("lift", ascending=False).iloc[0]
        n = int(r["n_baskets"])
        st.markdown(f"""
Rule **{r['antecedent']} → {r['consequent']}** mined from **{n:,}** orders in this run:
- orders containing {r['antecedent']}: **{int(r['antecedent_count']):,}** · containing {r['consequent']}: **{int(r['consequent_count']):,}** · both: **{int(r['pair_count']):,}**
- support = {int(r['pair_count']):,} / {n:,} = **{r['support']:.4f}**
- confidence = {int(r['pair_count']):,} / {int(r['antecedent_count']):,} = **{r['confidence']:.3f}**
- lift = confidence / (support of {r['consequent']}) = {r['confidence']:.3f} / ({int(r['consequent_count']):,} / {n:,}) = **{r['lift']:.2f}×**

A customer who bought {r['antecedent']} gets {r['consequent']} candidates with this rule cited as the reason.""")
with tab2:
    hl = cfg.get("features.recency_half_life_days")
    w = cfg.get("features.engagement_weights")
    st.markdown(f"""
strength = Σ quantity × 0.5^(age_days / {hl}) − Σ returned × 0.5^(age / {hl}) + Σ engagement weight × decay
(engagement weights: {w}).
Example: 1 unit bought 90 days before the cutoff → 1 × 0.5 = **0.5**; plus a view 10 days ago → 0.1 × 0.5^(10/{hl}) = **{0.1 * 0.5 ** (10 / hl):.3f}**;
total ≈ **{0.5 + 0.1 * 0.5 ** (10 / hl):.3f}**. ALS confidence = 1 + α × strength = 1 + {cfg.get('models.als.alpha')} × {0.5 + 0.1 * 0.5 ** (10 / hl):.3f}.""")
    it = read("gold", "customer_product_interactions")
    if len(it):
        st.dataframe(it.sort_values("strength", ascending=False).head(10)[["customer_id", "product_id", "purchase_count",
                     "total_quantity", "returned_quantity", "engagement_score", "strength"]].round(3), hide_index=True)
with tab3:
    ev = read("ml", "model_evaluation")
    if len(ev):
        w = ev[["window", "window_start", "window_end"]].drop_duplicates().sort_values("window_start")
        rows = [f"- **{r.window}**: features and models built from data before {pd.Timestamp(r.window_start).date()}, "
                f"evaluated on purchases in [{pd.Timestamp(r.window_start).date()}, {pd.Timestamp(r.window_end).date()})"
                for r in w.itertuples()]
        st.markdown("\n".join(rows) + "\n- **production model**: refit on all data up to the last transaction date.")
        note("Random splits would let the model learn from purchases that happen after the ones it is asked to "
             "predict. Chronological splits mimic real use: train on the past, predict the future.")
with tab4:
    st.markdown("""
Recommended R = [A, B, C, D, E]; products the customer actually bought next (new to them) T = {B, E, X}.
- Precision@5 = 2/5 = 0.40 · Recall@5 = 2/3 = 0.667 · Hit rate@5 = 1
- NDCG@5 = (1/log₂3 + 1/log₂6) / (1 + 1/log₂3 + 1/log₂4) = 1.018 / 2.131 = **0.478**
- These exact numbers are asserted in tests/unit/test_metrics.py.""")

st.subheader("Onboarding real client data")
note("1) Profile the client tables and fill configs/client_template.yaml (table names + column mapping). "
     "2) Run the setup + training jobs with the new config — the adapter validates the contract and reports missing "
     "columns. 3) Re-baseline quality thresholds with the data owners. 4) Revisit features, complement definitions, "
     "business rules and the model shortlist against the real data — synthetic results do not carry over. "
     "5) Agree a controlled campaign test to measure incremental uplift. See docs/client_onboarding.md.")
