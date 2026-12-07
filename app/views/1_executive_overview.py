import pandas as pd
import streamlit as st
from components.ui import DISCLAIMER, badge, empty_state, flow, fmt_int, fmt_money, header, kpi, note
from services.data import kpi_value, latest, read

header("Overview", "Retail Cross-Sell Intelligence", "From Retail Data to Personalized Business Actions")
note(DISCLAIMER)
st.write("")

runs = read("monitoring", "pipeline_runs")
if runs.empty:
    empty_state("pipeline outputs")
    st.stop()

st.subheader("Business objective")
st.markdown(
    "Identify **complementary products a customer is likely to buy next** — shirts → trousers or belts, "
    "footwear → socks, handbags → wallets — and turn them into **ranked, explainable recommendation signals** "
    "that CRM and marketing teams can act on. This is **cross-selling** (new, complementary products), not "
    "**upselling** (a pricier version of the same item) and not **repeat purchase** prediction (re-buying the same "
    "product); previously bought products are excluded by design.")

# --------------------------------------------------------------- KPIs (all read from pipeline outputs)
dq = read("monitoring", "dq_results")
dq_b = latest(dq[dq["layer"] == "bronze"], order_col="executed_at") if len(dq) else dq
dq_s = latest(dq[dq["layer"] == "silver"], order_col="executed_at") if len(dq) else dq
reg = read("ml", "model_registry_log")
bm = read("monitoring", "batch_metrics")

c = st.columns(4)
kpi(c[0], "Registered customers", fmt_int(kpi_value("customers_registered")),
    f"{fmt_int(kpi_value('customers_with_purchases'))} with purchases")
kpi(c[1], "Products in catalogue", fmt_int(kpi_value("products")))
kpi(c[2], "Transaction lines (Silver)", fmt_int(kpi_value("transaction_lines")),
    f"{fmt_int(kpi_value('orders'))} orders · {kpi_value('data_start')} → {kpi_value('data_end')}")
kpi(c[3], "Net revenue", fmt_money(kpi_value("revenue")),
    f"AOV {fmt_money(kpi_value('avg_order_value'))}")
st.write("")
c = st.columns(4)
if len(dq_b):
    n_warn, n_fail = int((dq_b["status"] == "WARN").sum()), int((dq_b["status"] == "FAIL").sum())
    kpi(c[0], "Raw data quality (Bronze)", f"{len(dq_b) - n_warn - n_fail}/{len(dq_b)} rules pass",
        f"{n_warn} warnings · {n_fail} failures (handled in Silver)")
if len(dq_s):
    kpi(c[1], "Curated data quality (Silver)", f"{int((dq_s['status'] == 'PASS').sum())}/{len(dq_s)} rules pass",
        "after de-duplication and quarantine")
if len(reg):
    r = reg.iloc[-1]
    kpi(c[2], "Active model", f"v{r['version']} · {r['default_strategy']}", f"alias @{r['alias']} · {r['registered_model']}")
if len(bm):
    b = bm.iloc[-1]
    kpi(c[3], "Recommendation coverage", f"{b['customer_coverage']:.1%}",
        f"{fmt_int(b['recommendations'])} signals · {b['model_share']:.0%} personalised")

# --------------------------------------------------------------- headline model result
ev = read("ml", "model_evaluation")
sel = read("ml", "model_selection")
if len(ev) and len(sel):
    last = sel["training_run_id"].iloc[-1]
    e = ev[(ev["training_run_id"] == last) & (ev["window"] == "test") & (ev["segment"] == "warm")]
    piv = e.pivot_table(index="model_name", columns="metric", values="value")
    champ = sel[(sel["training_run_id"] == last) & sel["champion"]]["model_name"].iloc[0]
    if "popularity" in piv.index and champ in piv.index:
        st.write("")
        st.subheader("Headline result (held-out test window, synthetic data)")
        c = st.columns(3)
        for col, m, label in [(c[0], "ndcg_at_10", "NDCG@10"), (c[1], "hit_rate_at_10", "Hit rate@10"),
                              (c[2], "catalog_coverage", "Catalogue coverage")]:
            ch, base = piv.loc[champ, m], piv.loc["popularity", m]
            kpi(col, f"{label}: {champ} vs popularity baseline", f"{ch:.3f} vs {base:.3f}",
                f"{(ch / base - 1):+.0%} relative to baseline" if base else "")
        st.caption("Selected on the validation window; test window untouched during selection. "
                   "See ML Experimentation for every metric and segment.")

# --------------------------------------------------------------- latest pipeline execution + workflow progress
st.write("")
st.subheader("Pipeline status")
last_run = runs.sort_values("started_at")["run_id"].iloc[-1]
lr = runs[runs["run_id"] == last_run]
status = "FAILED" if (lr["status"] == "FAILED").any() else "SUCCEEDED"
st.markdown(f"Latest run `{last_run}` ({lr['job_name'].iloc[0]}) — {badge(status)} · "
            f"{len(lr)} tasks · {lr['duration_seconds'].sum():.1f}s total", unsafe_allow_html=True)
ok = set(runs[runs["status"] == "SUCCEEDED"]["task_name"])
flow([("Synthetic data", "generate_data" in ok), ("Bronze", "ingest_bronze" in ok),
      ("Quality gate", "assess_bronze" in ok), ("Silver", "prepare_silver" in ok), ("EDA", "eda" in ok),
      ("Gold features", "features" in ok), ("Train · evaluate · register", "train_evaluate_register" in ok),
      ("Batch inference", "batch_inference" in ok), ("Activation (simulated)", "activation_simulation" in ok),
      ("Monitoring", "drift_monitoring" in ok)])

st.subheader("Architecture at a glance")
st.graphviz_chart("""
digraph G { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#f7f8fa",
 color="#cfcfcf", fontname="Helvetica", fontsize=10]; edge [color="#9a9a9a"];
 src [label="Synthetic data /\\nfuture client data"]; ad [label="Source adapter\\n+ data contracts"];
 b [label="Bronze"]; dq [label="Quality gate"]; s [label="Silver\\n(clean, quarantine)"]; g [label="Gold\\nfeatures & rules"];
 ml [label="Train · evaluate\\nMLflow"]; reg [label="Model registry\\n@champion"]; eng [label="Recommendation engine\\nrules · Top-K · reasons"];
 bat [label="Batch signals\\n(Delta)"]; on [label="Online serving\\n(REST)"]; app [label="App · activation\\n(simulation)"];
 mon [label="Monitoring & drift", fillcolor="#eef4fc"];
 src->ad->b->dq->s->g->ml->reg->eng; eng->bat; eng->on; bat->app; on->app; s->mon; bat->mon; }
""", use_container_width=True)
