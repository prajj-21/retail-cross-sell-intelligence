import pandas as pd
import plotly.express as px
import streamlit as st
from components.ui import SERIES, badge, empty_state, fmt_int, header, note, style_fig
from services.data import latest, list_tables, read, table_name

header("Data", "Data Explorer & Assessment",
       "What arrived, what was wrong with it, and how it was fixed before any model saw it")

dq = read("monitoring", "dq_results")
if dq.empty:
    empty_state("data quality results")
    st.stop()

t_ds, t_dq, t_prof, t_rec, t_q, t_lin = st.tabs(["Datasets", "Quality rules", "Column profile",
                                                  "Bronze → Silver reconciliation", "Quarantine", "Lineage"])

with t_ds:
    c1, c2 = st.columns([1, 3])
    layer = c1.radio("Layer", ["bronze", "silver", "gold", "ml", "serving", "monitoring"], index=1)
    tables = list_tables(layer)
    if not tables:
        st.info("No tables in this layer yet.")
    else:
        name = c2.selectbox("Table", tables)
        df = read(layer, name)
        st.markdown(f"`{table_name(layer, name)}` — **{fmt_int(len(df))} rows**, {df.shape[1]} columns")
        schema = pd.DataFrame({"column": df.columns, "dtype": [str(t) for t in df.dtypes],
                               "null %": [f"{v:.2%}" for v in df.isna().mean()],
                               "distinct": [df[c].nunique(dropna=True) if df[c].dtype != object or len(df) < 300_000 else None
                                            for c in df.columns]})
        a, b = st.columns([2, 3])
        a.markdown("**Schema**")
        a.dataframe(schema, hide_index=True, use_container_width=True, height=360)
        b.markdown("**Sample records**")
        b.dataframe(df.head(50), hide_index=True, use_container_width=True, height=360)

with t_dq:
    layer = st.radio("Assessment layer", ["bronze", "silver"], horizontal=True, key="dq_layer")
    d = latest(dq[dq["layer"] == layer], order_col="executed_at")
    c = st.columns(4)
    for col, s in zip(c, ["PASS", "WARN", "FAIL"]):
        col.markdown(f"{badge(s)} &nbsp; **{int((d['status'] == s).sum())}** rules", unsafe_allow_html=True)
    c[3].caption(f"Run `{d['run_id'].iloc[0]}`")
    st.caption("Severity thresholds: a *critical* rule failing above its threshold stops the pipeline "
               "(QualityGateError). WARN = failures present but within tolerance — those records are quarantined or "
               "repaired in Silver.")
    view = d[["table_name", "rule_name", "severity", "records_checked", "failed_records", "failure_pct",
              "threshold", "status", "rule_description", "why_it_matters"]].copy()
    view["failure_pct"] = view["failure_pct"].map(lambda v: f"{v:.3%}")
    view["threshold"] = view["threshold"].map(lambda v: f"{v:.0%}")
    st.dataframe(view, hide_index=True, use_container_width=True, height=420)
    f = d[d["failed_records"] > 0]
    if len(f):
        fig = px.bar(f.assign(rule=f["table_name"] + "." + f["rule_name"]).sort_values("failed_records"),
                     x="failed_records", y="rule", orientation="h", color_discrete_sequence=[SERIES[0]],
                     hover_data=["failure_pct", "severity"])
        st.plotly_chart(style_fig(fig, 60 + 28 * len(f), "Failed records by rule"), use_container_width=True)
    inj = read("landing", "synthetic_injection_log")
    if len(inj) and layer == "bronze":
        with st.expander("Synthetic validation: injected defects vs. what the framework detected"):
            note("The generator deliberately injected these defects. Comparing them with detected failures shows "
                 "the framework catches what it should. (This comparison is only possible with synthetic data.)")
            st.dataframe(inj, hide_index=True, use_container_width=True)

with t_prof:
    prof = read("monitoring", "data_profile")
    prof = latest(prof, order_col="profiled_at")
    layer = st.radio("Profile layer", sorted(prof["layer"].unique()), horizontal=True, key="pl")
    p = prof[prof["layer"] == layer]
    tbl = st.selectbox("Table", sorted(p["table_name"].unique()), key="pt")
    p = p[p["table_name"] == tbl]
    fig = px.bar(p, x="column_name", y="null_pct", color_discrete_sequence=[SERIES[0]],
                 labels={"null_pct": "Null share", "column_name": ""})
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(style_fig(fig, 300, f"Null percentage per column — {layer}.{tbl}"), use_container_width=True)
    st.dataframe(p[["column_name", "dtype", "row_count", "null_count", "null_pct", "distinct_count", "cardinality_ratio",
                    "min_value", "max_value", "mean_value", "p50", "top_values"]], hide_index=True, use_container_width=True)

with t_rec:
    rec = latest(read("monitoring", "reconciliation"), order_col="reconciled_at")
    st.markdown("Every Bronze record is accounted for: **bronze rows = silver rows + exact duplicates + key "
                "duplicates + quarantined rows**.")
    st.dataframe(rec.drop(columns=["run_id"]), hide_index=True, use_container_width=True)
    long = rec.melt(id_vars="table_name", value_vars=["silver_rows", "exact_duplicates_removed",
                                                       "key_duplicates_removed", "quarantined_rows"])
    long = long[long["table_name"].isin(["transactions", "customers", "products"])]
    fig = px.bar(long, x="value", y="table_name", color="variable", orientation="h", log_x=True,
                 color_discrete_sequence=SERIES, labels={"value": "rows (log scale)", "table_name": ""})
    st.plotly_chart(style_fig(fig, 260, "Where Bronze rows went"), use_container_width=True)

with t_q:
    q = read("silver", "quarantine_transactions")
    if q.empty:
        st.success("No quarantined transactions.")
    else:
        r = q["quarantine_reason"].value_counts().rename_axis("reason").reset_index(name="rows")
        a, b = st.columns([2, 3])
        fig = px.bar(r, x="rows", y="reason", orientation="h", color_discrete_sequence=[SERIES[1]])
        a.plotly_chart(style_fig(fig, 260, "Quarantined transactions by reason"), use_container_width=True)
        b.dataframe(q.head(200), hide_index=True, use_container_width=True, height=300)

with t_lin:
    st.graphviz_chart("""
    digraph L { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#f7f8fa",
     color="#cfcfcf", fontname="Helvetica", fontsize=10]; edge [color="#9a9a9a", fontsize=8, fontname="Helvetica"];
     subgraph cluster_l { label="landing (source system)"; color="#dddddd"; L [label="customers · products · transactions\\nstores · inventory · returns · engagement"]; }
     subgraph cluster_b { label="bronze"; color="#dddddd"; B [label="contract-mapped raw copies\\n+ _run_id, _ingested_at"]; }
     subgraph cluster_s { label="silver"; color="#dddddd"; S [label="typed · de-duplicated · standardised"]; Q [label="quarantine_*", fillcolor="#fdf0ea"]; }
     subgraph cluster_g { label="gold"; color="#dddddd"; G [label="customer_features · product_features\\ncustomer_category_affinity · interactions\\nproduct/category_associations · eda_*"]; }
     subgraph cluster_m { label="ml"; color="#dddddd"; M [label="model_evaluation · tuning_results\\nmodel_selection · registry log"]; }
     subgraph cluster_v { label="serving"; color="#dddddd"; V [label="recommendations\\nactivation_audience"]; }
     L->B [label="source adapter"]; B->S [label="prepare_silver"]; B->Q; S->G [label="features / EDA"]; G->M [label="training"];
     M->V [label="batch inference"]; }
    """, use_container_width=True)
