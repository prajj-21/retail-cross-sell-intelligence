import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.ui import SERIES, badge, empty_state, header, kpi, note, status_text, style_fig
from services.data import get_cfg, latest, read

header("Operate", "Monitoring & Observability", "Recorded pipeline executions, data quality, drift and serving checks")

runs = read("monitoring", "pipeline_runs")
if runs.empty:
    empty_state("pipeline run history")
    st.stop()
cfg = get_cfg()

t1, t2, t3, t4, t5 = st.tabs(["Pipeline runs", "Data quality trend", "Drift", "Recommendations & outputs", "Serving"])

with t1:
    r = runs.sort_values("started_at", ascending=False)
    c = st.columns(4)
    kpi(c[0], "Recorded task executions", f"{len(r):,}")
    kpi(c[1], "Distinct pipeline runs", f"{r['run_id'].nunique():,}")
    kpi(c[2], "Failed tasks", f"{int((r['status'] == 'FAILED').sum())}")
    kpi(c[3], "Last execution", str(pd.Timestamp(r['started_at'].iloc[0]).strftime('%d %b %H:%M UTC')))
    st.write("")
    v = r.head(60).copy()
    v["status"] = v["status"].map(status_text)
    st.dataframe(v[["run_id", "job_name", "task_name", "status", "started_at", "duration_seconds", "rows_in",
                    "rows_out", "message", "error"]], hide_index=True, use_container_width=True, height=380)
    pipe = r[r["job_name"] != "serving_tests"]
    lastrun = (pipe if len(pipe) else r)["run_id"].iloc[0]
    d = r[r["run_id"] == lastrun].sort_values("started_at")
    fig = px.bar(d, x="duration_seconds", y="task_name", orientation="h", color_discrete_sequence=[SERIES[0]],
                 labels={"duration_seconds": "seconds", "task_name": ""})
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style_fig(fig, 80 + 28 * len(d), f"Task durations — latest run {lastrun}"), use_container_width=True)

with t2:
    dq = read("monitoring", "dq_results")
    if len(dq):
        g = dq.groupby(["run_id", "layer", "status"]).size().reset_index(name="rules")
        g = g.merge(dq.groupby("run_id")["executed_at"].max().reset_index(), on="run_id").sort_values("executed_at")
        fig = px.bar(g, x="executed_at", y="rules", color="status", facet_row="layer", barmode="stack",
                     color_discrete_map={"PASS": "#0f7b2e", "WARN": "#c98a00", "FAIL": "#b3261e"})
        st.plotly_chart(style_fig(fig, 420, "Rule outcomes per assessment run"), use_container_width=True)
        bad = dq[dq["status"] != "PASS"].sort_values("executed_at", ascending=False)
        st.markdown("**Warnings and failures (all runs)**")
        st.dataframe(bad[["executed_at", "layer", "table_name", "rule_name", "severity", "failed_records", "failure_pct",
                          "status"]].head(200), hide_index=True, use_container_width=True)

with t3:
    dr = read("monitoring", "drift_results")
    if dr.empty:
        empty_state("drift results", "python -m rcsi.pipeline --config demo --job monitoring")
    else:
        d = latest(dr, order_col="evaluated_at")
        scen = st.radio("Scenario", ["actual", "simulated_drift"], horizontal=True,
                        format_func=lambda s: "Actual (recorded data)" if s == "actual" else "Simulated drift test")
        if scen == "simulated_drift":
            st.warning("SIMULATED: the current feature snapshot was deliberately perturbed (spend ×"
                       f"{cfg.get('monitoring.simulated_drift.monetary_multiplier')}, +discount, +online share) to prove the "
                       "monitor detects shifts. These are not real observations.")
        else:
            note("Reference = customer features at the test cutoff (what the evaluated model saw). Current = features "
                 "at the end of the data. Seasonal change between the two is expected and is what drift monitoring is for.")
        x = d[d["scenario"] == scen].copy()
        st.dataframe(x[["drift_type", "feature", "method", "value", "warn_threshold", "alert_threshold", "status"]]
                     .assign(status=x["status"].map(status_text)).round(4), hide_index=True, use_container_width=True)
        xf = x[np.isfinite(x["value"].astype(float))]
        fig = go.Figure()
        fig.add_bar(x=xf["value"], y=xf["feature"] + " (" + xf["method"] + ")", orientation="h",
                    marker_color=[{"OK": "#8fb9ea", "WARN": "#c98a00", "ALERT": "#b3261e"}.get(s, "#999") for s in xf["status"]])
        fig.add_vline(x=cfg.get("monitoring.psi_warn"), line_dash="dot", line_color="#c98a00", annotation_text="PSI warn")
        fig.add_vline(x=cfg.get("monitoring.psi_alert"), line_dash="dash", line_color="#b3261e", annotation_text="PSI alert")
        st.plotly_chart(style_fig(fig, 80 + 28 * len(xf), "Drift magnitude by feature"), use_container_width=True)
        cf = read("gold", "customer_features")
        feats = [f for f in cfg.get("monitoring.drift_features", []) if f in cf]
        feat = st.selectbox("Compare distributions", feats)
        ref = cf[(cf["snapshot"] == "reference") & cf["has_history"]]
        cur = cf[(cf["snapshot"] == "current") & cf["has_history"]]
        hi = cur[feat].quantile(0.99)
        fig = go.Figure()
        fig.add_histogram(x=ref[feat].clip(upper=hi), name="reference (test cutoff)", histnorm="probability",
                          marker_color=SERIES[0], opacity=0.6, nbinsx=40)
        fig.add_histogram(x=cur[feat].clip(upper=hi), name="current", histnorm="probability",
                          marker_color=SERIES[1], opacity=0.6, nbinsx=40)
        fig.update_layout(barmode="overlay")
        st.plotly_chart(style_fig(fig, 320, f"{feat}: reference vs current"), use_container_width=True)
        with st.expander("How drift is calculated and what to do about it"):
            st.markdown(r"""
**Data / feature drift** — the distribution of inputs changes. **Prediction drift** — the distribution of model
outputs (scores, recommended categories) changes between batch runs.
- **PSI** = Σ (cur% − ref%) · ln(cur% / ref%) over reference-quantile bins. Example: ref [50%, 50%], cur [70%, 30%]
  → 0.2·ln(1.4) + (−0.2)·ln(0.6) = **0.169** (moderate). Thresholds (configurable): warn 0.10, alert 0.25.
- **Jensen–Shannon divergence** for categorical features (0 = identical, 1 = disjoint).

**Actions on alert:** check upstream data first (a broken feed looks like drift); confirm whether the change is
seasonal/expected; re-run training on recent data and compare against the champion on the validation protocol;
promote only if it wins. **Concept drift** (the relationship between behaviour and future purchases changing) cannot
be confirmed without post-campaign outcomes, so it is not claimed here.""")

with t4:
    bm = read("monitoring", "batch_metrics")
    if len(bm):
        b = bm.iloc[-1]
        c = st.columns(4)
        kpi(c[0], "Customers scored", f"{int(b['customers_scored']):,}")
        kpi(c[1], "Customer coverage", f"{b['customer_coverage']:.1%}")
        kpi(c[2], "Catalogue coverage", f"{b['catalog_coverage']:.1%}")
        kpi(c[3], "Batch duration", f"{b['duration_seconds']:.1f}s")
        st.dataframe(bm.sort_values("executed_at", ascending=False), hide_index=True, use_container_width=True)
    recs = read("serving", "recommendations")
    if len(recs):
        a, bb = st.columns(2)
        fig = px.histogram(recs, x="recommendation_score", color="recommendation_source", nbins=40,
                           color_discrete_sequence=SERIES, barmode="overlay")
        a.plotly_chart(style_fig(fig, 300, "Score distribution — latest batch"), use_container_width=True)
        ex = read("monitoring", "rule_exclusions")
        if len(ex):
            ex = latest(ex, order_col="evaluated_at")
            fig = px.bar(ex, x="excluded_candidates", y="exclusion_reason", orientation="h",
                         color_discrete_sequence=[SERIES[1]])
            bb.plotly_chart(style_fig(fig, 300, "Candidates removed by business rules — latest batch"),
                            use_container_width=True)
    ov = read("monitoring", "output_validation")
    if len(ov):
        ov = latest(ov, order_col="checked_at").copy()
        ov["status"] = ov["status"].map(status_text)
        st.markdown("**Output validation — latest batch**")
        st.dataframe(ov[["check_name", "description", "failed_records", "status"]], hide_index=True,
                     use_container_width=True)

with t5:
    st_ = read("monitoring", "serving_tests")
    if st_.empty:
        st.info("No serving tests recorded yet. Run `python scripts/test_serving.py --config demo`.")
    else:
        last = latest(st_, order_col="tested_at").copy()
        lat = last[last["scenario"].str.startswith("latency")]
        if len(lat):
            st.markdown(f"**Latency profile:** {lat['detail'].iloc[0]} (target: `{lat['target'].iloc[0]}`)")
        last["passed"] = last["passed"].map(lambda p: status_text("PASS" if p else "FAIL"))
        st.dataframe(last[["scenario", "expected_status", "actual_status", "passed", "latency_ms", "detail"]],
                     hide_index=True, use_container_width=True)
        st.caption("Recorded by scripts/test_serving.py against the local MLflow-protocol service. Databricks Model "
                   "Serving latency and scale-to-zero cold starts are not measured here (no workspace access).")
