import json

import pandas as pd
import plotly.express as px
import streamlit as st
from components.ui import SERIES, empty_state, header, kpi, note, style_fig
from services.data import get_cfg, read

header("Machine Learning", "ML Experimentation & Evaluation",
       "Four recommendation strategies, one temporal protocol, results logged to MLflow")

ev = read("ml", "model_evaluation")
sel = read("ml", "model_selection")
if ev.empty or sel.empty:
    empty_state("model evaluation results", "python -m rcsi.pipeline --config demo --job training")
    st.stop()

runs = list(dict.fromkeys(sel.sort_values("selected_at")["training_run_id"]))[::-1]
run = st.selectbox("Training run", runs, help="Each pipeline training run is a parent MLflow run with nested model runs")
s = sel[sel["training_run_id"] == run]
e = ev[ev["training_run_id"] == run]
champ = s[s["champion"]].iloc[0]
c = st.columns(4)
kpi(c[0], "Selected strategy", champ["model_name"], f"selection metric: validation {champ['selection_metric']}")
kpi(c[1], "Registered version", f"v{champ['registered_version']}", f"{champ['registered_model']} @{champ['alias']}")
kpi(c[2], f"Validation {champ['selection_metric']}", f"{champ['val_primary']:.4f}", "used for selection")
kpi(c[3], f"Test {champ['selection_metric']}", f"{champ['test_primary']:.4f}", "held out, reported only")
st.write("")
note(f"<b>Why this model:</b> {champ['selection_reason']}")

w = e[["window", "window_start", "window_end"]].drop_duplicates()
st.caption(" · ".join(f"{r.window}: [{pd.Timestamp(r.window_start).date()}, {pd.Timestamp(r.window_end).date()})"
                      for r in w.itertuples()) + " · features and models use only data before each window start")

t1, t2, t3, t4, t5 = st.tabs(["Model comparison", "All metrics", "Tuning", "Parameters & versions", "How it works"])

with t1:
    a, b, cc = st.columns(3)
    window = a.radio("Window", ["test", "validation"], horizontal=True)
    segment = b.radio("Customer segment", ["warm", "light_history", "cold_start"], horizontal=True,
                      help="warm: had purchases before the window · light_history: ≤2 prior orders · cold_start: none")
    metrics = ["ndcg_at_10", "precision_at_10", "recall_at_10", "hit_rate_at_10", "map_at_10", "ndcg_at_5",
               "precision_at_5", "recall_at_5", "customer_coverage", "catalog_coverage", "diversity",
               "category_hit_rate_at_10"]
    metric = cc.selectbox("Metric", [m for m in metrics if m in set(e["metric"])])
    d = e[(e["window"] == window) & (e["segment"] == segment) & (e["metric"] == metric)]
    order = ["popularity", "association", "als", "hybrid"]
    d = d.set_index("model_name").reindex([m for m in order if m in set(d["model_name"])]).reset_index()
    fig = px.bar(d, x="model_name", y="value", color="model_name", color_discrete_sequence=SERIES, text_auto=".4f",
                 labels={"model_name": "", "value": metric})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False)
    st.plotly_chart(style_fig(fig, 360, f"{metric} · {window} window · {segment} customers"), use_container_width=True)
    if segment == "cold_start":
        st.caption("Cold-start customers have no history before the window, so every strategy uses the same "
                   "segment-popularity fallback — identical scores are expected.")
    k = e[(e["window"] == window) & (e["segment"] == segment) & e["metric"].isin(
        ["precision_at_5", "precision_at_10", "recall_at_5", "recall_at_10", "ndcg_at_5", "ndcg_at_10"])]
    k = k.assign(K=k["metric"].str.extract(r"_at_(\d+)")[0].astype(int), m=k["metric"].str.replace(r"_at_\d+", "", regex=True))
    fig = px.line(k.sort_values("K"), x="K", y="value", color="model_name", facet_col="m", markers=True,
                  color_discrete_sequence=SERIES, category_orders={"model_name": order})
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.for_each_annotation(lambda an: an.update(text=an.text.split("=")[-1]))
    st.plotly_chart(style_fig(fig, 300, "Metrics at K = 5 and 10"), use_container_width=True)

with t2:
    piv = e.pivot_table(index=["window", "segment", "metric"], columns="model_name", values="value")
    st.dataframe(piv.round(4), use_container_width=True, height=520)
    stats = read("ml", "evaluation_window_stats")
    if len(stats):
        st.markdown("**Test-window ground truth** (cross-sell = products new to the customer)")
        st.dataframe(stats[stats["training_run_id"] == run].drop(columns=["training_run_id"]), hide_index=True,
                     use_container_width=True)

with t3:
    tr = read("ml", "tuning_results")
    tr = tr[tr["training_run_id"] == run]
    als = tr[tr["tuning"] == "als"].copy()
    if len(als):
        p = pd.json_normalize(als["params"].map(json.loads))
        als = pd.concat([als.reset_index(drop=True), p[["factors", "regularization", "alpha"]]], axis=1)
        fig = px.bar(als.assign(config=als.apply(lambda r: f"k={r.factors} λ={r.regularization} α={r.alpha}", axis=1)),
                     x="config", y="value", color_discrete_sequence=[SERIES[0]], text_auto=".4f",
                     labels={"value": "validation " + champ["selection_metric"], "config": ""})
        st.plotly_chart(style_fig(fig, 320, "ALS hyper-parameter grid (validation window)"), use_container_width=True)
    hw = tr[tr["tuning"] == "hybrid_weights"]
    if len(hw):
        hp = pd.json_normalize(hw["params"].map(json.loads)).assign(value=hw["value"].to_numpy())
        st.markdown("**Hybrid weight grid (validation window)**")
        st.dataframe(hp.sort_values("value", ascending=False).round(4), hide_index=True, use_container_width=True)

with t4:
    reg = read("ml", "model_registry_log")
    st.markdown("**Registered versions**")
    st.dataframe(reg.sort_values("registered_at", ascending=False), hide_index=True, use_container_width=True)
    try:
        import mlflow
        from rcsi.common.mlflow_utils import setup_mlflow
        setup_mlflow(get_cfg())
        parent = mlflow.search_runs(filter_string=f"tags.pipeline_run_id = '{run}' and attributes.run_name = 'training-{run}'",
                                    search_all_experiments=True)
        if len(parent):
            pid = parent["run_id"].iloc[0]
            kids = mlflow.search_runs(filter_string=f"tags.mlflow.parentRunId = '{pid}'", search_all_experiments=True)
            kids = kids[kids["tags.mlflow.runName"].str.startswith(("model-", "champion"))]
            cols = [c for c in kids.columns if c.startswith("params.") or c in ("tags.mlflow.runName", "run_id",
                    "metrics.training_seconds", "metrics.test_warm_ndcg_at_10", "metrics.val_warm_ndcg_at_10")]
            st.markdown(f"**MLflow runs** (parent `{pid}`) — read live from the tracking server")
            st.dataframe(kids[cols].dropna(axis=1, how="all"), hide_index=True, use_container_width=True)
    except Exception as exc:  # noqa: BLE001
        st.caption(f"MLflow tracking server not reachable from the app ({exc}). Tables above are the persisted copy.")

with t5:
    with st.expander("Popularity baseline"):
        st.markdown("Recommends the products bought by the most distinct customers in the last 90 days, excluding "
                    "products the customer already owns. It is the minimum benchmark: a personalised model must beat it "
                    "to justify its complexity. Segment popularity (region × age group) is the cold-start fallback.")
    with st.expander("Market basket analysis (association rules)"):
        st.markdown(r"""
For rule A → B over N baskets: **support(A,B)** = baskets with both / N; **confidence(A→B)** = support(A,B) / support(A);
**lift(A→B)** = confidence / support(B). Example: 1,000 baskets, 100 with shirts, 80 with belts, 30 with both →
support 0.03, confidence 30%, lift 0.30 / 0.08 = **3.75×** (bought together almost 4× more often than chance).
Rules are mined at product level and at subcategory level (back-off for long-tail and new products).
Every association recommendation carries the rule that produced it as its explanation.""")
    with st.expander("Implicit ALS collaborative filtering"):
        st.markdown(r"""
Builds a customer × product matrix of **implicit** signals (recency-decayed purchases minus returns, plus views,
wish-lists and add-to-carts). Confidence $c_{ui} = 1 + \alpha r_{ui}$. ALS learns k-dimensional latent factors
$x_u$, $y_i$ so that $x_u \cdot y_i$ ≈ 1 where the customer interacted, weighting errors by confidence. Score = dot product.
It uses **only interactions** — no customer attributes. It cannot score customers it has never seen (cold start).""")
    with st.expander("Hybrid"):
        st.markdown("Weighted blend of normalised ALS, association, popularity and category-affinity scores over the "
                    "union of the components' candidate lists. Weights are tuned on the validation window only.")
    with st.expander("Evaluation metrics (formulas and worked example)"):
        st.markdown(r"""
Recommended R = [A, B, C, D, E], relevant T = {B, E, X}, K = 5 → hits at ranks 2 and 5.
- **Precision@5** = 2/5 = 0.40 · **Recall@5** = 2/3 = 0.667 · **Hit rate@5** = 1
- **NDCG@5** = (1/log₂3 + 1/log₂6) / (1 + 1/log₂3 + 1/log₂4) = 1.018 / 2.131 = **0.478**
- **MAP@5** = (P@2 + P@5) / min(|T|, 5) = (0.5 + 0.4) / 3 = **0.30**
- **Coverage**: share of customers served; share of catalogue ever recommended. **Diversity**: distinct
  subcategories ÷ list length.

**Ground truth** = products bought in the window that the customer had *never* bought before (cross-sell).
Repeat purchases are excluded — that would be replenishment prediction, not cross-sell.""")
    st.warning("All metrics are computed on synthetic data. They demonstrate that the pipeline measures relevance "
               "correctly; they do not predict real-world uplift, which requires a controlled campaign test.")
