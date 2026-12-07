import pandas as pd
import plotly.express as px
import streamlit as st
from components.ui import SERIES, empty_state, header, kpi, note, style_fig
from services import recommender as R
from services.data import read

header("Machine Learning", "Personalized Recommendation Studio",
       "Pick a customer, inspect their history, and generate ranked cross-sell recommendations")

cust = read("silver", "customers")
hist = read("gold", "customer_purchase_history")
cf = read("gold", "customer_features")
aff = read("gold", "customer_category_affinity")
reg = read("ml", "model_registry_log")
if cust.empty or hist.empty or reg.empty:
    empty_state("customers or a registered model")
    st.stop()
champion_strategy = reg.iloc[-1]["default_strategy"]

# ------------------------------------------------------------------ controls
buyers = hist.groupby("customer_id")["order_id"].nunique().sort_values(ascending=False)
no_hist = sorted(set(cust["customer_id"]) - set(buyers.index))
c1, c2, c3, c4 = st.columns([2.2, 2.4, 1.4, 1])
pick = c1.selectbox("Customer", list(buyers.index) + no_hist,
                    format_func=lambda c: f"{c} · {buyers.get(c, 0)} orders" if c in buyers.index else f"{c} · no purchases",
                    help="Sorted by number of orders. Customers without purchases demonstrate cold-start handling.")
typed = c1.text_input("…or type any customer ID (unknown IDs allowed)", "")
customer_id = typed.strip() or pick
mode = c2.radio("Execution mode", R.available_modes(), help=R.__doc__)
strategies = ["hybrid", "als", "association", "popularity"]
strategy = c3.selectbox("Strategy", strategies, index=strategies.index(champion_strategy),
                        disabled=(mode == R.BATCH), help=f"Registered champion strategy: {champion_strategy}")
top_k = c4.number_input("Top-K", 1, 20, 5)

# ------------------------------------------------------------------ profile
st.write("")
known = customer_id in set(cust["customer_id"])
ch = hist[hist["customer_id"] == customer_id].sort_values("transaction_date", ascending=False)
f = cf[(cf["customer_id"] == customer_id) & (cf["snapshot"] == "current")]
p1, p2 = st.columns([1.25, 2])
with p1:
    st.markdown("**Customer profile**")
    if not known:
        st.warning("Unknown customer ID — the engine will return global popularity (cold-start fallback).")
    else:
        row = cust[cust["customer_id"] == customer_id].iloc[0]
        st.markdown(f"Region **{row['region']}** · City **{row['city']}** · Age **{row['age_group']}**  \n"
                    f"Loyalty **{row['loyalty_tier']}** · Declared channel **{row['preferred_channel']}**  \n"
                    f"Registered **{pd.Timestamp(row['registration_date']).date()}** · WhatsApp consent "
                    f"**{'yes' if row.get('whatsapp_opt_in') else 'no'}**")
        if len(f) and f.iloc[0]["has_history"]:
            r = f.iloc[0]
            st.markdown(f"**{int(r['frequency_orders'])}** orders · **₹{r['monetary_value'] / 1000:,.1f}K** spend · "
                        f"last purchase **{int(r['recency_days'])} days** ago · top category **{r['top_category']}**")
    a = aff[aff["customer_id"] == customer_id].sort_values("affinity", ascending=False)
    if len(a):
        fig = px.bar(a, x="affinity", y="category", orientation="h", color_discrete_sequence=[SERIES[0]],
                     hover_data={"spend_share": ":.1%"},
                     labels={"affinity": "recency-weighted share of spend", "category": ""})
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(fig, 60 + 30 * len(a), "Preferred categories"), use_container_width=True)
with p2:
    st.markdown(f"**Purchase history** ({len(ch)} lines)")
    if ch.empty:
        st.info("No purchases — personalised models cannot score this customer; the fallback will be used.")
    else:
        st.dataframe(ch[["transaction_date", "order_id", "product_name", "category", "subcategory", "quantity",
                         "net_amount", "sales_channel"]].head(25), hide_index=True, use_container_width=True, height=330)

# ------------------------------------------------------------------ generate
st.divider()
if st.button("Generate recommendations", type="primary"):
    try:
        with st.spinner("Generating candidates, scoring and applying business rules..."):
            if mode == R.LIVE_MODEL:
                recs, excl, ms = R.run_live(customer_id, strategy, int(top_k))
            elif mode == R.ENDPOINT:
                recs, excl, ms = R.run_endpoint(customer_id, strategy, int(top_k))
            else:
                recs, excl, ms = R.run_batch(customer_id, int(top_k))
        st.session_state["studio"] = dict(recs=recs, excl=excl, ms=ms, mode=mode, cid=customer_id, strategy=strategy)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not generate recommendations: {exc}")

res = st.session_state.get("studio")
if res and res["cid"] == customer_id:
    recs, excl = res["recs"], res["excl"]
    label = {R.LIVE_MODEL: "Live model inference — candidates generated and scored now by the registered model",
             R.ENDPOINT: "Serving endpoint — scored on request by the deployed model",
             R.BATCH: "Precomputed batch results — read from serving.recommendations (no model call)"}[res["mode"]]
    note(f"<b>Execution mode:</b> {label}"
         + (f" · {res['ms']:.0f} ms" if res["ms"] else "")
         + (f" · model v{recs['model_version'].iloc[0]} · strategy {recs['model_name'].iloc[0]}" if len(recs) else ""))
    if recs.empty:
        st.warning("No recommendations returned (customer not in the latest batch, or every candidate was excluded).")
    else:
        left, right = st.columns([1.5, 1])
        with left:
            st.markdown("**Ranked recommendations**")
            for r in recs.sort_values("recommendation_rank").itertuples():
                st.markdown(
                    f"<div class='rec-card'><div class='rank'>#{r.recommendation_rank} · score {r.recommendation_score:.3f}"
                    f" · {r.recommendation_source}</div><div class='name'>{r.product_name}</div>"
                    f"<div class='meta'>{r.category} › {r.subcategory} · {r.brand} · ₹{r.price:,.0f} · {r.recommended_entity_id}</div>"
                    f"<div class='why'>{r.recommendation_reason}</div></div>", unsafe_allow_html=True)
        with right:
            fig = px.bar(recs.sort_values("recommendation_rank"), x="recommendation_score", y="product_name",
                         orientation="h", color_discrete_sequence=[SERIES[0]], labels={"product_name": "",
                                                                                         "recommendation_score": "score"})
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(style_fig(fig, 80 + 34 * len(recs), "Relative ranking score"), use_container_width=True)
            st.caption("Scores are relative ranking scores within this customer's list (0–1]. They are **not** "
                       "probabilities of purchase.")
            st.download_button("Export recommendation signals (CSV)", recs.to_csv(index=False).encode(),
                               f"recommendations_{customer_id}.csv", "text/csv")
        if len(excl):
            with st.expander(f"Business-rule exclusions ({len(excl)} candidates removed)"):
                st.dataframe(excl.groupby("exclusion_reason").size().rename("candidates").reset_index(),
                             hide_index=True)
                st.dataframe(excl.head(100), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ compare strategies (live)
st.divider()
st.subheader("Compare recommendation approaches")
st.caption("Runs all four strategies live through the registered model for the selected customer.")
if st.button("Run comparison"):
    try:
        lists = {}
        for s in strategies:
            r, _, ms = R.run_live(customer_id, s, int(top_k))
            lists[s] = r
        cols = st.columns(4)
        for col, (s, r) in zip(cols, lists.items()):
            col.markdown(f"**{s}**")
            for x in r.itertuples():
                col.markdown(f"{x.recommendation_rank}. {x.product_name}  \n<span style='color:#666;font-size:.8rem'>"
                             f"{x.subcategory} · {x.reason_code}</span>", unsafe_allow_html=True)
        sets = {s: set(r["recommended_entity_id"]) for s, r in lists.items()}
        ov = pd.DataFrame([[len(sets[a] & sets[b]) for b in sets] for a in sets], index=list(sets), columns=list(sets))
        st.markdown("**Overlap between Top-K lists** (number of shared products)")
        st.dataframe(ov, use_container_width=True)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Comparison failed: {exc}")
