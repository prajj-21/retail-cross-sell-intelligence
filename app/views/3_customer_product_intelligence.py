import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.ui import DIVERGING, SERIES, SEQ, empty_state, header, kpi, note, style_fig
from services.data import read

header("Data", "Customer & Product Intelligence", "Purchasing behaviour, preferences and complementary relationships")

hist = read("gold", "customer_purchase_history")
cust = read("silver", "customers")
if hist.empty:
    empty_state("purchase history")
    st.stop()

# ------------------------------------------------------------------ filters (one row, above the charts)
f1, f2, f3 = st.columns(3)
regions = f1.multiselect("Region", sorted(cust["region"].dropna().unique()))
cats = f2.multiselect("Category", sorted(hist["category"].dropna().unique()))
channel = f3.multiselect("Sales channel", sorted(hist["sales_channel"].dropna().unique()))
h = hist.merge(cust[["customer_id", "region", "age_group", "loyalty_tier"]], on="customer_id", how="left")
if regions:
    h = h[h["region"].isin(regions)]
if cats:
    h = h[h["category"].isin(cats)]
if channel:
    h = h[h["sales_channel"].isin(channel)]
h["month"] = pd.to_datetime(h["transaction_date"]).dt.to_period("M").astype(str)
orders = h.groupby("order_id").agg(value=("net_amount", "sum"), lines=("transaction_id", "count"))
c = st.columns(4)
kpi(c[0], "Customers (filtered)", f"{h['customer_id'].nunique():,}")
kpi(c[1], "Orders", f"{len(orders):,}")
kpi(c[2], "Average order value", f"₹{orders['value'].mean():,.0f}" if len(orders) else "—")
kpi(c[3], "Average basket size", f"{orders['lines'].mean():.2f} lines" if len(orders) else "—")
st.write("")

t1, t2, t3, t4 = st.tabs(["Sales & seasonality", "Customers & segments", "Products & long tail", "Basket affinity"])

with t1:
    a, b = st.columns(2)
    m = h.groupby(["month", "sales_channel"])["net_amount"].sum().reset_index()
    fig = px.line(m, x="month", y="net_amount", color="sales_channel", markers=True,
                  color_discrete_sequence=SERIES, labels={"net_amount": "Net revenue (₹)", "month": ""})
    a.plotly_chart(style_fig(fig, 340, "Monthly revenue by channel"), use_container_width=True)
    cr = h.groupby("category")["net_amount"].sum().sort_values().reset_index()
    fig = px.bar(cr, x="net_amount", y="category", orientation="h", color_discrete_sequence=[SERIES[0]],
                 labels={"net_amount": "Net revenue (₹)", "category": ""})
    b.plotly_chart(style_fig(fig, 340, "Revenue by category"), use_container_width=True)
    cm = h.groupby(["category", "month"])["net_amount"].sum().reset_index()
    cm["index"] = cm["net_amount"] / cm.groupby("category")["net_amount"].transform("mean")
    piv = cm.pivot(index="category", columns="month", values="index")
    fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index, colorscale=SEQ,
                               colorbar=dict(title="index"), hovertemplate="%{y} · %{x}<br>index %{z:.2f}<extra></extra>",
                               xgap=2, ygap=2))
    st.plotly_chart(style_fig(fig, 380, "Seasonality index (category revenue ÷ its monthly average)"), use_container_width=True)

with t2:
    cf = read("gold", "customer_features")
    cur = cf[(cf["snapshot"] == "current") & cf["has_history"]].copy()
    if regions:
        cur = cur[cur["region"].isin(regions)]
    # Data-derived segments (transparent rules on RFM features — NOT the generator's hidden personas)
    q_m = cur["monetary_value"].quantile(0.75)
    def seg(r):
        if r["frequency_orders"] == 1 and r["recency_days"] <= 60:
            return "New / first purchase"
        if r["recency_days"] > 180:
            return "Lapsed (>180 days)"
        if r["frequency_orders"] >= 6 and r["monetary_value"] >= q_m:
            return "High-value regulars"
        if r["frequency_orders"] >= 3:
            return "Repeat customers"
        if r["recency_days"] > 90:
            return "At risk (91-180 days)"
        return "Occasional"
    cur["segment"] = cur.apply(seg, axis=1)
    s = cur.groupby("segment").agg(customers=("customer_id", "count"), avg_spend=("monetary_value", "mean"),
                                   avg_orders=("frequency_orders", "mean"), avg_recency=("recency_days", "mean"),
                                   discount_sensitivity=("discount_sensitivity", "mean")).reset_index()
    a, b = st.columns([3, 2])
    fig = px.bar(s.sort_values("customers"), x="customers", y="segment", orientation="h",
                 color_discrete_sequence=[SERIES[0]], hover_data=["avg_spend", "avg_orders", "avg_recency"])
    a.plotly_chart(style_fig(fig, 320, "Customer segments derived from RFM features"), use_container_width=True)
    b.dataframe(s.round(2), hide_index=True, use_container_width=True)
    note("Segment rules use only observed purchase features (recency, frequency, monetary). The synthetic "
         "generator's hidden personas are never exposed to the app or the models.")
    a, b = st.columns(2)
    fq = cur["frequency_orders"].clip(upper=12).value_counts().sort_index().reset_index()
    fq.columns = ["orders", "customers"]
    fig = px.bar(fq, x="orders", y="customers", color_discrete_sequence=[SERIES[0]])
    a.plotly_chart(style_fig(fig, 300, "Purchase frequency (orders per customer, 12 = 12+)"), use_container_width=True)
    fig = px.histogram(cur, x="monetary_value", nbins=40, color_discrete_sequence=[SERIES[0]],
                       labels={"monetary_value": "12-month spend (₹)"})
    a2 = b.plotly_chart(style_fig(fig, 300, "Customer spend distribution"), use_container_width=True)
    aff = read("gold", "customer_category_affinity")
    if len(aff):
        top = aff[aff["affinity_rank"] == 1]["category"].value_counts().reset_index()
        top.columns = ["category", "customers"]
        fig = px.bar(top.sort_values("customers"), x="customers", y="category", orientation="h",
                     color_discrete_sequence=[SERIES[0]])
        st.plotly_chart(style_fig(fig, 320, "Preferred category (highest recency-weighted spend share)"),
                        use_container_width=True)

with t3:
    pp = h.groupby(["product_id", "product_name", "category"]).agg(units=("quantity", "sum"),
                                                                    buyers=("customer_id", "nunique")).reset_index()
    pp = pp.sort_values("units", ascending=False).reset_index(drop=True)
    pp["rank"] = np.arange(1, len(pp) + 1)
    pp["cumulative share of units"] = pp["units"].cumsum() / pp["units"].sum()
    a, b = st.columns(2)
    fig = px.line(pp, x="rank", y="cumulative share of units", color_discrete_sequence=[SERIES[0]],
                  hover_data=["product_name"])
    fig.update_yaxes(tickformat=".0%")
    a.plotly_chart(style_fig(fig, 320, "Long tail: cumulative unit share by product rank"), use_container_width=True)
    b.markdown("**Top products**")
    b.dataframe(pp.head(15)[["rank", "product_name", "category", "units", "buyers"]], hide_index=True,
                use_container_width=True, height=300)
    pf = read("gold", "product_features")
    if len(pf):
        fig = px.scatter(pf, x="recent_buyers", y="return_rate", color="category", hover_data=["product_name", "price"],
                         color_discrete_sequence=SERIES + ["#888888", "#444444"],
                         labels={"recent_buyers": "Buyers in last 90 days", "return_rate": "Return rate"})
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color="#ffffff")))
        st.plotly_chart(style_fig(fig, 360, "Product popularity vs return rate"), use_container_width=True)

with t4:
    cr = read("gold", "category_associations")
    if len(cr):
        piv = cr.pivot(index="antecedent", columns="consequent", values="lift")
        z = np.log2(piv.values.astype(float))
        fig = go.Figure(go.Heatmap(z=z, x=piv.columns, y=piv.index, colorscale=DIVERGING, zmid=0,
                                   customdata=piv.values, xgap=2, ygap=2,
                                   colorbar=dict(title="log2 lift", tickvals=[-1, 0, 1, 2], ticktext=["0.5x", "1x", "2x", "4x"]),
                                   hovertemplate="%{y} → %{x}<br>lift %{customdata:.2f}<extra></extra>"))
        st.plotly_chart(style_fig(fig, 480, "Category affinity: lift of buying column given row, same basket "
                                            "(orange = together more than chance)"), use_container_width=True)
    sr = read("gold", "eda_subcategory_rules")
    if len(sr):
        st.markdown("**Strongest subcategory association rules (same order)**")
        v = sr[(sr["confidence"] >= 0.05)].sort_values("lift", ascending=False).head(25)
        st.dataframe(v[["antecedent", "consequent", "pair_count", "support", "confidence", "lift"]].round(4),
                     hide_index=True, use_container_width=True)
    ins = read("gold", "eda_insights")
    if len(ins):
        st.markdown("**Analysis notes — computed from the data**")
        for r in ins.itertuples():
            with st.expander(r.analysis):
                st.markdown(f"**What:** {r.what}  \n**Why it matters:** {r.why}  \n**How:** {r.how}  \n"
                            f"**Result:** {r.result}  \n**Implication for modelling:** {r.model_implication}")
