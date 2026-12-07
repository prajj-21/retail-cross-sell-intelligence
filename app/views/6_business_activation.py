import json

import plotly.express as px
import streamlit as st
from components.ui import SERIES, empty_state, header, kpi, note, style_fig
from services.data import get_cfg, read

from rcsi.activation.simulator import build_audience, render_message, reverse_etl_payload

header("Operate", "Business Activation", "Turn recommendation signals into campaign-ready audiences — simulation mode")
st.error("SIMULATION MODE — no messages are sent and no external system is contacted. Live activation is "
         "intentionally not implemented in this POC and requires explicit authorisation.")

recs = read("serving", "recommendations")
hist = read("gold", "customer_purchase_history")
cust = read("silver", "customers")
if recs.empty:
    empty_state("published recommendations", "python -m rcsi.pipeline --config demo --job inference")
    st.stop()
cfg = get_cfg()

f1, f2, f3, f4 = st.columns(4)
max_rank = f1.slider("Include ranks up to", 1, int(recs["recommendation_rank"].max()), 3)
min_score = f2.slider("Minimum recommendation score", 0.0, 1.0, 0.0, 0.05,
                      help="Relative ranking score, not a probability")
cats = f3.multiselect("Recommended category", sorted(recs["category"].unique()))
sources = f4.multiselect("Recommendation source", ["model", "fallback"], default=["model"],
                         help="model = personalised; fallback = popularity for customers with little history")
require = st.checkbox("Apply eligibility rules (WhatsApp consent, product active and in stock)", value=True)
aud = build_audience(recs, hist, cust, max_rank, min_score, cats, require, sources)

c = st.columns(4)
kpi(c[0], "Audience customers", f"{aud['customer_id'].nunique():,}")
kpi(c[1], "Customer × product signals", f"{len(aud):,}")
kpi(c[2], "Share of all customers", f"{aud['customer_id'].nunique() / max(1, recs['customer_id'].nunique()):.1%}")
kpi(c[3], "Messages sent", "0", "simulation")
st.write("")
if aud.empty:
    st.warning("No customers match these filters.")
    st.stop()

a, b = st.columns(2)
cc = aud["category"].value_counts().rename_axis("category").reset_index(name="signals")
fig = px.bar(cc.sort_values("signals"), x="signals", y="category", orientation="h", color_discrete_sequence=[SERIES[0]])
a.plotly_chart(style_fig(fig, 320, "Audience by recommended category"), use_container_width=True)
rc = aud["reason_code"].value_counts().rename_axis("reason").reset_index(name="signals")
fig = px.bar(rc.sort_values("signals"), x="signals", y="reason", orientation="h", color_discrete_sequence=[SERIES[2]])
b.plotly_chart(style_fig(fig, 320, "Why customers are in the audience (reason code)"), use_container_width=True)

st.subheader("Personalised message preview")
channel = st.radio("Channel", ["whatsapp", "email"], horizontal=True)
tpl = st.text_area("Template (fields: {anchor_item}, {anchor_category}, {product_name}, {category}, {brand}, {price})",
                   cfg.get(f"activation.message_templates.{channel}"), height=80)
sample = aud.sort_values(["customer_id", "recommendation_rank"]).drop_duplicates("customer_id").head(6)
m1, m2 = st.columns([1, 1.3])
with m1:
    first = sample.iloc[0].to_dict()
    st.markdown("**Simulated WhatsApp nudge**")
    st.markdown(
        "<div style='background:#e5ddd5;border-radius:10px;padding:14px;max-width:360px'>"
        "<div style='background:#dcf8c6;border-radius:8px;padding:10px 12px;font-size:.9rem;color:#111;"
        "box-shadow:0 1px 1px rgba(0,0,0,.1)'>" + render_message(first, tpl) +
        "<div style='text-align:right;font-size:.7rem;color:#667'>preview · not sent</div></div></div>",
        unsafe_allow_html=True)
    st.caption(f"Customer {first['customer_id']} · rank {first['recommendation_rank']} · {first['reason_code']}")
with m2:
    st.markdown("**More previews**")
    for r in sample.iloc[1:].to_dict("records"):
        st.markdown(f"- `{r['customer_id']}` — {render_message(r, tpl)}")

st.subheader("Export & Reverse ETL preview")
out = aud.assign(message_preview=[render_message(r, tpl) for r in aud.to_dict("records")], channel=channel,
                 activation_mode="simulation")
cols = ["customer_id", "recommended_entity_id", "product_name", "category", "recommendation_rank",
        "recommendation_score", "reason_code", "anchor_item", "channel", "message_preview", "model_version",
        "valid_until", "activation_mode"]
e1, e2 = st.columns([1, 1.4])
e1.download_button("Download audience (CSV)", out[cols].to_csv(index=False).encode(), "activation_audience.csv",
                   "text/csv", type="primary")
e1.dataframe(out[cols].head(100), hide_index=True, use_container_width=True, height=300)
payload = reverse_etl_payload(out.head(300), channel, "SIM-APP-PREVIEW")
e2.markdown("**Payload a CRM / engagement platform would receive** (first 2 customers — not transmitted)")
e2.code(json.dumps(payload[:2], indent=2, default=str), language="json")
note("In production this step would be a governed Reverse ETL sync (e.g. a Lakeflow Job writing to the CRM's API) "
     "with consent re-checks, frequency capping, a hold-out control group to measure incremental uplift, and an "
     "audit trail. None of that is executed here.")
