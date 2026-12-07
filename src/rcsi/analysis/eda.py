"""Exploratory data analysis on Silver data -> reusable Gold ``eda_*`` tables.

Each analysis produces (a) a table the app charts directly and (b) a row in
``gold.eda_insights`` explaining what/why/how, the *computed* result, and the
implication for model selection. Result text is generated from the numbers, so it
cannot drift from the data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.runtime import RunContext
from ..features.build import SilverData
from ..models.association import mine_pair_rules


def run_eda(ctx: RunContext) -> dict[str, int]:
    sd = SilverData.load(ctx.store)
    tx = sd.transactions.merge(sd.products[["product_id", "category", "subcategory", "product_name"]], on="product_id")
    tx["month"] = pd.to_datetime(tx["transaction_date"]).dt.to_period("M").astype(str)
    data_end = sd.data_end
    out: dict[str, pd.DataFrame] = {}
    insights = []

    def add(analysis, what, why, how, result, implication):
        insights.append(dict(analysis=analysis, what=what, why=why, how=how, result=result,
                             model_implication=implication, run_id=ctx.run_id))

    # --- KPIs -------------------------------------------------------------------------------
    orders = tx.groupby("order_id").agg(value=("net_amount", "sum"), lines=("transaction_id", "count"),
                                        customer_id=("customer_id", "first"))
    kpi = {"customers_registered": len(sd.customers), "customers_with_purchases": tx["customer_id"].nunique(),
           "products": len(sd.products), "transaction_lines": len(tx), "orders": len(orders),
           "revenue": float(tx["net_amount"].sum()), "avg_order_value": float(orders["value"].mean()),
           "avg_basket_size": float(orders["lines"].mean()),
           "multi_item_basket_share": float((orders["lines"] > 1).mean()),
           "data_start": str(pd.to_datetime(tx["transaction_date"]).min().date()),
           "data_end": str((data_end - pd.Timedelta(days=1)).date())}
    out["eda_kpis"] = pd.DataFrame([{"metric": k, "value": str(v)} for k, v in kpi.items()])

    # --- Monthly trend ----------------------------------------------------------------------
    m = tx.groupby("month").agg(revenue=("net_amount", "sum"), orders=("order_id", "nunique"),
                                customers=("customer_id", "nunique"), lines=("transaction_id", "count")).reset_index()
    out["eda_monthly_sales"] = m
    peak = m.loc[m["revenue"].idxmax()]
    add("Monthly sales trend", "Revenue, orders and active customers per month",
        "Seasonality changes what is relevant to recommend and when", "Sum of net_amount and distinct orders by month",
        f"Peak month {peak['month']} with revenue {peak['revenue']:,.0f}; lowest month revenue "
        f"{m['revenue'].min():,.0f} ({m['revenue'].min() / peak['revenue']:.0%} of peak).",
        "Use recency-decayed interactions and a trailing popularity window so recommendations follow the season; "
        "evaluate on a chronological hold-out rather than a random split.")

    # --- Category revenue -------------------------------------------------------------------
    c = tx.groupby("category").agg(revenue=("net_amount", "sum"), units=("quantity", "sum"),
                                   orders=("order_id", "nunique"), customers=("customer_id", "nunique")).reset_index()
    c["revenue_share"] = c["revenue"] / c["revenue"].sum()
    out["eda_category_revenue"] = c.sort_values("revenue", ascending=False)
    top = c.sort_values("revenue", ascending=False).iloc[0]
    add("Revenue by category", "Revenue, units and buyers per category", "Shows where cross-sell value concentrates",
        "Sum of net_amount by product category",
        f"Top category {top['category']} = {top['revenue_share']:.1%} of revenue across {len(c)} categories.",
        "Category affinity is a useful explanatory feature; diversity constraints stop a dominant category "
        "crowding out complementary ones.")

    # --- Category x month seasonality index ---------------------------------------------------
    cm = tx.groupby(["category", "month"])["net_amount"].sum().reset_index()
    cm["index"] = cm["net_amount"] / cm.groupby("category")["net_amount"].transform("mean")
    out["eda_category_seasonality"] = cm

    # --- Product popularity / long tail -----------------------------------------------------
    pp = tx.groupby(["product_id", "product_name", "category"]).agg(buyers=("customer_id", "nunique"),
                                                                     units=("quantity", "sum"),
                                                                     revenue=("net_amount", "sum")).reset_index()
    pp = pp.sort_values("units", ascending=False).reset_index(drop=True)
    pp["rank"] = np.arange(1, len(pp) + 1)
    pp["cum_units_share"] = pp["units"].cumsum() / pp["units"].sum()
    out["eda_product_popularity"] = pp
    top20 = float(pp.loc[pp["rank"] <= max(1, int(0.2 * len(sd.products))), "units"].sum() / pp["units"].sum())
    unsold = len(sd.products) - len(pp)
    add("Product popularity (long tail)", "Units and buyers per product, ranked", "A strong long tail means a pure "
        "popularity model recommends the same few items to everyone", "Rank products by units; cumulative share",
        f"Top 20% of products generate {top20:.0%} of units; {unsold} catalogue products have no sales.",
        "Popularity is a necessary baseline but will have low catalogue coverage; personalised models are needed "
        "to surface relevant long-tail items, and a subcategory back-off helps sparse products.")

    # --- Purchase frequency, recency, spend --------------------------------------------------
    cf = tx.groupby("customer_id").agg(orders=("order_id", "nunique"), spend=("net_amount", "sum"),
                                       last=("transaction_date", "max"))
    cf["recency_days"] = (data_end - pd.to_datetime(cf["last"])).dt.days
    freq = cf["orders"].clip(upper=10).value_counts().sort_index().rename_axis("orders").reset_index(name="customers")
    freq["orders"] = freq["orders"].astype(int).astype(str).replace({"10": "10+"})
    out["eda_customer_frequency"] = freq
    out["eda_customer_recency"] = pd.cut(cf["recency_days"], [-1, 30, 60, 90, 180, 365, 10_000],
                                         labels=["0-30", "31-60", "61-90", "91-180", "181-365", "365+"]
                                         ).value_counts().sort_index().rename_axis("recency_bucket").reset_index(name="customers")
    out["eda_customer_recency"]["recency_bucket"] = out["eda_customer_recency"]["recency_bucket"].astype(str)
    cf_spend = cf["spend"]
    out["eda_customer_spend"] = pd.DataFrame({"decile": np.arange(1, 11), "spend_upper_bound": cf_spend.quantile(
        np.linspace(0.1, 1.0, 10)).to_numpy()})
    one_order = float((cf["orders"] == 1).mean())
    add("Purchase frequency", "Distribution of orders per purchasing customer",
        "Few orders per customer means little personal history to learn from", "Distinct orders per customer",
        f"{one_order:.0%} of purchasing customers have exactly one order; median orders = {cf['orders'].median():.0f}.",
        "Many customers have thin histories: item-to-item association rules (need only one anchor purchase) "
        "and fallbacks matter as much as collaborative filtering.")
    add("Customer recency", "Days since last purchase at the end of the data", "Lapsed customers need different "
        "treatment from active ones", "data_end - last purchase date",
        f"{float((cf['recency_days'] <= 90).mean()):.0%} of purchasing customers bought within the last 90 days.",
        "Recency decay in interaction strength prioritises recent purchases as cross-sell anchors.")

    # --- Basket size ----------------------------------------------------------------------
    bs = orders["lines"].clip(upper=6).value_counts().sort_index().rename_axis("basket_size").reset_index(name="orders")
    bs["basket_size"] = bs["basket_size"].astype(int).astype(str).replace({"6": "6+"})
    out["eda_basket_size"] = bs
    add("Basket size", "Lines per order", "Market basket analysis only learns from multi-item baskets",
        "Count of lines per order_id", f"Average basket size {kpi['avg_basket_size']:.2f}; "
        f"{kpi['multi_item_basket_share']:.0%} of orders contain more than one product.",
        "Enough multi-item baskets exist to mine reliable pairwise rules at subcategory level; product-level "
        "rules are sparser, so minimum support and a subcategory back-off are needed.")

    # --- Repeat behaviour -----------------------------------------------------------------
    first = tx.sort_values("transaction_date").drop_duplicates(["customer_id", "product_id"])
    repeat_lines = len(tx) - len(first)
    rep_sub = (tx.groupby(["customer_id", "product_id", "subcategory"])["order_id"].nunique().reset_index()
               .assign(rep=lambda d: d["order_id"] > 1).groupby("subcategory")["rep"].mean()
               .sort_values(ascending=False).rename("repeat_rate").reset_index())
    out["eda_repeat_by_subcategory"] = rep_sub
    add("Repeat purchasing", "Share of lines that re-buy a product the customer already bought",
        "Cross-sell must be separated from repeat purchase", "Lines minus first purchase per (customer, product)",
        f"{repeat_lines / len(tx):.1%} of lines are repeat purchases; highest repeat rate subcategory: "
        f"{rep_sub.iloc[0]['subcategory']} ({rep_sub.iloc[0]['repeat_rate']:.0%}).",
        "Evaluation excludes previously bought products from the ground truth and the engine excludes owned "
        "products, so metrics measure cross-sell rather than replenishment.")

    # --- Co-occurrence / affinity -----------------------------------------------------------
    b = tx[["order_id", "category"]].rename(columns={"order_id": "basket_id"})
    cat_rules = mine_pair_rules(b, "category", min_pair_count=1)
    out["eda_category_cooccurrence"] = cat_rules
    sub_rules = mine_pair_rules(tx[["order_id", "subcategory"]].rename(columns={"order_id": "basket_id"}),
                                "subcategory", min_pair_count=3)
    out["eda_subcategory_rules"] = sub_rules
    if len(sub_rules):
        best = sub_rules.sort_values("lift", ascending=False).iloc[0]
        strong = sub_rules[(sub_rules["lift"] > 2) & (sub_rules["confidence"] > 0.1)]
        add("Product / category co-occurrence", "Pairwise association rules between subcategories in the same order",
            "Complementary relationships are the core cross-sell signal", "support, confidence and lift over orders",
            f"{len(strong)} subcategory rules with lift > 2 and confidence > 10%; strongest: {best['antecedent']} -> "
            f"{best['consequent']} (lift {best['lift']:.1f}, confidence {best['confidence']:.0%}).",
            "Association rules capture complementary structure directly and provide human-readable explanations.")

    # --- Store / channel ----------------------------------------------------------------------
    if sd.stores is not None:
        st = tx.merge(sd.stores, on="store_id", how="left").groupby(["store_id", "store_name", "region", "store_type"],
                                                                    dropna=False).agg(
            revenue=("net_amount", "sum"), orders=("order_id", "nunique")).reset_index()
        out["eda_store_sales"] = st.sort_values("revenue", ascending=False)
    ch = tx.groupby(["month", "sales_channel"])["net_amount"].sum().reset_index()
    out["eda_channel_month"] = ch

    # --- Sparsity and cold start ------------------------------------------------------------
    n_u, n_i = tx["customer_id"].nunique(), tx["product_id"].nunique()
    n_ui = tx[["customer_id", "product_id"]].drop_duplicates().shape[0]
    density = n_ui / (n_u * n_i)
    no_tx = len(sd.customers) - n_u
    recent_new = sd.customers[pd.to_datetime(sd.customers["registration_date"]) >= data_end - pd.Timedelta(days=60)]
    launch = pd.to_datetime(sd.products["launch_date"])
    new_products = sd.products[launch >= data_end - pd.Timedelta(days=60)]
    sold_new = tx[tx["product_id"].isin(new_products["product_id"])]["product_id"].nunique()
    out["eda_sparsity"] = pd.DataFrame([dict(customers=n_u, products=n_i, interactions=n_ui, density=density,
                                             avg_products_per_customer=n_ui / n_u,
                                             customers_without_purchases=no_tx,
                                             customers_registered_last_60d=len(recent_new),
                                             products_launched_last_60d=len(new_products),
                                             new_products_with_sales=sold_new)])
    add("Interaction sparsity", "Density of the customer x product interaction matrix",
        "Sparse matrices limit how much collaborative filtering can learn per customer",
        "distinct (customer, product) pairs / (customers x products)",
        f"Density {density:.2%}: on average {n_ui / n_u:.1f} distinct products per purchasing customer out of {n_i}.",
        "Implicit-feedback matrix factorisation (ALS) is designed for sparse data; low-rank factors and "
        "regularisation are tuned on a validation window.")
    add("Cold start", "Customers and products with little or no history",
        "Personalised models cannot score entities they have never seen",
        "Registered customers with no purchase; recent registrations and launches",
        f"{no_tx} registered customers have no purchases; {len(recent_new)} registered in the last 60 days; "
        f"{len(new_products)} products launched in the last 60 days ({sold_new} of them sold).",
        "Segment popularity (region x age group) serves new customers; subcategory-level rules let new products "
        "inherit complementary relationships from their subcategory.")

    out["eda_insights"] = pd.DataFrame(insights)
    counts = {}
    for name, df in out.items():
        counts[name] = ctx.store.write(df, "gold", name)
    return counts
