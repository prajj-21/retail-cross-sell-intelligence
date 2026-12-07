# Feature dictionary

All features are computed by `src/rcsi/features/build.py` **as of a cutoff** (`as_of`, exclusive): only records
strictly before the cutoff are used. `tests/unit/test_features_and_splits.py::test_no_leakage_future_records_do_not_change_features`
proves that adding future transactions leaves every feature unchanged.

These are **initial demonstration features**, not client-approved features. "Consumed by" states exactly which
models read each feature — e.g. ALS reads *only* interaction strength, never customer attributes.

## Interaction features — `gold.customer_product_interactions` (grain: customer × product)

| Feature | Source columns | Logic | Business meaning | Type | Consumed by | Limitations |
|---|---|---|---|---|---|---|
| purchase_count | transactions.order_id | distinct orders containing the product | how often re-bought | int | engine (owned rule), app | ignores quantity |
| total_quantity | quantity | Σ quantity | volume | int | app | — |
| decayed_quantity | quantity, transaction_date | Σ qty × 0.5^(age_days/90) | recent, weighted engagement | float | association (history weights) | half-life is a guess; tune on real data |
| returned_quantity / decayed_returns | returns.returned_quantity, return_date | Σ (decayed) returned units, returns before as_of only | dissatisfaction | float | strength | returns lag purchases; recent purchases may still be returned |
| engagement_score | engagement.event_type, event_timestamp | Σ weight(view .1, wishlist .3, cart .5) × decay | digital interest | float | strength | weights are assumptions |
| **strength** | above | max(0, decayed_qty − decayed_returns + engagement_score) | implicit preference | float | **ALS** (confidence 1+α·strength) | conflates purchase and browse |
| is_purchased | purchase_count | > 0 | owned | bool | engine owned-exclusion, ground truth | — |
| last_purchase_date | transaction_date | max | recency anchor for reasons | timestamp | explanations | — |

## Customer features — `gold.customer_features` (grain: customer × snapshot)

| Feature | Source | Logic | Business meaning | Type | Consumed by | Limitations |
|---|---|---|---|---|---|---|
| recency_days | transaction_date | as_of − last purchase (days) | how recently active | int | segments, drift | NaN when no history |
| frequency_orders | order_id | distinct orders | loyalty | float | segments, drift | — |
| monetary_value | net_amount | Σ | value | float | segments, drift | not margin |
| avg_order_value | order totals | mean order value | basket value | float | drift | — |
| avg_basket_size | lines per order | mean | multi-item propensity | float | app | — |
| total_units, distinct_products | quantity, product_id | Σ / count distinct | breadth | float | app | — |
| distinct_categories | products.category | count distinct | cross-category behaviour | float | drift | — |
| top_category | net_amount by category | arg-max spend | preferred category | string | drift (JS), app | ties broken by order |
| discount_sensitivity | discount | share of lines with discount > 0 | promo responsiveness | float | drift, app | does not use discount depth |
| online_share | sales_channel | share of online lines | channel preference (observed) | float | drift | — |
| preferred_channel_observed | online_share | Online if ≥ 0.5 else Store; None if no history | channel | string | drift (JS) | — |
| tenure_days | customers.registration_date | as_of − registration | relationship length | int | drift | — |
| returned_units, return_rate | returns | Σ returned / units | return behaviour | float | app | — |
| region, age_group, loyalty_tier, preferred_channel | customer master | carried | static attributes known at registration | string | **popularity segment fallback** (region, age_group) | demographic fallback can reinforce averages |
| has_history | frequency_orders | > 0 | warm vs cold | bool | app, drift filters | — |
| snapshot / as_of_date | — | reference = test cutoff; current = data end | drift comparison | string/ts | monitoring | — |

## Category affinity — `gold.customer_category_affinity` (grain: customer × category)

| Feature | Logic | Consumed by |
|---|---|---|
| spend, spend_share | Σ net_amount; share of customer total | explanations ("65% of your spend"), app |
| decayed_spend, **affinity** | Σ net_amount × 0.5^(age/90); share of customer decayed total | **hybrid** (normalised by the customer's top affinity), app |
| affinity_rank | rank within customer | app ("preferred category") |

## Product features — `gold.product_features` (grain: product)

| Feature | Logic | Consumed by | Note |
|---|---|---|---|
| buyers, units, revenue, orders | all-time before as_of | app | — |
| recent_buyers, popularity_rank | distinct buyers in last 90 days | popularity model, app | — |
| return_rate | returned units / units | app | candidate business rule on real data |
| days_since_launch | as_of − launch_date | app, cold-start analysis | — |
| is_available, available_quantity_total | Σ inventory > 0 (current snapshot) | **engine availability rule (serving only)** | not point-in-time → disabled in back-tests |
| active_status, price_segment, category, subcategory, brand | product master | engine rules, diversity cap, reasons | — |

## Model-specific transformations (not in Gold)

| Model | Transformation |
|---|---|
| Association | baskets = (order_id, product_id) / (order_id, subcategory); pairwise counts → support, confidence, lift |
| ALS | sparse CSR confidence matrix C = 1 + α·strength over the full product catalogue |
| Popularity | distinct buyers in trailing window, globally and per (region, age_group) |
| Hybrid | per-customer min-max / max normalisation of component scores; affinity joined by product category |

## Feature selection & review on client data
Expect to add: size/fit and colour, occasion (festive/wedding/workwear), store vs online context, price-band
affinity, brand affinity, margin, return reasons. Every new feature must keep the `as_of` contract and get a leakage test.
