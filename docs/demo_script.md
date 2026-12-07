# Senior-management demo script (≈ 8–9 minutes)

**Before the meeting:** run `bash scripts/run_demo.sh` (or the Databricks jobs), open the app, pre-select customer
**C000017** in the Recommendation Studio, and keep `docs/customer_walkthrough.md` open as backup.
Rule for the whole demo: every number on screen comes from the pipeline; say "synthetic" whenever you quote one.

| Time | Page | Say | Show |
|---|---|---|---|
| 0:00–1:00 | **Executive Overview** | "The question: *what should this customer buy next that complements what they already have* — trousers after a shirt, socks after sneakers. Not upselling, not re-buying the same item. This is an internal POC on synthetic data, built so real data can be plugged in later." | Business objective, KPI tiles (10,000 customers, 500 products, ~99k clean lines). |
| 1:00–2:00 | Executive Overview → **Data Explorer** | "We deliberately injected real-world data problems. The platform found every one, quarantined bad records with reasons, and can prove the numbers add up." | Quality rules tab (20 pass / 10 warn / 0 critical); Reconciliation tab (100,079 = 98,936 + 498 duplicates + 645 quarantined). |
| 2:00–3:00 | **Customer & Product Intelligence** | "Before modelling we checked the behaviour. Festive season peaks; a long tail of products; and strong complementary pairs." | Seasonality heatmap; Basket affinity heatmap (orange cells = bought together more than chance). |
| 3:00–4:30 | **ML Experimentation** | "We compared four approaches fairly: tuned and selected on one month, then tested on the next two months the models never saw. The popular-items baseline is strong — pure collaborative filtering loses to it. The hybrid wins: about 13% better ranking quality and 9% more customers with at least one correct suggestion, while using six times more of the catalogue." | Selected-strategy tiles and 'Why this model' box; Model comparison bar chart (test, warm). |
| 4:30–6:30 | **Recommendation Studio** (centrepiece) | "Here is one customer. Their history: shirts, trousers… The registered model runs *now*. Top pick: a belt — because 17% of baskets with the shirt they bought on 20 November also contain it, three times more than chance. Every reason is evidence, not a story. Products they own, out-of-stock and too-similar items were removed by business rules." | Profile + history → *Generate* → cards with reasons → exclusions expander → *Run comparison* across strategies. |
| 6:30–7:30 | **Business Activation** | "Turning signals into action: an audience of consenting customers, a personalised WhatsApp preview and the exact payload a CRM would receive. It is locked to simulation — nothing is sent." | Audience KPIs, WhatsApp bubble, JSON payload. |
| 7:30–8:15 | **Monitoring** | "Every run is recorded. Drift monitoring flags that recency shifted between October and December — expected seasonality — and our simulated drift test proves alerts fire." | Pipeline runs; Drift tab actual vs simulated. |
| 8:15–9:00 | **Architecture** + close | "Built on Databricks patterns — Unity Catalog, Delta, MLflow, Lakeflow Jobs, Model Serving, Apps — and configuration-driven: a different source schema runs with a YAML change. Next steps: client data discovery, re-validate features and models on real data, and a controlled pilot with a hold-out group — the only way to measure real uplift." | Architecture diagram; onboarding note. |

## Must-say caveats (say them before you are asked)
1. Synthetic data: metrics show the method works, not that revenue will rise.
2. Databricks deployment artefacts are ready but were not executed on a workspace in this build.
3. Model choice will be re-done on real data.

## Likely interruptions and short answers
* *"Why is precision only 5%?"* — It is measured against what customers bought on their own within 60 days, without any nudge; what matters is the fair gap to the baseline. Campaign conversion is a different (and testable) quantity.
* *"Is that score a probability?"* — No, a relative ranking score within one customer's list.
* *"Could this message actually go out?"* — No. Live activation is not implemented by design.
