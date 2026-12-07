# Algorithm explanation

Four strategies share one interface (`rcsi.models.base.Recommender`: `fit`, `candidates`, `save`/`load`, `params`).
Each converts the common `TrainingData` (point-in-time transactions, interactions, affinity) into its own input
format — the *model-specific adapters*.

| Strategy | Learns from | Uses customer attributes? | Cold start | Explanation it can give |
|---|---|---|---|---|
| Popularity | distinct buyers per product, last 90 days | segment fallback only (region × age group) | yes | "most bought (in your segment)" |
| Association rules | baskets (orders) | no | needs ≥1 purchase | the exact rule: antecedent, confidence, lift |
| ALS (implicit CF) | customer × product interaction strengths | **no** — interactions only | no | "similar customers bought this" (no item-level reason exists) |
| Hybrid | the three above + category affinity | category affinity (engineered) | via fallback | the component that contributed most |

## 1. Popularity baseline — the bar every model must clear

`score(p) = buyers_90d(p) / max_p buyers_90d`. Owned products are excluded per customer.
Segment variant: same within `(region, age_group)`; used for customers without history, topped up with global
popularity. **Why keep it:** it is cheap, robust and surprisingly strong — on this data it beats pure ALS.

## 2. Market basket analysis (association rules)

Over N baskets (orders), for a rule A → B:

* support(A,B) = baskets with A and B / N
* confidence(A→B) = support(A,B) / support(A) — "of baskets with A, how many also have B"
* lift(A→B) = confidence(A→B) / support(B) — "how much more likely than chance"; 1 = independent

**Worked example.** 1,000 baskets; 100 contain a shirt, 80 a belt, 30 both.
support = 30/1000 = 0.03; confidence = 30/100 = 0.30; lift = 0.30 / (80/1000) = **3.75**.
A shirt buyer is 3.75× as likely as an average shopper to have a belt in the same basket.

**Real example from this run** (subcategory level, 59,564 orders): Shirts → Trousers, confidence 47%, lift 7.0×.

**Implementation choices.**
* Pairwise rules (the 2-itemset stage of Apriori/FP-Growth) counted *exactly* with a self-join on basket id —
  cross-sell only needs item → item rules, and exact counting is cheap at this scale. FP-Growth (e.g.
  `pyspark.ml.fpm.FPGrowth`) is the drop-in choice when longer itemsets or much larger data are needed.
* Two levels: **product** rules (specific, sparse) and **subcategory** rules (dense) used as a weighted back-off
  and expanded to the most-bought products of the consequent subcategory — this is how long-tail and new
  products inherit complementary knowledge.
* Thresholds (`min_pair_count`, `min_confidence`, `min_lift`) and **blocked category pairs** come from config.

**Customer scoring.** For each owned product h (weight w_h = recency-decayed quantity ÷ customer max):
`score(j) = Σ_h w_h·confidence(h→j) + β·Σ_h w_h·confidence(sub(h)→sub(j))·share(j)`. The strongest single
contribution is stored as the **evidence** shown in the explanation.

## 3. Implicit-feedback collaborative filtering (ALS)

**Collaborative filtering** recommends what customers with similar behaviour bought, without knowing *why*.

**User–item matrix.** Rows = customers, columns = products, cell r_ui = interaction strength:
recency-decayed purchased quantity − decayed returns + decayed engagement (view 0.1, wishlist 0.3, add-to-cart 0.5;
half-life 90 days). Density here is 1.9% — very sparse.

**Implicit feedback.** No ratings exist; a purchase means "probably likes", absence means "unknown", not "dislikes".
Hu, Koren & Volinsky (2008) model a preference p_ui = 1 if r_ui > 0 and a confidence c_ui = 1 + α·r_ui.

**Latent factors.** Each customer gets a vector x_u and each product y_i (k = 32 dimensions here). Training minimises
Σ c_ui (p_ui − x_u·y_i)² + λ(‖x_u‖² + ‖y_i‖²) over **all** cells (unobserved cells have c = 1, p = 0).

**Training (Alternating Least Squares).** Fix Y, solve every x_u in closed form; fix X, solve every y_i; repeat.
x_u = (YᵀY + Yᵀ(C_u − I)Y + λI)⁻¹ Yᵀ C_u p_u — YᵀY is shared, so each solve only touches that user's items.

Tiny example: α = 10, a customer bought a shirt once (strength 1) → c = 11; a never-bought belt → c = 1, p = 0.
The model is pushed 11× harder to score the shirt near 1 than to score the belt near 0, so a belt can still score
high if similar customers bought shirts *and* belts.

**Recommendation.** score(u, i) = x_u·y_i; owned items masked; top-N via `argpartition` (no full sort).

**Tuned on validation:** factors {16, 32} × λ {0.05, 0.5} × α {10, 40} → selected k=32, λ=0.5, α=10.

**Limitations.** Cannot score customers or products unseen in training (cold start); scores are not
interpretable per item; does not use customer attributes, price or season directly.

**Why NumPy and not Spark ALS?** Identical maths and hyper-parameters, but the learned factors are packaged inside
an MLflow pyfunc that runs in a plain Python Model Serving container — a Spark ALS model cannot be served there
directly. For client scale, train with `pyspark.ml.recommendation.ALS(implicitPrefs=True)` and export
`userFactors`/`itemFactors` into the same bundle format (see low_level_design.md).

## 4. Hybrid

Candidates = union of each component's top-N (ALS 100, association 100, popularity 50) — never the full
customer × product Cartesian product. For each candidate:

`hybrid = w_als·norm_als + w_assoc·norm_assoc + w_pop·pop + w_aff·norm_affinity(category)`

* norm_als: min–max within the customer's ALS list; norm_assoc: ÷ customer max; pop: global [0,1];
  norm_affinity: the customer's recency-weighted spend share in that category ÷ their top category share.
* Weights tuned on validation from a config grid; selected {als .25, association .25, popularity .45, affinity .05}.

Why it wins here: association/ALS identify **which complementary need** a customer has; popularity is a good
proxy for **which product** within that need sells. Neither signal alone is as good.

**Explanation rule:** if association evidence contributes ≥25% of the score, cite the rule; otherwise cite the
largest of ALS / popularity / category affinity. A test (`test_hybrid_reason_matches_dominant_component`) enforces
that an explanation never names a mechanism that did not drive the score.

## Why final model selection must be revisited with client data

Synthetic behaviour encodes our assumptions (complement graph, persona mix, popularity skew). Real data will differ
in sparsity, basket size, seasonality, catalogue churn and return behaviour — any of which can reorder the
strategies. The evaluation protocol, interfaces and engine are reusable; the *choice* is not.

## Alternatives considered

| Alternative | Why not in the POC |
|---|---|
| Item-kNN (cosine on co-purchase) | Very close to association rules here; adds little |
| LightFM / factorisation machines with side features | Useful once real attributes exist; extra dependency |
| Sequence models (GRU4Rec, SASRec), two-tower retrieval | Need much more data and GPU serving; unjustified for POC |
| Gradient-boosted re-ranker (LightGBM) on features | Good next step on real data; needs reliable negatives |
| Spark FPGrowth / Spark ALS | Scale path; not needed for 100k lines and not directly servable |
