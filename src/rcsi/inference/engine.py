"""Recommendation engine — separated from the ML models.

Workflow for a set of customers:
 1. identify customers (known with history / known without history / unknown)
 2. retrieve purchase history (owned products) from the bundle
 3-5. generate candidates with the selected strategy (model scores); cold-start customers
    get segment-popularity fallback candidates; everyone gets fallback top-up candidates
 6. apply business rules (inactive, unavailable, owned, restricted categories/brands)
 7. remove duplicates
 8. diversity constraint (max N per subcategory)
 9. rank, 10. select Top-K
11. attach evidence-based explanations
12. emit rows that satisfy the recommendation output contract

The engine is deterministic for a given bundle + request.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from ..common.runtime import utcnow
from ..models.bundle import STRATEGIES, ModelBundle

OUTPUT_COLUMNS = ["recommendation_id", "customer_id", "recommended_entity_id", "entity_type", "product_name",
                  "category", "subcategory", "brand", "price", "recommendation_score", "recommendation_rank",
                  "recommendation_reason", "reason_code", "recommendation_source", "model_name", "model_version",
                  "generated_at", "valid_until", "run_id", "is_eligible"]


def _fmt_date(v) -> str:
    try:
        return pd.Timestamp(v).strftime("%d %b %Y")
    except Exception:  # noqa: BLE001
        return "earlier"


class RecommendationEngine:
    def __init__(self, bundle: ModelBundle):
        self.b = bundle
        self.products = bundle.products.set_index("product_id")
        purchased = bundle.history[bundle.history["is_purchased"]]
        self.owned = purchased[["customer_id", "product_id"]]
        self.history_customers = set(purchased["customer_id"])
        self.known_customers = set(bundle.customers["customer_id"])
        self.customers = bundle.customers.set_index("customer_id")
        self.top_affinity = (bundle.category_affinity.sort_values("affinity", ascending=False)
                             .drop_duplicates("customer_id").set_index("customer_id"))

    # ------------------------------------------------------------------ public
    def recommend(self, customer_ids, strategy: str | None = None, top_k: int | None = None,
                  apply_availability: bool | None = None, apply_inactive: bool | None = None,
                  run_id: str = "adhoc", model_version: str = "unregistered",
                  return_exclusions: bool = False):
        rules = self.b.rules
        strategy = strategy or self.b.meta.get("default_strategy", "hybrid")
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy '{strategy}'. Available: {list(STRATEGIES)}")
        top_k = int(top_k or rules.get("top_k", 10))
        apply_availability = rules.get("require_availability", True) if apply_availability is None else apply_availability
        apply_inactive = rules.get("exclude_inactive_products", True) if apply_inactive is None else apply_inactive
        ids = [str(c) for c in pd.unique(pd.Series(list(customer_ids), dtype=object)) if c is not None and str(c) != ""]
        owned = self.owned if rules.get("exclude_purchased", True) else None
        pool = top_k * 4 + 20

        personal = [c for c in ids if c in self.history_customers]
        model_c = self.b.model(strategy).candidates(personal, pool, owned) if personal else pd.DataFrame()
        if len(model_c):
            model_c["priority"] = 0
            model_c["source"] = "model"
        # Fallback candidates for every customer (cold-start, or top-up when rules filter too much)
        cust_attr = pd.DataFrame({"customer_id": ids}).merge(self.b.customers, on="customer_id", how="left")
        fb = self.b.popularity.segment_candidates(cust_attr, pool, owned)
        fb["priority"] = 1
        fb["source"] = "fallback"
        cand = pd.concat([model_c, fb], ignore_index=True)
        cand = cand.sort_values(["customer_id", "priority", "score"], ascending=[True, True, False])
        cand = cand.drop_duplicates(["customer_id", "product_id"], keep="first")      # step 7: dedupe

        # --------------------------------------------------- business rules (step 6)
        p = self.products
        cand = cand[cand["product_id"].isin(p.index)].copy()
        cand["exclusion_reason"] = None
        def flag(mask, reason):
            cand.loc[mask & cand["exclusion_reason"].isna(), "exclusion_reason"] = reason
        prod = p.loc[cand["product_id"]]
        if apply_inactive:
            flag(~prod["active_status"].astype(bool).to_numpy(), "inactive_product")
        if apply_availability:
            flag(~prod["is_available"].astype(bool).to_numpy(), "out_of_stock")
        if rules.get("excluded_categories"):
            flag(prod["category"].isin(rules["excluded_categories"]).to_numpy(), "category_restricted")
        if rules.get("excluded_brands"):
            flag(prod["brand"].isin(rules["excluded_brands"]).to_numpy(), "brand_restricted")
        if owned is not None and len(owned):
            o = cand.merge(owned.assign(_o=1), on=["customer_id", "product_id"], how="left")["_o"].notna().to_numpy()
            flag(o, "already_purchased")
        cand["subcategory"] = prod["subcategory"].to_numpy()

        # ------------------------------------------- diversity + Top-K (steps 8-10)
        ok = cand[cand["exclusion_reason"].isna()].copy()
        ok["sub_rank"] = ok.groupby(["customer_id", "subcategory"]).cumcount() + 1
        cap = int(rules.get("max_per_subcategory", 0) or 0)
        if cap > 0:
            cand.loc[ok.index[ok["sub_rank"] > cap], "exclusion_reason"] = "diversity_cap"
            ok = ok[ok["sub_rank"] <= cap]
        ok["recommendation_rank"] = ok.groupby("customer_id").cumcount() + 1
        top = ok[ok["recommendation_rank"] <= top_k].copy()

        out = self._to_contract(top, strategy, run_id, model_version, rules)
        if return_exclusions:
            ex = cand[cand["exclusion_reason"].notna()][["customer_id", "product_id", "score", "source",
                                                          "exclusion_reason"]]
            ex = ex.merge(p[["product_name", "category"]], left_on="product_id", right_index=True, how="left")
            return out, ex.reset_index(drop=True)
        return out

    # --------------------------------------------------------------- internals
    def _display_score(self, top: pd.DataFrame) -> pd.Series:
        """Rank-consistent relative score in (0, 1]. NOT a probability."""
        s = top["score"].astype(float).clip(lower=0)
        model = top["priority"] == 0
        mx = s[model].groupby(top.loc[model, "customer_id"]).transform("max").replace(0, 1)
        out = pd.Series(np.nan, index=top.index)
        out[model] = s[model] / mx
        min_model = out[model].groupby(top.loc[model, "customer_id"]).min()
        floor = top["customer_id"].map(min_model).fillna(1.0)
        out[~model] = (s[~model] * floor[~model] * 0.99).clip(lower=1e-4)
        return out.round(4)

    def _explain(self, r) -> tuple[str, str]:
        p = self.products
        lookback = self.b.meta.get("popularity_lookback_days", 90)
        et = r.get("evidence_type")
        if r["source"] == "fallback":
            c = self.customers.loc[r["customer_id"]] if r["customer_id"] in self.customers.index else None
            if et == "segment_popularity" and c is not None:
                return (f"Popular with {c['age_group']} shoppers in the {c['region']} region over the last "
                        f"{lookback} days (limited purchase history, so a segment-level recommendation is used).",
                        "segment_popularity")
            return (f"One of the most-bought products over the last {lookback} days "
                    f"(no purchase history available for personalisation).", "global_popularity")
        assoc_ok = isinstance(r.get("evidence_antecedent"), str) and pd.notna(r.get("evidence_confidence"))
        strategy_assoc_share = 1.0
        if "c_association" in r and pd.notna(r.get("score")) and r["score"] > 0:
            strategy_assoc_share = float(r.get("c_association", 0) or 0) / float(r["score"])
        if assoc_ok and (et in ("product_rule", "subcategory_rule")) and strategy_assoc_share >= 0.25:
            ant = r["evidence_antecedent"]
            ant_name = p.loc[ant, "product_name"] if ant in p.index else ant
            ant_sub = p.loc[ant, "subcategory"] if ant in p.index else "that item"
            when = _fmt_date(r.get("evidence_purchase_date"))
            if et == "product_rule":
                return (f"Frequently bought together with {ant_name}, which you bought on {when}: "
                        f"{r['evidence_confidence']:.0%} of baskets with that item also contain this product "
                        f"(lift {r['evidence_lift']:.1f}x).", "association_product")
            cons_sub = p.loc[r["product_id"], "subcategory"]
            return (f"Shoppers who buy {ant_sub} often add {cons_sub} "
                    f"({r['evidence_confidence']:.0%} of {ant_sub} baskets, lift {r['evidence_lift']:.1f}x); "
                    f"you bought {ant_name} on {when}.", "association_subcategory")
        cat = p.loc[r["product_id"], "category"]
        ta = self.top_affinity
        in_top_cat = r["customer_id"] in ta.index and ta.loc[r["customer_id"], "category"] == cat
        cat_clause = (f" It is in your most-purchased category, {cat} "
                      f"({ta.loc[r['customer_id'], 'spend_share']:.0%} of your spend).") if in_top_cat else ""
        # Hybrid: explain with the component that actually contributed most to THIS score
        if "c_als" in r:
            contrib = {k: float(r.get(f"c_{k}", 0) or 0) for k in ("als", "popularity", "category_affinity")}
            dominant = max(contrib, key=contrib.get)
            if contrib[dominant] <= 0:
                dominant = "popularity"
            if dominant == "popularity":
                return (f"Among the most-bought products over the last {lookback} days." + cat_clause, "popularity" + ("+category_affinity" if in_top_cat else ""))
            if dominant == "category_affinity":
                return (f"Matches the category you buy most, {cat} "
                        f"({ta.loc[r['customer_id'], 'spend_share']:.0%} of your spend).", "category_affinity")
        if et == "global_popularity":
            return (f"One of the most-bought products over the last {lookback} days." + cat_clause,
                    "global_popularity")
        reason = "Customers with purchase patterns similar to yours also bought this (collaborative filtering)."
        if in_top_cat:
            return reason + cat_clause, "collaborative_filtering+category_affinity"
        return reason, "collaborative_filtering"

    def _to_contract(self, top: pd.DataFrame, strategy: str, run_id: str, model_version: str, rules: dict) -> pd.DataFrame:
        if top.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)
        p = self.products
        now = utcnow()
        top = top.reset_index(drop=True)
        expl = [self._explain(r) for r in top.to_dict("records")]
        prod = p.loc[top["product_id"]]
        cust = self.customers.reindex(top["customer_id"])
        opt_in = cust["whatsapp_opt_in"].fillna(False).astype(bool).to_numpy() if "whatsapp_opt_in" in cust else False
        out = pd.DataFrame({
            "recommendation_id": [hashlib.sha1(f"{run_id}|{c}|{i}|{strategy}".encode()).hexdigest()[:20]
                                  for c, i in zip(top["customer_id"], top["product_id"])],
            "customer_id": top["customer_id"], "recommended_entity_id": top["product_id"], "entity_type": "product",
            "product_name": prod["product_name"].to_numpy(), "category": prod["category"].to_numpy(),
            "subcategory": prod["subcategory"].to_numpy(), "brand": prod["brand"].to_numpy(),
            "price": prod["price"].to_numpy(),
            "recommendation_score": self._display_score(top).to_numpy(),
            "recommendation_rank": top["recommendation_rank"].astype(int).to_numpy(),
            "recommendation_reason": [e[0] for e in expl], "reason_code": [e[1] for e in expl],
            "recommendation_source": top["source"].to_numpy(),
            "model_name": strategy, "model_version": str(model_version), "generated_at": now,
            "valid_until": now + pd.Timedelta(days=int(rules.get("valid_days", 7))), "run_id": run_id,
            # eligible for activation: known customer with marketing consent and product sellable now
            "is_eligible": (np.asarray(opt_in) & prod["is_available"].astype(bool).to_numpy()
                            & prod["active_status"].astype(bool).to_numpy()),
        })
        return out[OUTPUT_COLUMNS]
