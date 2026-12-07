import copy

import pandas as pd
import pytest

from rcsi.activation.simulator import ActivationModeError, assert_simulation, build_audience
from rcsi.inference.engine import OUTPUT_COLUMNS, RecommendationEngine
from rcsi.serving.pyfunc_model import RequestValidationError, validate_request

STRATS = ("popularity", "association", "als", "hybrid")


def _warm(bundle, n=30):
    return bundle.history[bundle.history["is_purchased"]]["customer_id"].unique()[:n]


@pytest.mark.parametrize("strategy", STRATS)
def test_output_contract_and_rules(bundle, strategy):
    ids = _warm(bundle)
    recs = RecommendationEngine(bundle).recommend(ids, strategy, top_k=5, run_id="r1", model_version="7")
    assert list(recs.columns) == OUTPUT_COLUMNS
    assert recs.groupby("customer_id").size().max() <= 5
    assert not recs.duplicated(["customer_id", "recommended_entity_id"]).any()
    for _, g in recs.groupby("customer_id"):
        assert list(g["recommendation_rank"]) == list(range(1, len(g) + 1))
        assert g["recommendation_score"].is_monotonic_decreasing
    assert recs["recommendation_score"].between(0, 1, inclusive="right").all()
    owned = bundle.history[bundle.history["is_purchased"]][["customer_id", "product_id"]]
    assert recs.merge(owned, left_on=["customer_id", "recommended_entity_id"],
                      right_on=["customer_id", "product_id"]).empty
    p = bundle.products.set_index("product_id").loc[recs["recommended_entity_id"]]
    assert p["active_status"].all() and p["is_available"].all()
    assert (recs["model_version"] == "7").all() and recs["recommendation_reason"].str.len().gt(20).all()


def test_diversity_cap(bundle):
    recs = RecommendationEngine(bundle).recommend(_warm(bundle), "hybrid", top_k=10)
    cap = bundle.rules["max_per_subcategory"]
    assert recs.groupby(["customer_id", "subcategory"]).size().max() <= cap


def test_excluded_category_and_inactive_rules(bundle):
    b = copy.copy(bundle)
    b.rules = {**bundle.rules, "excluded_categories": ["Footwear"]}
    b.products = bundle.products.copy()
    victim = RecommendationEngine(bundle).recommend(_warm(bundle, 5), "popularity", 3)["recommended_entity_id"].iloc[0]
    b.products.loc[b.products["product_id"] == victim, "active_status"] = False
    recs, ex = RecommendationEngine(b).recommend(_warm(bundle, 5), "popularity", 3, return_exclusions=True)
    assert "Footwear" not in set(recs["category"]) and victim not in set(recs["recommended_entity_id"])
    assert {"inactive_product", "category_restricted"} & set(ex["exclusion_reason"])


def test_cold_start_and_unknown_customers(bundle):
    known_no_hist = sorted(set(bundle.customers["customer_id"]) - set(bundle.history["customer_id"]))
    ids = known_no_hist[:2] + ["NOT_A_CUSTOMER"]
    recs = RecommendationEngine(bundle).recommend(ids, "hybrid", 5)
    assert set(recs["customer_id"]) == set(ids)
    assert (recs["recommendation_source"] == "fallback").all()
    assert set(recs[recs.customer_id == "NOT_A_CUSTOMER"]["reason_code"]) == {"global_popularity"}


def test_association_reasons_cite_real_evidence(bundle):
    recs = RecommendationEngine(bundle).recommend(_warm(bundle, 60), "association", 5)
    r = recs[recs["reason_code"].str.startswith("association")]
    assert len(r) and r["recommendation_reason"].str.contains("lift").all()


def test_hybrid_reason_matches_dominant_component(bundle):
    """Explanations must not claim a mechanism that did not drive the score."""
    ids = _warm(bundle, 40)
    recs = RecommendationEngine(bundle).recommend(ids, "hybrid", 5)
    comp = bundle.model("hybrid").candidates(ids, 200, RecommendationEngine(bundle).owned)
    m = recs.merge(comp, left_on=["customer_id", "recommended_entity_id"], right_on=["customer_id", "product_id"])
    cf = m[m["reason_code"].str.startswith("collaborative")]
    assert (cf["c_als"] >= cf[["c_popularity", "c_category_affinity"]].max(axis=1)).all()
    pop = m[m["reason_code"].str.startswith("popularity")]
    assert (pop["c_popularity"] >= pop[["c_als", "c_category_affinity"]].max(axis=1)).all()
    assoc = m[m["reason_code"].str.startswith("association")]
    assert (assoc["c_association"] >= 0.25 * assoc["score"]).all()


def test_request_validation():
    v = lambda df: validate_request(pd.DataFrame(df), STRATS, 50, 10, "hybrid")  # noqa: E731
    ok = v([{"customer_id": " C1 "}])
    assert ok.iloc[0]["customer_id"] == "C1" and ok.iloc[0]["top_k"] == 10 and ok.iloc[0]["strategy"] == "hybrid"
    for bad in ([{"top_k": 3}], [{"customer_id": "C1", "top_k": 0}], [{"customer_id": "C1", "top_k": 2.5}],
                [{"customer_id": "C1", "strategy": "x"}], [{"customer_id": ""}]):
        with pytest.raises(RequestValidationError):
            v(bad)


def test_activation_is_simulation_only(bundle):
    with pytest.raises(ActivationModeError):
        assert_simulation("live")
    recs = RecommendationEngine(bundle).recommend(_warm(bundle), "hybrid", 5)
    hist = pd.DataFrame({"customer_id": [], "product_name": [], "category": [], "transaction_date": []})
    a = build_audience(recs, hist, bundle.customers, max_rank=2, require_eligible=True)
    assert (a["recommendation_rank"] <= 2).all() and a["is_eligible"].all()
