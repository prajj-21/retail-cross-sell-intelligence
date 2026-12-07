import numpy as np
import pandas as pd
import pytest

from rcsi.models.als import ALSRecommender
from rcsi.models.association import AssociationRecommender, mine_pair_rules
from rcsi.models.base import TrainingData
from rcsi.models.bundle import ModelBundle


def test_rule_metrics_match_definition():
    # 10 baskets: A in 5, B in 4, A&B in 3
    rows = [(i, "A") for i in range(5)] + [(i, "B") for i in [0, 1, 2, 7]] + [(i, "C") for i in range(5, 10)]
    b = pd.DataFrame(rows, columns=["basket_id", "item"])
    r = mine_pair_rules(b, "item", min_pair_count=1).set_index(["antecedent", "consequent"])
    ab = r.loc[("A", "B")]
    assert ab["support"] == pytest.approx(0.3)
    assert ab["confidence"] == pytest.approx(3 / 5)
    assert ab["lift"] == pytest.approx((3 / 5) / (4 / 10))
    assert ("A", "C") not in r.index                      # never together


def _td_blocks():
    """Two user groups with disjoint item tastes -> ALS should separate them."""
    users = [f"u{i}" for i in range(200)]
    items = [f"p{j}" for j in range(10)]
    rows = []
    rng = np.random.default_rng(0)
    for i, u in enumerate(users):
        pool = items[:5] if i < 100 else items[5:]
        for p in rng.choice(pool, 3, replace=False):
            rows.append((u, p, 1.0, 1, True))
    inter = pd.DataFrame(rows, columns=["customer_id", "product_id", "strength", "purchase_count", "is_purchased"])
    prods = pd.DataFrame({"product_id": items})
    return TrainingData(as_of=pd.Timestamp("2026-01-01"), transactions=pd.DataFrame(), products=prods,
                        customers=pd.DataFrame(), interactions=inter, category_affinity=pd.DataFrame())


def test_als_learns_group_structure_and_roundtrips(tmp_path):
    td = _td_blocks()
    m = ALSRecommender(factors=2, regularization=0.1, alpha=10, iterations=10).fit(td)   # rank = number of taste groups
    assert m.loss_history[-1] < m.loss_history[0]
    owned = td.interactions[["customer_id", "product_id"]]
    users = td.interactions["customer_id"].unique()
    top1 = m.candidates(users, top_n=1, owned=owned).set_index("customer_id")["product_id"]
    group_a = set(f"p{j}" for j in range(5))
    in_group = [(p in group_a) == (int(u[1:]) < 100) for u, p in top1.items()]
    assert np.mean(in_group) > 0.95          # top recommendation comes from the user's own taste group
    c = m.candidates(users, top_n=3, owned=owned)
    assert c.merge(owned, on=["customer_id", "product_id"]).empty        # owned items never returned
    m.save(tmp_path / "als")
    m2 = ALSRecommender.load(tmp_path / "als")
    np.testing.assert_allclose(m2.user_factors, m.user_factors)
    assert m2.candidates(["unknown"], 5).empty                           # cold start -> no ALS candidates


def test_association_blocks_category_pairs(silver, cfg):
    from rcsi.models.bundle import training_data
    td = training_data(silver, silver.data_end, cfg)
    a = AssociationRecommender(min_pair_count=1, min_confidence=0, min_lift=0,
                               blocked_category_pairs=[["Footwear", "Socks & Innerwear"]]).fit(td)
    cat = td.products.drop_duplicates("subcategory").set_index("subcategory")["category"]
    pairs = set(zip(a.subcat_rules["antecedent"].map(cat), a.subcat_rules["consequent"].map(cat)))
    assert ("Footwear", "Socks & Innerwear") not in pairs and ("Socks & Innerwear", "Footwear") not in pairs


def test_bundle_save_load_identical_recommendations(bundle, tmp_path):
    from rcsi.inference.engine import RecommendationEngine
    ids = bundle.history["customer_id"].unique()[:20]
    a = RecommendationEngine(bundle).recommend(ids, "hybrid", 5, run_id="x")
    b2 = ModelBundle.load(bundle.save(tmp_path / "b"))
    b = RecommendationEngine(b2).recommend(ids, "hybrid", 5, run_id="x")
    pd.testing.assert_frame_equal(a.drop(columns=["generated_at", "valid_until"]),
                                  b.drop(columns=["generated_at", "valid_until"]))


def test_bundle_saves_when_inputs_carry_databricks_attrs(silver, cfg, tmp_path):
    """Regression: on Databricks, toPandas() attaches non-JSON objects (PlanMetrics) to df.attrs,
    which made to_parquet fail while saving the model bundle."""
    import copy
    from rcsi.features.build import SilverData
    from rcsi.models.bundle import build_bundle

    class PlanMetrics:  # stand-in for the Spark Connect object
        pass

    frames = {k: getattr(silver, k).copy() for k in ["customers", "products", "transactions", "returns",
                                                     "engagement", "inventory", "stores"]}
    for df in frames.values():
        df.attrs["metrics"] = PlanMetrics()
    with pytest.raises(TypeError):              # proves the stand-in reproduces the failure
        frames["products"].to_parquet(tmp_path / "x.parquet")
    sd = SilverData(**frames)
    b, _ = build_bundle(sd, sd.data_end, cfg, als_params={"factors": 4, "iterations": 2})
    ModelBundle.load(b.save(tmp_path / "bundle"))   # must not raise
