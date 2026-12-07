import numpy as np
import pandas as pd
import pytest

from rcsi.evaluation.metrics import evaluate, per_customer_metrics
from rcsi.monitoring.drift import js_divergence, psi


def _recs(items, cid="u"):
    return pd.DataFrame({"customer_id": cid, "product_id": items, "rank": range(1, len(items) + 1)})


def test_documented_worked_example():
    recs = _recs(list("ABCDE"))
    truth = pd.DataFrame({"customer_id": "u", "product_id": ["B", "E", "X"]})
    m = per_customer_metrics(recs, truth, 5).iloc[0]
    assert m["precision"] == pytest.approx(0.4)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["hit"] == 1
    assert m["ndcg"] == pytest.approx((1 / np.log2(3) + 1 / np.log2(6)) / (1 + 1 / np.log2(3) + 0.5), rel=1e-9)
    assert m["ndcg"] == pytest.approx(0.478, abs=1e-3)
    assert m["ap"] == pytest.approx(0.30)


def test_perfect_and_empty_rankings():
    truth = pd.DataFrame({"customer_id": ["u", "v"], "product_id": ["A", "Z"]})
    recs = pd.concat([_recs(["A", "B"], "u")])          # v receives nothing
    out = evaluate(recs, truth, [2], catalog_size=10, products=pd.DataFrame({"product_id": list("ABZ"), "subcategory": list("xyz")}))
    assert out["ndcg_at_2"] == pytest.approx(0.5)       # 1.0 for u, 0 for v
    assert out["customer_coverage"] == pytest.approx(0.5)
    assert out["catalog_coverage"] == pytest.approx(0.2)


def test_psi_documented_example_and_stability():
    ref = pd.Series([0] * 50 + [1] * 50)
    cur = pd.Series([0] * 70 + [1] * 30)
    assert psi(ref, cur, bins=2) == pytest.approx(0.2 * np.log(1.4) + (-0.2) * np.log(0.6), rel=1e-3)
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)
    assert psi(x, x * 1.5 + 1) > 0.25


def test_js_divergence_bounds():
    a = pd.Series(list("aabb"))
    assert js_divergence(a, a) == pytest.approx(0, abs=1e-6)
    assert js_divergence(pd.Series(list("aaaa")), pd.Series(list("bbbb"))) == pytest.approx(1, abs=1e-3)
