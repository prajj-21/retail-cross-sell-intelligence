"""Drift evaluation.

PSI (Population Stability Index), numeric features:
    bins = quantiles of the REFERENCE distribution
    PSI  = Σ_b (cur_b − ref_b) · ln(cur_b / ref_b)        (shares per bin, ε-smoothed)
    rule of thumb: < 0.10 stable, 0.10–0.25 moderate shift, > 0.25 significant shift
    Example: ref shares [0.5, 0.5], cur [0.7, 0.3] -> 0.2·ln(1.4) + (−0.2)·ln(0.6) = 0.067 + 0.102 = 0.169

Jensen–Shannon divergence, categorical features (base 2, bounded in [0, 1]):
    JS(P, Q) = ½ KL(P‖M) + ½ KL(Q‖M),  M = ½(P + Q)

What we monitor:
  * feature drift      — customer feature snapshot at the test cutoff (reference) vs now
  * prediction drift   — recommendation score / category mix of the latest batch vs previous batch
  * coverage change    — customer coverage of the latest batch vs previous batch
A controlled *simulated* scenario perturbs the current snapshot to prove detection works;
those rows are labelled scenario='simulated_drift' and never mixed with actual results.
Concept drift / performance degradation requires post-campaign ground truth and is NOT claimed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common.runtime import RunContext, utcnow

EPS = 1e-6


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    ref, cur = pd.to_numeric(ref, errors="coerce").dropna(), pd.to_numeric(cur, errors="coerce").dropna()
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.allclose(cur, edges[0]) else float("inf")
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def js_divergence(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.dropna().astype(str)) | set(cur.dropna().astype(str)))
    p = ref.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + EPS
    q = cur.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy() + EPS
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a * np.log2(a / b)))  # noqa: E731
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _status(v: float, warn: float, alert: float) -> str:
    if not np.isfinite(v):
        return "NOT_EVALUATED"
    return "ALERT" if v >= alert else ("WARN" if v >= warn else "OK")


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, mon: dict, scenario: str, run_id: str) -> list[dict]:
    rows, now = [], utcnow()
    for f in mon.get("drift_features", []):
        if f in ref and f in cur:
            v = psi(ref[f], cur[f], int(mon.get("psi_bins", 10)))
            rows.append(dict(run_id=run_id, scenario=scenario, drift_type="feature", feature=f, method="PSI",
                             value=v, warn_threshold=mon["psi_warn"], alert_threshold=mon["psi_alert"],
                             status=_status(v, mon["psi_warn"], mon["psi_alert"]),
                             reference_rows=len(ref), current_rows=len(cur), evaluated_at=now))
    for f in mon.get("categorical_drift_features", []):
        if f in ref and f in cur:
            v = js_divergence(ref[f], cur[f])
            rows.append(dict(run_id=run_id, scenario=scenario, drift_type="feature", feature=f, method="JS",
                             value=v, warn_threshold=mon["js_warn"], alert_threshold=mon["js_alert"],
                             status=_status(v, mon["js_warn"], mon["js_alert"]),
                             reference_rows=len(ref), current_rows=len(cur), evaluated_at=now))
    return rows


def simulate_drift(cur: pd.DataFrame, sim: dict, seed: int = 0) -> pd.DataFrame:
    """Controlled perturbation: higher spend, more discount-driven and more online behaviour."""
    rng = np.random.default_rng(seed)
    d = cur.copy()
    mult = float(sim.get("monetary_multiplier", 1.45))
    d["monetary_value"] = d["monetary_value"] * mult * rng.lognormal(0, 0.1, len(d))
    d["avg_order_value"] = d["avg_order_value"] * mult
    d["discount_sensitivity"] = (d["discount_sensitivity"] + float(sim.get("discount_shift", 0.2))).clip(0, 1)
    d["online_share"] = (d["online_share"] + float(sim.get("online_share_shift", 0.25))).clip(0, 1)
    d["preferred_channel_observed"] = np.where(d["online_share"] >= 0.5, "Online", "Store")
    return d


def run_monitoring(ctx: RunContext, simulate: bool = True) -> pd.DataFrame:
    cfg, store = ctx.cfg, ctx.store
    mon = cfg.section("monitoring")
    rows: list[dict] = []
    cf = store.read("gold", "customer_features")
    ref = cf[(cf["snapshot"] == "reference") & cf["has_history"]]
    cur = cf[(cf["snapshot"] == "current") & cf["has_history"]]
    rows += feature_drift(ref, cur, mon, "actual", ctx.run_id)
    if simulate:
        rows += feature_drift(ref, simulate_drift(cur, mon.get("simulated_drift", {})), mon, "simulated_drift", ctx.run_id)

    now = utcnow()
    hist = store.read_or_empty("serving", "recommendations_history")
    runs = (hist.groupby("run_id")["generated_at"].max().sort_values().index.tolist()) if len(hist) else []
    if len(runs) >= 2:
        prev, last = hist[hist["run_id"] == runs[-2]], hist[hist["run_id"] == runs[-1]]
        v = psi(prev["recommendation_score"], last["recommendation_score"], int(mon.get("psi_bins", 10)))
        rows.append(dict(run_id=ctx.run_id, scenario="actual", drift_type="prediction", feature="recommendation_score",
                         method="PSI", value=v, warn_threshold=mon["psi_warn"], alert_threshold=mon["psi_alert"],
                         status=_status(v, mon["psi_warn"], mon["psi_alert"]), reference_rows=len(prev),
                         current_rows=len(last), evaluated_at=now))
        v = js_divergence(prev["category"], last["category"])
        rows.append(dict(run_id=ctx.run_id, scenario="actual", drift_type="prediction", feature="recommended_category_mix",
                         method="JS", value=v, warn_threshold=mon["js_warn"], alert_threshold=mon["js_alert"],
                         status=_status(v, mon["js_warn"], mon["js_alert"]), reference_rows=len(prev),
                         current_rows=len(last), evaluated_at=now))
    else:
        rows.append(dict(run_id=ctx.run_id, scenario="actual", drift_type="prediction", feature="recommendation_score",
                         method="PSI", value=float("nan"), warn_threshold=mon["psi_warn"], alert_threshold=mon["psi_alert"],
                         status="NOT_EVALUATED", reference_rows=0, current_rows=len(hist), evaluated_at=now))
    bm = store.read_or_empty("monitoring", "batch_metrics")
    if len(bm) >= 2:
        prev_c, last_c = bm["customer_coverage"].iloc[-2], bm["customer_coverage"].iloc[-1]
        drop = float(prev_c - last_c)
        rows.append(dict(run_id=ctx.run_id, scenario="actual", drift_type="coverage", feature="customer_coverage",
                         method="absolute_change", value=drop, warn_threshold=mon["coverage_drop_alert"] / 2,
                         alert_threshold=mon["coverage_drop_alert"],
                         status=_status(drop, mon["coverage_drop_alert"] / 2, mon["coverage_drop_alert"]),
                         reference_rows=1, current_rows=1, evaluated_at=now))
    df = pd.DataFrame(rows)
    store.write(df, "monitoring", "drift_results", mode="append")
    ctx.log.info("Drift: %s", df.groupby(["scenario", "status"]).size().to_dict())
    return df
